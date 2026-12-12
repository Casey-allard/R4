#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::env;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Instant;
    use uor_r4_core::model::{
        forward_step_exact, forward_step_with_rep_penalty, run_rung1_recall_suite,
        SimpleVocabDecoder, UorlV2Model, UorlV2State, UortDataset,
    };
    use uor_r4_core::{SpeakerPhase, TIER_1_5M, TIER_256K, TIER_6M};
    use uor_r4_cpu_serve::{LockFreePairWorker, NativeHopfServeModel, NativeHopfWeights};

    fn run_trained_uorl_cpu(
        uorl_path: &str,
        tokenizer_path: Option<&str>,
        prompt_text: Option<&str>,
        tokens: usize,
        gen_tokens: usize,
        streams: usize,
    ) {
        let t_load = Instant::now();
        let model = match UorlV2Model::load_file(uorl_path) {
            Ok(m) => Arc::new(m),
            Err(e) => {
                eprintln!("ERROR loading {uorl_path}: {e}");
                std::process::exit(1);
            }
        };
        let hdr = &model.header;
        let file_bytes = std::fs::metadata(uorl_path).map(|m| m.len()).unwrap_or(0);
        println!(
            "=== UOR-R4 Gate 1 Trained CPU Serve Verification (UORL v{}) ===\n\
             File={} ({:.2} MB) | loaded in {:.1} ms\n\
             Config: blocks={} d={} shared={} expert={} experts={} top_k={} ro_dim={} sh_modes={} vocab={} | train_steps={} | val_BPB={:.3}",
            hdr.version,
            uorl_path,
            (file_bytes as f64) / (1024.0 * 1024.0),
            t_load.elapsed().as_secs_f64() * 1e3,
            hdr.num_blocks,
            hdr.d_model,
            hdr.shared_inter,
            hdr.expert_inter,
            hdr.num_experts,
            hdr.top_k,
            hdr.ro_dim,
            hdr.sh_modes,
            hdr.vocab_size,
            hdr.train_steps,
            (hdr.val_bpb_x1000 as f64) / 1000.0
        );

        // 1. Cross-architecture (GPU -> x86/ARM) exact parity checksum check (UORL v4/v5/v6)
        let t_len = 32usize;
        let vocab = hdr.vocab_size as usize;
        let mut p_state = UorlV2State::new(hdr);
        let mut parity_chk: u64 = if hdr.version >= 6 {
            0x554F_524C_0006_0000
        } else if hdr.version >= 5 {
            0x554F_524C_0005_0000
        } else {
            0x554F_524C_0004_0000
        };
        for t in 0..t_len {
            let tok = ((t * 173 + 29) % vocab) as u32;
            let phase = if (t & 1) == 0 {
                SpeakerPhase::User
            } else {
                SpeakerPhase::Assistant
            };
            let (pred, _, _) = forward_step_exact(&model, &mut p_state, tok, phase, false);
            parity_chk = parity_chk
                .wrapping_mul(6364136223846793005)
                .wrapping_add(pred as u64);
        }
        if hdr.parity_checksum != 0 {
            assert_eq!(
                parity_chk, hdr.parity_checksum,
                "CRITICAL: CPU parity checksum 0x{:016x} != GPU header checksum 0x{:016x}!",
                parity_chk, hdr.parity_checksum
            );
            println!(
                "  [GPU == CPU PARITY]         BIT-EXACT MATCH (0x{:016x})",
                parity_chk
            );
        } else {
            println!("  [CPU PARITY CHECKSUM]       0x{:016x}", parity_chk);
        }

        // 2. Trained-model 1-thread CPU speed benchmark
        let mut st_1t = UorlV2State::new(hdr);
        let mut tok = 42u32 % hdr.vocab_size;
        for _ in 0..32 {
            let (p, _, _) = forward_step_exact(&model, &mut st_1t, tok, SpeakerPhase::User, false);
            tok = p;
        }
        let t0 = Instant::now();
        let mut chk_1t: u64 = 0;
        for step in 0..tokens {
            let phase = if (step & 1) == 0 {
                SpeakerPhase::User
            } else {
                SpeakerPhase::Assistant
            };
            let (p, logit, _) = forward_step_exact(&model, &mut st_1t, tok, phase, false);
            tok = p;
            let mix = ((p as u64) << 32) ^ (logit as u32 as u64);
            chk_1t = chk_1t.wrapping_mul(6364136223846793005).wrapping_add(mix);
        }
        let secs_1t = t0.elapsed().as_secs_f64().max(1e-9);
        let tps_1t = (tokens as f64) / secs_1t;
        println!(
            "  [TRAINED 1-THREAD CPU]      {:.1} tok/s | {:.2} us/tok | checksum=0x{:016x}",
            tps_1t,
            (secs_1t * 1e6) / (tokens as f64),
            chk_1t
        );

        // 3. All-core parallel trained-model serving throughput
        let start_barrier = Arc::new(Barrier::new(streams + 1));
        let mut handles = Vec::with_capacity(streams);
        for _ in 0..streams {
            let m_arc = Arc::clone(&model);
            let b_arc = Arc::clone(&start_barrier);
            handles.push(thread::spawn(move || {
                let mut st = UorlV2State::new(&m_arc.header);
                let mut t = 42u32 % m_arc.header.vocab_size;
                for _ in 0..32 {
                    let (p, _, _) = forward_step_exact(&m_arc, &mut st, t, SpeakerPhase::User, false);
                    t = p;
                }
                b_arc.wait();
                let mut c: u64 = 0;
                for step in 0..tokens {
                    let phase = if (step & 1) == 0 {
                        SpeakerPhase::User
                    } else {
                        SpeakerPhase::Assistant
                    };
                    let (p, logit, _) = forward_step_exact(&m_arc, &mut st, t, phase, false);
                    t = p;
                    let mix = ((p as u64) << 32) ^ (logit as u32 as u64);
                    c = c.wrapping_mul(6364136223846793005).wrapping_add(mix);
                }
                c
            }));
        }
        start_barrier.wait();
        let t0_all = Instant::now();
        for h in handles {
            let c = h.join().expect("worker panicked");
            assert_eq!(c, chk_1t, "CRITICAL: All-core trained-model checksum mismatch!");
        }
        let secs_all = t0_all.elapsed().as_secs_f64().max(1e-9);
        let total_toks = (streams * tokens) as f64;
        println!(
            "  [TRAINED {streams}T ALL-CORE]     {:.1} tok/s | {:.2}x vs 1T | BIT-EXACT",
            total_toks / secs_all,
            (total_toks / secs_all) / tps_1t.max(1e-9)
        );

        // 4. HARD RUNG 1 GATE (L-009 + L-010): store=OFF control vs store=ON emitted-token recall
        let rung1 = run_rung1_recall_suite(&model);
        print!("  [RUNG 1 CPU EMIT (L9/L10)]  ");
        for r in &rung1 {
            print!(
                "L={}: OFF={:.0}% -> ON={:.0}% (asst={:.0}%, leaks={}, U1={}) | ",
                r.seq_len,
                r.no_mem_recall_pct,
                r.mem_recall_pct,
                r.assistant_recall_pct,
                r.cross_speaker_leaks,
                r.u1_isolation_ok
            );
        }
        println!();
        for r in &rung1 {
            assert!(
                r.mem_recall_pct >= 100.0 && r.u1_isolation_ok && r.cross_speaker_leaks == 0,
                "CRITICAL: Rung 1 hard gate failed at L={} (OFF={:.0}%, ON={:.0}%, leaks={}, U1={})",
                r.seq_len,
                r.no_mem_recall_pct,
                r.mem_recall_pct,
                r.cross_speaker_leaks,
                r.u1_isolation_ok
            );
        }
        println!(
            "  [RUNG 1 HARD GATE]          PASS (L-009 emitted-token recall 100% vs L-010 store=OFF control, 0 leaks)"
        );

        // 5. Autoregressive sample generation on CPU (pure LM backbone: Greedy + Rep-Penalty)
        let mut gen_st = UorlV2State::new(hdr);
        let mut g_tok = 1u32 % hdr.vocab_size;
        let mut gen_ids = Vec::with_capacity(gen_tokens);
        for _ in 0..gen_tokens {
            let (p, _, _) = forward_step_exact(&model, &mut gen_st, g_tok, SpeakerPhase::Assistant, false);
            gen_ids.push(p);
            g_tok = p;
        }

        let mut rep_st = UorlV2State::new(hdr);
        let mut r_tok = 1u32 % hdr.vocab_size;
        let mut rep_ids = Vec::with_capacity(gen_tokens);
        for _ in 0..gen_tokens {
            let win = rep_ids.len().saturating_sub(24);
            let (p, _, _) = forward_step_with_rep_penalty(
                &model,
                &mut rep_st,
                r_tok,
                SpeakerPhase::Assistant,
                false,
                &rep_ids[win..],
                32,
            );
            rep_ids.push(p);
            r_tok = p;
        }

        if let Some(tp) = tokenizer_path {
            if let Ok(dec) = SimpleVocabDecoder::load_hf_json(tp, vocab) {
                println!(
                    "  [CPU GREEDY ({gen_tokens} tok)]     {}",
                    dec.decode(&gen_ids).replace('\n', "\\n")
                );
                println!(
                    "  [CPU REP-PEN ({gen_tokens} tok)]    {}",
                    dec.decode(&rep_ids).replace('\n', "\\n")
                );
                if let Some(ptxt) = prompt_text {
                    let pids = dec.encode_greedy(ptxt);
                    if !pids.is_empty() {
                        let mut pst = UorlV2State::new(hdr);
                        let mut rec: Vec<u32> = Vec::with_capacity(pids.len() + gen_tokens);
                        let mut nxt = 0u32;
                        for &pt in &pids {
                            let (p, _, _) = forward_step_exact(&model, &mut pst, pt, SpeakerPhase::User, false);
                            rec.push(pt);
                            nxt = p;
                        }
                        let mut pout = Vec::with_capacity(gen_tokens);
                        for _ in 0..gen_tokens {
                            pout.push(nxt);
                            rec.push(nxt);
                            let ws = rec.len().saturating_sub(24);
                            let (p, _, _) = forward_step_with_rep_penalty(
                                &model,
                                &mut pst,
                                nxt,
                                SpeakerPhase::Assistant,
                                false,
                                &rec[ws..],
                                48,
                            );
                            nxt = p;
                        }
                        println!(
                            "  [CPU PROMPT]                {} => {}",
                            ptxt.replace('\n', "\\n"),
                            dec.decode(&pout).replace('\n', "\\n")
                        );
                    }
                }
            }
        } else {
            println!(
                "  [CPU GREEDY IDS]            {:?}",
                &gen_ids[..gen_ids.len().min(24)]
            );
            println!(
                "  [CPU REP-PEN IDS]           {:?}",
                &rep_ids[..rep_ids.len().min(24)]
            );
        }
    }

    fn run_peek_corpus(tokens_path: &str, mask_path: Option<&str>, tokenizer_path: Option<&str>) {
        const INSPECT_TOKS: usize = 262_144;
        let ds = match UortDataset::load(tokens_path, mask_path, Some(INSPECT_TOKS)) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ERROR inspecting corpus {tokens_path}: {e}");
                std::process::exit(1);
            }
        };
        let n = ds.tokens.len();
        let mask1 = ds.mask.iter().filter(|&&m| m != 0).count();
        let mut transitions: Vec<usize> = Vec::new();
        for i in 1..n {
            if ds.mask[i - 1] == 0 && ds.mask[i] != 0 {
                transitions.push(i);
            }
        }
        println!(
            "=== UOR-R4 Corpus Peek (Pure Rust, First {} tokens) ===\n\
             Tokens={} | Mask={} | vocab={} | mask=1 ratio={:.2}% ({}/{}) | prompt->resp transitions={}",
            n,
            tokens_path,
            mask_path.unwrap_or("<none>"),
            ds.vocab_size,
            (mask1 as f64) * 100.0 / (n.max(1) as f64),
            mask1,
            n,
            transitions.len()
        );
        let Some(tp) = tokenizer_path else {
            println!("  (Pass --tokenizer <tokenizer.json> to decode sample windows and tag frequencies.)");
            return;
        };
        let dec = match SimpleVocabDecoder::load_hf_json(tp, ds.vocab_size as usize) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ERROR loading tokenizer {tp}: {e}");
                std::process::exit(1);
            }
        };
        let all_ids: Vec<u32> = ds.tokens.iter().map(|&t| t as u32).collect();
        let full_text = dec.decode(&all_ids);
        let c_think_open = full_text.matches("<think>").count();
        let c_think_close = full_text.matches("</think>").count();
        let c_user = full_text.matches("User:").count();
        let c_asst = full_text.matches("Assistant:").count();
        let c_im = full_text.matches("<|").count();
        let c_hash = full_text.matches("###").count();
        println!(
            "  [TAG COUNTS in {} tok] <think>={} | </think>={} | User:={} | Assistant:={} | <|={} | ###={}",
            n, c_think_open, c_think_close, c_user, c_asst, c_im, c_hash
        );

        let sample_points: Vec<usize> = if !transitions.is_empty() {
            let step = (transitions.len() / 3).max(1);
            transitions.iter().step_by(step).take(3).copied().collect()
        } else {
            vec![0, (n / 3).min(n), ((2 * n) / 3).min(n)]
        };

        for (idx, &pos) in sample_points.iter().enumerate() {
            let p_start = pos.saturating_sub(64);
            let p_end = pos.min(n);
            let r_end = (pos + 96).min(n);
            let p_ids: Vec<u32> = ds.tokens[p_start..p_end].iter().map(|&t| t as u32).collect();
            let r_ids: Vec<u32> = ds.tokens[p_end..r_end].iter().map(|&t| t as u32).collect();
            let p_txt = dec.decode(&p_ids).replace('\n', "\\n");
            let r_txt = dec.decode(&r_ids).replace('\n', "\\n");
            println!(
                "  [SAMPLE #{} @ tok {}]\n    [PROMPT mask=0] {}\n    [RESP   mask=1] {}",
                idx + 1,
                pos,
                p_txt,
                r_txt
            );
        }
    }

    fn run_sequence_1t(model: &mut NativeHopfServeModel, tokens: usize) -> (u64, f64) {
        let mut tok = 101u32;
        for _ in 0..64 {
            tok = model.step_token(tok, SpeakerPhase::User);
        }
        let t0 = Instant::now();
        let mut checksum: u64 = 0;
        for step in 0..tokens {
            let phase = if (step & 1) == 0 {
                SpeakerPhase::User
            } else {
                SpeakerPhase::Assistant
            };
            tok = model.step_token(tok, phase);
            checksum = checksum.wrapping_mul(6364136223846793005).wrapping_add(tok as u64);
        }
        (checksum, t0.elapsed().as_secs_f64().max(1e-9))
    }

    fn run_sequence_2t(
        model: &mut NativeHopfServeModel,
        worker: &LockFreePairWorker,
        tokens: usize,
    ) -> (u64, f64) {
        let mut tok = 101u32;
        for _ in 0..64 {
            tok = model.step_token_multicore(tok, SpeakerPhase::User, worker);
        }
        let t0 = Instant::now();
        let mut checksum: u64 = 0;
        for step in 0..tokens {
            let phase = if (step & 1) == 0 {
                SpeakerPhase::User
            } else {
                SpeakerPhase::Assistant
            };
            tok = model.step_token_multicore(tok, phase, worker);
            checksum = checksum.wrapping_mul(6364136223846793005).wrapping_add(tok as u64);
        }
        (checksum, t0.elapsed().as_secs_f64().max(1e-9))
    }

    let args: Vec<String> = env::args().collect();
    let mut tier = "256k".to_string();
    let mut tokens: usize = 4096;
    let mut gen_tokens: usize = 48;
    let mut full_bank = true;
    let mut load_uorl: Option<String> = None;
    let mut peek_corpus: Option<String> = None;
    let mut mask_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut prompt_text: Option<String> = None;
    let mut streams: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--load-uorl" if i + 1 < args.len() => {
                load_uorl = Some(args[i + 1].clone());
                i += 2;
            }
            "--peek-corpus" if i + 1 < args.len() => {
                peek_corpus = Some(args[i + 1].clone());
                i += 2;
            }
            "--mask" if i + 1 < args.len() => {
                mask_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tokenizer_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt_text = Some(args[i + 1].clone());
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--tokens" if i + 1 < args.len() => {
                tokens = args[i + 1].parse().unwrap_or(4096);
                i += 2;
            }
            "--gen-tokens" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().unwrap_or(48);
                i += 2;
            }
            "--streams" if i + 1 < args.len() => {
                streams = args[i + 1].parse().unwrap_or(streams).max(1);
                i += 2;
            }
            "--compact-bank" => {
                full_bank = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if let Some(tokens_path) = peek_corpus {
        run_peek_corpus(
            &tokens_path,
            mask_path.as_deref(),
            tokenizer_path.as_deref(),
        );
        return;
    }

    if let Some(uorl_path) = load_uorl {
        run_trained_uorl_cpu(
            &uorl_path,
            tokenizer_path.as_deref(),
            prompt_text.as_deref(),
            tokens,
            gen_tokens,
            streams,
        );
        return;
    }

    let cfg = match tier.as_str() {
        "6m" | "tier3" => TIER_6M,
        "1.5m" | "tier2" => TIER_1_5M,
        _ => TIER_256K,
    };

    println!(
        "UOR-R4 Gate 0 CPU Benchmark | tier={} | blocks={} d={} inter={} experts={} top_k={} | total_params={:.1}M | active_bytes/tok={:.1} KB | cpu_threads={}",
        cfg.name,
        cfg.num_blocks,
        cfg.d_model,
        cfg.expert_inter,
        cfg.num_experts,
        cfg.top_k,
        (cfg.total_params() as f64) / 1e6,
        (cfg.active_bytes_per_token() as f64) / 1024.0,
        streams
    );

    let shared_weights = Arc::new(NativeHopfWeights::new_gate0(cfg, full_bank));

    // 1. Single-thread floor + U(1) speaker-phase zero-crosstalk verification
    let mut model_1t = NativeHopfServeModel::from_shared_weights(Arc::clone(&shared_weights));
    let speaker_ok = model_1t.verify_speaker_phase_isolation();
    assert!(
        speaker_ok,
        "CRITICAL: U(1) speaker-phase isolation check failed!"
    );
    let (checksum_1t, secs_1t) = run_sequence_1t(&mut model_1t, tokens);
    let tps_1t = (tokens as f64) / secs_1t;
    let us_1t = (secs_1t * 1e6) / (tokens as f64);
    println!(
        "  [1-THREAD FLOOR]            {:.1} tok/s | {:.2} us/tok | speaker_U1={} | checksum=0x{:016x}",
        tps_1t, us_1t, speaker_ok, checksum_1t
    );

    // 2. Lock-free 2-core single-stream (concurrent Top-2 H4 experts + 256-cell E8 CSR split)
    let mut model_2t = NativeHopfServeModel::from_shared_weights(Arc::clone(&shared_weights));
    assert!(model_2t.verify_speaker_phase_isolation());
    let pair_worker = LockFreePairWorker::spawn(Arc::clone(&shared_weights));
    let (checksum_2t, secs_2t) = run_sequence_2t(&mut model_2t, &pair_worker, tokens);
    drop(pair_worker);
    assert_eq!(
        checksum_2t, checksum_1t,
        "CRITICAL: Multi-core single-stream checksum diverged from 1-thread baseline!"
    );
    let tps_2t = (tokens as f64) / secs_2t;
    let us_2t = (secs_2t * 1e6) / (tokens as f64);
    println!(
        "  [2-CORE LOCK-FREE STREAM]   {:.1} tok/s | {:.2} us/tok | {:.2}x vs 1T | BIT-EXACT (0x{:016x})",
        tps_2t,
        us_2t,
        tps_2t / tps_1t.max(1e-9),
        checksum_2t
    );

    // 3. All-core parallel speculative / batch throughput with Barrier sync after warmup
    let tokens_per_stream = tokens;
    let start_barrier = Arc::new(Barrier::new(streams + 1));
    let mut handles = Vec::with_capacity(streams);
    for _ in 0..streams {
        let w = Arc::clone(&shared_weights);
        let b = Arc::clone(&start_barrier);
        handles.push(thread::spawn(move || {
            let mut m = NativeHopfServeModel::from_shared_weights(w);
            assert!(m.verify_speaker_phase_isolation());
            let mut tok = 101u32;
            for _ in 0..64 {
                tok = m.step_token(tok, SpeakerPhase::User);
            }
            b.wait();
            let mut checksum: u64 = 0;
            for step in 0..tokens_per_stream {
                let phase = if (step & 1) == 0 {
                    SpeakerPhase::User
                } else {
                    SpeakerPhase::Assistant
                };
                tok = m.step_token(tok, phase);
                checksum = checksum.wrapping_mul(6364136223846793005).wrapping_add(tok as u64);
            }
            checksum
        }));
    }
    start_barrier.wait();
    let t0_all = Instant::now();
    let mut all_match = true;
    for h in handles {
        let chk = h.join().expect("worker panicked");
        if chk != checksum_1t {
            all_match = false;
        }
    }
    let secs_all = t0_all.elapsed().as_secs_f64().max(1e-9);
    assert!(all_match, "CRITICAL: All-core parallel stream checksum mismatch!");
    let total_all_toks = (streams * tokens_per_stream) as f64;
    let tps_all = total_all_toks / secs_all;
    println!(
        "  [ALL-CORE ({streams}T SPEC/BATCH)] {:.1} tok/s | {:.2} us/tok eff | {:.2}x vs 1T | BIT-EXACT",
        tps_all,
        (secs_all * 1e6) / total_all_toks,
        tps_all / tps_1t.max(1e-9)
    );
    println!(
        "RESULT: 1T={:.1} tok/s | 2T-stream={:.1} tok/s | {}T-allcore={:.1} tok/s | 0 floats | 0 MatMul | 0 Softmax | speaker_U1_isolation={}",
        tps_1t, tps_2t, streams, tps_all, speaker_ok
    );
}
