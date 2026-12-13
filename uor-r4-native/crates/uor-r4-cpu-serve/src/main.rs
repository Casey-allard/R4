#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Instant;
    use uor_r4_core::model::{
        extract_clean_qa_turns, forward_step_exact, forward_step_with_rep_penalty,
        inspect_json_top_keys, run_rung1_recall_suite, BpeFastEncoder, CleanTurnsResult,
        SimpleVocabDecoder, UorlV2Model, UorlV2State, UortDataset,
    };
    use uor_r4_core::v9::{UorlV9Model, UorlV9RuntimeState, UORL_V9_VERSION};
    use uor_r4_core::{SpeakerPhase, TIER_1_5M, TIER_256K, TIER_6M, TIER_SUB1GB};
    use uor_r4_cpu_serve::{LockFreePairWorker, NativeHopfServeModel, NativeHopfWeights};

    fn run_trained_uorl_cpu(
        uorl_path: &str,
        tokenizer_path: Option<&str>,
        prompt_text: Option<&str>,
        tokens: usize,
        gen_tokens: usize,
        streams: usize,
    ) {
        // Peek magic + version to dispatch UORL v9 cleanly while keeping v2-v8 100% untouched
        if let Ok(mut f) = File::open(uorl_path) {
            use std::io::Read;
            let mut hdr8 = [0u8; 8];
            if f.read_exact(&mut hdr8).is_ok()
                && &hdr8[0..4] == b"UORL"
                && u32::from_le_bytes([hdr8[4], hdr8[5], hdr8[6], hdr8[7]]) == UORL_V9_VERSION
            {
                let t_load = Instant::now();
                let model = match UorlV9Model::load_file(uorl_path) {
                    Ok(m) => Arc::new(m),
                    Err(e) => {
                        eprintln!("ERROR loading UORL v9 {uorl_path}: {e}");
                        std::process::exit(1);
                    }
                };
                let hdr = &model.header;
                let file_bytes = std::fs::metadata(uorl_path).map(|m| m.len()).unwrap_or(0);
                println!(
                    "=== UOR-R4 UORL v9 CPU Serve Verification (Nested S^3 + Cl+(0,6) + Kuramoto + Sparsemax) ===\n\
                     File={} ({:.2} MB) | loaded in {:.1} ms | sub-1GB_tier_ref={}M params\n\
                     Config: blocks={} d={} heads={} window={} max_l={} experts={} vocab={} | embedded_tok={} | embedded_manifest={}",
                    uorl_path,
                    (file_bytes as f64) / (1024.0 * 1024.0),
                    t_load.elapsed().as_secs_f64() * 1e3,
                    TIER_SUB1GB.total_params() / 1_000_000,
                    hdr.num_blocks,
                    hdr.d_model,
                    hdr.num_heads,
                    model.ext.window_slots,
                    model.ext.max_l,
                    hdr.num_experts,
                    hdr.vocab_size,
                    model.embedded_tokenizer_json.is_some(),
                    model.embedded_manifest_json.is_some()
                );
                let chk = model.compute_parity_checksum();
                if hdr.parity_checksum != 0 {
                    assert_eq!(
                        chk, hdr.parity_checksum,
                        "CRITICAL: UORL v9 parity checksum mismatch: 0x{:016x} != 0x{:016x}",
                        chk, hdr.parity_checksum
                    );
                    println!("  [UORL v9 PARITY]            BIT-EXACT MATCH (0x{:016x})", chk);
                }
                let mut st = UorlV9RuntimeState::new(&model);
                let mut tok = 1usize;
                for _ in 0..16 {
                    tok = model.step_token(tok, &mut st);
                }
                let t0 = Instant::now();
                let mut h1: u64 = 0;
                for _ in 0..tokens {
                    tok = model.step_token(tok, &mut st);
                    h1 = h1.wrapping_mul(6364136223846793005).wrapping_add(tok as u64);
                }
                let secs1 = t0.elapsed().as_secs_f64().max(1e-9);
                let tps1 = (tokens as f64) / secs1;
                println!(
                    "  [UORL v9 1-THREAD]          {:.1} tok/s | {:.2} us/tok | checksum=0x{:016x}",
                    tps1,
                    (secs1 * 1e6) / (tokens as f64),
                    h1
                );
                let _ = (tokenizer_path, prompt_text, gen_tokens, streams);
                return;
            }
        }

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

        // 1. Cross-architecture (GPU -> x86/ARM) exact parity checksum check (UORL v4/v5/v6/v7/v8)
        let t_len = 32usize;
        let vocab = hdr.vocab_size as usize;
        let mut p_state = UorlV2State::new(hdr);
        let mut parity_chk: u64 = if hdr.version >= 8 {
            0x554F_524C_0008_0000
        } else if hdr.version >= 7 {
            0x554F_524C_0007_0000
        } else if hdr.version >= 6 {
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
                        for gi in 0..gen_tokens {
                            pout.push(nxt);
                            rec.push(nxt);
                            if (gi + 1) % 8 == 0 && dec.decode(&pout).contains("\nUser:") {
                                break;
                            }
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
                        let full_out = dec.decode(&pout);
                        let trimmed = match full_out.find("\nUser:") {
                            Some(idx) => &full_out[..idx],
                            None => full_out.as_str(),
                        };
                        println!(
                            "  [CPU PROMPT]                {} => {}",
                            ptxt.replace('\n', "\\n"),
                            trimmed.replace('\n', "\\n")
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

    fn truncate_chars(s: &str, max_chars: usize) -> String {
        let mut out = String::new();
        for (idx, ch) in s.chars().enumerate() {
            if idx >= max_chars {
                out.push_str("...");
                break;
            }
            out.push(ch);
        }
        out.replace('\n', "\\n").replace('\r', "")
    }

    fn collect_shards_rec(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        entries.sort();
        for p in entries {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                if matches!(
                    fname.as_str(),
                    "inputs" | "meta" | "metadata" | "target" | ".git" | "logs"
                ) {
                    continue;
                }
                collect_shards_rec(&p, out);
            } else if p.is_file() {
                if fname.starts_with("counts")
                    || fname.starts_with("rate")
                    || fname.contains("receipt")
                    || fname.contains("merkle")
                    || fname.contains("manifest")
                    || fname.contains("sha256")
                    || fname.contains("checksum")
                    || fname.contains("readme")
                    || fname.contains("license")
                    || fname.contains("tokenizer")
                    || fname.contains("vocab")
                    || fname.contains("config")
                    || fname.contains("index")
                    || fname.contains("metrics")
                    || fname.contains("dropped")
                    || fname.contains("segments")
                    || fname.contains("bank")
                {
                    continue;
                }
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(
                    ext.as_str(),
                    "zst" | "jsonl" | "ndjson" | "txt" | "json" | "log" | "tsv"
                ) {
                    out.push(p);
                }
            }
        }
    }

    fn collect_corpus_shards(root_spec: &str) -> Vec<PathBuf> {
        let mut shards = Vec::new();
        for part in root_spec.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p = Path::new(trimmed);
            if p.is_file() {
                shards.push(p.to_path_buf());
            } else if p.is_dir() {
                collect_shards_rec(p, &mut shards);
            } else {
                eprintln!("WARNING: corpus path does not exist: {trimmed}");
            }
        }
        shards.sort();
        shards.dedup();
        shards
    }

    /// Streams lines read-only from either a `.zst` compressed shard (via `zstd -dc`) or a plain text/JSONL file.
    /// Callback returns `true` to continue reading or `false` to stop early.
    fn for_each_shard_line<F>(path: &Path, mut cb: F) -> Result<(), String>
    where
        F: FnMut(&str) -> bool,
    {
        let is_zst = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("zst"))
            .unwrap_or(false);
        if is_zst {
            let mut child = Command::new("zstd")
                .args(["-dc", "--no-progress"])
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Failed to spawn `zstd -dc` for {}: {e}", path.display()))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| format!("Missing stdout pipe from zstd for {}", path.display()))?;
            let mut reader = BufReader::with_capacity(1024 * 1024, stdout);
            let mut line = String::with_capacity(4096);
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if !cb(&line) {
                            let _ = child.kill();
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!("Read error streaming {}: {e}", path.display()));
                    }
                }
            }
            let _ = child.wait();
            Ok(())
        } else {
            let f = File::open(path)
                .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
            let mut reader = BufReader::with_capacity(1024 * 1024, f);
            let mut line = String::with_capacity(4096);
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if !cb(&line) {
                            break;
                        }
                    }
                    Err(e) => return Err(format!("Read error reading {}: {e}", path.display())),
                }
            }
            Ok(())
        }
    }

    fn run_inspect_raw_corpus(root_spec: &str) {
        let shards = collect_corpus_shards(root_spec);
        let total_bytes: u64 = shards
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        println!(
            "=== UOR-R4 Raw Donor Corpus Inspection (Pure Rust, Read-Only, Plain + .zst) ===\n\
             Root={} | Shards={} | TotalSize={:.2} MB",
            root_spec,
            shards.len(),
            (total_bytes as f64) / (1024.0 * 1024.0)
        );
        if shards.is_empty() {
            eprintln!("ERROR: No shard files found under {root_spec}");
            std::process::exit(2);
        }
        for (idx, p) in shards.iter().take(5).enumerate() {
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            println!(
                "  [SHARD {}] {} ({:.2} MB)",
                idx + 1,
                p.display(),
                (sz as f64) / (1024.0 * 1024.0)
            );
        }

        // Sample evenly across up to 20 shards (100 non-empty lines/shard = up to 2,000 records)
        let shard_step = (shards.len() / 20).max(1);
        let mut key_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut scanned = 0usize;
        let mut kept_convs = 0usize;
        let mut kept_turns = 0usize;
        let mut multi_turn_convs = 0usize;
        let mut stripped_think = 0usize;
        let mut dropped_preamble = 0usize;
        let mut dropped_short = 0usize;
        let mut unparsed = 0usize;
        let mut clean_samples: Vec<(String, Vec<(String, String)>, bool)> = Vec::new();
        let mut fail_samples: Vec<(String, String)> = Vec::new();

        for sp in shards.iter().step_by(shard_step).take(20) {
            let shard_label = sp
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .to_string();
            let mut per_shard = 0usize;
            if let Err(e) = for_each_shard_line(sp, |line| {
                let t = line.trim();
                if t.is_empty() {
                    return true;
                }
                scanned += 1;
                per_shard += 1;
                for k in inspect_json_top_keys(t) {
                    *key_counts.entry(k).or_insert(0) += 1;
                }
                match extract_clean_qa_turns(t) {
                    CleanTurnsResult::Clean {
                        turns,
                        stripped_think: st,
                    } => {
                        kept_convs += 1;
                        kept_turns += turns.len();
                        if turns.len() > 1 {
                            multi_turn_convs += 1;
                        }
                        if st {
                            stripped_think += 1;
                        }
                        if clean_samples.len() < 3 {
                            clean_samples.push((shard_label.clone(), turns, st));
                        }
                    }
                    CleanTurnsResult::DroppedPreamble => {
                        dropped_preamble += 1;
                        if fail_samples.len() < 3 {
                            fail_samples.push(("DroppedPreamble".to_string(), truncate_chars(t, 220)));
                        }
                    }
                    CleanTurnsResult::DroppedShort => {
                        dropped_short += 1;
                    }
                    CleanTurnsResult::Unparsed => {
                        unparsed += 1;
                        if fail_samples.len() < 3 {
                            fail_samples.push(("Unparsed".to_string(), truncate_chars(t, 220)));
                        }
                    }
                }
                per_shard < 100 && scanned < 2000
            }) {
                eprintln!("WARNING: {e}");
            }
            if scanned >= 2000 {
                break;
            }
        }

        let mut sorted_keys: Vec<(String, usize)> = key_counts.into_iter().collect();
        sorted_keys.sort_by(|a, b| b.1.cmp(&a.1));
        print!("  [TOP JSON KEYS] ");
        for (k, c) in sorted_keys.iter().take(12) {
            print!("{k}={c} ");
        }
        println!();
        println!(
            "  [SAMPLE STATS (n={})] kept_convs={} ({:.1}%, turns={}, multi_turn={}, stripped_think={}) | dropped_preamble={} | dropped_short={} | unparsed={}",
            scanned,
            kept_convs,
            (kept_convs as f64) * 100.0 / (scanned.max(1) as f64),
            kept_turns,
            multi_turn_convs,
            stripped_think,
            dropped_preamble,
            dropped_short,
            unparsed
        );
        for (idx, (sh, turns, st)) in clean_samples.iter().enumerate() {
            println!(
                "  [CLEAN SAMPLE #{} ({}, turns={}, stripped_think={})]",
                idx + 1,
                sh,
                turns.len(),
                st
            );
            for (ti, (p, a)) in turns.iter().enumerate() {
                println!(
                    "    [Turn {}] User: {}\n             Assistant: {}",
                    ti + 1,
                    truncate_chars(p, 160),
                    truncate_chars(a, 200)
                );
            }
        }
        for (idx, (reason, raw)) in fail_samples.iter().enumerate() {
            println!("  [REJECT SAMPLE #{} ({})] {}", idx + 1, reason, raw);
        }
        if kept_convs == 0 {
            eprintln!("ERROR: Inspection kept 0 clean conversations!");
            std::process::exit(2);
        }
    }

    fn run_pack_clean_corpus(
        root_spec: &str,
        tokenizer_path: &str,
        out_dir: &str,
        max_records: Option<usize>,
    ) {
        let t0 = Instant::now();
        let shards = collect_corpus_shards(root_spec);
        if shards.is_empty() {
            eprintln!("ERROR: No shard files found under {root_spec}");
            std::process::exit(2);
        }
        let dec = match SimpleVocabDecoder::load_hf_json(tokenizer_path, 4096) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ERROR loading tokenizer {tokenizer_path}: {e}");
                std::process::exit(1);
            }
        };
        let encoder = BpeFastEncoder::from_decoder(&dec);

        println!(
            "=== UOR-R4 Clean Direct-Answer Corpus Packer (Pure Rust, Read-Only Source, Plain + .zst) ===\n\
             Source={} ({} shards) | Tokenizer={} | OutDir={} | MaxRecords={}",
            root_spec,
            shards.len(),
            tokenizer_path,
            out_dir,
            max_records
                .map(|m| m.to_string())
                .unwrap_or_else(|| "ALL".to_string())
        );

        let mut convs: Vec<Vec<(String, String)>> = Vec::new();
        let mut total_lines = 0usize;
        let mut total_turns = 0usize;
        let mut multi_turn_convs = 0usize;
        let mut stripped_think = 0usize;
        let mut dropped_preamble = 0usize;
        let mut dropped_short = 0usize;
        let mut unparsed = 0usize;
        let mut sample_unparsed: Vec<String> = Vec::new();
        let mut reached_limit = false;

        for (s_idx, sp) in shards.iter().enumerate() {
            if let Err(e) = for_each_shard_line(sp, |line| {
                let t = line.trim();
                if t.is_empty() {
                    return true;
                }
                total_lines += 1;
                match extract_clean_qa_turns(t) {
                    CleanTurnsResult::Clean {
                        turns,
                        stripped_think: st,
                    } => {
                        if st {
                            stripped_think += 1;
                        }
                        if turns.len() > 1 {
                            multi_turn_convs += 1;
                        }
                        total_turns += turns.len();
                        convs.push(turns);
                        if let Some(lim) = max_records {
                            if convs.len() >= lim {
                                reached_limit = true;
                                return false;
                            }
                        }
                    }
                    CleanTurnsResult::DroppedPreamble => dropped_preamble += 1,
                    CleanTurnsResult::DroppedShort => dropped_short += 1,
                    CleanTurnsResult::Unparsed => {
                        unparsed += 1;
                        if sample_unparsed.len() < 3 {
                            sample_unparsed.push(truncate_chars(t, 220));
                        }
                    }
                }
                true
            }) {
                eprintln!("ERROR streaming shard {}: {e}", sp.display());
                std::process::exit(2);
            }
            if (s_idx + 1) % 25 == 0 || s_idx + 1 == shards.len() || reached_limit {
                println!(
                    "  [SCAN {}/{}] lines={} | kept_convs={} (turns={}, multi_turn={}, stripped_think={}) | dropped_preamble={} | dropped_short={} | unparsed={} | {:.1}s",
                    s_idx + 1,
                    shards.len(),
                    total_lines,
                    convs.len(),
                    total_turns,
                    multi_turn_convs,
                    stripped_think,
                    dropped_preamble,
                    dropped_short,
                    unparsed,
                    t0.elapsed().as_secs_f64()
                );
            }
            if reached_limit {
                break;
            }
        }

        let min_required = max_records.map(|m| m.min(1000)).unwrap_or(1000);
        if convs.len() < min_required {
            eprintln!(
                "ERROR: Only {} clean conversations extracted (required >= {}). Stopping safely so GPU training does not run on an unparsed schema!",
                convs.len(),
                min_required
            );
            for (idx, u) in sample_unparsed.iter().enumerate() {
                eprintln!("  [UNPARSED SAMPLE #{}] {}", idx + 1, u);
            }
            std::process::exit(2);
        }

        // Deterministic splitmix64 Fisher-Yates shuffle so train & held-out val share identical distribution
        let mut rng: u64 = 0x554F_524C_2026_0018;
        for idx in (1..convs.len()).rev() {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (idx + 1);
            convs.swap(idx, j);
        }

        // Deterministic multi-threaded BPE encoding across all CPU cores (bit-identical regardless of core count)
        let t_enc = Instant::now();
        let n_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(convs.len().max(1));
        let chunk_sz = (convs.len() + n_workers - 1) / n_workers;
        println!(
            "  [ENCODE] Encoding {} conversations ({} turns) across {} CPU threads...",
            convs.len(),
            total_turns,
            n_workers
        );

        let chunk_results: Vec<(Vec<u16>, Vec<u8>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in convs.chunks(chunk_sz) {
                let enc_ref = &encoder;
                handles.push(s.spawn(move || {
                    let mut loc_toks: Vec<u16> = Vec::with_capacity(chunk.len().saturating_mul(256));
                    let mut loc_mask: Vec<u8> = Vec::with_capacity(chunk.len().saturating_mul(256));
                    let mut p_buf = String::with_capacity(512);
                    let mut a_buf = String::with_capacity(1024);
                    for turns in chunk {
                        for (prompt, answer) in turns {
                            p_buf.clear();
                            p_buf.push_str("User: ");
                            p_buf.push_str(prompt.trim());
                            p_buf.push_str("\nAssistant:");
                            let before_p = loc_toks.len();
                            enc_ref.encode_into_u16(&p_buf, &mut loc_toks);
                            let p_toks = loc_toks.len() - before_p;
                            loc_mask.resize(loc_mask.len() + p_toks, 0u8);

                            a_buf.clear();
                            a_buf.push(' ');
                            a_buf.push_str(answer.trim());
                            a_buf.push_str("\n\n");
                            let before_a = loc_toks.len();
                            enc_ref.encode_into_u16(&a_buf, &mut loc_toks);
                            let a_toks = loc_toks.len() - before_a;
                            loc_mask.resize(loc_mask.len() + a_toks, 1u8);
                        }
                    }
                    (loc_toks, loc_mask)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("BPE encoder worker panicked"))
                .collect()
        });

        let total_tok_len: usize = chunk_results.iter().map(|(t, _)| t.len()).sum();
        let mut tokens: Vec<u16> = Vec::with_capacity(total_tok_len);
        let mut mask: Vec<u8> = Vec::with_capacity(total_tok_len);
        for (lt, lm) in chunk_results {
            tokens.extend_from_slice(&lt);
            mask.extend_from_slice(&lm);
        }
        println!(
            "  [ENCODE DONE] total_tokens={:.2}M in {:.1}s ({:.2}M tok/s)",
            (tokens.len() as f64) / 1e6,
            t_enc.elapsed().as_secs_f64(),
            (tokens.len() as f64) / (t_enc.elapsed().as_secs_f64().max(1e-6) * 1e6)
        );

        if let Err(e) = fs::create_dir_all(out_dir) {
            eprintln!("ERROR creating output dir {out_dir}: {e}");
            std::process::exit(1);
        }
        let tok_out = format!("{}/train.tokens.u16", out_dir.trim_end_matches('/'));
        let mask_out = format!("{}/train.mask.u8", out_dir.trim_end_matches('/'));
        if let Err(e) = UortDataset::write_uort_uorm(&tok_out, &mask_out, 4096, &tokens, &mask) {
            eprintln!("ERROR writing UORT/UORM files to {out_dir}: {e}");
            std::process::exit(1);
        }

        let mask1 = mask.iter().filter(|&&m| m != 0).count();
        println!(
            "PACK CLEAN CORPUS COMPLETE | shards={} | lines={} | kept_convs={} (turns={}, multi_turn={}, stripped_think={}) | dropped_preamble={} | dropped_short={} | unparsed={} | total_tokens={} ({:.2}M) | mask1={:.2}% | avg_toks/conv={:.1} | elapsed={:.1}s\n  Tokens: {}\n  Mask:   {}",
            shards.len(),
            total_lines,
            convs.len(),
            total_turns,
            multi_turn_convs,
            stripped_think,
            dropped_preamble,
            dropped_short,
            unparsed,
            tokens.len(),
            (tokens.len() as f64) / 1e6,
            (mask1 as f64) * 100.0 / (tokens.len().max(1) as f64),
            (tokens.len() as f64) / (convs.len().max(1) as f64),
            t0.elapsed().as_secs_f64(),
            tok_out,
            mask_out
        );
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
    let mut inspect_raw_corpus: Option<String> = None;
    let mut pack_clean_corpus: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut max_records: Option<usize> = None;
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
            "--inspect-raw-corpus" if i + 1 < args.len() => {
                inspect_raw_corpus = Some(args[i + 1].clone());
                i += 2;
            }
            "--pack-clean-corpus" if i + 1 < args.len() => {
                pack_clean_corpus = Some(args[i + 1].clone());
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-records" if i + 1 < args.len() => {
                max_records = args[i + 1].parse().ok();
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

    if let Some(raw_spec) = inspect_raw_corpus {
        run_inspect_raw_corpus(&raw_spec);
        return;
    }

    if let Some(raw_spec) = pack_clean_corpus {
        let Some(tp) = tokenizer_path.as_deref() else {
            eprintln!("ERROR: --pack-clean-corpus requires --tokenizer <tokenizer.json>");
            std::process::exit(2);
        };
        let Some(od) = out_dir.as_deref() else {
            eprintln!("ERROR: --pack-clean-corpus requires --out-dir <output_dir>");
            std::process::exit(2);
        };
        run_pack_clean_corpus(&raw_spec, tp, od, max_records);
        return;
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
