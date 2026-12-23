//! `uor-r4-q40-serve` — Native pure-integer 40-layer UOR-R4 (`UORQ40`) CLI runtime.
//! Zero `llama.cpp`, zero Python, zero softmax / dense FP matmul in serving.

#[cfg(feature = "cuda")]
mod cuda_rt;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use uor_r4_core::q40::format::OracleRef;
use uor_r4_core::q40::forward::{Q40Model, Q40State, QsaMode};
use uor_r4_core::q40::int_ops::{fnv1a_i32, Q40Luts};
use uor_r4_core::q40::tokenizer::Q40Tokenizer;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_get_string(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)?;
    let rest = line[idx + pat.len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut chars = rest[1..].chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(uc) = char::from_u32(code) {
                            out.push(uc);
                        }
                    }
                }
                other => out.push(other),
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn json_get_usize(line: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)?;
    let rest = line[idx + pat.len()..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn eval_score_logits(logits: &[i32], tgt: usize) -> (f64, bool, bool) {
    let mut mx = logits[0];
    let mut argmx = 0usize;
    for (v, &lv) in logits.iter().enumerate().skip(1) {
        if lv > mx {
            mx = lv;
            argmx = v;
        }
    }
    let lt = logits[tgt];
    let mut greater = 0usize;
    let mut se = 0.0f64;
    let mx_f = (mx as f64) / 65536.0;
    let lt_f = (lt as f64) / 65536.0;
    // Evaluation-only f64 cross-entropy loss (never used inside serving).
    for &lv in logits {
        if lv > lt {
            greater += 1;
        }
        let d = (lv as f64) / 65536.0 - mx_f;
        if d >= -24.0 {
            se += d.exp();
        }
    }
    let nll = mx_f + se.ln() - lt_f;
    (nll, argmx == tgt, greater < 5)
}

fn load_val_seqs(data_path: &str, val_offset: u64, n_eval: usize, seq_len: usize) -> io::Result<Vec<Vec<i32>>> {
    let bytes = std::fs::read(data_path)?;
    let total_tok = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let read_n = (total_tok - val_offset).min((n_eval * 2) as u64) as usize;
    let start = 64 + (val_offset as usize) * 2;
    let mut raw = Vec::with_capacity(read_n);
    for i in 0..read_n {
        let p = start + i * 2;
        raw.push(u16::from_le_bytes([bytes[p], bytes[p + 1]]));
    }
    let mut seqs = Vec::new();
    let mut pos = 0usize;
    let mut collected = 0usize;
    while pos < raw.len() && collected < n_eval {
        while pos < raw.len() && raw[pos] >= 32764 {
            pos += 1;
        }
        let mut s = Vec::new();
        while pos < raw.len() && raw[pos] < 32764 && s.len() < seq_len {
            s.push(raw[pos] as i32);
            pos += 1;
        }
        if s.len() >= 32 {
            collected += s.len() - 1;
            seqs.push(s);
        }
    }
    Ok(seqs)
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if let Some(out_path) = parse_arg(&args, "--emit-luts") {
        let luts = Q40Luts::build();
        let mut s = String::new();
        s.push_str("// Auto-generated exact Q16 integer LUTs from uor-r4-core::q40::int_ops::Q40Luts\n");
        let emit_arr = |buf: &mut String, name: &str, arr: &[i32; 257]| {
            buf.push_str(&format!("export const {}: readonly number[] = [", name));
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    buf.push(',');
                }
                buf.push_str(&v.to_string());
            }
            buf.push_str("];\n");
        };
        emit_arr(&mut s, "Q40_LUT_SIGMOID", &luts.sigmoid);
        emit_arr(&mut s, "Q40_LUT_SOFTPLUS", &luts.softplus);
        emit_arr(&mut s, "Q40_LUT_DECAY_EXP", &luts.decay_exp);
        std::fs::write(&out_path, s)?;
        println!("[emit-luts] wrote {}", out_path);
        return Ok(());
    }

    let qsa_mode = match parse_arg(&args, "--qsa-mode").as_deref() {
        Some("diag-softmax") => QsaMode::DiagSoftmax,
        _ => QsaMode::CubicRational,
    };
    let use_cuda = has_flag(&args, "--cuda");

    if let Some(micro_path) = parse_arg(&args, "--micro") {
        let mut model = Q40Model::load_micro(&PathBuf::from(&micro_path), 128)?;
        if has_flag(&args, "--plant-moe-flip") {
            let m = model.hot.meta("blk.0.ffn_gate_exps.weight").unwrap();
            let off = (model.hot.data_base + m.offset) as usize;
            if let uor_r4_core::q40::forward::MoeSource::InMemory(ref mut f) = model.moe {
                f.bytes[off] ^= 1;
            }
        }
        if has_flag(&args, "--plant-ple-flip") {
            if let uor_r4_core::q40::forward::PleSource::InMemory(ref mut b) = model.ple {
                b[0] ^= 1;
            }
        }
        let tokens: Vec<i32> = (1..=8).map(|i| i * 7 + 3).collect();
        let mut st = Q40State::new(&model.cfg);
        let t0 = Instant::now();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward_token(tok, &mut st, qsa_mode, None)?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let h_cpu = fnv1a_i32(&cpu_logits);
        let top1_cpu = cpu_logits.iter().enumerate().max_by_key(|(_, &v)| v).map(|(i, _)| i).unwrap_or(0);
        println!(
            "[micro-cpu] tokens={} mode={:?} top1={} logits_fnv1a64=0x{:016x} elapsed={:.3}s ({:.2} tok/s)",
            tokens.len(), qsa_mode, top1_cpu, h_cpu, dt, tokens.len() as f64 / dt
        );

        #[cfg(feature = "cuda")]
        if use_cuda {
            let mut gpu = cuda_rt::Q40CudaEngine::from_model(&model, None, 128)?;
            let mut gpu_logits = vec![0i32; model.cfg.vocab_size];
            let mut top1_gpu = 0i32;
            let tg0 = Instant::now();
            for (ti, &tok) in tokens.iter().enumerate() {
                if ti + 1 == tokens.len() {
                    gpu.forward_token(tok, qsa_mode, Some(&mut gpu_logits), Some(&mut top1_gpu))?;
                } else {
                    gpu.forward_token(tok, qsa_mode, None, None)?;
                }
            }
            let dtg = tg0.elapsed().as_secs_f64();
            let h_gpu = fnv1a_i32(&gpu_logits);
            let max_diff = cpu_logits.iter().zip(gpu_logits.iter()).map(|(a, b)| (a - b).abs()).max().unwrap_or(0);
            println!(
                "[micro-gpu] tokens={} mode={:?} top1={} logits_fnv1a64=0x{:016x} max_abs_diff={} elapsed={:.3}s ({:.2} tok/s)",
                tokens.len(), qsa_mode, top1_gpu, h_gpu, max_diff, dtg, tokens.len() as f64 / dtg
            );
            if max_diff != 0 || h_gpu != h_cpu {
                for (i, (a, b)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
                    if a != b {
                        eprintln!("  first diff idx={} cpu={} gpu={}", i, a, b);
                        break;
                    }
                }
                std::process::exit(2);
            }
            println!("[micro-parity] EXACT_MATCH CPU == CUDA (max_abs_diff=0)");
        }

        if let Some(json_out) = parse_arg(&args, "--dump-json") {
            let mut s = format!("{{\"fnv1a64\":\"0x{:016x}\",\"top1\":{},\"logits\":[", h_cpu, top1_cpu);
            for (i, v) in cpu_logits.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&v.to_string());
            }
            s.push_str("]}\n");
            std::fs::write(json_out, s)?;
        }
        return Ok(());
    }

    if let Some(dir) = parse_arg(&args, "--model-dir") {
        let dir_p = PathBuf::from(&dir);
        let t_load = Instant::now();
        let mut model = Q40Model::load_dir(&dir_p, 1024)?;
        println!(
            "[q40] loaded hot_core ({} tensors) + 40 MoE + PLE in {:.2}s",
            model.hot.tensors.len(),
            t_load.elapsed().as_secs_f64()
        );

        #[cfg(feature = "cuda")]
        if use_cuda {
            let tu = Instant::now();
            let mut gpu = cuda_rt::Q40CudaEngine::from_model(&model, Some(&dir_p), 1024)?;
            println!("[q40-cuda] uploaded hot_core + 40 MoE shards to RTX 4090 VRAM in {:.2}s", tu.elapsed().as_secs_f64());

            if has_flag(&args, "--verify-cpu-gpu") {
                let oracle = OracleRef::load(&PathBuf::from(parse_arg(&args, "--verify-oracle").unwrap()))?;
                let mut st = Q40State::new(&model.cfg);
                let mut cpu_logits = Vec::new();
                for (ti, &tok) in oracle.tokens.iter().enumerate() {
                    cpu_logits = model.forward_token_opt(tok, &mut st, qsa_mode, None, ti + 1 == oracle.tokens.len())?;
                }
                gpu.reset()?;
                let mut gpu_logits = vec![0i32; model.cfg.vocab_size];
                let mut top1_gpu = 0i32;
                let tg = Instant::now();
                for (ti, &tok) in oracle.tokens.iter().enumerate() {
                    if ti + 1 == oracle.tokens.len() {
                        gpu.forward_token(tok, qsa_mode, Some(&mut gpu_logits), Some(&mut top1_gpu))?;
                    } else {
                        gpu.forward_token(tok, qsa_mode, None, None)?;
                    }
                }
                let dtg = tg.elapsed().as_secs_f64();
                let h_cpu = fnv1a_i32(&cpu_logits);
                let h_gpu = fnv1a_i32(&gpu_logits);
                let max_diff = cpu_logits.iter().zip(gpu_logits.iter()).map(|(a, b)| (a - b).abs()).max().unwrap_or(0);
                println!(
                    "[40L-cpu-gpu] mode={:?} n_tok={} cpu_fnv1a64=0x{:016x} gpu_fnv1a64=0x{:016x} max_abs_diff={} top1_gpu={} gpu_time={:.3}s ({:.2} tok/s)",
                    qsa_mode, oracle.tokens.len(), h_cpu, h_gpu, max_diff, top1_gpu, dtg, oracle.tokens.len() as f64 / dtg
                );
                if max_diff != 0 || h_cpu != h_gpu {
                    eprintln!("[40L-cpu-gpu] MISMATCH!");
                    std::process::exit(2);
                }
                println!("[40L-parity] EXACT_MATCH 40-LAYER CPU == CUDA (max_abs_diff=0)");
            }

            if let Some(data_path) = parse_arg(&args, "--eval-nll") {
                let val_off: u64 = parse_arg(&args, "--val-offset").and_then(|v| v.parse().ok()).unwrap_or(654_250_223);
                let n_eval: usize = parse_arg(&args, "--n-eval").and_then(|v| v.parse().ok()).unwrap_or(4096);
                let seq_len: usize = parse_arg(&args, "--seq-len").and_then(|v| v.parse().ok()).unwrap_or(512);
                let label = parse_arg(&args, "--label").unwrap_or_else(|| "q40_cuda".to_string());
                let seqs = load_val_seqs(&data_path, val_off, n_eval, seq_len)?;
                let mut sum_nll = 0.0f64;
                let mut n_pred = 0usize;
                let mut n_top1 = 0usize;
                let mut n_top5 = 0usize;
                let mut logits = vec![0i32; model.cfg.vocab_size];
                let te0 = Instant::now();
                for (si, seq) in seqs.iter().enumerate() {
                    gpu.reset()?;
                    let l_len = seq.len() - 1;
                    for i in 0..l_len {
                        gpu.forward_token(seq[i], qsa_mode, Some(&mut logits), None)?;
                        let tgt = seq[i + 1] as usize;
                        let (nll, t1, t5) = eval_score_logits(&logits, tgt);
                        sum_nll += nll;
                        if t1 { n_top1 += 1; }
                        if t5 { n_top5 += 1; }
                        n_pred += 1;
                    }
                    println!(
                        "[eval-progress] seq {}/{} n_pred={} running_nll={:.4} top1={:.2}% elapsed={:.1}s",
                        si + 1, seqs.len(), n_pred, sum_nll / n_pred as f64,
                        100.0 * n_top1 as f64 / n_pred as f64, te0.elapsed().as_secs_f64()
                    );
                    let _ = io::stdout().flush();
                }
                let eval_s = te0.elapsed().as_secs_f64();
                println!(
                    "[Q40-NLL] label={} mode={:?} seqs={} n_pred={} val_nll={:.4} top1={:.2}% top5={:.2}% eval_s={:.2} ({:.1} tok/s)",
                    label, qsa_mode, seqs.len(), n_pred,
                    sum_nll / n_pred.max(1) as f64,
                    100.0 * n_top1 as f64 / n_pred.max(1) as f64,
                    100.0 * n_top5 as f64 / n_pred.max(1) as f64,
                    eval_s, n_pred as f64 / eval_s.max(1e-6)
                );
            }

            if has_flag(&args, "--serve-stdio") {
                let tok_bin = Q40Tokenizer::load(&dir_p.join("uorq40_tokenizer.bin"))?;
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                eprintln!("[serve-stdio] ready mode={:?}", qsa_mode);
                for line_res in stdin.lock().lines() {
                    let line = line_res?;
                    if line.trim().is_empty() { continue; }
                    let id = json_get_string(&line, "id").unwrap_or_default();
                    let prompt = json_get_string(&line, "prompt").unwrap_or_default();
                    let max_new = json_get_usize(&line, "max_tokens").unwrap_or(256);
                    let pids = tok_bin.encode(&prompt);
                    gpu.reset()?;
                    let t0 = Instant::now();
                    let mut top1 = 0i32;
                    for (i, &tid) in pids.iter().enumerate() {
                        if i + 1 == pids.len() {
                            gpu.forward_token(tid, qsa_mode, None, Some(&mut top1))?;
                        } else {
                            gpu.forward_token(tid, qsa_mode, None, None)?;
                        }
                    }
                    let mut gen = Vec::new();
                    for _ in 0..max_new {
                        gen.push(top1);
                        if top1 == tok_bin.eos_id as i32 || top1 == 248044 || top1 == 248046 {
                            break;
                        }
                        if gen.len() >= max_new { break; }
                        gpu.forward_token(top1, qsa_mode, None, Some(&mut top1))?;
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    let text = tok_bin.decode(&gen);
                    let tok_s = (gen.len() as f64) / dt.max(1e-6);
                    writeln!(
                        stdout,
                        "{{\"id\":\"{}\",\"n_prompt\":{},\"n_gen\":{},\"tok_s\":{:.2},\"completion\":\"{}\"}}",
                        json_escape(&id), pids.len(), gen.len(), tok_s, json_escape(&text)
                    )?;
                    stdout.flush()?;
                }
            }
            return Ok(());
        }

        if let Some(oracle_path) = parse_arg(&args, "--verify-oracle") {
            let oracle = OracleRef::load(&PathBuf::from(oracle_path))?;
            let t0 = Instant::now();
            model.verify_against_oracle(&oracle, qsa_mode)?;
            println!("[verify-oracle] elapsed={:.2}s", t0.elapsed().as_secs_f64());
            return Ok(());
        }
    }

    let _ = use_cuda;
    eprintln!("Usage: uor-r4-q40-serve [--micro path | --model-dir dir] [--cuda] [--qsa-mode cubic|diag-softmax] ...");
    std::process::exit(1);
}
