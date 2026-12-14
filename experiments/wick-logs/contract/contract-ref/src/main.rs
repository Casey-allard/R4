// Read-only reference for the Studio WO-04 contract test.
// 1) Greedy log: runs the trainer's own CPU forward (uor-r4-core forward_step_exact, store off)
//    with the exact procedure of uorlContractTest.ts runUorlContractSuite (v2-v8 path):
//    prompt -> "User: {prompt}\nAssistant:" (unless raw), trainer encode_greedy, every prompt token
//    in the User phase, then pure greedy in the Assistant phase, stop at id 2 or "\nUser:".
// 2) Val slice: picks a turn-aligned window from the held-out val tail, writes it as a UORT v1
//    file (64-byte header + u16le) and the trainer's decode of it as the reference text.
use uor_r4_core::model::{forward_step_exact, SimpleVocabDecoder, UorlV2Model, UorlV2State};
use uor_r4_core::v10::UorlV10Model;
use uor_r4_core::SpeakerPhase;

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model_p, tok_p, tail_tok, tail_mask, out) = (&a[1], &a[2], &a[3], &a[4], &a[5]);
    // v10 files (bytes 4..8 = 10) run the same forward with the routed experts read from the E8
    // planes (UorlV10Model::forward_step); every other version runs forward_step_exact.
    let raw = std::fs::read(model_p).expect("model");
    let is_v10 = raw.len() >= 8 && u32::from_le_bytes(raw[4..8].try_into().unwrap()) == 10;
    let (v8, v10) = if is_v10 {
        (None, Some(UorlV10Model::from_bytes(&raw).expect("v10 model")))
    } else {
        (Some(UorlV2Model::from_bytes(&raw).expect("model")), None)
    };
    let hdr = match (&v8, &v10) { (Some(m), _) => &m.header, (_, Some(m)) => &m.base.header, _ => unreachable!() };
    let step = |st: &mut UorlV2State, t: u32, ph: SpeakerPhase| -> u32 {
        match (&v8, &v10) {
            (Some(m), _) => forward_step_exact(m, st, t, ph, false).0,
            (_, Some(m)) => m.forward_step(st, t, ph, false).0,
            _ => unreachable!(),
        }
    };
    let vocab = hdr.vocab_size as usize;
    let dec = SimpleVocabDecoder::load_hf_json(tok_p, vocab).expect("tokenizer");
    println!("model v{} vocab {}{}", hdr.version, vocab, match &v10 {
        Some(m) => format!(" | parity_probe=0x{:016x} header_parity=0x{:016x}", m.parity_probe(), hdr.parity_checksum),
        None => String::new(),
    });

    let cases: [(&str, usize, bool); 5] = [
        ("The quick brown fox", 32, false),
        ("What is the capital of France?", 48, true),
        ("Explain the Hopf fibration.", 48, true),
        ("Write a short poem about the sea.", 48, true),
        ("2 + 2 =", 16, true),
    ];
    let mut js = String::from("[\n");
    for (ci, (prompt, max_new, tmpl)) in cases.iter().enumerate() {
        let input = if *tmpl { format!("User: {}\nAssistant:", prompt.trim()) } else { prompt.to_string() };
        let mut ids: Vec<u32> = dec.encode_greedy(&input).into_iter().map(|x| x % vocab as u32).collect();
        if ids.is_empty() {
            ids = input.bytes().map(|b| b as u32 % vocab as u32).collect();
            if ids.is_empty() { ids.push(1); }
        }
        let mut st = UorlV2State::new(hdr);
        let mut next = 1u32;
        for &t in &ids {
            next = step(&mut st, t, SpeakerPhase::User);
        }
        let mut gen: Vec<u32> = Vec::new();
        let mut reply = String::new();
        for _ in 0..*max_new {
            if next == 2 { break; }
            gen.push(next);
            reply.push_str(&dec.decode(&[next]));
            if let Some(i) = reply.find("\nUser:") { reply.truncate(i); break; }
            next = step(&mut st, next, SpeakerPhase::Assistant);
        }
        let joint = dec.decode(&gen);
        println!("case {ci}: prompt_ids={:?}\n  reply(per-piece)={:?}\n  joint_decode_equal_prefix={}", ids, reply, joint.starts_with(&reply));
        js.push_str(&format!(
            "  {{\"prompt\": {}, \"maxNewTokens\": {}, \"useChatTemplate\": {}, \"expectedReply\": {}, \"expectedTokenIds\": {:?}}}{}\n",
            json_str(prompt), max_new, tmpl, json_str(&reply), gen, if ci + 1 < cases.len() { "," } else { "" }));
    }
    js.push(']');
    std::fs::write(format!("{out}/greedy_log.json"), js).unwrap();

    // Val slice: last 8192 corpus tokens are in the held-out val tail. Take the first turn start
    // (mask 0 after mask 1) and run to the 3rd turn start after it.
    let tb = std::fs::read(tail_tok).unwrap();
    let mb = std::fs::read(tail_mask).unwrap();
    let toks: Vec<u16> = tb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(toks.len(), mb.len());
    let starts: Vec<usize> = (1..mb.len()).filter(|&i| mb[i] == 0 && mb[i - 1] != 0).collect();
    let (s0, s1) = (starts[0], starts[3.min(starts.len() - 1)]);
    let slice = &toks[s0..s1];
    let ids32: Vec<u32> = slice.iter().map(|&x| x as u32).collect();
    let text = dec.decode(&ids32);
    let reenc = dec.encode_greedy(&text);
    let first_diff = reenc.iter().zip(&ids32).position(|(x, y)| x != y);
    println!("val slice: tail offsets {s0}..{s1} ({} tokens, {} chars); trainer re-encode equal={} first_diff={:?} reenc_len={}",
        slice.len(), text.len(), reenc == ids32, first_diff, reenc.len());
    let mut u = vec![0u8; 64];
    u[0..4].copy_from_slice(b"UORT");
    u[4..8].copy_from_slice(&1u32.to_le_bytes());
    u[8..16].copy_from_slice(&(slice.len() as u64).to_le_bytes());
    u[16..20].copy_from_slice(&(vocab as u32).to_le_bytes());
    for &t in slice { u.extend_from_slice(&t.to_le_bytes()); }
    std::fs::write(format!("{out}/val_slice.uort"), u).unwrap();
    std::fs::write(format!("{out}/val_slice.txt"), &text).unwrap();
    println!("--- val slice text (first 300 chars) ---\n{}", text.chars().take(300).collect::<String>());
}
