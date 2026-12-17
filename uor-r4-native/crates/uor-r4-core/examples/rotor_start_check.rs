//! Stage 2A gates G1 and G2 on a real V11-F checkpoint: with zero rotor weights mode 11 must equal mode 10 bit for bit
//! (carrier, prediction, logit and memory at every token), and with the file's own random weights it must not.
//! Usage: rotor_start_check FILE.uor-lut [TOKENS=2048]
use uor_r4_core::{v10::UorlV10Model, SpeakerPhase};

fn hashes(m: &UorlV10Model, n: usize) -> Vec<u64> {
    let mut st = m.new_state();
    (0..n)
        .map(|t| {
            let tok = ((t * 173 + 29 + t * t % 977) % m.base.header.vocab_size as usize) as u32;
            let (p, l, _) = m.forward_step(&mut st, tok, SpeakerPhase::User, false);
            let mem = st.harmonic_mem.iter().flatten().map(|&x| x as u64);
            let all = st.carrier.iter().map(|&c| c as u64).chain([p as u64, l as u64]).chain(mem);
            all.fold(0xCBF2_9CE4_8422_2325u64, |h, x| (h ^ x).wrapping_mul(0x0000_0100_0000_01B3))
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = a.get(2).map_or(2048, |s| s.parse().expect("TOKENS"));
    let f = UorlV10Model::from_bytes(&std::fs::read(&a[1]).expect("read")).expect("load");
    assert_eq!(f.base.mem_mode, 10, "needs a file that records mode 10");
    let mut random = f.clone();
    random.base.mem_mode = 11;
    let mut zero = random.clone();
    zero.base.blocks.iter_mut().for_each(|b| b.w_rotor.fill(0));
    let differ = |x: &[u64], y: &[u64]| x.iter().zip(y).filter(|(a, b)| a != b).count();
    let base = hashes(&f, n);
    let (z, r) = (differ(&base, &hashes(&zero, n)), differ(&base, &hashes(&random, n)));
    println!("tokens {n}: zero rotor differs from mode 10 at {z}, random rotor at {r}");
    assert!(z == 0 && r > n / 2, "start-point check failed");
}
