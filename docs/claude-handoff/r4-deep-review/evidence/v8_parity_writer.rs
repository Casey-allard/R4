use uor_r4_core::model::{UorlV2Model, UorlV2State, forward_step_exact};
use uor_r4_core::{SpeakerPhase, TierConfig};
fn main() {
    let cfg = TierConfig { name: "x", num_blocks: 2, d_model: 64, expert_inter: 32, num_experts: 8, top_k: 2, num_heads: 4, radial_shells: 4, vocab_size: 256, csr_top_cells: 2, clifford_slots: 32 };
    let m = UorlV2Model::new_deterministic(cfg, 99);
    m.save_file("/tmp/r4rev/parity_v8.uor-lut").unwrap();
    for (label, spk) in [("user", SpeakerPhase::User), ("assistant", SpeakerPhase::Assistant)] {
        let mut st = UorlV2State::new(&m.header);
        let mut out = vec![]; let mut t = 5u32;
        for i in 0..48 { let inp = if i < 8 { [3,9,27,81,1,2,4,8][i] } else { t }; t = forward_step_exact(&m, &mut st, inp, spk, false).0; out.push(t); }
        println!("v{} {label}: {:?}", m.header.version, out);
    }
}
