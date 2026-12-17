// Rebuilds the gradcheck's z draws (same RNG, same draw order) and asks: if the analytic beta'(z) is exact, what
// slope ratio (analytic / central FD of the integer beta_gate_q8) does step h give? Equal weight per gate input.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 { self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15); let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); z ^ (z >> 31) }
    fn unif(&mut self) -> f64 { ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
    fn normal(&mut self) -> f64 { let (a, b) = (self.unif(), self.unif()); (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos() }
}
fn beta(z: i64) -> i64 { let n = z * 128; let d = 64 + z.abs(); (128 + (n + if n >= 0 { d / 2 } else { -(d / 2) }) / d).clamp(0, 256) }
fn main() {
    let (n_tok, d, qk, nh) = (512usize, 512usize, 128usize, 8usize);
    for (mode, name) in [(7u64, "V11C"), (8, "V11D")] {
        for (scen, sat, small, seed, used) in [("unsaturated", false, false, 0x0B5Eu64, 16i64), ("saturated", true, false, 0x5A7, 32), ("small-r", false, true, 0x5EA1, 8)] {
            let mut r = Rng(seed ^ mode << 32);
            let ks = if sat { 170.0 } else { 60.0 };
            let mut zs: Vec<Vec<i32>> = vec![];
            for _ in 0..2 {
                for _ in 0..d { if sat { for _ in 0..5 { r.next_u64(); } } else { for _ in 0..4 { r.normal(); } r.next_u64(); } }
                for _ in 0..n_tok * d { r.normal(); }
                for _ in 0..n_tok * qk { r.normal(); }
                zs.push((0..n_tok * qk).map(|_| (r.normal() * ks) as i32).collect());
                for _ in 0..n_tok * d { r.normal(); }
            }
            if small { for b in 0..2 { for _ in 0..n_tok * qk { r.normal(); } for x in zs[b].iter_mut() { *x = (r.normal() * 6.0) as i32; }
                for t in (0..n_tok).step_by(5) { for x in &mut zs[b][t * qk..(t + 1) * qk] { *x = 0; } } } }
            for b in 0..2 {
                let z: Vec<i64> = zs[b].chunks(qk).flat_map(|c| c[..nh].iter().map(|&x| x as i64)).collect();
                let mut a: Vec<i64> = z.iter().map(|x| x.abs()).collect(); a.sort();
                let n = a.len(); let pct = |p: f64| a[((n - 1) as f64 * p) as usize];
                print!("{name} {scen:<11} b{b} z: min {} max {} |z| p10/50/90 {}/{}/{} share |z|<32 {:.1}% | expected ratio", z.iter().min().unwrap(), z.iter().max().unwrap(), pct(0.1), pct(0.5), pct(0.9), 100.0 * a.iter().filter(|&&x| x < 32).count() as f64 / n as f64);
                for h in [32i64, 16, 8, 4] {
                    let (mut af, mut ff) = (0.0, 0.0);
                    for &x in &z { let an = 256.0 * 32.0 / ((64 + x.abs()) as f64).powi(2); let fd = (beta(x + h) - beta(x - h)) as f64 / (2 * h) as f64; af += an * fd; ff += fd * fd; }
                    print!(" h={h}{} {:.3}", if h == used { "*" } else { "" }, af / ff);
                }
                println!();
            }
        }
    }
}
