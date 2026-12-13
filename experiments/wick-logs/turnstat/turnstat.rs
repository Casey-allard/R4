// Read-only: active-target counts per row (sliding vs turn-aligned, L=256, P0 answer-room
// filter) and how many turn-aligned rows share the same first tokens.
use std::collections::HashMap;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mask = std::fs::read(&a[1]).unwrap();
    let tokb = std::fs::read(&a[2]).unwrap();
    let (m, tk) = (&mask[64..], &tokb[64..]);
    let tok = |i: usize| u16::from_le_bytes([tk[2 * i], tk[2 * i + 1]]);
    let l = 256usize;
    let ones = m.iter().filter(|&&x| x != 0).count();
    println!("corpus tokens={} mask1 fraction={:.4} => sliding row mean active ~{:.1} of {}", m.len(), ones as f64 / m.len() as f64, l as f64 * ones as f64 / m.len() as f64, l);
    // sliding rows: every L-th offset, targets m[off+1..=off+L]
    let mut sl: Vec<u32> = (0..(m.len() - l - 2)).step_by(l).map(|o| m[o + 1..=o + l].iter().filter(|&&x| x != 0).count() as u32).collect();
    let limit = m.len() - l - 2;
    let mut starts = Vec::new();
    for i in 0..limit { if m[i] == 0 && (i == 0 || m[i - 1] != 0) { starts.push(i); } }
    let last_ok = l + 1 - 16;
    let kept: Vec<usize> = starts.iter().copied().filter(|&s| m[s + 1..=s + last_ok].iter().any(|&x| x != 0)).collect();
    let mut tr: Vec<u32> = kept.iter().map(|&s| m[s + 1..=s + l].iter().filter(|&&x| x != 0).count() as u32).collect();
    let stat = |v: &mut Vec<u32>| { v.sort_unstable(); let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64; let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize]; format!("mean={:.1} p10={} p50={} p90={} (x24 rows => batch ~{:.0})", mean, q(0.1), q(0.5), q(0.9), 24.0 * mean) };
    println!("sliding rows n={} active {}", sl.len(), stat(&mut sl));
    println!("turn-aligned kept n={} active {}", tr.len(), stat(&mut tr));
    for k in 1..=6 {
        let mut c: HashMap<Vec<u16>, usize> = HashMap::new();
        for &s in &kept { *c.entry((0..k).map(|j| tok(s + j)).collect()).or_default() += 1; }
        let mut v: Vec<_> = c.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        println!("first {} tokens: distinct={} top={:?} share={:.2}%", k, v.len(), v[0].0, 100.0 * v[0].1 as f64 / kept.len() as f64);
    }
}
