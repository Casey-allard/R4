fn main() {
    let g = uor_r4_core::v9::Cl06Group::get();
    let mut b: Vec<u8> = Vec::new();
    for r in &g.perm { b.extend_from_slice(r); }
    for r in &g.sign { b.extend(r.iter().map(|&x| x as u8)); }
    for r in &g.compose { b.extend_from_slice(r); }
    b.extend_from_slice(&g.inverse);
    b.extend_from_slice(&g.generators);
    std::fs::write(std::env::args().nth(1).unwrap(), &b).unwrap();
}
