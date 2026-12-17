//! B1 gate O1 fixture: a copy of a trained v10 file with one expert group set to the largest legal scale, so that
//! re-quantizing its decoded weights overflows raw G while the group itself is canonical and in range.
//! Usage: ovfcraft IN.uor-lut OUT.uor-lut BLOCK
//! Group 0 of expert 0's up matrix in BLOCK: the first nonzero E8 block k gets q1 = 15 and idx2 = idx1, and G = 32767.
//! Decoded, that block is gs * 15 * 1.5 * r1, whose projection gain re-quantizes to raw G = 1.5 * 32767 > 32767.
use uor_r4_core::v10::UorlV10Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        return Err("usage: ovfcraft IN.uor-lut OUT.uor-lut BLOCK".into());
    }
    let mut m = UorlV10Model::load_file(&a[1])?;
    let bi: usize = a[3].parse()?;
    let mat = &mut m.e8_up[bi][0];
    let k = (0..8).find(|&k| mat.q1(0, k) > 0 && mat.idx[k] < 240).ok_or("group 0 has no nonzero block")?;
    let before = (mat.g[0], mat.q1(0, k), mat.idx[k], mat.idx[8 + k]);
    let byte = &mut mat.q[k >> 1];
    *byte = if k & 1 == 0 { (*byte & 0xF0) | 15 } else { (*byte & 0x0F) | (15 << 4) };
    mat.idx[8 + k] = mat.idx[k];
    mat.g[0] = 32767;
    mat.check_group(0).map_err(|f| format!("crafted group is not canonical: {f:?}"))?;
    m.base.header.parity_checksum = m.parity_probe();
    let bytes = m.save_file(&a[2])?;
    let re = UorlV10Model::load_file(&a[2])?;
    if re.parity_probe() != m.base.header.parity_checksum {
        return Err("reload parity differs".into());
    }
    println!(
        "[OVFCRAFT] {} -> {} ({bytes} bytes) | block {bi} up expert 0 group 0 E8 block {k}: (G, q1, idx1, idx2) {:?} -> (32767, 15, {}, {}) | parity 0x{:016x}",
        a[1], a[2], before, mat_idx(&re, bi, k), mat_idx(&re, bi, k), m.base.header.parity_checksum
    );
    Ok(())
}

fn mat_idx(m: &UorlV10Model, bi: usize, k: usize) -> u8 {
    m.e8_up[bi][0].idx[k]
}
