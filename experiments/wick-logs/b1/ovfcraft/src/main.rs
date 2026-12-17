//! B1 gate O1/O2 fixture: a copy of a trained v10 file in which group 0 of every expert's up matrix in one block is set to
//! the largest legal scale, so that re-quantizing its decoded weights overflows raw G while the group itself stays canonical
//! and in range. Usage: ovfcraft IN.uor-lut OUT.uor-lut BLOCK
//! In each such group the first nonzero E8 block k gets q1 = 15 and idx2 = idx1, and G = 32767. Decoded, that block is
//! (G/2^19) * 15 * 3 * R[idx1], 1.5 times the largest coded magnitude along R[idx1] at G = 32767, so its re-quantization
//! asks for raw G = 1.5 * 32767 > 32767.
//! O1 (0-step resume): no group is trained, so the overflows belong to the file and the export keeps the file's planes.
//! O2 (1 training step): training clamps the shadows of the groups it touches (to +-min(4, max_row_scale/256)), so they no
//! longer overflow and the export goes through. O2b plants shadows 1 ulp from the decoded weights: the export must refuse.
use uor_r4_core::v10::UorlV10Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        return Err("usage: ovfcraft IN.uor-lut OUT.uor-lut BLOCK".into());
    }
    let mut m = UorlV10Model::load_file(&a[1])?;
    let bi: usize = a[3].parse()?;
    let n_experts = m.e8_up[bi].len();
    let mut first = None;
    for (e, mat) in m.e8_up[bi].iter_mut().enumerate() {
        let k = (0..8)
            .find(|&k| mat.q1(0, k) > 0 && mat.idx[k] < 240)
            .ok_or_else(|| format!("expert {e} group 0 has no nonzero block"))?;
        let before = (mat.g[0], mat.q1(0, k), mat.idx[k], mat.idx[8 + k]);
        let byte = &mut mat.q[k >> 1];
        *byte = if k & 1 == 0 { (*byte & 0xF0) | 15 } else { (*byte & 0x0F) | (15 << 4) };
        mat.idx[8 + k] = mat.idx[k];
        mat.g[0] = 32767;
        mat.check_group(0).map_err(|f| format!("expert {e}: crafted group is not canonical: {f:?}"))?;
        if first.is_none() {
            first = Some((k, before, mat.idx[k]));
        }
    }
    m.base.header.parity_checksum = m.parity_probe();
    let bytes = m.save_file(&a[2])?;
    let re = UorlV10Model::load_file(&a[2])?;
    if re.parity_probe() != m.base.header.parity_checksum {
        return Err("reload parity differs".into());
    }
    let (k, before, i1) = first.unwrap();
    println!(
        "[OVFCRAFT] {} -> {} ({bytes} bytes) | block {bi} up, group 0 of all {n_experts} experts set to G 32767, q1 15, idx2 = idx1 \
         | expert 0: E8 block {k} (G, q1, idx1, idx2) {before:?} -> (32767, 15, {i1}, {i1}) | parity 0x{:016x}",
        a[1], a[2], m.base.header.parity_checksum
    );
    Ok(())
}
