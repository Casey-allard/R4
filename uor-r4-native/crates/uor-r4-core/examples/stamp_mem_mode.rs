//! Writes a copy of an old v10 `.uor-lut` with its memory mode recorded in the header flags.
//!
//! stamp_mem_mode IN.uor-lut MODE OUT.uor-lut
//!   MODE is the number the file was trained with (9 = V11-E, 10 = V11-F). IN is only read and OUT must not exist. The
//!   mode must reproduce the parity hash the trainer stored in IN, and only flags bytes 80..=83 may change.

use uor_r4_core::v10::UorlV10Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [input, mode, out] = a.as_slice() else {
        return Err("usage: stamp_mem_mode IN.uor-lut MODE OUT.uor-lut".into());
    };
    let old = std::fs::read(input)?;
    let mut m = UorlV10Model::from_bytes(&old)?;
    if m.mem_mode_recorded {
        return Err(format!("{input} already records mem_mode {}", m.base.mem_mode).into());
    }
    let mode = m.resolve_mem_mode(Some(mode.parse()?))?;
    let (got, want) = (m.parity_probe(), m.base.header.parity_checksum);
    if got != want {
        return Err(format!("mem_mode {mode} gives parity 0x{got:016x}, the file says 0x{want:016x}: wrong mode").into());
    }
    m.mem_mode_recorded = true;
    let new = m.to_bytes()?;
    let diff: Vec<usize> = (0..old.len().min(new.len())).filter(|&i| old[i] != new[i]).collect();
    if new.len() != old.len() || diff.iter().any(|i| !(80..84).contains(i)) {
        return Err(format!("{} bytes became {}, changed offsets {:?}", old.len(), new.len(), &diff[..diff.len().min(8)]).into());
    }
    use std::io::Write;
    std::fs::OpenOptions::new().write(true).create_new(true).open(out)?.write_all(&new)?;
    println!("{out}: mem_mode {mode} recorded, parity 0x{got:016x}, {} bytes, changed offsets {diff:?}", new.len());
    Ok(())
}
