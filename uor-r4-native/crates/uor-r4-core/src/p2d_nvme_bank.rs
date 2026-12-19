//! Phase 2 / P2-D: Pure-Rust One-Pass NVMe `.uort` Manifold Bank Populator & Verifier (`O(1)` RAM).
//!
//! Provides:
//! - `populate_uort_v1_domain_shard`: writes WebStudio-compatible `UORT v1` (`8×8` canonical tile bank)
//!   bit-identical to `src/engine/uorAddrCodebook.ts::UorAddrTileBank.deserialize()`.
//! - `populate_uort_v2_nvme_bank` & `verify_uort_v2_shard`: streams `UORT v2` (`4×4 B_4`, `1.125 bpw`,
//!   `40`-byte header + codebooks + `36 B/group` planes + trailing `32`-byte SHA-256) in `O(1)` RAM
//!   with deterministic `2I`/Clifford domain offsets and `manifest.uort-bank.json` accounting.

use crate::stage3c::{addressable_params, MOE_2I_SIZE};
use crate::tilebank::{
    decode_tile_4x4, pack_slot_4x4, unpack_slot_4x4, UorAddrTileBank, B4_PERM_COUNT,
    B4_TABLES_FNV1A32, DEFAULT_TILE4_CODEBOOK_K, TILE4_ELEMS, UOR_ADDR_CONTAINER_MAGIC,
};
use crate::v10::{
    Sha256Hasher, UorAddrTile4ExpertMatrix, UorlV10Model, V10_G_MAX,
    V10_WEIGHT_CODE_UOR_ADDR_TILE4,
};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const UORT_V2_VERSION: u32 = 2;
pub const UORT_V2_HEADER_BYTES: usize = 40;

struct Sha256Writer<W: Write> {
    inner: W,
    hasher: Sha256Hasher,
    bytes_written: u64,
}

impl<W: Write> Sha256Writer<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256Hasher::new(),
            bytes_written: 0,
        }
    }

    #[inline]
    fn write_all_hashed(&mut self, buf: &[u8]) -> Result<(), String> {
        self.inner
            .write_all(buf)
            .map_err(|e| format!("NVMe shard write error: {e}"))?;
        self.hasher.update(buf);
        self.bytes_written += buf.len() as u64;
        Ok(())
    }

    fn finish_with_sha256(mut self) -> Result<(u64, [u8; 32]), String> {
        let digest = self.hasher.finalize();
        self.inner
            .write_all(&digest)
            .map_err(|e| format!("NVMe shard SHA-256 trailer write error: {e}"))?;
        self.inner
            .flush()
            .map_err(|e| format!("NVMe shard flush error: {e}"))?;
        Ok((self.bytes_written + 32, digest))
    }
}

#[inline]
fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Clone, Debug, PartialEq)]
pub struct UortShardEntry {
    pub domain_id: u32,
    pub filename: String,
    pub disk_bytes: u64,
    pub sha256_hex: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UortBankManifest {
    pub version: u32,
    pub num_domains: u32,
    pub num_blocks: u32,
    pub d_model: u32,
    pub micro_inter: u32,
    pub k_tiles: u32,
    pub n_experts: u32,
    pub total_disk_bytes: u64,
    pub wall_sec: f64,
    pub throughput_mb_s: f64,
    pub addressable_params: u64,
    pub effective_bpw: f64,
    pub domains_for_500b: u64,
    pub bytes_for_500b: u64,
    pub domains_for_1t: u64,
    pub bytes_for_1t: u64,
    pub shards: Vec<UortShardEntry>,
}

impl UortBankManifest {
    pub fn to_json_pretty(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!("  \"format\": \"uort-nvme-bank\",\n"));
        s.push_str(&format!("  \"version\": {},\n", self.version));
        s.push_str(&format!("  \"num_domains\": {},\n", self.num_domains));
        s.push_str(&format!("  \"num_blocks\": {},\n", self.num_blocks));
        s.push_str(&format!("  \"d_model\": {},\n", self.d_model));
        s.push_str(&format!("  \"micro_inter\": {},\n", self.micro_inter));
        s.push_str(&format!("  \"k_tiles\": {},\n", self.k_tiles));
        s.push_str(&format!("  \"n_experts\": {},\n", self.n_experts));
        s.push_str(&format!("  \"total_disk_bytes\": {},\n", self.total_disk_bytes));
        s.push_str(&format!("  \"wall_sec\": {:.6},\n", self.wall_sec));
        s.push_str(&format!("  \"throughput_mb_s\": {:.3},\n", self.throughput_mb_s));
        s.push_str(&format!("  \"addressable_params\": {},\n", self.addressable_params));
        s.push_str(&format!("  \"effective_bpw\": {:.6},\n", self.effective_bpw));
        s.push_str(&format!("  \"domains_for_500b\": {},\n", self.domains_for_500b));
        s.push_str(&format!("  \"bytes_for_500b\": {},\n", self.bytes_for_500b));
        s.push_str(&format!("  \"domains_for_1t\": {},\n", self.domains_for_1t));
        s.push_str(&format!("  \"bytes_for_1t\": {},\n", self.bytes_for_1t));
        s.push_str("  \"shards\": [\n");
        for (i, sh) in self.shards.iter().enumerate() {
            let comma = if i + 1 < self.shards.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"domain_id\": {}, \"filename\": \"{}\", \"disk_bytes\": {}, \"sha256\": \"{}\"}}{}\n",
                sh.domain_id, sh.filename, sh.disk_bytes, sh.sha256_hex, comma
            ));
        }
        s.push_str("  ]\n");
        s.push_str("}\n");
        s
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UortV2VerifyStats {
    pub domain_id: u32,
    pub num_blocks: u32,
    pub d_model: u32,
    pub micro_inter: u32,
    pub k_tiles: u32,
    pub n_experts: u32,
    pub total_groups: u64,
    pub nonzero_slots: u64,
    pub disk_bytes: u64,
    pub sha256_hex: String,
}

/// Writes a WebStudio-compatible `UORT v1` (`8×8` canonical tile bank) shard bit-exact with
/// `src/engine/uorAddrCodebook.ts::UorAddrTileBank.deserialize()`.
pub fn populate_uort_v1_domain_shard(
    path: &Path,
    name: &str,
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let mut bank = UorAddrTileBank::default();
    bank.add_matrix_f32(name, weights_f32, rows, cols, false)?;
    let bytes = bank.serialize();
    fs::write(path, &bytes).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(bytes.len())
}

#[inline]
fn compose_domain_matrix(
    src: &UorAddrTile4ExpertMatrix,
    k_tiles: usize,
    domain_id: u32,
    seed: u64,
    salt: u64,
    idx_out: &mut Vec<u8>,
    q_out: &mut Vec<u8>,
    g_out: &mut Vec<u8>,
) {
    let n = src.num_groups();
    idx_out.resize(32 * n, 0);
    q_out.resize(2 * n, 0);
    g_out.resize(2 * n, 0);

    let mut st = seed ^ ((domain_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ salt;
    let perm_shift = (splitmix64_step(&mut st) % (B4_PERM_COUNT as u64)) as u8;
    let sign_xor = (splitmix64_step(&mut st) & 0x0F) as u8;
    let tid_shift = (splitmix64_step(&mut st) % (k_tiles as u64)) as u8;
    let g_delta = ((splitmix64_step(&mut st) & 0x1F) as i32) - 15;

    for gi in 0..n {
        let g0 = src.g[gi];
        if g0 == 0 {
            idx_out[32 * gi..32 * gi + 32].fill(0);
            q_out[2 * gi..2 * gi + 2].fill(0);
            g_out[2 * gi..2 * gi + 2].copy_from_slice(&0u16.to_le_bytes());
            continue;
        }
        let mut qmask = 0u16;
        let mut any_nz = false;
        for s in 0..16 {
            let (tid, perm_id, sign_mask, q_tile) = src.unpack_slot(gi, s);
            let io = 32 * gi + 2 * s;
            if q_tile == 0 {
                idx_out[io..io + 2].copy_from_slice(&0u16.to_le_bytes());
            } else {
                any_nz = true;
                let new_tid = ((tid as usize + tid_shift as usize) % k_tiles) as u8;
                let new_perm = ((perm_id as usize + perm_shift as usize) % B4_PERM_COUNT) as u8;
                let new_sign = (sign_mask ^ sign_xor) & 0x0F;
                let packed = pack_slot_4x4(new_tid, new_perm, new_sign, q_tile);
                let lo = (packed & 0xFFFF) as u16;
                idx_out[io..io + 2].copy_from_slice(&lo.to_le_bytes());
                if (q_tile >> 2) & 1 != 0 {
                    qmask |= 1u16 << s;
                }
            }
        }
        let g_new = if any_nz {
            ((g0 as i32 + g_delta).clamp(1, V10_G_MAX as i32)) as u16
        } else {
            0
        };
        q_out[2 * gi..2 * gi + 2].copy_from_slice(&qmask.to_le_bytes());
        g_out[2 * gi..2 * gi + 2].copy_from_slice(&g_new.to_le_bytes());
    }
}

/// Streams `num_domains` canonical `UORT v2` (`4×4 B_4`, `1.125 bpw`) domain shards directly to
/// `out_dir/domain_XXX.uort` in `O(1)` RAM (`BufWriter` + incremental `Sha256Hasher`),
/// writing `out_dir/manifest.uort-bank.json`.
pub fn populate_uort_v2_nvme_bank(
    out_dir: &Path,
    base_model: &UorlV10Model,
    num_domains: u32,
    seed: u64,
) -> Result<UortBankManifest, String> {
    if num_domains == 0 {
        return Err("num_domains must be > 0".to_string());
    }
    if base_model.weight_code() != V10_WEIGHT_CODE_UOR_ADDR_TILE4 {
        return Err(format!(
            "populate_uort_v2_nvme_bank requires weight_code={} (Tile4), got {}",
            V10_WEIGHT_CODE_UOR_ADDR_TILE4,
            base_model.weight_code()
        ));
    }
    let cb = base_model
        .tile4_codebooks
        .as_ref()
        .ok_or_else(|| "missing tile4_codebooks on base_model".to_string())?;
    let tu = base_model
        .tile4_up
        .as_ref()
        .ok_or_else(|| "missing tile4_up on base_model".to_string())?;
    let td = base_model
        .tile4_down
        .as_ref()
        .ok_or_else(|| "missing tile4_down on base_model".to_string())?;

    let h = &base_model.base.header;
    let nb = h.num_blocks as usize;
    let d_model = h.d_model as usize;
    let micro_inter = h.expert_inter as usize;
    let n_experts = h.num_experts as usize;
    let k_tiles = cb.k_tiles as usize;
    cb.validate(nb)?;

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let t0 = Instant::now();
    let mut shards = Vec::with_capacity(num_domains as usize);
    let mut total_disk_bytes = 0u64;
    let mut idx_buf = Vec::new();
    let mut q_buf = Vec::new();
    let mut g_buf = Vec::new();

    for domain_id in 0..num_domains {
        let filename = format!("domain_{domain_id:03}.uort");
        let path: PathBuf = out_dir.join(&filename);
        let file = File::create(&path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
        let mut sw = Sha256Writer::new(BufWriter::with_capacity(64 * 1024, file));

        // 40-byte header
        for &w in &[
            UOR_ADDR_CONTAINER_MAGIC,
            UORT_V2_VERSION,
            domain_id,
            h.num_blocks,
            h.d_model,
            h.expert_inter,
            cb.k_tiles,
            h.num_experts,
            B4_TABLES_FNV1A32,
            0u32,
        ] {
            sw.write_all_hashed(&w.to_le_bytes())?;
        }

        // Codebook section: num_blocks * 2 * k_tiles * 16 bytes
        let mut cb_bytes = vec![0u8; TILE4_ELEMS];
        for b in 0..nb {
            let mut dom_st =
                seed ^ ((domain_id as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)) ^ (b as u64);
            let perm_cb = (splitmix64_step(&mut dom_st) % (B4_PERM_COUNT as u64)) as u8;
            let sign_cb = (splitmix64_step(&mut dom_st) & 0x0F) as u8;
            for side in [&cb.up_cb_i8[b], &cb.down_cb_i8[b]] {
                for tile in side {
                    let rotated = if domain_id == 0 {
                        *tile
                    } else {
                        decode_tile_4x4(tile, perm_cb, sign_cb)
                    };
                    for c in 0..TILE4_ELEMS {
                        cb_bytes[c] = rotated[c] as u8;
                    }
                    sw.write_all_hashed(&cb_bytes)?;
                }
            }
        }

        // Planes section streamed matrix-by-matrix in O(1) RAM
        for b in 0..nb {
            for e in 0..n_experts {
                for (side_salt, mat) in [(0x1111u64, &tu[b][e]), (0x2222u64, &td[b][e])] {
                    let salt = ((b as u64) << 32) ^ ((e as u64) << 8) ^ side_salt;
                    compose_domain_matrix(
                        mat,
                        k_tiles,
                        domain_id,
                        seed,
                        salt,
                        &mut idx_buf,
                        &mut q_buf,
                        &mut g_buf,
                    );
                    sw.write_all_hashed(&idx_buf)?;
                    sw.write_all_hashed(&q_buf)?;
                    sw.write_all_hashed(&g_buf)?;
                }
            }
        }

        let (disk_bytes, digest) = sw.finish_with_sha256()?;
        total_disk_bytes += disk_bytes;
        let sha_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        shards.push(UortShardEntry {
            domain_id,
            filename,
            disk_bytes,
            sha256_hex: sha_hex,
        });
    }

    let wall_sec = t0.elapsed().as_secs_f64();
    let throughput_mb_s = (total_disk_bytes as f64 / (1024.0 * 1024.0)) / wall_sec.max(1e-6);
    let per_domain_params = if n_experts == 2 * MOE_2I_SIZE {
        addressable_params(nb, d_model, micro_inter)
    } else {
        (nb as u64) * (n_experts as u64) * ((micro_inter as u64) * (d_model as u64) * 2)
    };
    let addressable_total = (num_domains as u64) * per_domain_params;
    let effective_bpw = ((total_disk_bytes as f64) * 8.0) / (addressable_total.max(1) as f64);
    let per_domain_bytes = total_disk_bytes / (num_domains as u64);
    let domains_for_500b = 500_000_000_000u64.div_ceil(per_domain_params);
    let domains_for_1t = 1_000_000_000_000u64.div_ceil(per_domain_params);

    let manifest = UortBankManifest {
        version: UORT_V2_VERSION,
        num_domains,
        num_blocks: h.num_blocks,
        d_model: h.d_model,
        micro_inter: h.expert_inter,
        k_tiles: cb.k_tiles,
        n_experts: h.num_experts,
        total_disk_bytes,
        wall_sec,
        throughput_mb_s,
        addressable_params: addressable_total,
        effective_bpw,
        domains_for_500b,
        bytes_for_500b: domains_for_500b * per_domain_bytes,
        domains_for_1t,
        bytes_for_1t: domains_for_1t * per_domain_bytes,
        shards,
    };
    let manifest_path = out_dir.join("manifest.uort-bank.json");
    fs::write(&manifest_path, manifest.to_json_pretty())
        .map_err(|e| format!("failed to write {}: {e}", manifest_path.display()))?;
    Ok(manifest)
}

/// Streams a `UORT v2` shard back from disk in `O(1)` RAM, verifying header, exact byte length,
/// every canonical `4×4 B_4` slot/group bound, and the trailing `32`-byte SHA-256 digest.
pub fn verify_uort_v2_shard(path: &Path) -> Result<UortV2VerifyStats, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("metadata error on {}: {e}", path.display()))?
        .len();
    if file_len < (UORT_V2_HEADER_BYTES as u64) + 32 {
        return Err(format!("truncated UORT v2 shard ({file_len} bytes)"));
    }

    let mut rdr = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256Hasher::new();

    let mut hdr = [0u8; UORT_V2_HEADER_BYTES];
    rdr.read_exact(&mut hdr)
        .map_err(|e| format!("header read error: {e}"))?;
    hasher.update(&hdr);

    let r_u32 = |off: usize| -> u32 { u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap()) };
    let magic = r_u32(0);
    let version = r_u32(4);
    let domain_id = r_u32(8);
    let num_blocks = r_u32(12);
    let d_model = r_u32(16);
    let micro_inter = r_u32(20);
    let k_tiles = r_u32(24);
    let n_experts = r_u32(28);
    let b4_fnv1a32 = r_u32(32);
    let flags = r_u32(36);

    if magic != UOR_ADDR_CONTAINER_MAGIC || version != UORT_V2_VERSION {
        return Err(format!("invalid UORT v2 magic/version (0x{magic:08x} v{version})"));
    }
    if b4_fnv1a32 != B4_TABLES_FNV1A32 {
        return Err(format!(
            "UORT v2 b4_fnv1a32 mismatch: got 0x{b4_fnv1a32:08x}, want 0x{B4_TABLES_FNV1A32:08x}"
        ));
    }
    if flags != 0 {
        return Err(format!("unknown UORT v2 flags 0x{flags:08x}"));
    }
    if k_tiles == 0 || (k_tiles as usize) > DEFAULT_TILE4_CODEBOOK_K {
        return Err(format!("invalid UORT v2 k_tiles {k_tiles}"));
    }
    if num_blocks == 0
        || n_experts == 0
        || d_model == 0
        || micro_inter == 0
        || d_model % 64 != 0
        || micro_inter % 64 != 0
    {
        return Err(format!(
            "invalid UORT v2 shape nb={num_blocks} ne={n_experts} d={d_model} inter={micro_inter}"
        ));
    }

    let groups_per_mat = ((micro_inter as u64) / 4) * ((d_model as u64) / 64);
    let total_mats = (num_blocks as u64) * (n_experts as u64) * 2;
    let total_groups = total_mats * groups_per_mat;
    let cb_bytes = (num_blocks as u64) * 2 * (k_tiles as u64) * (TILE4_ELEMS as u64);
    let planes_bytes = total_groups * 36;
    let expected_len = (UORT_V2_HEADER_BYTES as u64) + cb_bytes + planes_bytes + 32;
    if file_len != expected_len {
        return Err(format!(
            "UORT v2 shard size {file_len} != expected {expected_len}"
        ));
    }

    // Stream codebooks in O(1) RAM
    let mut tile_buf = [0u8; TILE4_ELEMS];
    for _ in 0..((num_blocks as usize) * 2 * (k_tiles as usize)) {
        rdr.read_exact(&mut tile_buf)
            .map_err(|e| format!("codebook read error: {e}"))?;
        hasher.update(&tile_buf);
        if tile_buf.iter().any(|&b| (b as i8) == i8::MIN) {
            return Err("codebook contains forbidden -128 entry".to_string());
        }
    }

    // Stream planes matrix-by-matrix in O(1) RAM (36 * groups_per_mat bytes at a time)
    let n = groups_per_mat as usize;
    let mut idx_buf = vec![0u8; 32 * n];
    let mut q_buf = vec![0u8; 2 * n];
    let mut g_buf = vec![0u8; 2 * n];
    let mut nonzero_slots = 0u64;
    let kt = k_tiles as usize;

    for m_idx in 0..total_mats {
        rdr.read_exact(&mut idx_buf)
            .map_err(|e| format!("idx plane read error: {e}"))?;
        rdr.read_exact(&mut q_buf)
            .map_err(|e| format!("q plane read error: {e}"))?;
        rdr.read_exact(&mut g_buf)
            .map_err(|e| format!("g plane read error: {e}"))?;
        hasher.update(&idx_buf);
        hasher.update(&q_buf);
        hasher.update(&g_buf);

        for gi in 0..n {
            let g_val = u16::from_le_bytes([g_buf[2 * gi], g_buf[2 * gi + 1]]);
            if g_val > V10_G_MAX {
                return Err(format!("matrix {m_idx} group {gi}: g={g_val} > {V10_G_MAX}"));
            }
            let qmask = u16::from_le_bytes([q_buf[2 * gi], q_buf[2 * gi + 1]]);
            let mut any_nz = false;
            for s in 0..16 {
                let io = 32 * gi + 2 * s;
                let lo = u16::from_le_bytes([idx_buf[io], idx_buf[io + 1]]) as u32;
                let q_hi = ((qmask >> s) & 1) as u32;
                let (tid, perm_id, sign_mask, q_tile) = unpack_slot_4x4(lo | (q_hi << 16));
                if (tid as usize) >= kt || (perm_id as usize) >= B4_PERM_COUNT {
                    return Err(format!(
                        "matrix {m_idx} group {gi} slot {s}: tid={tid} perm={perm_id} out of range"
                    ));
                }
                if q_tile == 0 {
                    if tid != 0 || perm_id != 0 || sign_mask != 0 {
                        return Err(format!(
                            "matrix {m_idx} group {gi} slot {s}: non-canonical zero slot"
                        ));
                    }
                } else {
                    any_nz = true;
                    nonzero_slots += 1;
                }
            }
            if (g_val == 0) != (!any_nz) {
                return Err(format!(
                    "matrix {m_idx} group {gi}: inconsistent g={g_val} vs any_nz={any_nz}"
                ));
            }
        }
    }

    let mut stored_sha = [0u8; 32];
    rdr.read_exact(&mut stored_sha)
        .map_err(|e| format!("SHA-256 trailer read error: {e}"))?;
    let computed_sha = hasher.finalize();
    if stored_sha != computed_sha {
        return Err("UORT v2 shard SHA-256 mismatch".to_string());
    }
    let sha_hex: String = computed_sha.iter().map(|b| format!("{b:02x}")).collect();

    Ok(UortV2VerifyStats {
        domain_id,
        num_blocks,
        d_model,
        micro_inter,
        k_tiles,
        n_experts,
        total_groups,
        nonzero_slots,
        disk_bytes: file_len,
        sha256_hex: sha_hex,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{UorlV2Model, UORL_V8_VERSION};
    use crate::stage3c::MOE_2I_SIZE;
    use crate::tilebank::UorAddrTile4CodebookQat;
    use crate::v10::{
        UorAddrTile4Codebooks, V10Manifest,
    };
    use crate::TierConfig;

    fn mini_tile4_v10_model() -> UorlV10Model {
        let cfg = TierConfig {
            name: "p2d-mini",
            num_blocks: 2,
            d_model: 64,
            expert_inter: 64,
            num_experts: 4,
            top_k: 2,
            num_heads: 4,
            radial_shells: 4,
            vocab_size: 128,
            csr_top_cells: 2,
            clifford_slots: 64,
        };
        let mut base = UorlV2Model::new_deterministic(cfg, 0x2D2D_0001);
        base.header.version = UORL_V8_VERSION;
        for b in &mut base.blocks {
            b.experts_up.clear();
            b.experts_down.clear();
        }
        let manifest = V10Manifest {
            trained: false,
            steps: 0,
            val_nll_x10000: 0,
            val_bpb_x10000: 0,
            trainer_commit: "test".into(),
            run: "p2d".into(),
            data: "synth".into(),
            tokenizer_sha256: String::new(),
            created_utc: "2026-12-19T00:00:00Z".into(),
        };
        let mut up_cb_i8 = Vec::with_capacity(2);
        let mut down_cb_i8 = Vec::with_capacity(2);
        let mut tu = Vec::with_capacity(2);
        let mut td = Vec::with_capacity(2);
        let kt = 8usize;
        for b in 0..2usize {
            let cu = UorAddrTile4CodebookQat::init_codebook(kt, 100 + b as u64);
            let cd = UorAddrTile4CodebookQat::init_codebook(kt, 200 + b as u64);
            up_cb_i8.push(cu.codebook);
            down_cb_i8.push(cd.codebook);
            let mut ups = Vec::with_capacity(4);
            let mut downs = Vec::with_capacity(4);
            for e in 0..4usize {
                let mut m_up = UorAddrTile4ExpertMatrix::zeros(64, 64);
                let mut m_dn = UorAddrTile4ExpertMatrix::zeros(64, 64);
                for gi in 0..m_up.num_groups() {
                    let p = pack_slot_4x4(((gi + e) % kt) as u8, ((gi * 5 + e) % 24) as u8, ((e + gi) % 16) as u8, 5);
                    m_up.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                    m_up.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                    m_up.g[gi] = 750;
                    m_dn.idx[32 * gi..32 * gi + 2].copy_from_slice(&((p & 0xFFFF) as u16).to_le_bytes());
                    m_dn.q[2 * gi..2 * gi + 2].copy_from_slice(&1u16.to_le_bytes());
                    m_dn.g[gi] = 650;
                }
                ups.push(m_up);
                downs.push(m_dn);
            }
            tu.push(ups);
            td.push(downs);
        }
        UorlV10Model {
            base,
            manifest,
            tokenizer: None,
            e8_up: Vec::new(),
            e8_down: Vec::new(),
            ham2_up: None,
            ham2_down: None,
            tile4_codebooks: Some(UorAddrTile4Codebooks {
                version: 1,
                k_tiles: kt as u32,
                up_cb_i8,
                down_cb_i8,
            }),
            tile4_up: Some(tu),
            tile4_down: Some(td),
            mem_mode_recorded: false,
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("uor_r4_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn p2d_uort_v1_and_v2_nvme_bank_populate_verify_tamper_and_projections() {
        let dir = temp_dir("p2d_nvme_bank");

        // 1. UORT v1 WebStudio-compatible 8x8 shard
        let v1_path = dir.join("webstudio_v1.uort");
        let w_f32: Vec<f32> = (0..(64 * 64))
            .map(|i| ((i as f32) * 0.13).sin() * 0.05)
            .collect();
        let v1_bytes_len = populate_uort_v1_domain_shard(&v1_path, "domain0.up", &w_f32, 64, 64).unwrap();
        let v1_raw = fs::read(&v1_path).unwrap();
        assert_eq!(v1_raw.len(), v1_bytes_len);
        let bank = UorAddrTileBank::deserialize(&v1_raw).unwrap();
        assert_eq!(bank.matrix_count(), 1);

        // 2. UORT v2 one-pass NVMe bank (3 domain shards)
        let model = mini_tile4_v10_model();
        let manifest = populate_uort_v2_nvme_bank(&dir, &model, 3, 0x2D2D_CAFE).unwrap();
        assert_eq!(manifest.num_domains, 3);
        assert_eq!(manifest.shards.len(), 3);
        assert!(manifest.total_disk_bytes > 0);
        assert!(manifest.domains_for_500b > 0);
        assert!(manifest.domains_for_1t >= manifest.domains_for_500b * 2 - 1);
        assert!(dir.join("manifest.uort-bank.json").exists());

        for sh in &manifest.shards {
            let stats = verify_uort_v2_shard(&dir.join(&sh.filename)).unwrap();
            assert_eq!(stats.domain_id, sh.domain_id);
            assert_eq!(stats.disk_bytes, sh.disk_bytes);
            assert_eq!(stats.sha256_hex, sh.sha256_hex);
            assert!(stats.nonzero_slots > 0);
        }

        // Verify domain_000 matvec check matches UorAddrTile4Matrix::matvec_uor_addr4_exact
        let act_i8: Vec<i8> = (0..64).map(|i| (((i as i32 * 3) % 15) - 7) as i8).collect();
        let act_i32: Vec<i32> = act_i8.iter().map(|&v| v as i32).collect();
        let m0 = model.tile4_up.as_ref().unwrap()[0][0].to_tile4_matrix();
        let cb0 = &model.tile4_codebooks.as_ref().unwrap().up_cb_i8[0];
        let y_tb = m0.matvec_uor_addr4_exact(cb0, &act_i8);
        let mut y_v10 = vec![0i64; 64];
        crate::v10::tile4_matvec_acc(cb0, &model.tile4_up.as_ref().unwrap()[0][0], &act_i32, &mut y_v10);
        assert_eq!(y_tb, y_v10);

        // Verify 500B / 1T projection formula when ne=240 (12 blocks, d=512, inter=64 -> 11.32B/domain -> 45 / 89 domains)
        let per_dom_6m = addressable_params(12, 512, 64);
        assert_eq!(500_000_000_000u64.div_ceil(per_dom_6m), 45);
        assert_eq!(1_000_000_000_000u64.div_ceil(per_dom_6m), 89);
        assert_eq!(MOE_2I_SIZE, 120);

        // 3. Planted 1-bit tamper in shard body must be caught by SHA-256 verifier
        let shard0 = dir.join(&manifest.shards[0].filename);
        let mut tampered = fs::read(&shard0).unwrap();
        tampered[60] ^= 0x01;
        let bad_path = dir.join("tampered.uort");
        fs::write(&bad_path, &tampered).unwrap();
        assert!(verify_uort_v2_shard(&bad_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
