//! Stage 3C Core: Canonical `8×8` `UOR-ADDR` Tile Codebook & `UORT` v1 Binary Container.
//!
//! Bit-for-bit compatible with:
//! - `src/engine/uorAddrCodebook.ts` (`UorAddrTileBank`, `canonicalizeTile8x8`, `createCanonicalStage3CTileBankFixture`)
//! - `src/engine/incrementalDecoder.ts` (`float32ToFloat16Bits`, `float16BitsToFloat32`)

use crate::s3_harmonics::{
    fnv1a_32_bytes, fnv1a_64_bytes, FNV1A_32_OFFSET, FNV1A_32_PRIME, FNV1A_64_OFFSET,
    FNV1A_64_PRIME,
};
use crate::v10::{sha256, sha256_hex};
use crate::v9::Cl06Group;
use std::collections::HashMap;

pub const UOR_TILE_DIM: usize = 8;
pub const UOR_TILE_ELEMENTS: usize = UOR_TILE_DIM * UOR_TILE_DIM;
pub const UOR_ADDR_MAX_TILES: usize = 65_536;
pub const UOR_ADDR_CONTAINER_MAGIC: u32 = 0x554f_5254; // 'UORT' written as LE u32
pub const UOR_ADDR_CONTAINER_VERSION: u32 = 1;

/// Formats a lowercase hex digest into a `uor://sha256/<hex>` content address.
#[inline]
pub fn format_uor_addr(sha256_hex_str: &str) -> String {
    format!("uor://sha256/{}", sha256_hex_str.to_ascii_lowercase())
}

/// Converts IEEE-754 binary32 (`f32`) to IEEE-754 binary16 (`u16` bits),
/// matching `src/engine/incrementalDecoder.ts::float32ToFloat16Bits` bit-for-bit.
#[inline]
pub fn float32_to_float16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mut mant = bits & 0x7f_ffff;

    if exp == 128 || exp > 15 {
        return sign | 0x7bff;
    }

    if exp < -14 {
        if exp < -24 {
            return sign;
        }
        mant |= 0x80_0000;
        let shift = (-14 - exp + 13) as u32;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let mut sub = mant >> shift;
        if rem > half || (rem == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let mut h_exp = (exp + 15) as u16;
    let rem = mant & 0x1fff;
    let mut h_mant = (mant >> 13) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

/// Converts IEEE-754 binary16 (`u16` bits) back to `f32`,
/// matching `src/engine/incrementalDecoder.ts::float16BitsToFloat32` bit-for-bit.
#[inline]
pub fn float16_bits_to_float32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        return f32::from_bits(bits);
    }

    if exp == 31 {
        let bits = sign | 0x7f80_0000 | (mant << 13);
        return f32::from_bits(bits);
    }

    let bits = sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
    f32::from_bits(bits)
}

/// Applies forward symmetry `sym ∈ 0..16` across an `8×8` signed byte tile.
///
/// Bit mapping matches `src/engine/uorAddrCodebook.ts::applyTileSymmetryForward`:
/// - bit 0 (1): negate values (clamping `-128` to `127`)
/// - bit 1 (2): transpose `(r, c) <-> (c, r)`
/// - bit 2 (4): reverse rows `r -> 7 - r`
/// - bit 3 (8): reverse cols `c -> 7 - c`
pub fn apply_tile_symmetry_forward(src: &[i8; UOR_TILE_ELEMENTS], sym: u8) -> [i8; UOR_TILE_ELEMENTS] {
    let neg = (sym & 1) != 0;
    let transpose = (sym & 2) != 0;
    let flip_row = (sym & 4) != 0;
    let flip_col = (sym & 8) != 0;
    let mut dst = [0i8; UOR_TILE_ELEMENTS];

    for r in 0..UOR_TILE_DIM {
        let rr = if flip_row { 7 - r } else { r };
        for c in 0..UOR_TILE_DIM {
            let cc = if flip_col { 7 - c } else { c };
            let sr = if transpose { cc } else { rr };
            let sc = if transpose { rr } else { cc };
            let raw = src[sr * UOR_TILE_DIM + sc] as i32;
            let signed = if neg { -raw } else { raw };
            dst[r * UOR_TILE_DIM + c] = if signed == -128 { 127 } else { signed as i8 };
        }
    }
    dst
}

/// Applies inverse symmetry `sym ∈ 0..16` across an `8×8` canonical tile.
/// Matches `src/engine/uorAddrCodebook.ts::applyTileSymmetryInverse`.
pub fn apply_tile_symmetry_inverse(src: &[i8; UOR_TILE_ELEMENTS], sym: u8) -> [i8; UOR_TILE_ELEMENTS] {
    let neg = (sym & 1) != 0;
    let transpose = (sym & 2) != 0;
    let flip_row = (sym & 4) != 0;
    let flip_col = (sym & 8) != 0;
    let mut dst = [0i8; UOR_TILE_ELEMENTS];

    for r in 0..UOR_TILE_DIM {
        let rr = if flip_row { 7 - r } else { r };
        for c in 0..UOR_TILE_DIM {
            let cc = if flip_col { 7 - c } else { c };
            let sr = if transpose { cc } else { rr };
            let sc = if transpose { rr } else { cc };
            let raw = src[r * UOR_TILE_DIM + c] as i32;
            let signed = if neg { -raw } else { raw };
            dst[sr * UOR_TILE_DIM + sc] = signed as i8;
        }
    }
    dst
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalTileResult {
    pub canonical: [i8; UOR_TILE_ELEMENTS],
    pub sym: u8,
    pub uor_addr: String,
    pub sha256_hex: String,
}

#[inline]
fn i8_slice_as_u8(tile: &[i8; UOR_TILE_ELEMENTS]) -> [u8; UOR_TILE_ELEMENTS] {
    let mut out = [0u8; UOR_TILE_ELEMENTS];
    for (i, &v) in tile.iter().enumerate() {
        out[i] = v as u8;
    }
    out
}

/// Finds the unique lexicographically minimal canonical `8×8` tile across all 16 symmetries.
pub fn canonicalize_tile_8x8(raw: &[i8; UOR_TILE_ELEMENTS]) -> CanonicalTileResult {
    let mut best = apply_tile_symmetry_forward(raw, 0);
    let mut best_sym = 0u8;
    for sym in 1..16u8 {
        let cand = apply_tile_symmetry_forward(raw, sym);
        if cand < best {
            best = cand;
            best_sym = sym;
        }
    }
    let raw_bytes = i8_slice_as_u8(&best);
    let hex = sha256_hex(&raw_bytes);
    let uor_addr = format_uor_addr(&hex);
    CanonicalTileResult {
        canonical: best,
        sym: best_sym,
        uor_addr,
        sha256_hex: hex,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedUorTileMatrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub tiles_y: usize,
    pub tiles_x: usize,
    pub tile_ids: Vec<u16>,
    pub syms: Vec<u8>,
    pub scale_f16: Vec<u16>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TileBankCompressionStats {
    pub unique_tiles: usize,
    pub total_tile_slots: usize,
    pub dedup_ratio: f64,
    pub codebook_bytes: usize,
    pub slot_bytes: usize,
    pub logical_int8_bytes: usize,
    pub effective_bits_per_weight: f64,
}

/// JS `Math.round(x)` semantics: round half toward `+∞`, matching ES `Math.round` identically.
#[inline]
fn js_math_round(x: f64) -> f64 {
    (x + 0.5_f64).floor()
}

/// Content-addressed `8×8` `UOR-ADDR` tile codebook and `UORT` v1 container encoder/decoder.
#[derive(Clone, Debug)]
pub struct UorAddrTileBank {
    pub max_tiles: usize,
    tiles: Vec<[i8; UOR_TILE_ELEMENTS]>,
    tile_addrs: Vec<String>,
    addr_to_id: HashMap<String, usize>,
    matrices: Vec<PackedUorTileMatrix>,
}

impl Default for UorAddrTileBank {
    fn default() -> Self {
        Self::new(UOR_ADDR_MAX_TILES)
    }
}

impl UorAddrTileBank {
    pub fn new(max_tiles: usize) -> Self {
        Self {
            max_tiles: max_tiles.clamp(1, UOR_ADDR_MAX_TILES),
            tiles: Vec::new(),
            tile_addrs: Vec::new(),
            addr_to_id: HashMap::new(),
            matrices: Vec::new(),
        }
    }

    pub fn unique_tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn matrix_count(&self) -> usize {
        self.matrices.len()
    }

    pub fn get_tile(&self, tile_id: usize) -> &[i8; UOR_TILE_ELEMENTS] {
        &self.tiles[tile_id]
    }

    pub fn get_tile_address(&self, tile_id: usize) -> &str {
        &self.tile_addrs[tile_id]
    }

    pub fn get_matrix(&self, idx: usize) -> &PackedUorTileMatrix {
        &self.matrices[idx]
    }

    fn intern_canonical_tile(
        &mut self,
        canon: [i8; UOR_TILE_ELEMENTS],
        addr: String,
    ) -> Result<u16, String> {
        if let Some(&id) = self.addr_to_id.get(&addr) {
            return Ok(id as u16);
        }
        if self.tiles.len() >= self.max_tiles {
            return Err(format!(
                "UorAddrTileBank capacity exceeded (max_tiles={})",
                self.max_tiles
            ));
        }
        let id = self.tiles.len();
        self.tiles.push(canon);
        self.tile_addrs.push(addr.clone());
        self.addr_to_id.insert(addr, id);
        Ok(id as u16)
    }

    /// Encodes a row-major `f32` matrix into canonical `8×8` `UOR-ADDR` tiles with FP16 scales.
    pub fn add_matrix_f32(
        &mut self,
        name: &str,
        weights: &[f32],
        rows: usize,
        cols: usize,
        pre_scaled: bool,
    ) -> Result<usize, String> {
        if weights.len() < rows * cols {
            return Err(format!(
                "weights length {} < rows*cols {}",
                weights.len(),
                rows * cols
            ));
        }
        let tiles_y = rows.div_ceil(UOR_TILE_DIM);
        let tiles_x = cols.div_ceil(UOR_TILE_DIM);
        let total_slots = tiles_y * tiles_x;
        let mut tile_ids = vec![0u16; total_slots];
        let mut syms = vec![0u8; total_slots];
        let mut scale_f16 = vec![0u16; total_slots];
        let mut raw_tile = [0i8; UOR_TILE_ELEMENTS];

        for ty in 0..tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..tiles_x {
                let c0 = tx * UOR_TILE_DIM;
                let mut max_abs = 0.0f64;
                for lr in 0..UOR_TILE_DIM {
                    let r = r0 + lr;
                    for lc in 0..UOR_TILE_DIM {
                        let c = c0 + lc;
                        let v = if r < rows && c < cols {
                            (weights[r * cols + c] as f64).abs()
                        } else {
                            0.0
                        };
                        if v > max_abs {
                            max_abs = v;
                        }
                    }
                }

                let scale = if pre_scaled {
                    1.0f32
                } else if max_abs > 1e-12 {
                    (max_abs / 127.0) as f32
                } else {
                    0.0f32
                };
                let f16_bits = float32_to_float16_bits(scale);
                let eff_scale = float16_bits_to_float32(f16_bits) as f64;
                let inv_scale = if eff_scale > 1e-12 {
                    1.0 / eff_scale
                } else {
                    0.0
                };

                for lr in 0..UOR_TILE_DIM {
                    let r = r0 + lr;
                    for lc in 0..UOR_TILE_DIM {
                        let c = c0 + lc;
                        let fv = if r < rows && c < cols {
                            weights[r * cols + c] as f64
                        } else {
                            0.0
                        };
                        let q = if eff_scale > 0.0 {
                            let rounded = js_math_round(fv * inv_scale) as i32;
                            rounded.clamp(-127, 127) as i8
                        } else {
                            0i8
                        };
                        raw_tile[lr * UOR_TILE_DIM + lc] = q;
                    }
                }

                let canon = canonicalize_tile_8x8(&raw_tile);
                let tile_id = self.intern_canonical_tile(canon.canonical, canon.uor_addr)?;
                let slot = ty * tiles_x + tx;
                tile_ids[slot] = tile_id;
                syms[slot] = canon.sym;
                scale_f16[slot] = f16_bits;
            }
        }

        let idx = self.matrices.len();
        self.matrices.push(PackedUorTileMatrix {
            name: name.to_string(),
            rows,
            cols,
            tiles_y,
            tiles_x,
            tile_ids,
            syms,
            scale_f16,
        });
        Ok(idx)
    }

    /// Reconstructs full `f32` matrix from canonical `8×8` tiles + inverse symmetry + FP16 scale.
    pub fn decode_matrix(&self, matrix_idx: usize) -> Vec<f32> {
        let mat = &self.matrices[matrix_idx];
        let mut out = vec![0.0f32; mat.rows * mat.cols];
        for ty in 0..mat.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..mat.tiles_x {
                let c0 = tx * UOR_TILE_DIM;
                let slot = ty * mat.tiles_x + tx;
                let canon = &self.tiles[mat.tile_ids[slot] as usize];
                let decoded = apply_tile_symmetry_inverse(canon, mat.syms[slot]);
                let scale = float16_bits_to_float32(mat.scale_f16[slot]);
                for lr in 0..UOR_TILE_DIM {
                    let r = r0 + lr;
                    if r >= mat.rows {
                        continue;
                    }
                    for lc in 0..UOR_TILE_DIM {
                        let c = c0 + lc;
                        if c >= mat.cols {
                            continue;
                        }
                        out[r * mat.cols + c] = (decoded[lr * UOR_TILE_DIM + lc] as f32) * scale;
                    }
                }
            }
        }
        out
    }

    /// Executes matrix-vector multiplication directly over canonical tiles without expanding matrix.
    pub fn matvec(&self, matrix_idx: usize, x: &[f32]) -> Vec<f32> {
        let mat = &self.matrices[matrix_idx];
        assert!(
            x.len() >= mat.cols,
            "Input vector length {} < cols {}",
            x.len(),
            mat.cols
        );
        let mut y = vec![0.0f32; mat.rows];
        for ty in 0..mat.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..mat.tiles_x {
                let c0 = tx * UOR_TILE_DIM;
                let slot = ty * mat.tiles_x + tx;
                let scale = float16_bits_to_float32(mat.scale_f16[slot]);
                if scale == 0.0 {
                    continue;
                }
                let canon = &self.tiles[mat.tile_ids[slot] as usize];
                let decoded = apply_tile_symmetry_inverse(canon, mat.syms[slot]);
                for lr in 0..UOR_TILE_DIM {
                    let r = r0 + lr;
                    if r >= mat.rows {
                        break;
                    }
                    let mut sum = 0.0f32;
                    let t_off = lr * UOR_TILE_DIM;
                    for lc in 0..UOR_TILE_DIM {
                        let c = c0 + lc;
                        if c >= mat.cols {
                            break;
                        }
                        sum += (decoded[t_off + lc] as f32) * x[c];
                    }
                    y[r] += sum * scale;
                }
            }
        }
        y
    }

    pub fn compression_stats(&self) -> TileBankCompressionStats {
        let mut total_slots = 0usize;
        let mut total_weights = 0usize;
        for m in &self.matrices {
            total_slots += m.tile_ids.len();
            total_weights += m.rows * m.cols;
        }
        let codebook_bytes = self.tiles.len() * UOR_TILE_ELEMENTS;
        let slot_bytes = total_slots * 5;
        let total_bytes = codebook_bytes + slot_bytes;
        TileBankCompressionStats {
            unique_tiles: self.tiles.len(),
            total_tile_slots: total_slots,
            dedup_ratio: if self.tiles.is_empty() {
                1.0
            } else {
                (total_slots as f64) / (self.tiles.len() as f64)
            },
            codebook_bytes,
            slot_bytes,
            logical_int8_bytes: total_weights,
            effective_bits_per_weight: if total_weights > 0 {
                ((total_bytes * 8) as f64) / (total_weights as f64)
            } else {
                0.0
            },
        }
    }

    /// Serializes the tile bank into the deterministic `UORT` v1 binary container.
    /// Byte-for-byte identical to `src/engine/uorAddrCodebook.ts::UorAddrTileBank.serialize()`.
    pub fn serialize(&self) -> Vec<u8> {
        let header_bytes = 16usize;
        let codebook_bytes = self.tiles.len() * UOR_TILE_ELEMENTS;
        let mut matrix_section_bytes = 0usize;
        for m in &self.matrices {
            matrix_section_bytes += 20 + m.name.len() + m.tile_ids.len() * 5;
        }
        let payload_len = header_bytes + codebook_bytes + matrix_section_bytes;
        let mut out = Vec::with_capacity(payload_len + 32);

        out.extend_from_slice(&UOR_ADDR_CONTAINER_MAGIC.to_le_bytes());
        out.extend_from_slice(&UOR_ADDR_CONTAINER_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tiles.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.matrices.len() as u32).to_le_bytes());

        for tile in &self.tiles {
            let bytes = i8_slice_as_u8(tile);
            out.extend_from_slice(&bytes);
        }

        for m in &self.matrices {
            let name_bytes = m.name.as_bytes();
            out.extend_from_slice(&(m.rows as u32).to_le_bytes());
            out.extend_from_slice(&(m.cols as u32).to_le_bytes());
            out.extend_from_slice(&(m.tiles_y as u32).to_le_bytes());
            out.extend_from_slice(&(m.tiles_x as u32).to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(name_bytes);
            for s in 0..m.tile_ids.len() {
                out.extend_from_slice(&m.tile_ids[s].to_le_bytes());
                out.push(m.syms[s]);
                out.extend_from_slice(&m.scale_f16[s].to_le_bytes());
            }
        }

        debug_assert_eq!(out.len(), payload_len);
        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Parses and SHA-256-verifies a `UORT` v1 binary container.
    pub fn deserialize(raw_bytes: &[u8]) -> Result<Self, String> {
        if raw_bytes.len() < 48 {
            return Err(format!(
                "Truncated UOR-ADDR tile bank ({} bytes)",
                raw_bytes.len()
            ));
        }
        let payload_end = raw_bytes.len() - 32;
        let expected_digest = sha256(&raw_bytes[..payload_end]);
        if raw_bytes[payload_end..] != expected_digest {
            return Err("UOR-ADDR container SHA-256 mismatch".to_string());
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([
                raw_bytes[off],
                raw_bytes[off + 1],
                raw_bytes[off + 2],
                raw_bytes[off + 3],
            ])
        };
        let read_u16 = |off: usize| -> u16 { u16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]) };

        let magic = read_u32(0);
        let version = read_u32(4);
        if magic != UOR_ADDR_CONTAINER_MAGIC || version != UOR_ADDR_CONTAINER_VERSION {
            return Err(format!(
                "Invalid UOR-ADDR header magic/version (0x{magic:08x} v{version})"
            ));
        }

        let unique_tiles = read_u32(8) as usize;
        let matrix_count = read_u32(12) as usize;
        let mut bank = Self::new(unique_tiles.max(UOR_ADDR_MAX_TILES));
        let mut cursor = 16usize;

        let codebook_end = cursor
            .checked_add(unique_tiles.saturating_mul(UOR_TILE_ELEMENTS))
            .ok_or_else(|| "Codebook size overflow".to_string())?;
        if codebook_end > payload_end {
            return Err("Corrupt UOR-ADDR codebook bounds".to_string());
        }

        for _ in 0..unique_tiles {
            let slice = &raw_bytes[cursor..cursor + UOR_TILE_ELEMENTS];
            let mut tile = [0i8; UOR_TILE_ELEMENTS];
            for (i, &b) in slice.iter().enumerate() {
                tile[i] = b as i8;
            }
            let addr = format_uor_addr(&sha256_hex(slice));
            bank.intern_canonical_tile(tile, addr)?;
            cursor += UOR_TILE_ELEMENTS;
        }

        for _ in 0..matrix_count {
            if cursor + 20 > payload_end {
                return Err("Corrupt matrix header bounds".to_string());
            }
            let rows = read_u32(cursor) as usize;
            let cols = read_u32(cursor + 4) as usize;
            let tiles_y = read_u32(cursor + 8) as usize;
            let tiles_x = read_u32(cursor + 12) as usize;
            let name_len = read_u32(cursor + 16) as usize;
            cursor += 20;
            if cursor + name_len > payload_end {
                return Err("Corrupt matrix name bounds".to_string());
            }
            let name = std::str::from_utf8(&raw_bytes[cursor..cursor + name_len])
                .map_err(|e| format!("Invalid UTF-8 matrix name: {e}"))?
                .to_string();
            cursor += name_len;

            let slots = tiles_y
                .checked_mul(tiles_x)
                .ok_or_else(|| "Matrix slot count overflow".to_string())?;
            if cursor + slots * 5 > payload_end {
                return Err("Corrupt matrix slot bounds".to_string());
            }
            let mut tile_ids = Vec::with_capacity(slots);
            let mut syms = Vec::with_capacity(slots);
            let mut scale_f16 = Vec::with_capacity(slots);
            for _ in 0..slots {
                let tid = read_u16(cursor);
                let sym = raw_bytes[cursor + 2];
                let sf16 = read_u16(cursor + 3);
                if (tid as usize) >= unique_tiles || sym >= 16 {
                    return Err(format!("Invalid tile slot ({tid}, sym={sym})"));
                }
                tile_ids.push(tid);
                syms.push(sym);
                scale_f16.push(sf16);
                cursor += 5;
            }
            bank.matrices.push(PackedUorTileMatrix {
                name,
                rows,
                cols,
                tiles_y,
                tiles_x,
                tile_ids,
                syms,
                scale_f16,
            });
        }

        if cursor != payload_end {
            return Err(format!(
                "Unexpected trailing bytes ({}) in UOR-ADDR container",
                payload_end - cursor
            ));
        }
        Ok(bank)
    }
}

/// Checks whether a buffer starts with the `UORT` v1 magic/version header and meets minimum length.
pub fn is_uor_addr_tile_bank_buffer(raw_bytes: &[u8]) -> bool {
    if raw_bytes.len() < 48 {
        return false;
    }
    let magic = u32::from_le_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]]);
    let version = u32::from_le_bytes([raw_bytes[4], raw_bytes[5], raw_bytes[6], raw_bytes[7]]);
    magic == UOR_ADDR_CONTAINER_MAGIC && version == UOR_ADDR_CONTAINER_VERSION
}

/// Builds the deterministic Stage 3C `8×8` tile bank fixture matching
/// `src/engine/uorAddrCodebook.ts::createCanonicalStage3CTileBankFixture()` byte-for-byte.
pub fn create_canonical_stage3c_tile_bank_fixture() -> UorAddrTileBank {
    let mut bank = UorAddrTileBank::default();
    let mut base_tiles = [[0i8; UOR_TILE_ELEMENTS]; 4];
    for b in 0..4usize {
        for r in 0..UOR_TILE_DIM {
            for c in 0..UOR_TILE_DIM {
                let ri = r as i32;
                let ci = c as i32;
                let bi = b as i32;
                let val = ((ri * (5 + bi * 2) - ci * (3 + bi) + ((ri + ci + bi) % 7)) * 3) % 120;
                base_tiles[b][r * UOR_TILE_DIM + c] = val.clamp(-127, 127) as i8;
            }
        }
    }

    let build_matrix = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        let mut weights = vec![0.0f32; rows * cols];
        let tiles_y = rows.div_ceil(UOR_TILE_DIM);
        let tiles_x = cols.div_ceil(UOR_TILE_DIM);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let base = &base_tiles[(ty + tx + seed) % base_tiles.len()];
                let sym = ((ty * 5 + tx * 3 + seed) % 16) as u8;
                let scale = 0.015_f64 * (1.0 + (((ty + tx + seed) % 4) as f64));
                let fwd = apply_tile_symmetry_forward(base, sym);
                for lr in 0..UOR_TILE_DIM {
                    let r = ty * UOR_TILE_DIM + lr;
                    if r >= rows {
                        continue;
                    }
                    for lc in 0..UOR_TILE_DIM {
                        let c = tx * UOR_TILE_DIM + lc;
                        if c >= cols {
                            continue;
                        }
                        weights[r * cols + c] =
                            ((fwd[lr * UOR_TILE_DIM + lc] as f64) * scale) as f32;
                    }
                }
            }
        }
        weights
    };

    bank.add_matrix_f32("expert0.up_proj", &build_matrix(64, 64, 0), 64, 64, false)
        .unwrap();
    bank.add_matrix_f32("expert0.down_proj", &build_matrix(64, 64, 1), 64, 64, false)
        .unwrap();
    bank.add_matrix_f32("expert1.shared_gate", &build_matrix(64, 64, 2), 64, 64, false)
        .unwrap();
    bank
}

// ============================================================================
// Stage 3C: Cl(0,6) 64-Symmetry 8x8 Canonical Tiles & UOR-ADDR QAT (0.41 bpw)
// ============================================================================

pub const UOR_ADDR_CL06_SYMS: usize = 64;
pub const UOR_ADDR_GROUP_TILES: usize = 64;
pub const UOR_ADDR_GROUP_WEIGHTS: usize = UOR_ADDR_GROUP_TILES * UOR_TILE_ELEMENTS; // 4,096
pub const UOR_ADDR_SLOT_BITS: usize = 26; // 16-bit tile_id + 6-bit sym + 4-bit q_tile
pub const UOR_ADDR_Q_MAX: u8 = 15;

/// Canonical `1,024`-byte serialization of `Cl06Group`:
/// - bytes `0..512`: `perm[64][8]` row-major `u8`
/// - bytes `512..1024`: `sign[64][8]` row-major `i8` as two's-complement `u8`
pub fn cl06_tables_bytes() -> [u8; 1024] {
    let g = Cl06Group::get();
    let mut out = [0u8; 1024];
    for sym in 0..UOR_ADDR_CL06_SYMS {
        let off = sym * UOR_TILE_DIM;
        out[off..off + UOR_TILE_DIM].copy_from_slice(&g.perm[sym]);
        for c in 0..UOR_TILE_DIM {
            out[512 + off + c] = g.sign[sym][c] as u8;
        }
    }
    out
}

/// Locked 64-bit FNV-1a checksum (`offset=0xcbf29ce484222325`, `prime=0x00000100000001b3`)
/// over the `1,024`-byte `Cl06Group` (`perm` then `sign`) tables.
pub fn cl06_tables_fnv1a64() -> u64 {
    fnv1a_64_bytes(&cl06_tables_bytes())
}

/// Locked 32-bit FNV-1a checksum (`offset=0x811c9dc5`, `prime=0x01000193`)
/// over the `1,024`-byte `Cl06Group` (`perm` then `sign`) tables.
pub fn cl06_tables_fnv1a32() -> u32 {
    fnv1a_32_bytes(&cl06_tables_bytes())
}

/// Applies forward `Cl(0,6)` column group symmetry `sym ∈ 0..64` on an `8×8` `i8` tile:
/// `(g · T)[r, c] = clamp(sign[g][c] * T[r, perm[g][c]], -127, 127)`.
pub fn apply_tile_cl06_forward(tile: &[i8; UOR_TILE_ELEMENTS], sym: u8) -> [i8; UOR_TILE_ELEMENTS] {
    assert!(
        (sym as usize) < UOR_ADDR_CL06_SYMS,
        "Cl(0,6) symmetry index {sym} >= 64"
    );
    let grp = Cl06Group::get();
    let p = &grp.perm[sym as usize];
    let s = &grp.sign[sym as usize];
    let mut dst = [0i8; UOR_TILE_ELEMENTS];
    for r in 0..UOR_TILE_DIM {
        let row = r * UOR_TILE_DIM;
        for c in 0..UOR_TILE_DIM {
            let v = (s[c] as i32) * (tile[row + p[c] as usize] as i32);
            dst[row + c] = v.clamp(-127, 127) as i8;
        }
    }
    dst
}

/// Applies inverse `Cl(0,6)` column group symmetry `sym ∈ 0..64` on a canonical `8×8` `i8` tile
/// via `Cl06Group::get().inverse[sym]`.
pub fn apply_tile_cl06_inverse(canon: &[i8; UOR_TILE_ELEMENTS], sym: u8) -> [i8; UOR_TILE_ELEMENTS] {
    assert!(
        (sym as usize) < UOR_ADDR_CL06_SYMS,
        "Cl(0,6) symmetry index {sym} >= 64"
    );
    let inv_sym = Cl06Group::get().inverse[sym as usize];
    apply_tile_cl06_forward(canon, inv_sym)
}

/// Float-space `Cl(0,6)` forward column group action for codebook QAT backward accumulation.
pub fn apply_tile_cl06_forward_f32(
    tile: &[f32; UOR_TILE_ELEMENTS],
    sym: u8,
) -> [f32; UOR_TILE_ELEMENTS] {
    assert!(
        (sym as usize) < UOR_ADDR_CL06_SYMS,
        "Cl(0,6) symmetry index {sym} >= 64"
    );
    let grp = Cl06Group::get();
    let p = &grp.perm[sym as usize];
    let s = &grp.sign[sym as usize];
    let mut dst = [0.0f32; UOR_TILE_ELEMENTS];
    for r in 0..UOR_TILE_DIM {
        let row = r * UOR_TILE_DIM;
        for c in 0..UOR_TILE_DIM {
            dst[row + c] = (s[c] as f32) * tile[row + p[c] as usize];
        }
    }
    dst
}

/// Float-space `Cl(0,6)` inverse column group action for codebook QAT forward/FD checks.
pub fn apply_tile_cl06_inverse_f32(
    canon: &[f32; UOR_TILE_ELEMENTS],
    sym: u8,
) -> [f32; UOR_TILE_ELEMENTS] {
    assert!(
        (sym as usize) < UOR_ADDR_CL06_SYMS,
        "Cl(0,6) symmetry index {sym} >= 64"
    );
    let inv_sym = Cl06Group::get().inverse[sym as usize];
    apply_tile_cl06_forward_f32(canon, inv_sym)
}

/// Finds the unique lexicographically minimal canonical `8×8` tile across all `64` `Cl(0,6)` symmetries.
pub fn canonicalize_tile_8x8_cl06(raw: &[i8; UOR_TILE_ELEMENTS]) -> CanonicalTileResult {
    let mut best = apply_tile_cl06_forward(raw, 0);
    let mut best_sym = 0u8;
    for sym in 1..UOR_ADDR_CL06_SYMS as u8 {
        let cand = apply_tile_cl06_forward(raw, sym);
        if cand < best {
            best = cand;
            best_sym = sym;
        }
    }
    let raw_bytes = i8_slice_as_u8(&best);
    let hex = sha256_hex(&raw_bytes);
    let uor_addr = format_uor_addr(&hex);
    CanonicalTileResult {
        canonical: best,
        sym: best_sym,
        uor_addr,
        sha256_hex: hex,
    }
}

/// Stage 3C `UOR-ADDR` `0.41 bpw` QAT weight matrix:
/// - `codebook`: `K_tiles <= 65,536` canonical `8×8` tiles in `[-127, 127]`
/// - Per `8×8` tile slot (`64` weights): `tile_id: u16` (16b) + `sym: u8` (6b, `0..64`) + `q_tile: u8` (4b, `0..15`)
/// - Per `64`-tile group (`4,096` weights): one shared `g_u16: u16` scale
/// - Raw bit cost = `26/64 + 16/4096 = 0.41015625 bpw` when `(rows*cols) % 4096 == 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UorAddrCodebookQat {
    pub codebook: Vec<[i8; UOR_TILE_ELEMENTS]>,
    pub rows: usize,
    pub cols: usize,
    pub tiles_y: usize,
    pub tiles_x: usize,
    pub tile_ids: Vec<u16>,
    pub syms: Vec<u8>,
    pub q_tiles: Vec<u8>,
    pub g_u16: Vec<u16>,
}

impl UorAddrCodebookQat {
    pub fn new(
        codebook: Vec<[i8; UOR_TILE_ELEMENTS]>,
        rows: usize,
        cols: usize,
        tile_ids: Vec<u16>,
        syms: Vec<u8>,
        q_tiles: Vec<u8>,
        g_u16: Vec<u16>,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 || rows % UOR_TILE_DIM != 0 || cols % UOR_TILE_DIM != 0 {
            return Err(format!(
                "UorAddrCodebookQat shape ({rows}x{cols}) must be non-zero multiples of {UOR_TILE_DIM}"
            ));
        }
        if codebook.is_empty() || codebook.len() > UOR_ADDR_MAX_TILES {
            return Err(format!(
                "codebook size {} must be in 1..={UOR_ADDR_MAX_TILES}",
                codebook.len()
            ));
        }
        for (tid, tile) in codebook.iter().enumerate() {
            if let Some(&bad) = tile.iter().find(|&&v| v == i8::MIN) {
                return Err(format!(
                    "codebook tile {tid} contains -128 ({bad}); entries must lie in [-127, 127]"
                ));
            }
        }
        let tiles_y = rows / UOR_TILE_DIM;
        let tiles_x = cols / UOR_TILE_DIM;
        let slots = tiles_y * tiles_x;
        if tile_ids.len() != slots || syms.len() != slots || q_tiles.len() != slots {
            return Err(format!(
                "slot array lengths ({}, {}, {}) must equal {slots}",
                tile_ids.len(),
                syms.len(),
                q_tiles.len()
            ));
        }
        let groups = slots.div_ceil(UOR_ADDR_GROUP_TILES);
        if g_u16.len() != groups {
            return Err(format!(
                "g_u16 length {} must equal {groups}",
                g_u16.len()
            ));
        }
        for s in 0..slots {
            if (tile_ids[s] as usize) >= codebook.len() {
                return Err(format!(
                    "slot {s} tile_id {} >= codebook.len() {}",
                    tile_ids[s],
                    codebook.len()
                ));
            }
            if (syms[s] as usize) >= UOR_ADDR_CL06_SYMS {
                return Err(format!("slot {s} sym {} >= 64", syms[s]));
            }
            if q_tiles[s] > UOR_ADDR_Q_MAX {
                return Err(format!("slot {s} q_tile {} > 15", q_tiles[s]));
            }
        }
        Ok(Self {
            codebook,
            rows,
            cols,
            tiles_y,
            tiles_x,
            tile_ids,
            syms,
            q_tiles,
            g_u16,
        })
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.tile_ids.len()
    }

    #[inline]
    pub fn group_count(&self) -> usize {
        self.g_u16.len()
    }

    /// Raw packed slot + group-scale bit count (`26` bits/tile + `16` bits/64-tile group).
    #[inline]
    pub fn bit_count(&self) -> usize {
        self.tile_ids.len() * UOR_ADDR_SLOT_BITS + self.g_u16.len() * 16
    }

    /// Raw packed bits per weight (`26/64 + 16/4096 = 0.41015625` when `slots % 64 == 0`).
    #[inline]
    pub fn raw_bpw(&self) -> f64 {
        (self.bit_count() as f64) / ((self.rows * self.cols) as f64)
    }

    /// Exact `INT8` expansion of tile `slot` using truncating-toward-zero `/ 16`:
    /// `w8[r, c] = (q_tile * apply_tile_cl06_inverse(codebook[tile_id], sym)[r, c]) / 16 ∈ [-119, 119]`.
    #[inline]
    pub fn decode_tile_i8(&self, slot: usize) -> [i8; UOR_TILE_ELEMENTS] {
        let decoded =
            apply_tile_cl06_inverse(&self.codebook[self.tile_ids[slot] as usize], self.syms[slot]);
        let q = self.q_tiles[slot] as i32;
        let mut w8 = [0i8; UOR_TILE_ELEMENTS];
        for k in 0..UOR_TILE_ELEMENTS {
            w8[k] = ((q * (decoded[k] as i32)) / 16) as i8;
        }
        w8
    }

    /// Expands the entire `rows × cols` matrix into row-major `INT8` weights in `[-119, 119]`.
    pub fn expand_matrix_i8(&self) -> Vec<i8> {
        let mut out = vec![0i8; self.rows * self.cols];
        for ty in 0..self.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..self.tiles_x {
                let c0 = tx * UOR_TILE_DIM;
                let w8 = self.decode_tile_i8(ty * self.tiles_x + tx);
                for lr in 0..UOR_TILE_DIM {
                    let dst = (r0 + lr) * self.cols + c0;
                    let src = lr * UOR_TILE_DIM;
                    out[dst..dst + UOR_TILE_DIM].copy_from_slice(&w8[src..src + UOR_TILE_DIM]);
                }
            }
        }
        out
    }

    /// Pure-integer exact matrix-vector product accumulating per-group scaled dot products:
    /// `out[r] += (Σ_{c in tile} act[c] * w8[r, c]) * (g_u16[slot / 64] as i64)`.
    pub fn matvec_uor_addr_exact_into(&self, act: &[i32], out: &mut [i64]) {
        assert!(
            act.len() >= self.cols,
            "activation len {} < cols {}",
            act.len(),
            self.cols
        );
        assert!(
            out.len() >= self.rows,
            "output len {} < rows {}",
            out.len(),
            self.rows
        );
        out[..self.rows].fill(0);
        for ty in 0..self.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..self.tiles_x {
                let slot = ty * self.tiles_x + tx;
                let g = self.g_u16[slot / UOR_ADDR_GROUP_TILES] as i64;
                if g == 0 || self.q_tiles[slot] == 0 {
                    continue;
                }
                let w8 = self.decode_tile_i8(slot);
                let c0 = tx * UOR_TILE_DIM;
                for lr in 0..UOR_TILE_DIM {
                    let mut sum = 0i32;
                    let off = lr * UOR_TILE_DIM;
                    for lc in 0..UOR_TILE_DIM {
                        sum += act[c0 + lc] * (w8[off + lc] as i32);
                    }
                    out[r0 + lr] += (sum as i64) * g;
                }
            }
        }
    }

    pub fn matvec_uor_addr_exact(&self, act: &[i32]) -> Vec<i64> {
        let mut out = vec![0i64; self.rows];
        self.matvec_uor_addr_exact_into(act, &mut out);
        out
    }

    /// Float QAT forward reference matching `uor_addr_codebook_bwd_accum` for FD gradchecks:
    /// `W_eff[r, c] = (g_u16 * g_scale_unit) * (q_tile / 16.0) * apply_tile_cl06_inverse_f32(C[tid], sym)[lr, lc]`.
    pub fn forward_f32(
        &self,
        codebook_f32: &[[f32; UOR_TILE_ELEMENTS]],
        g_scale_unit: f32,
        act: &[f32],
    ) -> Vec<f32> {
        assert_eq!(codebook_f32.len(), self.codebook.len());
        assert!(act.len() >= self.cols);
        let mut out = vec![0.0f32; self.rows];
        for ty in 0..self.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..self.tiles_x {
                let slot = ty * self.tiles_x + tx;
                let g_scale = (self.g_u16[slot / UOR_ADDR_GROUP_TILES] as f32) * g_scale_unit;
                let q_scale = (self.q_tiles[slot] as f32) / 16.0;
                let eff_scale = g_scale * q_scale;
                if eff_scale == 0.0 {
                    continue;
                }
                let decoded =
                    apply_tile_cl06_inverse_f32(&codebook_f32[self.tile_ids[slot] as usize], self.syms[slot]);
                let c0 = tx * UOR_TILE_DIM;
                for lr in 0..UOR_TILE_DIM {
                    let mut sum = 0.0f32;
                    let off = lr * UOR_TILE_DIM;
                    for lc in 0..UOR_TILE_DIM {
                        sum += decoded[off + lc] * act[c0 + lc];
                    }
                    out[r0 + lr] += sum * eff_scale;
                }
            }
        }
        out
    }

    /// Exact backward accumulation into canonical `codebook` tiles:
    /// `dC[tile_id] += apply_tile_cl06_forward_f32(dW_tile * (q_tile / 16.0) * g_scale, sym)`.
    pub fn uor_addr_codebook_bwd_accum(
        &self,
        dw: &[f32],
        g_scale_unit: f32,
        d_codebook: &mut [[f32; UOR_TILE_ELEMENTS]],
    ) {
        assert!(dw.len() >= self.rows * self.cols);
        assert_eq!(d_codebook.len(), self.codebook.len());
        for ty in 0..self.tiles_y {
            let r0 = ty * UOR_TILE_DIM;
            for tx in 0..self.tiles_x {
                let slot = ty * self.tiles_x + tx;
                let g_scale = (self.g_u16[slot / UOR_ADDR_GROUP_TILES] as f32) * g_scale_unit;
                let eff_scale = g_scale * ((self.q_tiles[slot] as f32) / 16.0);
                if eff_scale == 0.0 {
                    continue;
                }
                let c0 = tx * UOR_TILE_DIM;
                let mut dw_tile = [0.0f32; UOR_TILE_ELEMENTS];
                for lr in 0..UOR_TILE_DIM {
                    let row = (r0 + lr) * self.cols + c0;
                    let off = lr * UOR_TILE_DIM;
                    for lc in 0..UOR_TILE_DIM {
                        dw_tile[off + lc] = dw[row + lc] * eff_scale;
                    }
                }
                let d_canon = apply_tile_cl06_forward_f32(&dw_tile, self.syms[slot]);
                let tid = self.tile_ids[slot] as usize;
                for k in 0..UOR_TILE_ELEMENTS {
                    d_codebook[tid][k] += d_canon[k];
                }
            }
        }
    }
}

// ============================================================================
// Stage 3C Tightening: 4×4 B_4 (384-Symmetry) UOR-ADDR Tile Codebook (1.125 bpw)
// ============================================================================

pub const TILE4_SIDE: usize = 4;
pub const TILE4_ELEMS: usize = TILE4_SIDE * TILE4_SIDE; // 16
pub const B4_PERM_COUNT: usize = 24;
pub const B4_SIGN_COUNT: usize = 16;
pub const B4_SYM_COUNT: usize = B4_PERM_COUNT * B4_SIGN_COUNT; // 384
pub const TILE4_GROUP_SLOTS: usize = 16; // 4×64 = 256 weights per g_u16
pub const TILE4_Q_MAX: u8 = 7;
pub const TILE4_Q_DENOM: i32 = 8;
pub const DEFAULT_TILE4_CODEBOOK_K: usize = 32;
pub const TILE4_GSCALE_SHIFT: f32 = 524_288.0; // 2^19

/// Exact lexicographic table of all `24` `S_4` column permutations.
pub const B4_PERM: [[u8; 4]; B4_PERM_COUNT] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

const fn compute_b4_inv_perm() -> [[u8; 4]; B4_PERM_COUNT] {
    let mut inv = [[0u8; 4]; B4_PERM_COUNT];
    let mut p = 0;
    while p < B4_PERM_COUNT {
        let mut c = 0;
        while c < 4 {
            inv[p][B4_PERM[p][c] as usize] = c as u8;
            c += 1;
        }
        p += 1;
    }
    inv
}

/// Exact inverse permutation table `B4_INV_PERM[p][B4_PERM[p][c]] == c`.
pub const B4_INV_PERM: [[u8; 4]; B4_PERM_COUNT] = compute_b4_inv_perm();

/// Canonical `192`-byte serialization of `B_4` permutation tables:
/// - bytes `0..96`: `B4_PERM[24][4]` row-major `u8`
/// - bytes `96..192`: `B4_INV_PERM[24][4]` row-major `u8`
pub const fn b4_tables_bytes() -> [u8; 192] {
    let mut out = [0u8; 192];
    let mut p = 0;
    while p < B4_PERM_COUNT {
        let mut c = 0;
        while c < 4 {
            out[p * 4 + c] = B4_PERM[p][c];
            out[96 + p * 4 + c] = B4_INV_PERM[p][c];
            c += 1;
        }
        p += 1;
    }
    out
}

const fn b4_fnv1a64_const() -> u64 {
    let bytes = b4_tables_bytes();
    let mut h = FNV1A_64_OFFSET;
    let mut i = 0;
    while i < bytes.len() {
        h = (h ^ (bytes[i] as u64)).wrapping_mul(FNV1A_64_PRIME);
        i += 1;
    }
    h
}

const fn b4_fnv1a32_const() -> u32 {
    let bytes = b4_tables_bytes();
    let mut h = FNV1A_32_OFFSET;
    let mut i = 0;
    while i < bytes.len() {
        h = (h ^ (bytes[i] as u32)).wrapping_mul(FNV1A_32_PRIME);
        i += 1;
    }
    h
}

pub const B4_TABLES_FNV1A64: u64 = b4_fnv1a64_const();
pub const B4_TABLES_FNV1A32: u32 = b4_fnv1a32_const();

pub fn b4_tables_fnv1a64() -> u64 {
    fnv1a_64_bytes(&b4_tables_bytes())
}

pub fn b4_tables_fnv1a32() -> u32 {
    fnv1a_32_bytes(&b4_tables_bytes())
}

/// Packs `(tile_id: 0..31, perm_id: 0..23, sign_mask: 0..15, q_tile: 0..7)` into `17` bits of `u32`:
/// `tile_id[0..5) | perm_id[5..10) | sign_mask[10..14) | q_tile[14..17)`.
#[inline]
pub const fn pack_slot_4x4(tile_id: u8, perm_id: u8, sign_mask: u8, q_tile: u8) -> u32 {
    ((tile_id as u32) & 0x1F)
        | (((perm_id as u32) & 0x1F) << 5)
        | (((sign_mask as u32) & 0x0F) << 10)
        | (((q_tile as u32) & 0x07) << 14)
}

/// Unpacks `(tile_id, perm_id, sign_mask, q_tile)` from a `pack_slot_4x4` `u32`.
#[inline]
pub const fn unpack_slot_4x4(packed: u32) -> (u8, u8, u8, u8) {
    (
        (packed & 0x1F) as u8,
        ((packed >> 5) & 0x1F) as u8,
        ((packed >> 10) & 0x0F) as u8,
        ((packed >> 14) & 0x07) as u8,
    )
}

/// Applies `B_4` symmetry `(perm_id ∈ 0..24, sign_mask ∈ 0..16)` on a `4×4` `i8` tile:
/// `out[r, c] = s_c * cb_tile[r, B4_PERM[perm_id][c]]` where `s_c = (-1)^((sign_mask >> c) & 1)`.
#[inline]
pub fn decode_tile_4x4(
    cb_tile: &[i8; TILE4_ELEMS],
    perm_id: u8,
    sign_mask: u8,
) -> [i8; TILE4_ELEMS] {
    assert!((perm_id as usize) < B4_PERM_COUNT, "perm_id {perm_id} >= 24");
    let p = &B4_PERM[perm_id as usize];
    let mut out = [0i8; TILE4_ELEMS];
    for r in 0..TILE4_SIDE {
        let row = r * TILE4_SIDE;
        for c in 0..TILE4_SIDE {
            let s_c = if ((sign_mask >> c) & 1) != 0 { -1i32 } else { 1i32 };
            out[row + c] = (s_c * (cb_tile[row + p[c] as usize] as i32)).clamp(-127, 127) as i8;
        }
    }
    out
}

/// Float-space `B_4` decode helper matching `decode_tile_4x4` for QAT FD gradchecks.
#[inline]
pub fn decode_tile_4x4_f32(
    cb_tile: &[f32; TILE4_ELEMS],
    perm_id: u8,
    sign_mask: u8,
) -> [f32; TILE4_ELEMS] {
    assert!((perm_id as usize) < B4_PERM_COUNT, "perm_id {perm_id} >= 24");
    let p = &B4_PERM[perm_id as usize];
    let mut out = [0.0f32; TILE4_ELEMS];
    for r in 0..TILE4_SIDE {
        let row = r * TILE4_SIDE;
        for c in 0..TILE4_SIDE {
            let s_c = if ((sign_mask >> c) & 1) != 0 { -1.0f32 } else { 1.0f32 };
            out[row + c] = s_c * cb_tile[row + p[c] as usize];
        }
    }
    out
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_unit_f64(state: &mut u64) -> f64 {
    let u = splitmix64_next(state) >> 11;
    ((u as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

/// One packed `4×4 B_4` (`384`-sym, `1.125 bpw`) matrix (`rows % 4 == 0`, `cols % 64 == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UorAddrTile4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub tiles_y: usize,
    pub tiles_x: usize,
    pub ngr: usize, // cols / 64
    pub packed_slots: Vec<u32>,
    pub g_plane: Vec<u16>,
}

impl UorAddrTile4Matrix {
    #[inline]
    pub fn bit_count(&self) -> usize {
        self.packed_slots.len() * 17 + self.g_plane.len() * 16
    }

    #[inline]
    pub fn raw_bpw(&self) -> f64 {
        (self.bit_count() as f64) / ((self.rows * self.cols) as f64)
    }

    #[inline]
    pub fn decode_slot_i8(&self, cb: &[[i8; TILE4_ELEMS]], slot: usize) -> [i8; TILE4_ELEMS] {
        let (tid, perm_id, sign_mask, q_tile) = unpack_slot_4x4(self.packed_slots[slot]);
        if q_tile == 0 {
            return [0i8; TILE4_ELEMS];
        }
        let dec = decode_tile_4x4(&cb[tid as usize], perm_id, sign_mask);
        let q = q_tile as i32;
        let mut w8 = [0i8; TILE4_ELEMS];
        for k in 0..TILE4_ELEMS {
            w8[k] = ((q * (dec[k] as i32)) / TILE4_Q_DENOM) as i8;
        }
        w8
    }

    pub fn expand_matrix_i8(&self, cb: &[[i8; TILE4_ELEMS]]) -> Vec<i8> {
        let mut out = vec![0i8; self.rows * self.cols];
        for ty in 0..self.tiles_y {
            let r0 = ty * TILE4_SIDE;
            for tx in 0..self.tiles_x {
                let c0 = tx * TILE4_SIDE;
                let w8 = self.decode_slot_i8(cb, ty * self.tiles_x + tx);
                for lr in 0..TILE4_SIDE {
                    let dst = (r0 + lr) * self.cols + c0;
                    let src = lr * TILE4_SIDE;
                    out[dst..dst + TILE4_SIDE].copy_from_slice(&w8[src..src + TILE4_SIDE]);
                }
            }
        }
        out
    }

    pub fn dequant_f32(&self, cb: &[[i8; TILE4_ELEMS]]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for ty in 0..self.tiles_y {
            let r0 = ty * TILE4_SIDE;
            for tx in 0..self.tiles_x {
                let g_val = self.g_plane[ty * self.ngr + (tx >> 4)];
                if g_val == 0 {
                    continue;
                }
                let gs = (g_val as f32) / TILE4_GSCALE_SHIFT;
                let w8 = self.decode_slot_i8(cb, ty * self.tiles_x + tx);
                let c0 = tx * TILE4_SIDE;
                for lr in 0..TILE4_SIDE {
                    let dst = (r0 + lr) * self.cols + c0;
                    let src = lr * TILE4_SIDE;
                    for lc in 0..TILE4_SIDE {
                        out[dst + lc] = (w8[src + lc] as f32) * gs;
                    }
                }
            }
        }
        out
    }

    /// Pure-integer exact matvec accumulating `(Σ_{cols in 4×64 group} act_i8[c] * w8[r, c]) * g_plane[ty * ngr + kc]`.
    pub fn matvec_uor_addr4_exact(&self, cb: &[[i8; TILE4_ELEMS]], act_i8: &[i8]) -> Vec<i64> {
        assert!(act_i8.len() >= self.cols);
        let mut out = vec![0i64; self.rows];
        for ty in 0..self.tiles_y {
            let r0 = ty * TILE4_SIDE;
            for kc in 0..self.ngr {
                let g = self.g_plane[ty * self.ngr + kc] as i64;
                if g == 0 {
                    continue;
                }
                let mut sum4 = [0i64; TILE4_SIDE];
                let tx0 = kc << 4;
                for stx in 0..TILE4_GROUP_SLOTS {
                    let tx = tx0 + stx;
                    let w8 = self.decode_slot_i8(cb, ty * self.tiles_x + tx);
                    let c0 = tx * TILE4_SIDE;
                    for lr in 0..TILE4_SIDE {
                        let off = lr * TILE4_SIDE;
                        let mut acc = 0i32;
                        for lc in 0..TILE4_SIDE {
                            acc += (act_i8[c0 + lc] as i32) * (w8[off + lc] as i32);
                        }
                        sum4[lr] += acc as i64;
                    }
                }
                for lr in 0..TILE4_SIDE {
                    out[r0 + lr] += sum4[lr] * g;
                }
            }
        }
        out
    }

    /// Float QAT forward reference matching `uor_addr4_codebook_bwd_accum` for FD gradchecks.
    pub fn forward_f32(&self, codebook_f32: &[[f32; TILE4_ELEMS]], act: &[f32]) -> Vec<f32> {
        assert!(act.len() >= self.cols);
        let mut out = vec![0.0f32; self.rows];
        for ty in 0..self.tiles_y {
            let r0 = ty * TILE4_SIDE;
            for tx in 0..self.tiles_x {
                let (tid, perm_id, sign_mask, q_tile) =
                    unpack_slot_4x4(self.packed_slots[ty * self.tiles_x + tx]);
                let g = (self.g_plane[ty * self.ngr + (tx >> 4)] as f32) / TILE4_GSCALE_SHIFT;
                let eff_scale = g * ((q_tile as f32) / (TILE4_Q_DENOM as f32));
                if eff_scale == 0.0 {
                    continue;
                }
                let dec = decode_tile_4x4_f32(&codebook_f32[tid as usize], perm_id, sign_mask);
                let c0 = tx * TILE4_SIDE;
                for lr in 0..TILE4_SIDE {
                    let off = lr * TILE4_SIDE;
                    let mut sum = 0.0f32;
                    for lc in 0..TILE4_SIDE {
                        sum += dec[off + lc] * act[c0 + lc];
                    }
                    out[r0 + lr] += sum * eff_scale;
                }
            }
        }
        out
    }

    /// Exact backward codebook accumulation:
    /// `dC[tid][r, p[c]] += s_c * dW[r, c] * eff_scale`,
    /// where `eff_scale = (g_u16 / 524288.0) * (q_tile / 8.0)`.
    pub fn uor_addr4_codebook_bwd_accum(
        &self,
        dw: &[f32],
        d_codebook: &mut [[f32; TILE4_ELEMS]],
    ) {
        assert!(dw.len() >= self.rows * self.cols);
        for ty in 0..self.tiles_y {
            let r0 = ty * TILE4_SIDE;
            for tx in 0..self.tiles_x {
                let (tid, perm_id, sign_mask, q_tile) =
                    unpack_slot_4x4(self.packed_slots[ty * self.tiles_x + tx]);
                let g = (self.g_plane[ty * self.ngr + (tx >> 4)] as f32) / TILE4_GSCALE_SHIFT;
                let eff_scale = g * ((q_tile as f32) / (TILE4_Q_DENOM as f32));
                if eff_scale == 0.0 {
                    continue;
                }
                let p = &B4_PERM[perm_id as usize];
                let c0 = tx * TILE4_SIDE;
                let d_tile = &mut d_codebook[tid as usize];
                for lr in 0..TILE4_SIDE {
                    let dw_row = (r0 + lr) * self.cols + c0;
                    let cb_row = lr * TILE4_SIDE;
                    for lc in 0..TILE4_SIDE {
                        let s_c = if ((sign_mask >> lc) & 1) != 0 { -1.0f32 } else { 1.0f32 };
                        d_tile[cb_row + p[lc] as usize] += s_c * dw[dw_row + lc] * eff_scale;
                    }
                }
            }
        }
    }
}

/// Codebook QAT manager for `4×4 B_4` (`384`-sym, `1.125 bpw`) `UOR-ADDR` tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UorAddrTile4CodebookQat {
    pub codebook: Vec<[i8; TILE4_ELEMS]>,
}

impl UorAddrTile4CodebookQat {
    pub fn init_codebook(k: usize, seed: u64) -> Self {
        assert!((1..=DEFAULT_TILE4_CODEBOOK_K).contains(&k), "k={k} must be in 1..=32");
        let mut st = seed ^ 0xB438_4000_0000_0001;
        let mut codebook = Vec::with_capacity(k);
        for _ in 0..k {
            let mut vals = [0.0f64; TILE4_ELEMS];
            for pair in 0..(TILE4_ELEMS / 2) {
                let u1 = splitmix64_unit_f64(&mut st).max(1e-12);
                let u2 = splitmix64_unit_f64(&mut st);
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = std::f64::consts::TAU * u2;
                vals[pair * 2] = r * theta.cos();
                vals[pair * 2 + 1] = r * theta.sin();
            }
            let max_abs = vals.iter().fold(0.0f64, |m, &v| m.max(v.abs())).max(1e-9);
            let scale = 120.0 / max_abs;
            let mut tile = [0i8; TILE4_ELEMS];
            for i in 0..TILE4_ELEMS {
                tile[i] = (vals[i] * scale).round().clamp(-127.0, 127.0) as i8;
            }
            codebook.push(tile);
        }
        Self { codebook }
    }

    /// Exact closed-form `abs(col_dot)` search over all `K × 24 × 16` `B_4` symmetries.
    pub fn quantize_matrix_4x4(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<UorAddrTile4Matrix, String> {
        self.quantize_matrix_4x4_ex(weights, rows, cols, false)
    }

    /// Quantizes `weights` into `4×4 B_4` tiles. When `l2_scale` is true (`M10` fidelity upgrade),
    /// each 16-slot group picks the L2-optimal scale from `{0.60, 0.70, 0.80, 0.88, 0.94, 1.00} * max_g`
    /// (zero wire-format or serving-decode change).
    pub fn quantize_matrix_4x4_ex(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        l2_scale: bool,
    ) -> Result<UorAddrTile4Matrix, String> {
        if rows == 0 || cols == 0 || rows % TILE4_SIDE != 0 || cols % 64 != 0 {
            return Err(format!(
                "quantize_matrix_4x4 shape ({rows}x{cols}) must satisfy rows % 4 == 0 and cols % 64 == 0"
            ));
        }
        if weights.len() < rows * cols {
            return Err("weights slice shorter than rows * cols".to_string());
        }
        let k_len = self.codebook.len();
        let tiles_y = rows / TILE4_SIDE;
        let tiles_x = cols / TILE4_SIDE;
        let ngr = cols / 64;

        let mut cb_f32 = vec![[0.0f32; TILE4_ELEMS]; k_len];
        let mut norm2_c = vec![0.0f32; k_len];
        let mut inv_norm = vec![0.0f32; k_len];
        for k in 0..k_len {
            let mut n2 = 0.0f32;
            for i in 0..TILE4_ELEMS {
                let v = self.codebook[k][i] as f32;
                cb_f32[k][i] = v;
                n2 += v * v;
            }
            norm2_c[k] = n2;
            inv_norm[k] = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
        }

        let total_slots = tiles_y * tiles_x;
        let mut best_tid = vec![0u8; total_slots];
        let mut best_perm = vec![0u8; total_slots];
        let mut best_sign = vec![0u8; total_slots];
        let mut alpha_opt = vec![0.0f32; total_slots];

        for ty in 0..tiles_y {
            let r0 = ty * TILE4_SIDE;
            for tx in 0..tiles_x {
                let c0 = tx * TILE4_SIDE;
                let mut t = [[0.0f32; TILE4_SIDE]; TILE4_SIDE];
                for r in 0..TILE4_SIDE {
                    for c in 0..TILE4_SIDE {
                        t[r][c] = weights[(r0 + r) * cols + (c0 + c)];
                    }
                }
                let mut b_k = 0usize;
                let mut b_pi = 0usize;
                let mut b_sc = -1.0f32;
                let mut b_tot = 0.0f32;
                let mut b_cols = [0.0f32; 4];

                for k in 0..k_len {
                    let cb = &cb_f32[k];
                    let mut m = [[0.0f32; 4]; 4];
                    for a in 0..4 {
                        for b in 0..4 {
                            m[a][b] = t[0][a] * cb[b]
                                + t[1][a] * cb[4 + b]
                                + t[2][a] * cb[8 + b]
                                + t[3][a] * cb[12 + b];
                        }
                    }
                    let invn = inv_norm[k];
                    for (pi, p) in B4_PERM.iter().enumerate() {
                        let d0 = m[0][p[0] as usize];
                        let d1 = m[1][p[1] as usize];
                        let d2 = m[2][p[2] as usize];
                        let d3 = m[3][p[3] as usize];
                        let tot = d0.abs() + d1.abs() + d2.abs() + d3.abs();
                        let sc = tot * invn;
                        if sc > b_sc {
                            b_sc = sc;
                            b_k = k;
                            b_pi = pi;
                            b_tot = tot;
                            b_cols = [d0, d1, d2, d3];
                        }
                    }
                }

                let mut sm = 0u8;
                for c in 0..4 {
                    if b_cols[c] < 0.0 {
                        sm |= 1 << c;
                    }
                }
                let slot = ty * tiles_x + tx;
                best_tid[slot] = b_k as u8;
                best_perm[slot] = b_pi as u8;
                best_sign[slot] = sm;
                alpha_opt[slot] = if norm2_c[b_k] > 0.0 {
                    b_tot / norm2_c[b_k]
                } else {
                    0.0
                };
            }
        }

        let mut packed_slots = vec![0u32; total_slots];
        let mut g_plane = vec![0u16; tiles_y * ngr];
        for ty in 0..tiles_y {
            for kc in 0..ngr {
                let mut mg = 0.0f32;
                let tx0 = kc << 4;
                for stx in 0..TILE4_GROUP_SLOTS {
                    let slot = ty * tiles_x + tx0 + stx;
                    mg = mg.max(alpha_opt[slot]);
                }
                let base_g_f = mg * ((TILE4_Q_DENOM as f32) / (TILE4_Q_MAX as f32)) * TILE4_GSCALE_SHIFT;
                let g_u16 = if !l2_scale {
                    base_g_f.round().clamp(0.0, 32767.0) as u16
                } else {
                    const MULTS: [f32; 6] = [0.60, 0.70, 0.80, 0.88, 0.94, 1.00];
                    let mut best_g = base_g_f.round().clamp(0.0, 32767.0) as u16;
                    let mut best_err = f32::INFINITY;
                    for &m in &MULTS {
                        let gc = (m * base_g_f).round().clamp(0.0, 32767.0) as u16;
                        let gsc = (gc as f32) / TILE4_GSCALE_SHIFT;
                        let mut err = 0.0f32;
                        for stx in 0..TILE4_GROUP_SLOTS {
                            let slot = ty * tiles_x + tx0 + stx;
                            let a_opt = alpha_opt[slot];
                            let q_t = if gsc > 0.0 {
                                ((a_opt * (TILE4_Q_DENOM as f32)) / gsc)
                                    .round()
                                    .clamp(0.0, TILE4_Q_MAX as f32)
                            } else {
                                0.0
                            };
                            let diff = a_opt - (q_t * gsc) / (TILE4_Q_DENOM as f32);
                            err += norm2_c[best_tid[slot] as usize] * diff * diff;
                        }
                        // Tie-break prefers larger mult (strict `<=` since MULTS is ascending).
                        if err <= best_err {
                            best_err = err;
                            best_g = gc;
                        }
                    }
                    best_g
                };
                let gs = (g_u16 as f32) / TILE4_GSCALE_SHIFT;
                let mut any_nz = false;
                for stx in 0..TILE4_GROUP_SLOTS {
                    let slot = ty * tiles_x + tx0 + stx;
                    let q_tile = if gs > 0.0 {
                        ((alpha_opt[slot] * (TILE4_Q_DENOM as f32)) / gs)
                            .round()
                            .clamp(0.0, TILE4_Q_MAX as f32) as u8
                    } else {
                        0
                    };
                    if q_tile > 0 {
                        any_nz = true;
                        packed_slots[slot] =
                            pack_slot_4x4(best_tid[slot], best_perm[slot], best_sign[slot], q_tile);
                    } else {
                        packed_slots[slot] = 0;
                    }
                }
                g_plane[ty * ngr + kc] = if any_nz { g_u16 } else { 0 };
            }
        }

        Ok(UorAddrTile4Matrix {
            rows,
            cols,
            tiles_y,
            tiles_x,
            ngr,
            packed_slots,
            g_plane,
        })
    }

    /// `B_4`-equivariant Lloyd codebook refinement with dead-tile rescue from highest-residual slots.
    pub fn lloyd_refine_codebook_4x4(
        &mut self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        iters: usize,
    ) -> Result<f32, String> {
        let k_len = self.codebook.len();
        let mut last_err = 0.0f32;
        for _ in 0..iters {
            let mat = self.quantize_matrix_4x4_ex(weights, rows, cols, true)?;
            let mut accum = vec![[0.0f64; TILE4_ELEMS]; k_len];
            let mut wt_sum = vec![0.0f64; k_len];
            let mut slot_errs: Vec<(f32, usize, usize)> = Vec::new();
            let mut total_err = 0.0f64;
            let mut total_ref = 0.0f64;
            for ty in 0..mat.tiles_y {
                let r0 = ty * TILE4_SIDE;
                for tx in 0..mat.tiles_x {
                    let c0 = tx * TILE4_SIDE;
                    let slot = ty * mat.tiles_x + tx;
                    let (tid, perm_id, sign_mask, q_tile) = unpack_slot_4x4(mat.packed_slots[slot]);
                    let g = (mat.g_plane[ty * mat.ngr + (tx >> 4)] as f64) / (TILE4_GSCALE_SHIFT as f64);
                    let eff = g * (q_tile as f64) / (TILE4_Q_DENOM as f64);
                    let dec = decode_tile_4x4(&self.codebook[tid as usize], perm_id, sign_mask);
                    let mut se = 0.0f64;
                    let mut inv_tile = [0.0f64; TILE4_ELEMS];
                    let p = &B4_PERM[perm_id as usize];
                    for r in 0..TILE4_SIDE {
                        for c in 0..TILE4_SIDE {
                            let wv = weights[(r0 + r) * cols + (c0 + c)] as f64;
                            let dv = (dec[r * TILE4_SIDE + c] as f64) * eff;
                            let e = dv - wv;
                            se += e * e;
                            total_ref += wv * wv;
                            let sgn = if ((sign_mask >> c) & 1) != 0 { -1.0 } else { 1.0 };
                            inv_tile[r * TILE4_SIDE + (p[c] as usize)] = wv * sgn;
                        }
                    }
                    total_err += se;
                    slot_errs.push((se as f32, ty, tx));
                    if q_tile > 0 && eff > 0.0 {
                        let k = tid as usize;
                        for i in 0..TILE4_ELEMS {
                            accum[k][i] += eff * inv_tile[i];
                        }
                        wt_sum[k] += eff * eff;
                    }
                }
            }
            last_err = if total_ref > 0.0 { (total_err / total_ref) as f32 } else { 0.0 };
            // Sort highest residual first for dead-tile rescue.
            slot_errs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut rescue_idx = 0usize;
            for k in 0..k_len {
                if wt_sum[k] > 1e-12 {
                    let mut max_a = 0.0f64;
                    let mut c_f = [0.0f64; TILE4_ELEMS];
                    for i in 0..TILE4_ELEMS {
                        let v = accum[k][i] / wt_sum[k];
                        c_f[i] = v;
                        max_a = max_a.max(v.abs());
                    }
                    if max_a > 1e-12 {
                        let s = 108.0 / max_a;
                        for i in 0..TILE4_ELEMS {
                            self.codebook[k][i] = (c_f[i] * s).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                } else if rescue_idx < slot_errs.len() {
                    let (_, ty, tx) = slot_errs[rescue_idx];
                    rescue_idx += 1;
                    let r0 = ty * TILE4_SIDE;
                    let c0 = tx * TILE4_SIDE;
                    let mut max_a = 0.0f32;
                    let mut tile_f = [0.0f32; TILE4_ELEMS];
                    for r in 0..TILE4_SIDE {
                        for c in 0..TILE4_SIDE {
                            let v = weights[(r0 + r) * cols + (c0 + c)];
                            tile_f[r * TILE4_SIDE + c] = v;
                            max_a = max_a.max(v.abs());
                        }
                    }
                    if max_a > 1e-12 {
                        let s = 108.0 / max_a;
                        for i in 0..TILE4_ELEMS {
                            self.codebook[k][i] = (tile_f[i] * s).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
        Ok(last_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_and_clamping() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.015, 0.00012207031, 65504.0] {
            let bits = float32_to_float16_bits(v);
            let rt = float16_bits_to_float32(bits);
            assert!((v - rt).abs() <= 1e-3 * v.abs().max(1.0), "v={v} rt={rt}");
        }
        // Overflow clamps to max finite fp16 (65504 -> 0x7bff)
        assert_eq!(float32_to_float16_bits(100_000.0), 0x7bff);
        assert_eq!(float32_to_float16_bits(-100_000.0), 0xfbff);
        assert_eq!(float32_to_float16_bits(f32::INFINITY), 0x7bff);
    }

    #[test]
    fn tile_symmetry_all_16_invert_cleanly_and_deduplicate() {
        let mut base = [0i8; UOR_TILE_ELEMENTS];
        for r in 0..8usize {
            for c in 0..8usize {
                base[r * 8 + c] = (((r * 7) as i32 - (c * 3) as i32 + ((r + c) % 5) as i32) * 2) as i8;
            }
        }
        for sym in 0..16u8 {
            let fwd = apply_tile_symmetry_forward(&base, sym);
            let inv = apply_tile_symmetry_inverse(&fwd, sym);
            assert_eq!(inv, base, "symmetry {sym} must invert cleanly");
        }

        let mut weights = vec![0.0f32; 32 * 32];
        for ty in 0..4usize {
            for tx in 0..4usize {
                let sym = ((ty * 4 + tx) % 16) as u8;
                let scale = 0.02 * (1.0 + (((ty + tx) % 3) as f32));
                let fwd = apply_tile_symmetry_forward(&base, sym);
                for lr in 0..8usize {
                    for lc in 0..8usize {
                        weights[(ty * 8 + lr) * 32 + (tx * 8 + lc)] =
                            (fwd[lr * 8 + lc] as f32) * scale;
                    }
                }
            }
        }
        let mut bank = UorAddrTileBank::default();
        bank.add_matrix_f32("expert.up_proj", &weights, 32, 32, false)
            .unwrap();
        let stats = bank.compression_stats();
        assert_eq!(stats.unique_tiles, 1);
        assert_eq!(stats.total_tile_slots, 16);
        assert!((stats.dedup_ratio - 16.0).abs() < 1e-12);

        let decoded = bank.decode_matrix(0);
        let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin() * 1.5).collect();
        let y_tile = bank.matvec(0, &x);
        for r in 0..32 {
            let mut y_dense = 0.0f32;
            for c in 0..32 {
                y_dense += decoded[r * 32 + c] * x[c];
            }
            assert!((y_tile[r] - y_dense).abs() < 1e-4);
        }
    }

    #[test]
    fn stage3c_canonical_fixture_roundtrip_tamper_and_parity() {
        let bank = create_canonical_stage3c_tile_bank_fixture();
        let raw = bank.serialize();
        assert!(is_uor_addr_tile_bank_buffer(&raw));
        assert!(!is_uor_addr_tile_bank_buffer(&[0u8; 64]));

        let stats = bank.compression_stats();
        assert!(stats.dedup_ratio >= 8.0);
        assert!(stats.effective_bits_per_weight < 1.5);

        let restored = UorAddrTileBank::deserialize(&raw).expect("valid container");
        assert_eq!(restored.unique_tile_count(), bank.unique_tile_count());
        assert_eq!(restored.matrix_count(), bank.matrix_count());
        for m in 0..bank.matrix_count() {
            assert_eq!(restored.decode_matrix(m), bank.decode_matrix(m));
        }

        // Planted 1-bit tamper must be rejected
        let mut tampered = raw.clone();
        tampered[24] ^= 0x01;
        assert!(UorAddrTileBank::deserialize(&tampered).is_err());

        let container_sha = sha256_hex(&raw);
        assert_eq!(raw.len(), 1375);
        assert_eq!(stats.unique_tiles, 4);
        assert_eq!(stats.total_tile_slots, 192);
        assert_eq!(
            container_sha,
            "f20bd04e3cef213e94dc464e28cadea6f7fefa2950bc288bc6a26afc10fafe73",
            "Stage 3C Rust UORT container must remain byte-identical to TS UorAddrTileBank"
        );
    }

    #[test]
    fn stage3c_cl06_64_sym_closure_inverse_orbit_and_checksum() {
        let g = Cl06Group::get();
        let h64 = cl06_tables_fnv1a64();
        let h32 = cl06_tables_fnv1a32();
        assert_eq!(h64, cl06_tables_fnv1a64());
        assert_eq!(h32, cl06_tables_fnv1a32());
        println!("CL06_TABLES_FNV1A64=0x{h64:016x} FNV1A32=0x{h32:08x}");

        // Verify all 64 symmetries are distinct, preserve ||T||_F^2 and invert cleanly
        let mut base = [0i8; UOR_TILE_ELEMENTS];
        for r in 0..8usize {
            for c in 0..8usize {
                let v = ((r as i32 * 13) - (c as i32 * 7) + ((r * c) % 11) as i32) * 2 - 40;
                base[r * 8 + c] = v.clamp(-127, 127) as i8;
            }
        }
        let base_norm2: i64 = base.iter().map(|&v| (v as i64) * (v as i64)).sum();
        let mut orbit_64 = Vec::with_capacity(64);
        for sym in 0..64u8 {
            let fwd = apply_tile_cl06_forward(&base, sym);
            let fwd_norm2: i64 = fwd.iter().map(|&v| (v as i64) * (v as i64)).sum();
            assert_eq!(fwd_norm2, base_norm2, "Cl06 action must preserve ||T||_F^2");
            let inv = apply_tile_cl06_inverse(&fwd, sym);
            assert_eq!(inv, base, "Cl06 inverse failed for sym={sym}");
            assert_eq!(
                apply_tile_cl06_forward(&apply_tile_cl06_inverse(&base, sym), sym),
                base
            );
            orbit_64.push(fwd);
        }
        let mut unique_64 = orbit_64.clone();
        unique_64.sort();
        unique_64.dedup();
        assert_eq!(unique_64.len(), 64, "generic tile must have full 64-elem Cl06 orbit");
        assert!(g.compose[0].iter().enumerate().all(|(i, &v)| v as usize == i));

        // 64-sym deduplication must have >= orbit size vs 16-sym (4x on generic Cl06-generated tiles)
        let canon0 = canonicalize_tile_8x8_cl06(&base);
        let mut unique_16 = Vec::new();
        for sym in 0..16u8 {
            unique_16.push(apply_tile_symmetry_forward(&base, sym));
        }
        unique_16.sort();
        unique_16.dedup();
        assert!(unique_64.len() >= unique_16.len());
        for sym in 0..64u8 {
            let rotated = apply_tile_cl06_forward(&base, sym);
            let c_rot = canonicalize_tile_8x8_cl06(&rotated);
            assert_eq!(c_rot.canonical, canon0.canonical);
            assert_eq!(c_rot.uor_addr, canon0.uor_addr);
        }
    }

    #[test]
    fn stage3c_uor_addr_qat_bpw_bounds_matvec_and_fd_gradcheck() {
        let mut codebook = Vec::new();
        // Tile 0: extremal +-127 tile to stress-test |w8| <= 119 bound
        let mut extreme = [0i8; UOR_TILE_ELEMENTS];
        for k in 0..UOR_TILE_ELEMENTS {
            extreme[k] = if k % 2 == 0 { 127 } else { -127 };
        }
        codebook.push(extreme);
        for tid in 1..64usize {
            let mut tile = [0i8; UOR_TILE_ELEMENTS];
            for r in 0..8usize {
                for c in 0..8usize {
                    let v = (((tid as i32 * 17 + r as i32 * 11 - c as i32 * 19) % 253) - 126)
                        .clamp(-127, 127);
                    tile[r * 8 + c] = v as i8;
                }
            }
            codebook.push(tile);
        }

        // 64 x 512 = 512 tiles = 8 groups of 64 tiles -> exact 0.41015625 bpw
        let rows = 64usize;
        let cols = 512usize;
        let slots = (rows / 8) * (cols / 8); // 512
        let mut tile_ids = Vec::with_capacity(slots);
        let mut syms = Vec::with_capacity(slots);
        let mut q_tiles = Vec::with_capacity(slots);
        for s in 0..slots {
            tile_ids.push(if s == 0 { 0 } else { (s % 64) as u16 });
            syms.push(((s * 7 + 3) % 64) as u8);
            q_tiles.push(if s == 0 { 15 } else { ((s * 5 + 1) % 16) as u8 });
        }
        let g_u16 = vec![1200u16, 0, 450, 999, 17, 3001, 512, 888];
        let qat = UorAddrCodebookQat::new(codebook, rows, cols, tile_ids, syms, q_tiles, g_u16)
            .expect("valid UorAddrCodebookQat");

        assert_eq!(qat.bit_count(), 512 * 26 + 8 * 16);
        let expected_bpw: f64 = 26.0 / 64.0 + 16.0 / 4096.0;
        assert!((expected_bpw - 0.41015625).abs() < 1e-12);
        assert!((qat.raw_bpw() - expected_bpw).abs() < 1e-12);

        // Verify extremal |w8| <= 119 bound across entire matrix
        let expanded = qat.expand_matrix_i8();
        assert_eq!(expanded[0], 119); // (15 * 127) / 16 = 119
        assert!(expanded.iter().any(|&v| v == -119));
        for &w in &expanded {
            assert!(w.abs() <= 119, "w8={w} exceeded 119 bound");
        }

        // 0-mismatch exact matvec vs dense expanded i8 dot product
        let act: Vec<i32> = (0..cols).map(|i| ((i as i32 * 13) % 41) - 20).collect();
        let y_uor = qat.matvec_uor_addr_exact(&act);
        for r in 0..rows {
            let mut y_ref = 0i64;
            for tx in 0..(cols / 8) {
                let slot = (r / 8) * (cols / 8) + tx;
                let g = qat.g_u16[slot / 64] as i64;
                let mut sum = 0i64;
                for lc in 0..8 {
                    let c = tx * 8 + lc;
                    sum += (expanded[r * cols + c] as i64) * (act[c] as i64);
                }
                y_ref += sum * g;
            }
            assert_eq!(y_uor[r], y_ref, "matvec_uor_addr_exact mismatch at row {r}");
        }

        // Also test 512 x 64 (vertical multi-strip 64-tile groups)
        let qat_tall = UorAddrCodebookQat::new(
            qat.codebook.clone(),
            512,
            64,
            qat.tile_ids.clone(),
            qat.syms.clone(),
            qat.q_tiles.clone(),
            qat.g_u16.clone(),
        )
        .unwrap();
        assert!((qat_tall.raw_bpw() - 0.41015625).abs() < 1e-12);
        let exp_tall = qat_tall.expand_matrix_i8();
        let act_64: Vec<i32> = (0..64).map(|i| (i as i32 * 3) - 90).collect();
        let y_tall = qat_tall.matvec_uor_addr_exact(&act_64);
        for r in 0..512 {
            let mut y_ref = 0i64;
            for tx in 0..8 {
                let slot = (r / 8) * 8 + tx;
                let g = qat_tall.g_u16[slot / 64] as i64;
                let mut sum = 0i64;
                for lc in 0..8 {
                    let c = tx * 8 + lc;
                    sum += (exp_tall[r * 64 + c] as i64) * (act_64[c] as i64);
                }
                y_ref += sum * g;
            }
            assert_eq!(y_tall[r], y_ref, "tall matvec mismatch at row {r}");
        }

        // FD gradcheck of uor_addr_codebook_bwd_accum (against exact f64 forward oracle)
        let codebook_f32: Vec<[f32; 64]> = qat
            .codebook
            .iter()
            .map(|t| {
                let mut out = [0.0f32; 64];
                for k in 0..64 {
                    out[k] = t[k] as f32 * 0.01;
                }
                out
            })
            .collect();
        let g_unit = 1.0f32 / 1024.0;
        let x_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin()).collect();
        let dy: Vec<f32> = (0..rows).map(|r| ((r as f32) * 0.31).cos()).collect();
        // Verify forward_f32 runs cleanly and build dW = dy * x^T
        let _y_f32 = qat.forward_f32(&codebook_f32, g_unit, &x_f32);
        let mut dw = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                dw[r * cols + c] = dy[r] * x_f32[c];
            }
        }
        let mut d_cb = vec![[0.0f32; 64]; codebook_f32.len()];
        qat.uor_addr_codebook_bwd_accum(&dw, g_unit, &mut d_cb);

        let grp = Cl06Group::get();
        let loss_f64 = |cb_arr: &[[f64; 64]]| -> f64 {
            let mut acc = 0.0f64;
            for ty in 0..qat.tiles_y {
                let r0 = ty * 8;
                for tx in 0..qat.tiles_x {
                    let slot = ty * qat.tiles_x + tx;
                    let g_scale = (qat.g_u16[slot / 64] as f64) * (g_unit as f64);
                    let eff_scale = g_scale * ((qat.q_tiles[slot] as f64) / 16.0);
                    if eff_scale == 0.0 {
                        continue;
                    }
                    let inv_sym = grp.inverse[qat.syms[slot] as usize] as usize;
                    let p = &grp.perm[inv_sym];
                    let s = &grp.sign[inv_sym];
                    let tid = qat.tile_ids[slot] as usize;
                    let c0 = tx * 8;
                    for lr in 0..8 {
                        let dy_r = dy[r0 + lr] as f64;
                        let off = lr * 8;
                        for lc in 0..8 {
                            let w = (s[lc] as f64) * cb_arr[tid][off + p[lc] as usize] * eff_scale;
                            acc += dy_r * w * (x_f32[c0 + lc] as f64);
                        }
                    }
                }
            }
            acc
        };
        let mut cb_pert: Vec<[f64; 64]> = codebook_f32
            .iter()
            .map(|t| std::array::from_fn(|k| t[k] as f64))
            .collect();
        let eps = 1e-5f64;
        let mut num_sq = 0.0f64;
        let mut diff_sq = 0.0f64;
        for tid in [0usize, 1, 5, 17, 63] {
            for k in (0..64).step_by(5) {
                let orig = cb_pert[tid][k];
                cb_pert[tid][k] = orig + eps;
                let lp = loss_f64(&cb_pert);
                cb_pert[tid][k] = orig - eps;
                let lm = loss_f64(&cb_pert);
                cb_pert[tid][k] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let an = d_cb[tid][k] as f64;
                num_sq += an * an;
                diff_sq += (an - fd) * (an - fd);
            }
        }
        let rel_l2 = (diff_sq / num_sq.max(1e-30)).sqrt();
        assert!(rel_l2 < 1e-6, "uor_addr_codebook_bwd_accum rel_l2={rel_l2}");
    }

    #[test]
    fn stage3c_b4_384_sym_axioms_checksum_and_slot_pack() {
        assert_eq!(b4_tables_fnv1a64(), B4_TABLES_FNV1A64);
        assert_eq!(b4_tables_fnv1a32(), B4_TABLES_FNV1A32);
        println!(
            "B4_TABLES_FNV1A64=0x{:016x} FNV1A32=0x{:08x}",
            B4_TABLES_FNV1A64, B4_TABLES_FNV1A32
        );

        // Verify all 24 permutations are distinct and B4_INV_PERM inverts cleanly
        let mut seen = B4_PERM.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), B4_PERM_COUNT);
        for p in 0..B4_PERM_COUNT {
            for c in 0..4usize {
                assert_eq!(B4_INV_PERM[p][B4_PERM[p][c] as usize], c as u8);
                assert_eq!(B4_PERM[p][B4_INV_PERM[p][c] as usize], c as u8);
            }
        }

        // Exact boundary roundtrip of pack_slot_4x4 / unpack_slot_4x4
        for &tid in &[0u8, 1, 15, 31] {
            for &perm in &[0u8, 1, 11, 23] {
                for &sign in &[0u8, 1, 5, 15] {
                    for &q in &[0u8, 1, 4, 7] {
                        let packed = pack_slot_4x4(tid, perm, sign, q);
                        assert!(packed < (1 << 17));
                        assert_eq!(unpack_slot_4x4(packed), (tid, perm, sign, q));
                    }
                }
            }
        }
    }

    #[test]
    fn stage3c_uor_addr4_gaussian_rel_sq_err_matvec_and_fd_gradcheck() {
        let qat = UorAddrTile4CodebookQat::init_codebook(DEFAULT_TILE4_CODEBOOK_K, 0x3C44_2026);
        let (rows, cols) = (128usize, 128usize);

        // Deterministic Box-Muller N(0, 0.03) Gaussian 128x128 matrix
        let mut st = 0x5151_9999_1234_5678u64;
        let mut weights = vec![0.0f32; rows * cols];
        for pair in 0..(rows * cols / 2) {
            let u1 = splitmix64_unit_f64(&mut st).max(1e-12);
            let u2 = splitmix64_unit_f64(&mut st);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            weights[pair * 2] = (r * theta.cos() * 0.03) as f32;
            weights[pair * 2 + 1] = (r * theta.sin() * 0.03) as f32;
        }

        let mat = qat.quantize_matrix_4x4(&weights, rows, cols).unwrap();
        assert!((mat.raw_bpw() - 1.125).abs() < 1e-12);

        let w8 = mat.expand_matrix_i8(&qat.codebook);
        for &v in &w8 {
            assert!(v.abs() <= 111, "|w8|={v} exceeded 111");
        }
        assert!(mat.g_plane.iter().all(|&g| g <= 32767));

        let deq = mat.dequant_f32(&qat.codebook);
        let mut err_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for (&w, &d) in weights.iter().zip(deq.iter()) {
            let diff = (w as f64) - (d as f64);
            err_sq += diff * diff;
            norm_sq += (w as f64) * (w as f64);
        }
        let rel_sq_err = err_sq / norm_sq.max(1e-30);
        println!("TILE4_GAUSSIAN_128x128_REL_SQ_ERR={rel_sq_err:.6}");
        assert!(
            rel_sq_err < 0.42,
            "128x128 Gaussian rel_sq_err={rel_sq_err} >= 0.42"
        );

        // Exact pure-integer matvec parity vs dense w8 x g_plane
        let act_i8: Vec<i8> = (0..cols).map(|i| (((i as i32 * 13) % 25) - 12) as i8).collect();
        let y_exact = mat.matvec_uor_addr4_exact(&qat.codebook, &act_i8);
        for r in 0..rows {
            let ty = r / 4;
            let mut y_ref = 0i64;
            for kc in 0..mat.ngr {
                let g = mat.g_plane[ty * mat.ngr + kc] as i64;
                let mut sum = 0i64;
                for c in (kc * 64)..((kc + 1) * 64) {
                    sum += (w8[r * cols + c] as i64) * (act_i8[c] as i64);
                }
                y_ref += sum * g;
            }
            assert_eq!(y_exact[r], y_ref, "matvec_uor_addr4_exact mismatch at row {r}");
        }

        // FD gradcheck of uor_addr4_codebook_bwd_accum
        let cb_f32: Vec<[f32; TILE4_ELEMS]> = qat
            .codebook
            .iter()
            .map(|t| std::array::from_fn(|k| (t[k] as f32) * 0.01))
            .collect();
        let x_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.19).sin()).collect();
        let dy: Vec<f32> = (0..rows).map(|r| ((r as f32) * 0.29).cos()).collect();
        let _y = mat.forward_f32(&cb_f32, &x_f32);
        let mut dw = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                dw[r * cols + c] = dy[r] * x_f32[c];
            }
        }
        let mut d_cb = vec![[0.0f32; TILE4_ELEMS]; cb_f32.len()];
        mat.uor_addr4_codebook_bwd_accum(&dw, &mut d_cb);

        let loss_f64 = |cb_arr: &[[f64; TILE4_ELEMS]]| -> f64 {
            let mut acc = 0.0f64;
            for ty in 0..mat.tiles_y {
                let r0 = ty * 4;
                for tx in 0..mat.tiles_x {
                    let (tid, perm_id, sign_mask, q_tile) =
                        unpack_slot_4x4(mat.packed_slots[ty * mat.tiles_x + tx]);
                    let g = (mat.g_plane[ty * mat.ngr + (tx >> 4)] as f64) / (TILE4_GSCALE_SHIFT as f64);
                    let eff = g * ((q_tile as f64) / (TILE4_Q_DENOM as f64));
                    if eff == 0.0 {
                        continue;
                    }
                    let p = &B4_PERM[perm_id as usize];
                    let c0 = tx * 4;
                    for lr in 0..4 {
                        let dy_r = dy[r0 + lr] as f64;
                        let off = lr * 4;
                        for lc in 0..4 {
                            let s_c = if ((sign_mask >> lc) & 1) != 0 { -1.0f64 } else { 1.0f64 };
                            let w = s_c * cb_arr[tid as usize][off + p[lc] as usize] * eff;
                            acc += dy_r * w * (x_f32[c0 + lc] as f64);
                        }
                    }
                }
            }
            acc
        };
        let mut cb_pert: Vec<[f64; TILE4_ELEMS]> = cb_f32
            .iter()
            .map(|t| std::array::from_fn(|k| t[k] as f64))
            .collect();
        let eps = 1e-5f64;
        let mut num_sq = 0.0f64;
        let mut diff_sq = 0.0f64;
        for tid in 0..cb_pert.len() {
            for k in (0..TILE4_ELEMS).step_by(3) {
                let orig = cb_pert[tid][k];
                cb_pert[tid][k] = orig + eps;
                let lp = loss_f64(&cb_pert);
                cb_pert[tid][k] = orig - eps;
                let lm = loss_f64(&cb_pert);
                cb_pert[tid][k] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let an = d_cb[tid][k] as f64;
                num_sq += an * an;
                diff_sq += (an - fd) * (an - fd);
            }
        }
        let rel_l2 = (diff_sq / num_sq.max(1e-30)).sqrt();
        println!("TILE4_CODEBOOK_FD_REL_L2={rel_l2:.3e}");
        assert!(rel_l2 < 1e-5, "uor_addr4_codebook_bwd_accum rel_l2={rel_l2}");
    }

    #[test]
    fn tile4_l2_scale_and_lloyd_refine_reduce_error_canonically() {
        let rows = 32usize;
        let cols = 128usize;
        let mut weights = vec![0.0f32; rows * cols];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for r in 0..rows {
            for c in 0..cols {
                // Heavy-tailed: 1 outlier tile per 64-col group, moderate magnitude elsewhere
                let mut v = next_f() * 0.01;
                if (c % 64) < 4 && (r % 4) < 4 {
                    v *= 4.5;
                }
                weights[r * cols + c] = v;
            }
        }
        let mut qat = UorAddrTile4CodebookQat::init_codebook(DEFAULT_TILE4_CODEBOOK_K, 0x1234_5678);
        let err_of = |cb: &[[i8; TILE4_ELEMS]], mat: &UorAddrTile4Matrix| -> f32 {
            let deq = mat.dequant_f32(cb);
            let mut e2 = 0.0f64;
            let mut r2 = 0.0f64;
            for i in 0..weights.len() {
                let d = (deq[i] - weights[i]) as f64;
                e2 += d * d;
                r2 += (weights[i] as f64) * (weights[i] as f64);
            }
            (e2 / r2) as f32
        };
        let m_max = qat.quantize_matrix_4x4_ex(&weights, rows, cols, false).unwrap();
        let m_l2 = qat.quantize_matrix_4x4_ex(&weights, rows, cols, true).unwrap();
        let e_max = err_of(&qat.codebook, &m_max);
        let e_l2 = err_of(&qat.codebook, &m_l2);
        assert!(
            e_l2 < e_max,
            "expected L2 scale err {e_l2:.6} < max scale err {e_max:.6}"
        );
        let v10_m = crate::v10::UorAddrTile4ExpertMatrix::from_tile4_matrix(&m_l2, DEFAULT_TILE4_CODEBOOK_K).unwrap();
        assert!(v10_m.validate_canonical(DEFAULT_TILE4_CODEBOOK_K).is_ok());
        let e_lloyd = qat.lloyd_refine_codebook_4x4(&weights, rows, cols, 3).unwrap();
        assert!(
            e_lloyd < e_l2,
            "expected Lloyd refined err {e_lloyd:.6} < initial L2 err {e_l2:.6}"
        );
    }
}
