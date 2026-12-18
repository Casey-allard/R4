//! Stage 3C Core: Canonical `8×8` `UOR-ADDR` Tile Codebook & `UORT` v1 Binary Container.
//!
//! Bit-for-bit compatible with:
//! - `src/engine/uorAddrCodebook.ts` (`UorAddrTileBank`, `canonicalizeTile8x8`, `createCanonicalStage3CTileBankFixture`)
//! - `src/engine/incrementalDecoder.ts` (`float32ToFloat16Bits`, `float16BitsToFloat32`)

use crate::v10::{sha256, sha256_hex};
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
}
