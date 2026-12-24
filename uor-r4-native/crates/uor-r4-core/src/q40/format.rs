//! `UORQ40` binary container readers (`UORQ`, `UORM`, `UORP`, `UORO` oracle).
//!
//! Supports both in-memory slices (micro fixture / WASM) and `pread` shard streaming
//! (`FileExt::read_exact_at`) so only active MoE experts (`8/256`) and PLE rows (`16`)
//! touch RAM per token.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub const KIND_Q16_VEC: u32 = 1;
pub const KIND_INT4_BP_G64: u32 = 2;
pub const KIND_INT4_BP_G64_RAW: u32 = 3;
pub const KIND_TERNARY_BP_G256: u32 = 4;
pub const KIND_PLE_SIGN1: u32 = 5;
pub const KIND_INT4_BP_G256: u32 = 6;
pub const KIND_INT3_BP_G256: u32 = 7;
pub const KIND_E8_240_G256: u32 = 8;
pub const KIND_UOR_ADDR_16D_K64_SYM16: u32 = 9;
pub const KIND_PLE_VQ6B: u32 = 10;
pub const KIND_PLE_VQ8B: u32 = 11;
pub const KIND_E8_240_G256_RAW: u32 = 12;
pub const KIND_BW16_4096_G512: u32 = 13;
pub const KIND_HYBRID_INT4_E8_RAW: u32 = 14;
pub const KIND_HYBRID_INT4_E8: u32 = 15;
pub const KIND_PLE_VQ4B: u32 = 16;
pub const KIND_E8_240_G512: u32 = 17;
pub const KIND_PLE_VQ1B: u32 = 18;
pub const KIND_PLE_HYBRID_SIGN1: u32 = 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleQ {
    pub mant: u16,
    pub shift: i8,
    pub pad: u8,
}

impl ScaleQ {
    #[inline]
    pub fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            mant: u16::from_le_bytes([b[0], b[1]]),
            shift: b[2] as i8,
            pad: b[3],
        }
    }
}

/// Lossless pure-integer decode of positive IEEE-754 binary16 scale bits (`sign=0`) to `(mant, shift)`
/// where exact value is `mant * 2^shift` (zero FP ops; matches CUDA & WASM SIMD128 bit-for-bit).
#[inline]
pub fn decode_f16_to_mant_shift(bits: u16) -> (u16, i32) {
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = bits & 0x03FF;
    if exp == 0 && mant == 0 {
        (0, 0)
    } else if exp == 0 {
        (mant, -24)
    } else if exp == 31 {
        (2047, 5)
    } else {
        (1024 + mant, exp - 25)
    }
}

/// Apply `(val * mant) * 2^shift` returning clamped Q16 `i32` (exact integer rounding toward -inf).
#[inline]
pub fn scale_i64_f16_to_q16(val: i64, bits: u16) -> i32 {
    let (mant, shift) = decode_f16_to_mant_shift(bits);
    if mant == 0 {
        return 0;
    }
    let prod = (val as i128) * (mant as i128);
    let sh = shift + 16;
    let q16 = if sh >= 0 {
        prod << sh.min(60)
    } else {
        prod >> (-sh).min(120)
    };
    q16.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

/// Pure-integer decode of positive IEEE-754 binary16 scale bits (`sign=0`) to Q16 `i32`.
/// Zero floating-point ops; matches CUDA & WASM SIMD128 bit-for-bit.
#[inline]
pub fn decode_ple_scale_u16_to_q16(bits: u16) -> i32 {
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u64;
    if exp == 0 && mant == 0 {
        return 0;
    }
    let (sig, shift): (u64, i32) = if exp == 0 {
        // subnormal: mant * 2^-24 -> Q16: mant * 2^-8
        (mant, -8)
    } else if exp == 31 {
        return i32::MAX;
    } else {
        // normal: (1024 + mant) * 2^(exp - 25) -> Q16: * 2^(exp - 9)
        (1024 + mant, exp - 9)
    };
    let val = if shift >= 0 {
        if shift >= 20 {
            i32::MAX as u64
        } else {
            sig << shift
        }
    } else {
        let r = (-shift) as u32;
        if r >= 64 {
            0
        } else {
            (sig + (1u64 << (r - 1))) >> r
        }
    };
    val.min(i32::MAX as u64) as i32
}

#[derive(Clone, Debug)]
pub struct UorqTensorMeta {
    pub name: String,
    pub rank: u32,
    pub dims: [u64; 4],
    pub kind: u32,
    pub offset: u64, // relative to data_base
    pub nbytes: u64,
}

#[derive(Clone, Debug)]
pub struct UorqFile {
    pub version: u32,
    pub flags: u32,
    pub data_base: u64,
    pub tensors: Vec<UorqTensorMeta>,
    pub index: HashMap<String, usize>,
    pub bytes: Vec<u8>,
}

impl UorqFile {
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        if bytes.len() < 24 || &bytes[0..4] != b"UORQ" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UORQ magic"));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let n_tensors = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let data_base = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let mut p = 24usize;
        let mut tensors = Vec::with_capacity(n_tensors);
        let mut index = HashMap::with_capacity(n_tensors);
        for i in 0..n_tensors {
            let nl = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let name = String::from_utf8(bytes[p..p + nl].to_vec())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            p += nl;
            let rank = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 4;
            let mut dims = [1u64; 4];
            for d in 0..4 {
                dims[d] = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
                p += 8;
            }
            let kind = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 8; // skip reserved u32
            let offset = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
            p += 8;
            let nbytes = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
            p += 8;
            if data_base + offset + nbytes > bytes.len() as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("tensor {} truncated", name),
                ));
            }
            index.insert(name.clone(), i);
            tensors.push(UorqTensorMeta {
                name,
                rank,
                dims,
                kind,
                offset,
                nbytes,
            });
        }
        Ok(Self {
            version,
            flags,
            data_base,
            tensors,
            index,
            bytes,
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        Self::from_bytes(std::fs::read(path)?)
    }

    pub fn meta(&self, name: &str) -> Option<&UorqTensorMeta> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, name: &str) -> &[u8] {
        let m = self
            .meta(name)
            .unwrap_or_else(|| panic!("missing UORQ tensor: {}", name));
        let start = (self.data_base + m.offset) as usize;
        &self.bytes[start..start + m.nbytes as usize]
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn q16_vec(&self, name: &str) -> Vec<i32> {
        let b = self.tensor_bytes(name);
        assert_eq!(b.len() % 4, 0);
        let mut out = Vec::with_capacity(b.len() / 4);
        for chunk in b.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        out
    }
}

/// Random-access byte reader abstraction supporting OS `File` (`pread`) and WASM OPFS sync handles.
pub trait RandomAccessRead: Send + Sync {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
}

impl RandomAccessRead for File {
    #[inline]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        read_exact_at(self, buf, offset)
    }
}

/// Streaming reader for `uorq40_moe_L{il}.bin` (`UORM` v1 ternary or v2 `UOR-ADDR` 16d K=64 sym16).
pub struct MoeShardReader {
    reader: Box<dyn RandomAccessRead>,
    pub version: u32,
    pub kind: u32,
    pub layer: u32,
    pub n_experts: u32,
    pub d_model: u32,
    pub ffn_inter: u32,
    pub data_offset: u64,
    pub exp_bytes: u64,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    /// For v2 `UOR_ADDR_16D_K64_SYM16`: 3 x 1024-byte `i8` codebooks (`[gate, up, down]`).
    pub codebooks: Vec<i8>,
}

impl MoeShardReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_reader(Box::new(File::open(path)?))
    }

    pub fn open_reader(reader: Box<dyn RandomAccessRead>) -> io::Result<Self> {
        let mut hdr = [0u8; 64];
        reader.read_exact_at(&mut hdr, 0)?;
        if &hdr[0..4] != b"UORM" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UORM magic"));
        }
        let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let layer = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let n_experts = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let d_model = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let ffn_inter = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let exp_bytes = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let kind = if version >= 2 {
            u32::from_le_bytes(hdr[32..36].try_into().unwrap())
        } else {
            KIND_TERNARY_BP_G256
        };
        let (g_bytes_per_grp, w_per_grp, data_offset, codebooks) = if kind == KIND_UOR_ADDR_16D_K64_SYM16 {
            let mut cb_u8 = vec![0u8; 3 * 1024];
            reader.read_exact_at(&mut cb_u8, 64)?;
            let cb_i8: Vec<i8> = cb_u8.into_iter().map(|b| b as i8).collect();
            (22usize, 256usize, 64u64 + 3072u64, cb_i8)
        } else if kind == KIND_BW16_4096_G512 {
            (50usize, 512usize, 64u64, Vec::new())
        } else if kind == KIND_E8_240_G512 {
            (66usize, 512usize, 64u64, Vec::new())
        } else {
            (68usize, 256usize, 64u64, Vec::new())
        };
        let gate_bytes = (ffn_inter as usize) * ((d_model as usize) / w_per_grp) * g_bytes_per_grp;
        let up_bytes = gate_bytes;
        let down_bytes = (d_model as usize) * ((ffn_inter as usize) / w_per_grp) * g_bytes_per_grp;
        if (gate_bytes + up_bytes + down_bytes) as u64 != exp_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "UORM expert size mismatch",
            ));
        }
        Ok(Self {
            reader,
            version,
            kind,
            layer,
            n_experts,
            d_model,
            ffn_inter,
            data_offset,
            exp_bytes,
            gate_bytes,
            up_bytes,
            down_bytes,
            codebooks,
        })
    }

    pub fn read_expert(&self, expert_id: usize, buf: &mut [u8]) -> io::Result<()> {
        debug_assert_eq!(buf.len(), self.exp_bytes as usize);
        let off = self.data_offset + (expert_id as u64) * self.exp_bytes;
        self.reader.read_exact_at(buf, off)
    }
}

/// Streaming `pread` reader for `UORP` v1 (`18 B/row` sign1), v2 (`VQ1B/4B/6B/8B`), or v3 (`PLE_HYBRID_SIGN1`).
pub struct PleShardReader {
    reader: Box<dyn RandomAccessRead>,
    pub version: u32,
    pub kind: u32,
    pub dim: u32,
    pub row_bytes: u32,
    pub n_rows: u64,
    pub scale_f16: u16,
    pub data_offset: u64,
    pub codebook: Vec<i8>,
    pub n_hot: u64,
    pub has_vq1b: bool,
    pub bitmap: Vec<u64>,
    pub rank_prefix: Vec<u32>,
    pub hot_offset: u64,
    pub vq1b_offset: u64,
}

impl PleShardReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_reader(Box::new(File::open(path)?))
    }

    pub fn open_reader(reader: Box<dyn RandomAccessRead>) -> io::Result<Self> {
        let mut hdr = [0u8; 64];
        reader.read_exact_at(&mut hdr, 0)?;
        if &hdr[0..4] != b"UORP" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UORP magic"));
        }
        let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let dim = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let row_bytes = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let n_rows = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if version >= 2 {
            let kind = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
            let scale_f16 = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as u16;
            let cb_len = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
            let mut cb_u8 = vec![0u8; cb_len];
            if cb_len > 0 {
                reader.read_exact_at(&mut cb_u8, 64)?;
            }
            let codebook: Vec<i8> = cb_u8.into_iter().map(|b| b as i8).collect();
            if kind == KIND_PLE_HYBRID_SIGN1 {
                let n_hot = u64::from_le_bytes(hdr[36..44].try_into().unwrap());
                let has_vq1b = u64::from_le_bytes(hdr[44..52].try_into().unwrap()) != 0;
                let n_words = ((n_rows + 63) / 64) as usize;
                let n_blocks = (n_words + 7) / 8;
                let mut bm_bytes = vec![0u8; n_words * 8];
                let bm_off = 64u64 + cb_len as u64;
                reader.read_exact_at(&mut bm_bytes, bm_off)?;
                let mut bitmap = Vec::with_capacity(n_words);
                for c in bm_bytes.chunks_exact(8) {
                    bitmap.push(u64::from_le_bytes(c.try_into().unwrap()));
                }
                let mut rp_bytes = vec![0u8; n_blocks * 4];
                let rp_off = bm_off + (n_words as u64) * 8;
                reader.read_exact_at(&mut rp_bytes, rp_off)?;
                let mut rank_prefix = Vec::with_capacity(n_blocks);
                for c in rp_bytes.chunks_exact(4) {
                    rank_prefix.push(u32::from_le_bytes(c.try_into().unwrap()));
                }
                let hot_offset = rp_off + (n_blocks as u64) * 4;
                let vq1b_offset = hot_offset + n_hot * 18u64;
                return Ok(Self {
                    reader,
                    version,
                    kind,
                    dim,
                    row_bytes,
                    n_rows,
                    scale_f16,
                    data_offset: hot_offset,
                    codebook,
                    n_hot,
                    has_vq1b,
                    bitmap,
                    rank_prefix,
                    hot_offset,
                    vq1b_offset,
                });
            }
            return Ok(Self {
                reader,
                version,
                kind,
                dim,
                row_bytes,
                n_rows,
                scale_f16,
                data_offset: 64 + cb_len as u64,
                codebook,
                n_hot: 0,
                has_vq1b: false,
                bitmap: Vec::new(),
                rank_prefix: Vec::new(),
                hot_offset: 0,
                vq1b_offset: 0,
            });
        }
        if dim != 128 || row_bytes != 18 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected UORP dims",
            ));
        }
        Ok(Self {
            reader,
            version,
            kind: KIND_PLE_SIGN1,
            dim,
            row_bytes,
            n_rows,
            scale_f16: 0,
            data_offset: 64,
            codebook: Vec::new(),
            n_hot: 0,
            has_vq1b: false,
            bitmap: Vec::new(),
            rank_prefix: Vec::new(),
            hot_offset: 0,
            vq1b_offset: 0,
        })
    }

    #[inline]
    pub fn lookup_hot_rank(&self, row_idx: u64) -> Option<u64> {
        let w = (row_idx >> 6) as usize;
        let bit = (row_idx & 63) as u32;
        if ((self.bitmap[w] >> bit) & 1) == 0 {
            return None;
        }
        let blk = w >> 3;
        let mut rank = self.rank_prefix[blk] as u64;
        for i in (blk << 3)..w {
            rank += self.bitmap[i].count_ones() as u64;
        }
        let mask = if bit == 0 { 0u64 } else { (1u64 << bit) - 1 };
        rank += (self.bitmap[w] & mask).count_ones() as u64;
        Some(rank)
    }

    pub fn read_row_q16(&self, row_idx: u64, out_q16: &mut [i32]) -> io::Result<()> {
        debug_assert_eq!(out_q16.len(), 128);
        match self.kind {
            KIND_PLE_HYBRID_SIGN1 => {
                if let Some(rank) = self.lookup_hot_rank(row_idx) {
                    let mut raw = [0u8; 18];
                    self.reader.read_exact_at(&mut raw, self.hot_offset + rank * 18u64)?;
                    decode_ple_row_18b_q16(&raw, out_q16);
                } else if self.has_vq1b {
                    let mut raw = [0u8; 1];
                    self.reader.read_exact_at(&mut raw, self.vq1b_offset + row_idx)?;
                    decode_ple_vq1b_row_q16(&raw, &self.codebook, self.scale_f16, out_q16);
                } else {
                    out_q16.fill(0);
                }
            }
            KIND_PLE_VQ1B => {
                let mut raw = [0u8; 1];
                self.reader.read_exact_at(&mut raw, self.data_offset + row_idx)?;
                decode_ple_vq1b_row_q16(&raw, &self.codebook, self.scale_f16, out_q16);
            }
            KIND_PLE_VQ4B => {
                let mut raw = [0u8; 4];
                self.reader.read_exact_at(&mut raw, self.data_offset + row_idx * 4u64)?;
                decode_ple_vq4b_row_q16(&raw, &self.codebook, self.scale_f16, out_q16);
            }
            KIND_PLE_VQ6B => {
                let mut raw = [0u8; 6];
                self.reader.read_exact_at(&mut raw, self.data_offset + row_idx * 6u64)?;
                decode_ple_vq6b_row_q16(&raw, &self.codebook, self.scale_f16, out_q16);
            }
            KIND_PLE_VQ8B => {
                let mut raw = [0u8; 8];
                self.reader.read_exact_at(&mut raw, self.data_offset + row_idx * 8u64)?;
                decode_ple_vq8b_row_q16(&raw, &self.codebook, self.scale_f16, out_q16);
            }
            _ => {
                let mut raw = [0u8; 18];
                self.reader.read_exact_at(&mut raw, self.data_offset + row_idx * 18u64)?;
                decode_ple_row_18b_q16(&raw, out_q16);
            }
        }
        Ok(())
    }
}

#[inline]
pub fn decode_ple_vq1b_row_q16(raw: &[u8], cb_i8: &[i8], scale_f16: u16, out_q16: &mut [i32]) {
    let n = out_q16.len().min(128);
    let code = raw[0] as usize;
    let k = code >> 4;
    let sym = code & 15;
    let sg: i64 = if (sym & 1) != 0 { -1 } else { 1 };
    let rev = (sym & 2) != 0;
    let rot = (sym >> 2) & 3;
    let base_cb = k * 128;
    for j in 0..n {
        let idx = if rev { 127 - j } else { j };
        let idx = (idx + rot * 32) & 127;
        out_q16[j] = scale_i64_f16_to_q16(sg * (cb_i8[base_cb + idx] as i64), scale_f16);
    }
}

#[inline]
pub fn decode_ple_vq4b_row_q16(raw: &[u8], cb_i8: &[i8], scale_f16: u16, out_q16: &mut [i32]) {
    let n = out_q16.len().min(128);
    for b in 0..4 {
        let code = raw[b] as usize;
        let k = code >> 4;
        let sym = code & 15;
        let sg: i64 = if (sym & 1) != 0 { -1 } else { 1 };
        let rev = (sym & 2) != 0;
        let rot = (sym >> 2) & 3;
        let base_cb = k * 32;
        for j in 0..32 {
            let dst = b * 32 + j;
            if dst >= n {
                break;
            }
            let idx = if rev { 31 - j } else { j };
            let idx = (idx + rot * 8) & 31;
            out_q16[dst] = scale_i64_f16_to_q16(sg * (cb_i8[base_cb + idx] as i64), scale_f16);
        }
    }
}

#[inline]
pub fn decode_ple_vq6b_row_q16(raw: &[u8], cb_i8: &[i8], scale_f16: u16, out_q16: &mut [i32]) {
    let unpack2 = |p: &[u8]| -> (usize, usize) {
        let c0 = (p[0] as usize) | (((p[1] & 0x0F) as usize) << 8);
        let c1 = (((p[1] >> 4) & 0x0F) as usize) | ((p[2] as usize) << 4);
        (c0, c1)
    };
    let (c0, c1) = unpack2(&raw[0..3]);
    let (c2, c3) = unpack2(&raw[3..6]);
    let codes = [c0, c1, c2, c3];
    let n = out_q16.len().min(128);
    for b in 0..4 {
        let code = codes[b];
        let k = code >> 4;
        let sym = code & 15;
        let sg: i64 = if (sym & 1) != 0 { -1 } else { 1 };
        let rev = (sym & 2) != 0;
        let rot = (sym >> 2) & 3;
        let base_cb = k * 32;
        for j in 0..32 {
            let dst = b * 32 + j;
            if dst >= n {
                break;
            }
            let idx = if rev { 31 - j } else { j };
            let idx = (idx + rot * 8) & 31;
            let cv = cb_i8[base_cb + idx] as i64;
            out_q16[dst] = scale_i64_f16_to_q16(sg * cv, scale_f16);
        }
    }
}

#[inline]
pub fn decode_ple_vq8b_row_q16(raw: &[u8], cb_i8: &[i8], scale_f16: u16, out_q16: &mut [i32]) {
    let n = out_q16.len().min(128);
    for b in 0..8 {
        let k = raw[b] as usize;
        let base_cb = k * 16;
        for j in 0..16 {
            let dst = b * 16 + j;
            if dst >= n {
                break;
            }
            out_q16[dst] = scale_i64_f16_to_q16(cb_i8[base_cb + j] as i64, scale_f16);
        }
    }
}

#[inline]
pub fn decode_ple_row_18b_q16(raw: &[u8], out_q16: &mut [i32]) {
    let lo = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let su = u16::from_le_bytes([raw[16], raw[17]]);
    let scale = decode_ple_scale_u16_to_q16(su);
    let n = out_q16.len().min(128);
    let n_lo = n.min(64);
    for i in 0..n_lo {
        out_q16[i] = if (lo >> i) & 1 != 0 { scale } else { -scale };
    }
    for i in 64..n {
        out_q16[i] = if (hi >> (i - 64)) & 1 != 0 { scale } else { -scale };
    }
}

#[cfg(unix)]
#[inline]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    FileExt::read_exact_at(file, buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "pread requires unix",
    ))
}

/// Model hyperparameters for `UORQ40` (full 40-layer Qwen4 or 4-layer micro fixture).
#[derive(Clone, Debug)]
pub struct Q40Config {
    pub n_layer: usize,
    pub d_model: usize,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub vocab_size: usize,
    pub rms_eps_q32: u64,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f64, // used ONLY once at init to build Q15 cos/sin table
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub is_recr: Vec<bool>,
    pub ple_layer: Option<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: i64,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub qsa_cubic_bias_q16: i32,
}

impl Q40Config {
    pub fn qwen4_35b_a3b() -> Self {
        let mut is_recr = Vec::with_capacity(40);
        for i in 0..40 {
            is_recr.push((i + 1) % 4 != 0);
        }
        Self {
            n_layer: 40,
            d_model: 2048,
            hc_mult: 4,
            hc_low_rank: 256,
            vocab_size: 248_320,
            rms_eps_q32: 4295, // 1e-6 * 2^32
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_freq_base: 10_000_000.0,
            ssm_d_conv: 4,
            ssm_d_inner: 4096,
            ssm_d_state: 128,
            ssm_dt_rank: 32,
            ssm_n_group: 16,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            n_ff_shexp: 512,
            is_recr,
            ple_layer: Some(1),
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_n_heads: 16,
            ple_head_dim: 128,
            ple_conv_kernel: 4,
            ple_eos_token_id: 248_044,
            ple_layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            ple_head_offsets: vec![
                0, 10_000_019, 20_000_098, 30_000_201, 40_000_322, 50_000_461, 60_000_602,
                70_000_771, 80_000_960, 90_001_183, 100_001_412, 110_001_659, 120_001_912,
                130_002_173, 140_002_444, 150_002_747,
            ],
            ple_head_vocab_sizes: vec![
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
            qsa_cubic_bias_q16: 32_768, // 0.5
        }
    }

    pub fn micro_4layer() -> Self {
        Self {
            n_layer: 4,
            d_model: 256,
            hc_mult: 4,
            hc_low_rank: 64,
            vocab_size: 256,
            rms_eps_q32: 4295,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 64,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            ssm_d_conv: 4,
            ssm_d_inner: 64,
            ssm_d_state: 16,
            ssm_dt_rank: 4,
            ssm_n_group: 4,
            n_expert: 4,
            n_expert_used: 2,
            n_ff_exp: 256,
            n_ff_shexp: 64,
            is_recr: vec![true, true, true, false],
            ple_layer: Some(1),
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_n_heads: 4,
            ple_head_dim: 64,
            ple_conv_kernel: 4,
            ple_eos_token_id: 2,
            ple_layer_multipliers: vec![17_942_4673, 15_485_863, 32_452_843],
            ple_head_offsets: vec![0, 64, 128, 192],
            ple_head_vocab_sizes: vec![64, 64, 64, 64],
            qsa_cubic_bias_q16: 32_768,
        }
    }
}

/// Oracle activation file written by `qwen4_dump_l1a_oracle` (`UORO` v1).
pub struct OracleRef {
    pub tokens: Vec<i32>,
    pub tensors: HashMap<String, ([i32; 4], Vec<f32>)>,
}

impl OracleRef {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 16 || &bytes[0..4] != b"UORO" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UORO magic"));
        }
        let mut p = 8usize;
        let nt = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let mut tokens = Vec::with_capacity(nt);
        for _ in 0..nt {
            tokens.push(i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()));
            p += 4;
        }
        let ne = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let mut tensors = HashMap::with_capacity(ne);
        for _ in 0..ne {
            let nl = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let name = String::from_utf8(bytes[p..p + nl].to_vec())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            p += nl;
            let mut dims = [0i32; 4];
            for d in 0..4 {
                dims[d] = i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
                p += 4;
            }
            let cnt = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut data = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                data.push(f32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()));
                p += 4;
            }
            tensors.insert(name, (dims, data));
        }
        Ok(Self { tokens, tensors })
    }
}

pub fn moe_shard_path(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("uorq40_moe_L{:02}.bin", layer))
}
