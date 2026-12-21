//! Mechanism 11: Prime Router Knowledge Store (Tier-A Engram + Tier-C Exact `κ` / Prime-Factor Store).
//!
//! Pure integer, zero-dependency, zero-float hot path:
//! - **Exact BLAKE3-256** (`blake3_256`, `kappa_bytes`, `format_kappa`) matching official BLAKE3 test vectors.
//! - **Prime-Atom Registry & `PrimeAddress`** (sorted sparse `(prime_idx, exp)` multiset algebra with exact
//!   `mul`, `gcd`, `lcm`, and `divides` containment).
//! - **Tier-C Exact Store (`UORPK01`)** with residual-`2I` semantic IDs (`<addr> c₁ c₂ c₃ </addr>`,
//!   `120³ = 1,728,000` addresses), exact integer `SemanticIdTrie` constrained decoder, zero-retrain
//!   post-training insertion (`M3.2`), and exact `gcd`/containment queries (`M3.3`).
//! - **Tier-A Engram (`V10_FLAG_ENGRAM = 1 << 17`)**: deterministic prime-modulus 2-gram / 3-gram lookup
//!   with learned `Z/256Z` 7-plane `AND + POPCNT + << k` projections and rational integer gate.

use crate::model::{dot_bitplane_int4_row, encode_int4_bitplane, rms_norm_q8};
use crate::s3_harmonics::S3PrimaryTables;
use crate::TernaryBitPlaneMatrix;
use std::collections::HashMap;
use std::sync::OnceLock;

// ============================================================================
// 1. ZERO-DEPENDENCY EXACT BLAKE3-256
// ============================================================================

const B3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const B3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const B3_CHUNK_LEN: usize = 1024;
const B3_BLOCK_LEN: usize = 64;
const B3_OUT_LEN: usize = 32;

const B3_FLAG_CHUNK_START: u32 = 1 << 0;
const B3_FLAG_CHUNK_END: u32 = 1 << 1;
const B3_FLAG_PARENT: u32 = 1 << 2;
const B3_FLAG_ROOT: u32 = 1 << 3;

#[inline(always)]
fn b3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn b3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(state, 0, 4, 8, 12, m[0], m[1]);
    b3_g(state, 1, 5, 9, 13, m[2], m[3]);
    b3_g(state, 2, 6, 10, 14, m[4], m[5]);
    b3_g(state, 3, 7, 11, 15, m[6], m[7]);
    b3_g(state, 0, 5, 10, 15, m[8], m[9]);
    b3_g(state, 1, 6, 11, 12, m[10], m[11]);
    b3_g(state, 2, 7, 8, 13, m[12], m[13]);
    b3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn b3_permute(m: &mut [u32; 16]) {
    let mut tmp = [0u32; 16];
    for i in 0..16 {
        tmp[i] = m[B3_MSG_PERM[i]];
    }
    *m = tmp;
}

fn b3_compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

#[inline]
fn b3_first_8(state: [u32; 16]) -> [u32; 8] {
    [
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    ]
}

#[inline]
fn b3_words_from_block(block: &[u8]) -> [u32; 16] {
    let mut buf = [0u8; B3_BLOCK_LEN];
    let n = block.len().min(B3_BLOCK_LEN);
    buf[..n].copy_from_slice(&block[..n]);
    let mut words = [0u32; 16];
    for i in 0..16 {
        let o = i * 4;
        words[i] = u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    }
    words
}

#[derive(Clone, Copy)]
struct B3Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    #[inline]
    fn chaining_value(&self) -> [u32; 8] {
        b3_first_8(b3_compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash_bytes(&self) -> [u8; B3_OUT_LEN] {
        let words = b3_compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | B3_FLAG_ROOT,
        );
        let mut out = [0u8; B3_OUT_LEN];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&words[i].to_le_bytes());
        }
        out
    }
}

struct B3ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; B3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl B3ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0u8; B3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        B3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            B3_FLAG_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if (self.block_len as usize) == B3_BLOCK_LEN {
                let words = b3_words_from_block(&self.block);
                self.chaining_value = b3_first_8(b3_compress(
                    &self.chaining_value,
                    &words,
                    self.chunk_counter,
                    B3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; B3_BLOCK_LEN];
                self.block_len = 0;
            }
            let take = (B3_BLOCK_LEN - self.block_len as usize).min(input.len());
            let bl = self.block_len as usize;
            self.block[bl..bl + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> B3Output {
        B3Output {
            input_chaining_value: self.chaining_value,
            block_words: b3_words_from_block(&self.block),
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | B3_FLAG_CHUNK_END,
        }
    }
}

fn b3_parent_output(left: [u32; 8], right: [u32; 8], key_words: [u32; 8], flags: u32) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    B3Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: B3_BLOCK_LEN as u32,
        flags: B3_FLAG_PARENT | flags,
    }
}

/// Exact official BLAKE3-256 hash over arbitrary byte slices.
pub fn blake3_256(mut input: &[u8]) -> [u8; B3_OUT_LEN] {
    let key_words = B3_IV;
    let flags = 0u32;
    let mut chunk_state = B3ChunkState::new(key_words, 0, flags);
    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len = 0usize;

    while !input.is_empty() {
        if chunk_state.len() == B3_CHUNK_LEN {
            let mut new_cv = chunk_state.output().chaining_value();
            let total_chunks = chunk_state.chunk_counter + 1;
            let mut tc = total_chunks;
            while (tc & 1) == 0 {
                cv_stack_len -= 1;
                let left = cv_stack[cv_stack_len];
                new_cv = b3_parent_output(left, new_cv, key_words, flags).chaining_value();
                tc >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            chunk_state = B3ChunkState::new(key_words, total_chunks, flags);
        }
        let want = B3_CHUNK_LEN - chunk_state.len();
        let take = want.min(input.len());
        chunk_state.update(&input[..take]);
        input = &input[take..];
    }

    let mut output = chunk_state.output();
    while cv_stack_len > 0 {
        cv_stack_len -= 1;
        output = b3_parent_output(
            cv_stack[cv_stack_len],
            output.chaining_value(),
            key_words,
            flags,
        );
    }
    output.root_hash_bytes()
}

/// Domain-separated `κ` address: `BLAKE3(len_le32(domain) || domain || payload)`.
pub fn kappa_bytes(domain: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(4 + domain.len() + payload.len());
    buf.extend_from_slice(&(domain.len() as u32).to_le_bytes());
    buf.extend_from_slice(domain);
    buf.extend_from_slice(payload);
    blake3_256(&buf)
}

pub fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn format_kappa(k: &[u8; 32]) -> String {
    format!("kappa:blake3:{}", hex_encode_32(k))
}

// ============================================================================
// 2. PRIME-ATOM REGISTRY & SORTED-FACTOR PRIME ADDRESS ALGEBRA
// ============================================================================

/// Returns true iff `n` is prime (deterministic trial division for `u32`).
#[inline]
pub fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if (n & 1) == 0 || n % 3 == 0 {
        return false;
    }
    let mut i = 5u64;
    let n64 = n as u64;
    while i * i <= n64 {
        if n64 % i == 0 || n64 % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

/// Deterministic `idx`-th prime (`0 -> 2`, `1 -> 3`, `2 -> 5`, ...).
pub fn nth_prime(idx: u32) -> u32 {
    if idx == 0 {
        return 2;
    }
    let mut count = 1u32;
    let mut cand = 3u32;
    loop {
        if is_prime_u32(cand) {
            if count == idx {
                return cand;
            }
            count += 1;
        }
        cand = cand.checked_add(2).expect("prime overflow in u32");
    }
}

/// Returns the first 4 primes `>= base` (strictly increasing).
pub fn next_four_primes(base: u32) -> [u32; 4] {
    let mut out = [0u32; 4];
    let mut cand = base.max(2);
    let mut found = 0usize;
    while found < 4 {
        if is_prime_u32(cand) {
            out[found] = cand;
            found += 1;
        }
        cand += 1;
    }
    out
}

/// Append-only arrival-order atom -> prime-index registry (never alphabetical).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrimeAtomRegistry {
    atoms: Vec<String>,
    by_name: HashMap<String, u32>,
}

impl PrimeAtomRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub fn atoms(&self) -> &[String] {
        &self.atoms
    }

    pub fn get_idx(&self, name: &str) -> Option<u32> {
        self.by_name.get(name).copied()
    }

    pub fn get_name(&self, idx: u32) -> Option<&str> {
        self.atoms.get(idx as usize).map(|s| s.as_str())
    }

    /// Registers `name` in arrival order if absent and returns its stable `prime_idx`.
    pub fn register(&mut self, name: &str) -> u32 {
        if let Some(&idx) = self.by_name.get(name) {
            return idx;
        }
        let idx = self.atoms.len() as u32;
        let owned = name.to_string();
        self.by_name.insert(owned.clone(), idx);
        self.atoms.push(owned);
        idx
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.atoms.len() as u32).to_le_bytes());
        for a in &self.atoms {
            let b = a.as_bytes();
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        out
    }

    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<(Self, usize), String> {
        if bytes.len() < 4 {
            return Err("prime registry truncated".to_string());
        }
        let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let mut off = 4usize;
        let mut reg = Self::new();
        for _ in 0..n {
            if off + 4 > bytes.len() {
                return Err("prime registry atom length truncated".to_string());
            }
            let alen =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as usize;
            off += 4;
            if off + alen > bytes.len() {
                return Err("prime registry atom bytes truncated".to_string());
            }
            let s = std::str::from_utf8(&bytes[off..off + alen])
                .map_err(|_| "prime registry invalid utf8".to_string())?;
            if reg.by_name.contains_key(s) {
                return Err(format!("duplicate atom `{s}` in prime registry"));
            }
            reg.register(s);
            off += alen;
        }
        Ok((reg, off))
    }

    pub fn kappa(&self) -> [u8; 32] {
        kappa_bytes(b"uor-r4:prime-registry:v1", &self.canonical_bytes())
    }
}

/// Canonical sorted sparse prime factorization: `Π nth_prime(p_i)^e_i` with strictly ascending `p_i` and `e_i > 0`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PrimeAddress {
    pub factors: Vec<(u32, u16)>,
}

impl PrimeAddress {
    pub fn unit() -> Self {
        Self {
            factors: Vec::new(),
        }
    }

    pub fn from_atom_idx(prime_idx: u32) -> Self {
        Self {
            factors: vec![(prime_idx, 1)],
        }
    }

    pub fn from_unsorted(raw: &[(u32, u16)]) -> Self {
        let mut sorted: Vec<(u32, u16)> = raw.iter().copied().filter(|&(_, e)| e > 0).collect();
        sorted.sort_by_key(|&(p, _)| p);
        let mut out: Vec<(u32, u16)> = Vec::with_capacity(sorted.len());
        for (p, e) in sorted {
            if let Some(last) = out.last_mut() {
                if last.0 == p {
                    last.1 = last.1.saturating_add(e);
                    continue;
                }
            }
            out.push((p, e));
        }
        Self { factors: out }
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut out = Vec::with_capacity(self.factors.len() + other.factors.len());
        while i < self.factors.len() && j < other.factors.len() {
            let (pa, ea) = self.factors[i];
            let (pb, eb) = other.factors[j];
            if pa == pb {
                out.push((pa, ea.saturating_add(eb)));
                i += 1;
                j += 1;
            } else if pa < pb {
                out.push((pa, ea));
                i += 1;
            } else {
                out.push((pb, eb));
                j += 1;
            }
        }
        out.extend_from_slice(&self.factors[i..]);
        out.extend_from_slice(&other.factors[j..]);
        Self { factors: out }
    }

    /// Exact multiset GCD = elementwise minimum exponent (shared content).
    pub fn gcd(&self, other: &Self) -> Self {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut out = Vec::new();
        while i < self.factors.len() && j < other.factors.len() {
            let (pa, ea) = self.factors[i];
            let (pb, eb) = other.factors[j];
            if pa == pb {
                out.push((pa, ea.min(eb)));
                i += 1;
                j += 1;
            } else if pa < pb {
                i += 1;
            } else {
                j += 1;
            }
        }
        Self { factors: out }
    }

    /// Exact multiset LCM = elementwise maximum exponent (union).
    pub fn lcm(&self, other: &Self) -> Self {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut out = Vec::with_capacity(self.factors.len() + other.factors.len());
        while i < self.factors.len() && j < other.factors.len() {
            let (pa, ea) = self.factors[i];
            let (pb, eb) = other.factors[j];
            if pa == pb {
                out.push((pa, ea.max(eb)));
                i += 1;
                j += 1;
            } else if pa < pb {
                out.push((pa, ea));
                i += 1;
            } else {
                out.push((pb, eb));
                j += 1;
            }
        }
        out.extend_from_slice(&self.factors[i..]);
        out.extend_from_slice(&other.factors[j..]);
        Self { factors: out }
    }

    /// Returns true iff `self | other` (every factor of `self` appears in `other` with `exp >= self.exp`).
    pub fn divides(&self, other: &Self) -> bool {
        let mut i = 0usize;
        let mut j = 0usize;
        while i < self.factors.len() {
            if j >= other.factors.len() {
                return false;
            }
            let (pa, ea) = self.factors[i];
            let (pb, eb) = other.factors[j];
            if pa == pb {
                if ea > eb {
                    return false;
                }
                i += 1;
                j += 1;
            } else if pa > pb {
                j += 1;
            } else {
                return false;
            }
        }
        true
    }

    /// Converts to `u128` product if it fits without overflow (for equivalence tests against scalar integers).
    pub fn to_u128_checked(&self) -> Option<u128> {
        let mut acc = 1u128;
        for &(pidx, exp) in &self.factors {
            let p = nth_prime(pidx) as u128;
            for _ in 0..exp {
                acc = acc.checked_mul(p)?;
            }
        }
        Some(acc)
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.factors.len() * 6);
        out.extend_from_slice(&(self.factors.len() as u32).to_le_bytes());
        for &(p, e) in &self.factors {
            out.extend_from_slice(&p.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
        }
        out
    }

    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<(Self, usize), String> {
        if bytes.len() < 4 {
            return Err("prime address truncated".to_string());
        }
        let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let need = 4 + n * 6;
        if bytes.len() < need {
            return Err("prime address factors truncated".to_string());
        }
        let mut factors = Vec::with_capacity(n);
        let mut prev: Option<u32> = None;
        let mut off = 4usize;
        for _ in 0..n {
            let p = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            let e = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]);
            off += 6;
            if e == 0 {
                return Err("prime address zero exponent".to_string());
            }
            if let Some(pp) = prev {
                if p <= pp {
                    return Err("prime address not strictly sorted".to_string());
                }
            }
            prev = Some(p);
            factors.push((p, e));
        }
        Ok((Self { factors }, off))
    }

    pub fn kappa(&self) -> [u8; 32] {
        kappa_bytes(b"uor-r4:prime-addr:v1", &self.canonical_bytes())
    }
}

// ============================================================================
// 3. TIER-C EXACT KNOWLEDGE STORE, RESIDUAL-2I SEMANTIC IDs & UORPK01
// ============================================================================

pub const UORPK_MAGIC: [u8; 7] = *b"UORPK01";
pub const UORPK_VERSION: u32 = 1;
pub const SEMANTIC_ID_LEVELS: usize = 3;
pub const SEMANTIC_ID_RADIX: usize = 120; // 120^3 = 1,728,000 addresses

/// Deterministic content-derived 4-D Q12 integer vector from arbitrary bytes (zero-retrain M3.2).
pub fn content_vec_from_bytes(data: &[u8]) -> [i32; 4] {
    let h = kappa_bytes(b"uor-r4:semantic-vec:v1", data);
    let mut v = [0i32; 4];
    for c in 0..4 {
        let raw = u32::from_le_bytes([h[c * 4], h[c * 4 + 1], h[c * 4 + 2], h[c * 4 + 3]]);
        // Map uniformly into [-4096, 4096]
        v[c] = ((raw & 0x1FFF) as i32) - 4096;
    }
    if v == [0, 0, 0, 0] {
        v[0] = 4096;
    }
    v
}

/// 3-level residual `2I` (120 unit icosians in `S³`) semantic ID `<addr> c₁ c₂ c₃ </addr>`.
/// Pure integer Q15 dot + residual subtraction, smallest-index tie-break.
pub fn encode_residual_2i_semantic_id(v: &[i32; 4]) -> [u8; SEMANTIC_ID_LEVELS] {
    static TABLES: OnceLock<S3PrimaryTables> = OnceLock::new();
    let quats = &TABLES.get_or_init(S3PrimaryTables::build).quats_q15;
    let mut res = [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64];
    let mut codes = [0u8; SEMANTIC_ID_LEVELS];
    for lvl in 0..SEMANTIC_ID_LEVELS {
        let mut best_idx = 0usize;
        let mut best_dot = i64::MIN;
        for (idx, q) in quats.iter().enumerate() {
            let dot = res[0] * (q[0] as i64)
                + res[1] * (q[1] as i64)
                + res[2] * (q[2] as i64)
                + res[3] * (q[3] as i64);
            if dot > best_dot {
                best_dot = dot;
                best_idx = idx;
            }
        }
        codes[lvl] = best_idx as u8;
        let q = &quats[best_idx];
        // Project residual onto unit icosian q (|q|^2 ≈ 2^30): alpha = dot >> 30
        let proj = best_dot >> 30;
        for c in 0..4 {
            res[c] -= (proj * (q[c] as i64)) >> 15;
        }
    }
    codes
}

/// Exact integer 3-level prefix trie constraining `<addr> c₁ c₂ c₃ </addr>` generation to valid codes.
#[derive(Clone, Debug, Default)]
pub struct SemanticIdTrie {
    /// Level 0 bitmask (2×u64 covering 0..120).
    l0: [u64; 2],
    /// Level 1 map: c0 -> bitmask covering valid c1 ∈ 0..120.
    l1: HashMap<u8, [u64; 2]>,
    /// Level 2 map: (c0, c1) -> bitmask covering valid c2 ∈ 0..120.
    l2: HashMap<(u8, u8), [u64; 2]>,
}

impl SemanticIdTrie {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn set_bit(mask: &mut [u64; 2], code: u8) {
        debug_assert!((code as usize) < SEMANTIC_ID_RADIX);
        mask[(code as usize) >> 6] |= 1u64 << (code & 63);
    }

    #[inline]
    fn collect_bits(mask: [u64; 2]) -> Vec<u8> {
        let mut out = Vec::new();
        for w in 0..2 {
            let mut bits = mask[w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let code = w * 64 + tz;
                if code < SEMANTIC_ID_RADIX {
                    out.push(code as u8);
                }
                bits &= bits - 1;
            }
        }
        out
    }

    pub fn insert(&mut self, sid: [u8; SEMANTIC_ID_LEVELS]) {
        Self::set_bit(&mut self.l0, sid[0]);
        let m1 = self.l1.entry(sid[0]).or_insert([0u64; 2]);
        Self::set_bit(m1, sid[1]);
        let m2 = self.l2.entry((sid[0], sid[1])).or_insert([0u64; 2]);
        Self::set_bit(m2, sid[2]);
    }

    pub fn valid_next(&self, prefix: &[u8]) -> Vec<u8> {
        match prefix.len() {
            0 => Self::collect_bits(self.l0),
            1 => self
                .l1
                .get(&prefix[0])
                .copied()
                .map(Self::collect_bits)
                .unwrap_or_default(),
            2 => self
                .l2
                .get(&(prefix[0], prefix[1]))
                .copied()
                .map(Self::collect_bits)
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    pub fn contains(&self, sid: [u8; SEMANTIC_ID_LEVELS]) -> bool {
        if let Some(m) = self.l2.get(&(sid[0], sid[1])) {
            ((m[(sid[2] as usize) >> 6] >> (sid[2] & 63)) & 1) != 0
        } else {
            false
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimeRecord {
    pub id: u32,
    pub entity: String,
    pub relation: String,
    pub prime_addr: PrimeAddress,
    pub semantic_id: [u8; SEMANTIC_ID_LEVELS],
    pub payload: Vec<u8>,
    pub kappa: [u8; 32],
}

impl PrimeRecord {
    pub fn compute_kappa(
        entity: &str,
        relation: &str,
        prime_addr: &PrimeAddress,
        semantic_id: [u8; SEMANTIC_ID_LEVELS],
        payload: &[u8],
    ) -> [u8; 32] {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(entity.len() as u32).to_le_bytes());
        buf.extend_from_slice(entity.as_bytes());
        buf.extend_from_slice(&(relation.len() as u32).to_le_bytes());
        buf.extend_from_slice(relation.as_bytes());
        let pa = prime_addr.canonical_bytes();
        buf.extend_from_slice(&(pa.len() as u32).to_le_bytes());
        buf.extend_from_slice(&pa);
        buf.extend_from_slice(&semantic_id);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        kappa_bytes(b"uor-r4:prime-record:v1", &buf)
    }

    pub fn verify_kappa(&self) -> bool {
        Self::compute_kappa(
            &self.entity,
            &self.relation,
            &self.prime_addr,
            self.semantic_id,
            &self.payload,
        ) == self.kappa
    }
}

/// Exact Tier-C `κ` / sorted-prime-factor knowledge store (`UORPK01`).
#[derive(Clone, Debug, Default)]
pub struct PrimeKnowledgeStore {
    pub registry: PrimeAtomRegistry,
    pub records: Vec<PrimeRecord>,
    by_sid: HashMap<[u8; SEMANTIC_ID_LEVELS], usize>,
    by_kappa: HashMap<[u8; 32], usize>,
    pub trie: SemanticIdTrie,
}

impl PrimeKnowledgeStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn resolve_collision(&self, mut sid: [u8; SEMANTIC_ID_LEVELS]) -> [u8; SEMANTIC_ID_LEVELS] {
        while self.by_sid.contains_key(&sid) {
            let mut next = sid[2] as usize + 1;
            sid[2] = (next % SEMANTIC_ID_RADIX) as u8;
            if next >= SEMANTIC_ID_RADIX {
                next = sid[1] as usize + 1;
                sid[1] = (next % SEMANTIC_ID_RADIX) as u8;
                if next >= SEMANTIC_ID_RADIX {
                    sid[0] = ((sid[0] as usize + 1) % SEMANTIC_ID_RADIX) as u8;
                }
            }
        }
        sid
    }

    /// Inserts a fact `(entity, relation, extra_atoms) -> payload` with a deterministic residual-`2I`
    /// semantic ID derived from its content (supports zero-retrain `M3.2` post-training insertion).
    pub fn insert_fact(
        &mut self,
        entity: &str,
        relation: &str,
        extra_atoms: &[&str],
        payload: &[u8],
    ) -> &PrimeRecord {
        let pe = self.registry.register(entity);
        let pr = self.registry.register(relation);
        let mut factors = vec![(pe, 1u16), (pr, 1u16)];
        for atom in extra_atoms {
            let pa = self.registry.register(atom);
            factors.push((pa, 1u16));
        }
        let prime_addr = PrimeAddress::from_unsorted(&factors);

        let mut key_material = Vec::with_capacity(entity.len() + relation.len() + 2);
        key_material.extend_from_slice(entity.as_bytes());
        key_material.push(0);
        key_material.extend_from_slice(relation.as_bytes());
        key_material.push(0);
        key_material.extend_from_slice(payload);
        let base_sid = encode_residual_2i_semantic_id(&content_vec_from_bytes(&key_material));
        let semantic_id = self.resolve_collision(base_sid);
        let kappa = PrimeRecord::compute_kappa(entity, relation, &prime_addr, semantic_id, payload);
        let id = self.records.len() as u32;
        let rec = PrimeRecord {
            id,
            entity: entity.to_string(),
            relation: relation.to_string(),
            prime_addr,
            semantic_id,
            payload: payload.to_vec(),
            kappa,
        };
        let pos = self.records.len();
        self.by_sid.insert(semantic_id, pos);
        self.by_kappa.insert(kappa, pos);
        self.trie.insert(semantic_id);
        self.records.push(rec);
        &self.records[pos]
    }

    pub fn get_by_semantic_id(&self, sid: [u8; SEMANTIC_ID_LEVELS]) -> Option<&PrimeRecord> {
        let &idx = self.by_sid.get(&sid)?;
        let rec = &self.records[idx];
        if rec.verify_kappa() {
            Some(rec)
        } else {
            None
        }
    }

    pub fn get_by_kappa(&self, k: &[u8; 32]) -> Option<&PrimeRecord> {
        let &idx = self.by_kappa.get(k)?;
        let rec = &self.records[idx];
        if rec.verify_kappa() {
            Some(rec)
        } else {
            None
        }
    }

    /// Exact `M3.3` composition: returns shared prime atoms (`gcd`) between two records.
    pub fn query_gcd_shared(&self, id_a: u32, id_b: u32) -> Option<PrimeAddress> {
        let a = self.records.get(id_a as usize)?;
        let b = self.records.get(id_b as usize)?;
        Some(a.prime_addr.gcd(&b.prime_addr))
    }

    /// Exact `M3.3` containment query: returns all records whose `prime_addr` is divisible by every atom name.
    pub fn query_containing(&self, required_atoms: &[&str]) -> Vec<&PrimeRecord> {
        let mut req_factors = Vec::with_capacity(required_atoms.len());
        for a in required_atoms {
            match self.registry.get_idx(a) {
                Some(idx) => req_factors.push((idx, 1u16)),
                None => return Vec::new(),
            }
        }
        let target = PrimeAddress::from_unsorted(&req_factors);
        self.records
            .iter()
            .filter(|r| target.divides(&r.prime_addr))
            .collect()
    }

    pub fn manifest_kappa(&self) -> [u8; 32] {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.registry.kappa());
        buf.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        for r in &self.records {
            buf.extend_from_slice(&r.kappa);
        }
        kappa_bytes(b"uor-r4:prime-store:v1", &buf)
    }

    /// Serializes to `UORPK01` binary container with pinned root BLAKE3 `κ`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&UORPK_MAGIC);
        out.push(0); // reserved
        out.extend_from_slice(&UORPK_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        let reg_bytes = self.registry.canonical_bytes();
        out.extend_from_slice(&(reg_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&reg_bytes);
        for r in &self.records {
            out.extend_from_slice(&r.id.to_le_bytes());
            out.extend_from_slice(&(r.entity.len() as u32).to_le_bytes());
            out.extend_from_slice(r.entity.as_bytes());
            out.extend_from_slice(&(r.relation.len() as u32).to_le_bytes());
            out.extend_from_slice(r.relation.as_bytes());
            let pa = r.prime_addr.canonical_bytes();
            out.extend_from_slice(&(pa.len() as u32).to_le_bytes());
            out.extend_from_slice(&pa);
            out.extend_from_slice(&r.semantic_id);
            out.extend_from_slice(&(r.payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&r.payload);
            out.extend_from_slice(&r.kappa);
        }
        let root_k = self.manifest_kappa();
        out.extend_from_slice(&root_k);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 + 32 {
            return Err("UORPK01 truncated".to_string());
        }
        if &bytes[0..7] != &UORPK_MAGIC {
            return Err("UORPK01 bad magic".to_string());
        }
        let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if ver != UORPK_VERSION {
            return Err(format!("UORPK01 unsupported version {ver}"));
        }
        let num_rec = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() < 20 + 32 {
            return Err("UORPK01 registry len truncated".to_string());
        }
        let reg_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let body_end = bytes.len() - 32;
        if 20 + reg_len > body_end {
            return Err("UORPK01 registry truncated".to_string());
        }
        let (registry, consumed) = PrimeAtomRegistry::from_canonical_bytes(&bytes[20..20 + reg_len])?;
        if consumed != reg_len {
            return Err("UORPK01 registry trailing bytes".to_string());
        }
        let mut off = 20 + reg_len;
        let r_u32 = |data: &[u8], pos: &mut usize| -> Result<u32, String> {
            if *pos + 4 > body_end {
                return Err("UORPK01 record truncated".to_string());
            }
            let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
            *pos += 4;
            Ok(v)
        };
        let mut store = Self {
            registry,
            records: Vec::with_capacity(num_rec),
            by_sid: HashMap::with_capacity(num_rec),
            by_kappa: HashMap::with_capacity(num_rec),
            trie: SemanticIdTrie::new(),
        };
        for i in 0..num_rec {
            let id = r_u32(bytes, &mut off)?;
            let elen = r_u32(bytes, &mut off)? as usize;
            if off + elen > body_end {
                return Err("UORPK01 entity truncated".to_string());
            }
            let entity = std::str::from_utf8(&bytes[off..off + elen])
                .map_err(|_| "UORPK01 entity invalid utf8".to_string())?
                .to_string();
            off += elen;
            let rlen = r_u32(bytes, &mut off)? as usize;
            if off + rlen > body_end {
                return Err("UORPK01 relation truncated".to_string());
            }
            let relation = std::str::from_utf8(&bytes[off..off + rlen])
                .map_err(|_| "UORPK01 relation invalid utf8".to_string())?
                .to_string();
            off += rlen;
            let palen = r_u32(bytes, &mut off)? as usize;
            if off + palen > body_end {
                return Err("UORPK01 prime_addr truncated".to_string());
            }
            let (prime_addr, pac) = PrimeAddress::from_canonical_bytes(&bytes[off..off + palen])?;
            if pac != palen {
                return Err("UORPK01 prime_addr trailing bytes".to_string());
            }
            off += palen;
            if off + SEMANTIC_ID_LEVELS > body_end {
                return Err("UORPK01 semantic_id truncated".to_string());
            }
            let sid = [bytes[off], bytes[off + 1], bytes[off + 2]];
            off += SEMANTIC_ID_LEVELS;
            if sid.iter().any(|&c| c as usize >= SEMANTIC_ID_RADIX) {
                return Err("UORPK01 semantic_id code out of range".to_string());
            }
            let plen = r_u32(bytes, &mut off)? as usize;
            if off + plen + 32 > body_end {
                return Err("UORPK01 payload/kappa truncated".to_string());
            }
            let payload = bytes[off..off + plen].to_vec();
            off += plen;
            let mut kappa = [0u8; 32];
            kappa.copy_from_slice(&bytes[off..off + 32]);
            off += 32;
            let rec = PrimeRecord {
                id,
                entity,
                relation,
                prime_addr,
                semantic_id: sid,
                payload,
                kappa,
            };
            if !rec.verify_kappa() {
                return Err(format!("UORPK01 record {i} kappa mismatch"));
            }
            if store.by_sid.insert(sid, i).is_some() {
                return Err(format!("UORPK01 duplicate semantic_id at record {i}"));
            }
            store.by_kappa.insert(kappa, i);
            store.trie.insert(sid);
            store.records.push(rec);
        }
        if off != body_end {
            return Err("UORPK01 trailing body bytes".to_string());
        }
        let expected_root = &bytes[body_end..];
        let actual_root = store.manifest_kappa();
        if expected_root != actual_root {
            return Err("UORPK01 root manifest kappa mismatch".to_string());
        }
        Ok(store)
    }
}

/// Builds the canonical seed `PrimeKnowledgeStore` for R4 self-knowledge + API facts + relational `gcd` queries.
pub fn build_default_r4_prime_store() -> PrimeKnowledgeStore {
    let mut store = PrimeKnowledgeStore::new();
    // Self-knowledge facts
    store.insert_fact("uor_r4", "north_star_scale", &["pillar:5", "uor_addr"], b"500B-1T effective addressable params in <5GB (<1GB hot boot)");
    store.insert_fact("uor_r4", "serving_speed", &["pillar:1", "wasm_simd128"], b"10,000+ tok/s browser-native, zero softmax, zero float matmul");
    store.insert_fact("uor_r4", "harmonic_filter", &["pillar:3", "s3_2i"], b"2I 9-class character filter L_max=8 with McKay affine E8 irreps");
    store.insert_fact("uor_r4", "memory_mode", &["pillar:4", "v11f"], b"mem_mode=10 Q18 delta-rule memory with cubic rational surprise gate");
    store.insert_fact("uor_r4", "tile4_code", &["pillar:5", "b4_sym"], b"weight_code=4 4x4 B_4 384-symmetry codebook at 1.125 bpw raw");
    store.insert_fact("uor_r4", "engram_tier_a", &["pillar:5", "prime_router"], b"V10_FLAG_ENGRAM=1<<17 4-head prime-modulus 2/3-gram table");
    store.insert_fact("uor_r4", "zero_python_law", &["governance", "law:8"], b"All R4 tooling in Rust, CUDA C++, and TypeScript only");
    // Multi-language coding / API facts
    store.insert_fact("rust:slice", "binary_search", &["lang:rust", "algo:search", "O(log_n)"], b"slice.binary_search(&x) -> Result<usize, usize>");
    store.insert_fact("rust:vec", "dedup_sorted", &["lang:rust", "algo:dedup"], b"v.sort(); v.dedup(); // removes consecutive duplicates");
    store.insert_fact("rust:hashmap", "entry_or_insert", &["lang:rust", "struct:map"], b"map.entry(k).or_insert(0) += 1");
    store.insert_fact("py:bisect", "bisect_left", &["lang:python", "algo:search", "O(log_n)"], b"bisect.bisect_left(a, x) -> leftmost insertion index");
    store.insert_fact("py:collections", "counter", &["lang:python", "struct:map"], b"Counter(iterable).most_common(k)");
    store.insert_fact("js:array", "reduce", &["lang:js", "algo:fold"], b"arr.reduce((acc, x) => acc + x, 0)");
    store.insert_fact("js:map", "get_or_default", &["lang:js", "struct:map"], b"map.set(k, (map.get(k) ?? 0) + 1)");
    // Relational entity graph for M3.3 gcd/containment queries
    store.insert_fact("film:inception", "director", &["person:nolan", "genre:scifi"], b"Christopher Nolan (2010)");
    store.insert_fact("film:interstellar", "director", &["person:nolan", "genre:scifi"], b"Christopher Nolan (2014)");
    store.insert_fact("film:dune", "director", &["person:villeneuve", "genre:scifi"], b"Denis Villeneuve (2021)");
    store
}

// ============================================================================
// 4. TIER-A ENGRAM (V10_FLAG_ENGRAM = 1 << 17)
// ============================================================================

pub const ENGRAM_VERSION: u32 = 1;
pub const ENGRAM_HEADS: usize = 4;
pub const ENGRAM_HEAD_DIM: usize = 64;
pub const ENGRAM_DIM: usize = ENGRAM_HEADS * ENGRAM_HEAD_DIM; // 256

pub const ENGRAM_PRIMES_MUL: [[u64; 3]; ENGRAM_HEADS] = [
    [1_000_000_007, 1_000_000_009, 0],
    [1_000_000_021, 1_000_000_033, 0],
    [1_000_000_087, 1_000_000_093, 1_000_000_097],
    [1_000_000_103, 1_000_000_123, 1_000_000_181],
];

pub const ENGRAM_SALTS: [u64; ENGRAM_HEADS] = [
    0x517C_C1B7_2722_0A95,
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
];

/// Deterministic prime-modulus 2-gram (`head < 2`) or 3-gram (`head >= 2`) hash into `0..prime_m`.
#[inline]
pub fn engram_hash_row(
    head: usize,
    t2: u32,
    t1: u32,
    t0: u32,
    prime_m: u32,
    null_salt: u64,
) -> Option<u32> {
    if head >= ENGRAM_HEADS || prime_m == 0 {
        return None;
    }
    let mut x = if head < 2 {
        if t1 == u32::MAX {
            return None;
        }
        (t1 as u64 + 1).wrapping_mul(ENGRAM_PRIMES_MUL[head][0])
            ^ (t0 as u64 + 1).wrapping_mul(ENGRAM_PRIMES_MUL[head][1])
            ^ ENGRAM_SALTS[head]
            ^ null_salt
    } else {
        if t2 == u32::MAX || t1 == u32::MAX {
            return None;
        }
        (t2 as u64 + 1).wrapping_mul(ENGRAM_PRIMES_MUL[head][0])
            ^ (t1 as u64 + 1).wrapping_mul(ENGRAM_PRIMES_MUL[head][1])
            ^ (t0 as u64 + 1).wrapping_mul(ENGRAM_PRIMES_MUL[head][2])
            ^ ENGRAM_SALTS[head]
            ^ null_salt
    };
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    Some((x % (prime_m as u64)) as u32)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramSiteParams {
    pub after_block: u16,
    pub primes: [u32; ENGRAM_HEADS],
    pub gate_bias_q8: i16,
    /// `[ENGRAM_DIM x d_model]` 2-bit ternary matrix mapping normed carrier -> key query.
    pub w_k: TernaryBitPlaneMatrix,
    /// `[d_model x ENGRAM_DIM]` 2-bit ternary matrix mapping gathered `e[0..256]` -> carrier delta.
    pub w_v: TernaryBitPlaneMatrix,
    /// Concatenated `i8` embedding tables of total rows `sum(primes)` × `ENGRAM_HEAD_DIM`.
    pub tables_i8: Vec<i8>,
}

impl EngramSiteParams {
    pub fn total_rows(&self) -> usize {
        self.primes.iter().map(|&p| p as usize).sum()
    }

    pub fn head_row_offset(&self, head: usize) -> usize {
        self.primes[..head].iter().map(|&p| p as usize).sum()
    }

    pub fn validate(&self, d_model: usize, num_blocks: usize) -> Result<(), String> {
        if (self.after_block as usize) >= num_blocks {
            return Err(format!(
                "engram after_block={} >= num_blocks={num_blocks}",
                self.after_block
            ));
        }
        for (h, &p) in self.primes.iter().enumerate() {
            if !is_prime_u32(p) {
                return Err(format!("engram head {h} modulus {p} is not prime"));
            }
        }
        if self.w_k.rows != ENGRAM_DIM || self.w_k.cols != d_model {
            return Err(format!(
                "engram w_k shape mismatch: expected {ENGRAM_DIM}x{d_model}, got {}x{}",
                self.w_k.rows, self.w_k.cols
            ));
        }
        if self.w_v.rows != d_model || self.w_v.cols != ENGRAM_DIM {
            return Err(format!(
                "engram w_v shape mismatch: expected {d_model}x{ENGRAM_DIM}, got {}x{}",
                self.w_v.rows, self.w_v.cols
            ));
        }
        let need_elems = self.total_rows() * ENGRAM_HEAD_DIM;
        if self.tables_i8.len() != need_elems {
            return Err(format!(
                "engram tables_i8 len mismatch: expected {need_elems}, got {}",
                self.tables_i8.len()
            ));
        }
        Ok(())
    }

    pub fn byte_len(&self, d_model: usize) -> usize {
        let wpr_k = d_model.div_ceil(64);
        let wk_bytes = ENGRAM_DIM * (2 * wpr_k * 8 + 2);
        let wpr_v = ENGRAM_DIM.div_ceil(64); // 4
        let wv_bytes = d_model * (2 * wpr_v * 8 + 2);
        let tbl_bytes = self.total_rows() * ENGRAM_HEAD_DIM;
        2 + 2 + 4 * 4 + wk_bytes + wv_bytes + tbl_bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramParams {
    pub version: u32,
    pub d_model: u32,
    pub sites: Vec<EngramSiteParams>,
}

fn write_ternary_mat(dst: &mut Vec<u8>, m: &TernaryBitPlaneMatrix) {
    for &w in &m.pos_bits {
        dst.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &m.neg_bits {
        dst.extend_from_slice(&w.to_le_bytes());
    }
    for &s in &m.row_scale_q15 {
        dst.extend_from_slice(&s.to_le_bytes());
    }
}

fn read_ternary_mat(
    src: &[u8],
    off: &mut usize,
    rows: usize,
    cols: usize,
) -> Result<TernaryBitPlaneMatrix, String> {
    let wpr = cols.div_ceil(64);
    let n_words = rows * wpr;
    let need = 2 * n_words * 8 + rows * 2;
    if *off + need > src.len() {
        return Err("engram ternary matrix truncated".to_string());
    }
    let mut pos_bits = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        pos_bits.push(u64::from_le_bytes(src[*off..*off + 8].try_into().unwrap()));
        *off += 8;
    }
    let mut neg_bits = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        neg_bits.push(u64::from_le_bytes(src[*off..*off + 8].try_into().unwrap()));
        *off += 8;
    }
    let mut row_scale_q15 = Vec::with_capacity(rows);
    for _ in 0..rows {
        row_scale_q15.push(i16::from_le_bytes([src[*off], src[*off + 1]]));
        *off += 2;
    }
    Ok(TernaryBitPlaneMatrix {
        rows,
        cols,
        words_per_row: wpr,
        pos_bits,
        neg_bits,
        row_scale_q15,
    })
}

impl EngramParams {
    pub fn trailer_bytes(&self) -> usize {
        let d = self.d_model as usize;
        12 + self.sites.iter().map(|s| s.byte_len(d)).sum::<usize>()
    }

    pub fn validate(&self, d_model: usize, num_blocks: usize) -> Result<(), String> {
        if self.version != ENGRAM_VERSION {
            return Err(format!("engram version={} != {ENGRAM_VERSION}", self.version));
        }
        if self.d_model as usize != d_model {
            return Err(format!("engram d_model={} != {d_model}", self.d_model));
        }
        if self.sites.is_empty() {
            return Err("engram requires at least 1 site".to_string());
        }
        for s in &self.sites {
            s.validate(d_model, num_blocks)?;
        }
        Ok(())
    }

    pub fn write_trailer(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.version.to_le_bytes());
        dst.extend_from_slice(&self.d_model.to_le_bytes());
        dst.extend_from_slice(&(self.sites.len() as u32).to_le_bytes());
        for s in &self.sites {
            dst.extend_from_slice(&s.after_block.to_le_bytes());
            dst.extend_from_slice(&s.gate_bias_q8.to_le_bytes());
            for &p in &s.primes {
                dst.extend_from_slice(&p.to_le_bytes());
            }
            write_ternary_mat(dst, &s.w_k);
            write_ternary_mat(dst, &s.w_v);
            for &v in &s.tables_i8 {
                dst.push(v as u8);
            }
        }
    }

    pub fn parse_trailer(
        src: &[u8],
        d_model: usize,
        num_blocks: usize,
    ) -> Result<(Self, usize), String> {
        if src.len() < 12 {
            return Err("engram trailer header truncated".to_string());
        }
        let version = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let dm = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        let n_sites = u32::from_le_bytes([src[8], src[9], src[10], src[11]]) as usize;
        if version != ENGRAM_VERSION {
            return Err(format!("engram trailer bad version {version}"));
        }
        if dm as usize != d_model {
            return Err(format!("engram trailer d_model {dm} != {d_model}"));
        }
        if n_sites == 0 || n_sites > num_blocks {
            return Err(format!("engram trailer bad num_sites {n_sites}"));
        }
        let mut off = 12usize;
        let mut sites = Vec::with_capacity(n_sites);
        for _ in 0..n_sites {
            if off + 20 > src.len() {
                return Err("engram site header truncated".to_string());
            }
            let after_block = u16::from_le_bytes([src[off], src[off + 1]]);
            let gate_bias_q8 = i16::from_le_bytes([src[off + 2], src[off + 3]]);
            off += 4;
            let mut primes = [0u32; ENGRAM_HEADS];
            for h in 0..ENGRAM_HEADS {
                primes[h] = u32::from_le_bytes([
                    src[off],
                    src[off + 1],
                    src[off + 2],
                    src[off + 3],
                ]);
                off += 4;
            }
            if (after_block as usize) >= num_blocks {
                return Err(format!(
                    "engram site after_block {after_block} >= {num_blocks}"
                ));
            }
            let mut total_rows = 0usize;
            for (h, &p) in primes.iter().enumerate() {
                if !is_prime_u32(p) {
                    return Err(format!("engram site head {h} prime {p} invalid"));
                }
                total_rows = total_rows
                    .checked_add(p as usize)
                    .ok_or_else(|| "engram total_rows overflow".to_string())?;
            }
            let w_k = read_ternary_mat(src, &mut off, ENGRAM_DIM, d_model)?;
            let w_v = read_ternary_mat(src, &mut off, d_model, ENGRAM_DIM)?;
            let tbl_len = total_rows
                .checked_mul(ENGRAM_HEAD_DIM)
                .ok_or_else(|| "engram table len overflow".to_string())?;
            if off + tbl_len > src.len() {
                return Err("engram table bytes truncated".to_string());
            }
            let tables_i8 = src[off..off + tbl_len].iter().map(|&b| b as i8).collect();
            off += tbl_len;
            sites.push(EngramSiteParams {
                after_block,
                primes,
                gate_bias_q8,
                w_k,
                w_v,
                tables_i8,
            });
        }
        Ok((
            Self {
                version,
                d_model: dm,
                sites,
            },
            off,
        ))
    }
}

/// Exact `Z/256Z` 7-plane `AND + POPCNT + << k` dot product between a 2-bit ternary row (`cols = 256`)
/// and an `i8[256]` vector (clamping `-128` -> `-127` in sign-magnitude 7-plane decomposition).
/// Wait: to be strictly exact for `-128` too, we use `mag = (e as i16).unsigned_abs()` (8th plane `bit 7`!).
#[inline]
pub fn dot_ternary_i8_z256(
    w_v: &TernaryBitPlaneMatrix,
    row: usize,
    e: &[i8; ENGRAM_DIM],
) -> i32 {
    debug_assert_eq!(w_v.cols, ENGRAM_DIM);
    debug_assert_eq!(w_v.words_per_row, 4);
    let mut e_pos = [0u64; 8 * 4];
    let mut e_neg = [0u64; 8 * 4];
    for j in 0..ENGRAM_DIM {
        let v = e[j] as i16;
        let w = j >> 6;
        let bit = 1u64 << (j & 63);
        if v > 0 {
            let mag = v as u16;
            for p in 0..8 {
                if ((mag >> p) & 1) != 0 {
                    e_pos[p * 4 + w] |= bit;
                }
            }
        } else if v < 0 {
            let mag = (-v) as u16;
            for p in 0..8 {
                if ((mag >> p) & 1) != 0 {
                    e_neg[p * 4 + w] |= bit;
                }
            }
        }
    }
    let off = row * 4;
    let mut total = 0i32;
    for p in 0..8 {
        let mut rp = 0i32;
        let base = p * 4;
        for w in 0..4 {
            let wp = w_v.pos_bits[off + w];
            let wn = w_v.neg_bits[off + w];
            let ap = e_pos[base + w];
            let an = e_neg[base + w];
            rp += ((wp & ap).count_ones() + (wn & an).count_ones()) as i32
                - ((wp & an).count_ones() + (wn & ap).count_ones()) as i32;
        }
        total += rp << p;
    }
    total
}

/// Pure-integer exact Tier-A Engram forward step at one site (matches CUDA & Browser WASM bit-for-bit).
#[allow(clippy::too_many_arguments)]
pub fn engram_site_step_exact(
    site: &EngramSiteParams,
    carrier: &mut [i32],
    normed: &mut [i32],
    act_pos: &mut [u64],
    act_neg: &mut [u64],
    q_buf: &mut [i32; ENGRAM_DIM],
    e_buf: &mut [i8; ENGRAM_DIM],
    t2: u32,
    t1: u32,
    t0: u32,
) {
    let d = carrier.len();
    // 1. Gather e[0..256] (i8) from prime-modulus tables (0 if N-gram unavailable).
    let mut row_base = 0usize;
    for h in 0..ENGRAM_HEADS {
        let dst = h * ENGRAM_HEAD_DIM;
        if let Some(r) = engram_hash_row(h, t2, t1, t0, site.primes[h], 0) {
            let src = (row_base + r as usize) * ENGRAM_HEAD_DIM;
            e_buf[dst..dst + ENGRAM_HEAD_DIM]
                .copy_from_slice(&site.tables_i8[src..src + ENGRAM_HEAD_DIM]);
        } else {
            e_buf[dst..dst + ENGRAM_HEAD_DIM].fill(0);
        }
        row_base += site.primes[h] as usize;
    }

    // 2. RMSNorm(carrier) -> 3-plane INT4 bit-planes.
    rms_norm_q8(&carrier[..d], &mut normed[..d]);
    encode_int4_bitplane(&normed[..d], act_pos, act_neg);

    // 3. Key projection q[0..256] via 3-plane INT4 x ternary POPCNT.
    let mut dot = 0i64;
    for j in 0..ENGRAM_DIM {
        let raw = dot_bitplane_int4_row(&site.w_k, j, act_pos, act_neg) as i64;
        let q = ((raw * (site.w_k.row_scale_q15[j] as i64)) >> 8).clamp(-4096, 4096) as i32;
        q_buf[j] = q;
        dot += (q as i64) * (e_buf[j] as i64);
    }

    // 4. Rational integer gate (zero exp/sigmoid/float): gate_q10 in [0, 1024].
    let z_q8 = ((dot >> 13) + site.gate_bias_q8 as i64).clamp(-2048, 2048);
    let gate_q10 = (512 + (512 * z_q8) / (256 + z_q8.abs())).clamp(0, 1024);

    // 5. Value projection via exact Z/256Z bit-plane AND+POPCNT+shift & gated residual add.
    // Pre-encode e_buf once for fast CPU execution.
    let mut e_pos = [0u64; 8 * 4];
    let mut e_neg = [0u64; 8 * 4];
    for j in 0..ENGRAM_DIM {
        let v = e_buf[j] as i16;
        let w = j >> 6;
        let bit = 1u64 << (j & 63);
        if v > 0 {
            let mag = v as u16;
            for p in 0..8 {
                if ((mag >> p) & 1) != 0 {
                    e_pos[p * 4 + w] |= bit;
                }
            }
        } else if v < 0 {
            let mag = (-v) as u16;
            for p in 0..8 {
                if ((mag >> p) & 1) != 0 {
                    e_neg[p * 4 + w] |= bit;
                }
            }
        }
    }
    for c in 0..d {
        let off = c * 4;
        let mut raw_v = 0i32;
        for p in 0..8 {
            let mut rp = 0i32;
            let base = p * 4;
            for w in 0..4 {
                let wp = site.w_v.pos_bits[off + w];
                let wn = site.w_v.neg_bits[off + w];
                let ap = e_pos[base + w];
                let an = e_neg[base + w];
                rp += ((wp & ap).count_ones() + (wn & an).count_ones()) as i32
                    - ((wp & an).count_ones() + (wn & ap).count_ones()) as i32;
            }
            raw_v += rp << p;
        }
        let v_q8 = ((raw_v as i64) * (site.w_v.row_scale_q15[c] as i64)) >> 13;
        let inj = (v_q8 * gate_q10) >> 10;
        carrier[c] = ((carrier[c] as i64) + inj).clamp(-32767, 32767) as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_official_test_vectors() {
        // Official BLAKE3 test vectors (test_vectors.json, hash length 32 bytes).
        assert_eq!(
            hex_encode_32(&blake3_256(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_encode_32(&blake3_256(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        let seq1024: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex_encode_32(&blake3_256(&seq1024)),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        let seq2049: Vec<u8> = (0..2049).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex_encode_32(&blake3_256(&seq2049)),
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"
        );
    }

    #[test]
    fn prime_address_algebra_and_u128_equivalence() {
        fn u128_gcd(mut a: u128, mut b: u128) -> u128 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        }

        let a = PrimeAddress::from_unsorted(&[(2, 2), (0, 1), (5, 3), (0, 2)]);
        let b = PrimeAddress::from_unsorted(&[(0, 2), (2, 1), (7, 1)]);
        let av = a.to_u128_checked().unwrap();
        let bv = b.to_u128_checked().unwrap();
        assert_eq!(a.gcd(&b).to_u128_checked().unwrap(), u128_gcd(av, bv));
        assert_eq!(
            a.lcm(&b).to_u128_checked().unwrap(),
            av / u128_gcd(av, bv) * bv
        );
        assert_eq!(a.mul(&b).to_u128_checked().unwrap(), av * bv);
        assert!(a.gcd(&b).divides(&a));
        assert!(a.gcd(&b).divides(&b));
        assert!(!a.divides(&b));
        assert!(b.divides(&a.lcm(&b)));
        let enc = a.canonical_bytes();
        let (dec, used) = PrimeAddress::from_canonical_bytes(&enc).unwrap();
        assert_eq!(used, enc.len());
        assert_eq!(dec, a);
    }

    #[test]
    fn tier_c_store_m32_insert_m33_gcd_trie_and_tamper_reject() {
        let mut store = build_default_r4_prime_store();
        // M3.3: exact gcd & containment
        let inc = store.records.iter().find(|r| r.entity == "film:inception").unwrap().id;
        let int = store.records.iter().find(|r| r.entity == "film:interstellar").unwrap().id;
        let dun = store.records.iter().find(|r| r.entity == "film:dune").unwrap().id;
        let shared_ni = store.query_gcd_shared(inc, int).unwrap();
        let shared_nd = store.query_gcd_shared(inc, dun).unwrap();
        let nolan_idx = store.registry.get_idx("person:nolan").unwrap();
        assert!(PrimeAddress::from_atom_idx(nolan_idx).divides(&shared_ni));
        assert!(!PrimeAddress::from_atom_idx(nolan_idx).divides(&shared_nd));
        assert_eq!(store.query_containing(&["person:nolan"]).len(), 2);
        assert_eq!(store.query_containing(&["genre:scifi"]).len(), 3);

        // Trie constrained decoding reaches every stored record
        for r in &store.records {
            assert!(store.trie.valid_next(&[]).contains(&r.semantic_id[0]));
            assert!(store.trie.valid_next(&r.semantic_id[..1]).contains(&r.semantic_id[1]));
            assert!(store.trie.valid_next(&r.semantic_id[..2]).contains(&r.semantic_id[2]));
            assert!(store.trie.contains(r.semantic_id));
            assert_eq!(store.get_by_semantic_id(r.semantic_id), Some(r));
        }

        // M3.2: post-training insertion without touching any weight
        let new_rec = store
            .insert_fact("film:tenet", "director", &["person:nolan", "genre:scifi"], b"Christopher Nolan (2020)")
            .clone();
        assert_eq!(store.query_containing(&["person:nolan"]).len(), 3);
        assert_eq!(store.get_by_kappa(&new_rec.kappa), Some(&new_rec));

        // Round-trip + tamper rejection
        let bytes = store.to_bytes();
        let reloaded = PrimeKnowledgeStore::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.manifest_kappa(), store.manifest_kappa());
        assert_eq!(reloaded.records.len(), store.records.len());

        let mut tampered = bytes.clone();
        tampered[bytes.len() - 50] ^= 0x01;
        assert!(PrimeKnowledgeStore::from_bytes(&tampered).is_err());
        let mut tampered_root = bytes;
        let last = tampered_root.len() - 1;
        tampered_root[last] ^= 0x80;
        assert!(PrimeKnowledgeStore::from_bytes(&tampered_root).is_err());
    }

    #[test]
    fn tier_a_z256_dot_exact_and_trailer_roundtrip() {
        let d = 64usize;
        let primes = next_four_primes(11);
        let mut w_k = TernaryBitPlaneMatrix::zeros(ENGRAM_DIM, d);
        let mut w_v = TernaryBitPlaneMatrix::zeros(d, ENGRAM_DIM);
        for r in 0..ENGRAM_DIM {
            w_k.row_scale_q15[r] = 128 + ((r as i16) % 64);
            for c in 0..d {
                let v = ((r * 31 + c * 17) % 3) as i32 - 1;
                if v > 0 {
                    w_k.pos_bits[r * w_k.words_per_row + (c >> 6)] |= 1u64 << (c & 63);
                } else if v < 0 {
                    w_k.neg_bits[r * w_k.words_per_row + (c >> 6)] |= 1u64 << (c & 63);
                }
            }
        }
        for r in 0..d {
            w_v.row_scale_q15[r] = 256 + ((r as i16) % 128);
            for c in 0..ENGRAM_DIM {
                let v = ((r * 13 + c * 29 + 1) % 3) as i32 - 1;
                if v > 0 {
                    w_v.pos_bits[r * 4 + (c >> 6)] |= 1u64 << (c & 63);
                } else if v < 0 {
                    w_v.neg_bits[r * 4 + (c >> 6)] |= 1u64 << (c & 63);
                }
            }
        }
        let mut e = [0i8; ENGRAM_DIM];
        for i in 0..ENGRAM_DIM {
            e[i] = if i == 0 {
                -128
            } else {
                (((i * 37) % 255) as i32 - 127) as i8
            };
        }
        for r in 0..d {
            let z256 = dot_ternary_i8_z256(&w_v, r, &e);
            let mut ref_dot = 0i32;
            for c in 0..ENGRAM_DIM {
                let w = c >> 6;
                let bit = 1u64 << (c & 63);
                let wp = (w_v.pos_bits[r * 4 + w] & bit) != 0;
                let wn = (w_v.neg_bits[r * 4 + w] & bit) != 0;
                let wt = (wp as i32) - (wn as i32);
                ref_dot += wt * (e[c] as i32);
            }
            assert_eq!(z256, ref_dot, "row {r} Z/256Z mismatch");
        }
        let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
        let tables_i8: Vec<i8> = (0..total_rows * ENGRAM_HEAD_DIM)
            .map(|i| (((i * 19 + 7) % 127) as i32 - 63) as i8)
            .collect();
        let params = EngramParams {
            version: ENGRAM_VERSION,
            d_model: d as u32,
            sites: vec![EngramSiteParams {
                after_block: 1,
                primes,
                gate_bias_q8: -128,
                w_k,
                w_v,
                tables_i8,
            }],
        };
        params.validate(d, 4).unwrap();
        let mut buf = Vec::new();
        params.write_trailer(&mut buf);
        assert_eq!(buf.len(), params.trailer_bytes());
        let (parsed, used) = EngramParams::parse_trailer(&buf, d, 4).unwrap();
        assert_eq!(used, buf.len());
        assert_eq!(parsed, params);
    }
}
