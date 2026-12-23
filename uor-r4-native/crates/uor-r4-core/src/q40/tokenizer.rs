//! Pure-Rust Byte-Level BPE Tokenizer (`UORT` v1) exported from `Qwen4-35B-A3B` GGUF.
//! Zero Python, zero `llama.cpp` dependency at serve time.

use std::collections::HashMap;
use std::io;
use std::path::Path;

pub struct Q40Tokenizer {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(33u8..=126);
    bs.extend(161u8..=172);
    bs.extend(174u8..=255);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

impl Q40Tokenizer {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 28 || &bytes[0..4] != b"UORT" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UORT magic"));
        }
        let n_tokens = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let n_merges = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let bos_id = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let eos_id = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let pad_id = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let mut p = 28usize;
        let mut tokens = Vec::with_capacity(n_tokens);
        let mut token_types = Vec::with_capacity(n_tokens);
        let mut token_to_id = HashMap::with_capacity(n_tokens);
        for i in 0..n_tokens {
            let tt = i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 4;
            let len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let s = String::from_utf8_lossy(&bytes[p..p + len]).into_owned();
            p += len;
            token_to_id.entry(s.clone()).or_insert(i as u32);
            token_types.push(tt);
            tokens.push(s);
        }
        let mut merges = HashMap::with_capacity(n_merges);
        for rank in 0..n_merges {
            let len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let s = String::from_utf8_lossy(&bytes[p..p + len]).into_owned();
            p += len;
            if let Some((a, b)) = s.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();
        Ok(Self {
            tokens,
            token_types,
            token_to_id,
            merges,
            bos_id,
            eos_id,
            pad_id,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if let Some(&id) = self.token_to_id.get(piece) {
            out.push(id as i32);
            return;
        }
        let mut word: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pos = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_pos = i;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_pos], word[best_pos + 1]);
            word[best_pos] = merged;
            word.remove(best_pos + 1);
        }
        for w in word {
            if let Some(&id) = self.token_to_id.get(&w) {
                out.push(id as i32);
            } else {
                for b in w.as_bytes() {
                    let s = self.byte_to_unicode[*b as usize].to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id as i32);
                    }
                }
            }
        }
    }

    /// Simple Qwen-style pre-tokenization + BPE merge encoder.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            // Group newlines together, spaces+word together, digits individually, punctuation individually
            let b = bytes[i];
            let mut j = i + 1;
            if b == b'\n' || b == b'\r' {
                while j < bytes.len() && (bytes[j] == b'\n' || bytes[j] == b'\r') {
                    j += 1;
                }
            } else if b == b' ' {
                if j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                        j += 1;
                    }
                } else {
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                }
            } else if b.is_ascii_alphabetic() {
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
            } else if b.is_ascii_digit() {
                // Qwen4 splits digits into singles
            } else if b >= 0x80 {
                // UTF-8 multibyte char
                while j < bytes.len() && (bytes[j] & 0xC0) == 0x80 {
                    j += 1;
                }
            }
            let mut mapped = String::with_capacity(j - i);
            for &bb in &bytes[i..j] {
                mapped.push(self.byte_to_unicode[bb as usize]);
            }
            self.bpe_piece(&mapped, &mut out);
            i = j;
        }
        out
    }

    pub fn decode_token(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.tokens.len() {
            return Vec::new();
        }
        let s = &self.tokens[id as usize];
        let mut bytes = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut all = Vec::new();
        for &id in ids {
            all.extend_from_slice(&self.decode_token(id));
        }
        String::from_utf8_lossy(&all).into_owned()
    }
}
