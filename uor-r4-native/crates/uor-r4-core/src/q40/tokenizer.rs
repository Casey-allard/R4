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
    pub special_tokens: Vec<(String, i32)>,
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
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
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
        let mut special_tokens: Vec<(String, i32)> = Vec::new();
        for i in 0..n_tokens {
            let tt = i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 4;
            let len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let s = String::from_utf8_lossy(&bytes[p..p + len]).into_owned();
            p += len;
            if (tt == 3 || tt == 4) && !s.is_empty() {
                special_tokens.push((s.clone(), i as i32));
            }
            token_to_id.entry(s.clone()).or_insert(i as u32);
            token_types.push(tt);
            tokens.push(s);
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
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
            special_tokens,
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

    #[inline]
    fn is_punct_char(c: char) -> bool {
        !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
    }

    fn match_contraction(tail: &str) -> Option<usize> {
        let b = tail.as_bytes();
        if b.len() < 2 || b[0] != b'\'' {
            return None;
        }
        let c1 = b[1].to_ascii_lowercase();
        if matches!(c1, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
        if b.len() >= 3 {
            let c2 = b[2].to_ascii_lowercase();
            if (c1 == b'r' && c2 == b'e')
                || (c1 == b'v' && c2 == b'e')
                || (c1 == b'l' && c2 == b'l')
            {
                return Some(3);
            }
        }
        None
    }

    /// Exact Qwen2.5/Qwen4 GPT-4 regex pre-tokenizer state machine (pure Rust, zero regex crate):
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
    /// |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    fn pretokenize_pieces(text: &str) -> Vec<&str> {
        let mut pieces = Vec::new();
        let mut i = 0usize;
        let len = text.len();
        while i < len {
            let tail = &text[i..];
            // Branch 1: Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if let Some(clen) = Self::match_contraction(tail) {
                pieces.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
            let mut it = tail.char_indices();
            let (_, ch0) = it.next().unwrap();
            let ch0_len = ch0.len_utf8();

            // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if ch0.is_alphabetic() {
                let mut end = ch0_len;
                for (off, c) in it {
                    if c.is_alphabetic() {
                        end = off + c.len_utf8();
                    } else {
                        break;
                    }
                }
                pieces.push(&text[i..i + end]);
                i += end;
                continue;
            }
            if ch0 != '\r' && ch0 != '\n' && !ch0.is_numeric() {
                if let Some((off1, ch1)) = it.next() {
                    if ch1.is_alphabetic() {
                        let mut end = off1 + ch1.len_utf8();
                        for (off, c) in it {
                            if c.is_alphabetic() {
                                end = off + c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        pieces.push(&text[i..i + end]);
                        i += end;
                        continue;
                    }
                }
            }

            // Branch 3: \p{N} (single digit/numeric char)
            if ch0.is_numeric() {
                pieces.push(&text[i..i + ch0_len]);
                i += ch0_len;
                continue;
            }

            // Branch 4: ' '?[^\s\p{L}\p{N}]+[\r\n]*
            {
                let mut it4 = tail.char_indices();
                let (_, c0) = it4.next().unwrap();
                let mut p_start = None;
                if Self::is_punct_char(c0) {
                    p_start = Some((0usize, c0.len_utf8()));
                } else if c0 == ' ' {
                    if let Some((off1, c1)) = it4.next() {
                        if Self::is_punct_char(c1) {
                            p_start = Some((off1, off1 + c1.len_utf8()));
                        }
                    }
                }
                if let Some((_, mut end)) = p_start {
                    while let Some((off, c)) = it4.next() {
                        if Self::is_punct_char(c) {
                            end = off + c.len_utf8();
                        } else if c == '\r' || c == '\n' {
                            end = off + c.len_utf8();
                            for (off2, c2) in it4 {
                                if c2 == '\r' || c2 == '\n' {
                                    end = off2 + c2.len_utf8();
                                } else {
                                    break;
                                }
                            }
                            break;
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }

            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if ch0.is_whitespace() {
                let mut ws_end = ch0_len;
                let mut last_nl_end: Option<usize> =
                    if ch0 == '\r' || ch0 == '\n' { Some(ch0_len) } else { None };
                let mut last_ws_start = 0usize;
                for (off, c) in tail[ch0_len..].char_indices() {
                    if c.is_whitespace() {
                        let aoff = ch0_len + off;
                        let aend = aoff + c.len_utf8();
                        last_ws_start = aoff;
                        ws_end = aend;
                        if c == '\r' || c == '\n' {
                            last_nl_end = Some(aend);
                        }
                    } else {
                        break;
                    }
                }
                if let Some(nl_end) = last_nl_end {
                    pieces.push(&text[i..i + nl_end]);
                    i += nl_end;
                } else if i + ws_end == len || last_ws_start == 0 {
                    pieces.push(&text[i..i + ws_end]);
                    i += ws_end;
                } else {
                    pieces.push(&text[i..i + last_ws_start]);
                    i += last_ws_start;
                }
                continue;
            }

            pieces.push(&text[i..i + ch0_len]);
            i += ch0_len;
        }
        pieces
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        for piece in Self::pretokenize_pieces(text) {
            let bytes = piece.as_bytes();
            let mut mapped = String::with_capacity(bytes.len());
            for &bb in bytes {
                mapped.push(self.byte_to_unicode[bb as usize]);
            }
            self.bpe_piece(&mapped, out);
        }
    }

    /// Qwen-style pre-tokenization + BPE merge encoder with longest-match special/control token splitting.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        if self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            if bytes[pos] == b'<' || self.special_tokens.iter().any(|(s, _)| s.as_bytes()[0] == bytes[pos]) {
                let tail = &text[pos..];
                if let Some((tok_s, id)) = self.special_tokens.iter().find(|(s, _)| tail.starts_with(s.as_str())) {
                    if pos > plain_start {
                        self.encode_plain(&text[plain_start..pos], &mut out);
                    }
                    out.push(*id);
                    pos += tok_s.len();
                    plain_start = pos;
                    continue;
                }
            }
            let ch_len = text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
        if plain_start < bytes.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    pub fn decode_token(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.tokens.len() {
            return Vec::new();
        }
        let uid = id as usize;
        let tt = self.token_types[uid];
        if tt == 3 || tt == 4 {
            return self.tokens[uid].as_bytes().to_vec();
        }
        let s = &self.tokens[uid];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_tok() -> Q40Tokenizer {
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();
        let entries: Vec<(&str, i32)> = vec![
            ("user", 1),
            ("hi", 1),
            ("\n", 1),
            ("assistant", 1),
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<|endoftext|>", 3),
        ];
        let mut tokens = Vec::new();
        let mut token_types = Vec::new();
        let mut token_to_id = HashMap::new();
        let mut special_tokens = Vec::new();
        for (i, (s, tt)) in entries.into_iter().enumerate() {
            let mut key = s.to_string();
            if tt == 1 {
                key = s.bytes().map(|b| byte_to_unicode[b as usize]).collect();
            } else {
                special_tokens.push((s.to_string(), i as i32));
            }
            token_to_id.insert(key.clone(), i as u32);
            tokens.push(if tt == 1 { key } else { s.to_string() });
            token_types.push(tt);
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Q40Tokenizer {
            tokens,
            token_types,
            token_to_id,
            merges: HashMap::new(),
            special_tokens,
            bos_id: 6,
            eos_id: 5,
            pad_id: 6,
            byte_to_unicode,
            unicode_to_byte,
        }
    }

    #[test]
    fn encodes_and_decodes_qwen4_chat_special_tokens() {
        let tok = make_test_tok();
        let prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
        let ids = tok.encode(prompt);
        assert_eq!(ids, vec![4, 0, 2, 1, 5, 2, 4, 3, 2]);
        assert_eq!(tok.decode(&ids), prompt);
    }

    #[test]
    fn encodes_plain_text_unchanged() {
        let tok = make_test_tok();
        assert_eq!(tok.encode("user\nhi"), vec![0, 2, 1]);
        assert_eq!(tok.decode(&[0, 2, 1]), "user\nhi");
    }

    #[test]
    fn pretokenizes_qwen4_code_and_contractions() {
        assert_eq!(
            Q40Tokenizer::pretokenize_pieces("exports.sub = (a, b) =>\n"),
            vec!["exports", ".sub", " =", " (", "a", ",", " b", ")", " =>\n"]
        );
        assert_eq!(
            Q40Tokenizer::pretokenize_pieces("def second_max(xs):\n"),
            vec!["def", " second", "_max", "(xs", "):\n"]
        );
        assert_eq!(
            Q40Tokenizer::pretokenize_pieces("don't I'll"),
            vec!["don", "'t", " I", "'ll"]
        );
        assert_eq!(
            Q40Tokenizer::pretokenize_pieces("    return x"),
            vec!["   ", " return", " x"]
        );
    }
}
