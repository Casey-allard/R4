//! First-consumer native response capture over chronological histories.
//! Each history starts with a fresh state. Block 0 advances once per token,
//! and only the Q/K/V projections of block 1 are read at the two sites.
//! The caller supplies a valid loaded model and authentic token and role order.

use super::{consumer::consume, paired::action::Native, CHANNELS};
use crate::{
    model::forward_block_step_exact,
    v10::{UorlV10Model, V10RoutedExperts},
    SpeakerPhase,
};

/// Chronological tokens, per-token roles (`0` User, `1` Assistant), and
/// strictly ordered inclusive capture sites ending at `ids.len() - 1`.
#[derive(Clone, Copy)]
pub struct History<'a> {
    pub ids: &'a [u16],
    pub roles: &'a [u8],
    pub sites: [usize; 2],
}

fn role_to_phase(role: u8) -> Result<SpeakerPhase, &'static str> {
    match role {
        0 => Ok(SpeakerPhase::User),
        1 => Ok(SpeakerPhase::Assistant),
        _ => Err("role must be 0 (User) or 1 (Assistant)"),
    }
}

fn validate_model(model: &UorlV10Model) -> Result<usize, &'static str> {
    let b = &model.base;
    if b.header.d_model as usize != CHANNELS {
        return Err("header d_model must equal CHANNELS");
    }
    let vocab = b.header.vocab_size as usize;
    let expected_embed = vocab.checked_mul(CHANNELS).ok_or("embed size overflow")?;
    if vocab == 0 || b.embed_q8.len() != expected_embed {
        return Err("embed_q8 length must equal vocab_size * CHANNELS");
    }
    if b.blocks.len() < 2 || b.mem_mode != 10 {
        return Err("model requires >=2 blocks and mem_mode == 10");
    }
    if b.s3_primary.is_none() || b.moe_2i2i.is_none() || b.engram.is_some() {
        return Err("unsupported model routing or memory configuration");
    }
    match b.stage3b.as_ref() {
        Some(s) if s.n_low >= 2 => Ok(vocab),
        _ => Err("stage3b must be present with n_low >= 2"),
    }
}

fn validate_history(input: &History<'_>, vocab: usize) -> Result<(), &'static str> {
    if input.ids.len() != input.roles.len() || input.ids.len() < 2 {
        return Err("ids and roles must match in length and have >= 2 tokens");
    }
    let [s0, s1] = input.sites;
    if s0 >= s1 || s1 != input.ids.len() - 1 {
        return Err("sites must be strictly ordered with final site at len - 1");
    }
    for &role in input.roles {
        role_to_phase(role)?;
    }
    if input.roles[s0] != 0 || input.roles[s1] != 1 {
        return Err("sites must match roles [0 (User), 1 (Assistant)]");
    }
    if input.ids.iter().any(|&tok| usize::from(tok) >= vocab) {
        return Err("token id out of vocab range");
    }
    Ok(())
}

fn validate_distinct_first_prefixes(inputs: &[History<'_>; 4]) -> Result<(), &'static str> {
    for i in 0..4 {
        let a = &inputs[i];
        let ae = a.sites[0];
        for b in &inputs[i + 1..] {
            let be = b.sites[0];
            if a.ids[..=ae] == b.ids[..=be] && a.roles[..=ae] == b.roles[..=be] {
                return Err("duplicate first-site causal prefix");
            }
        }
    }
    Ok(())
}

fn transpose_quartet<T>(rows: [[T; 2]; 4]) -> [[T; 4]; 2] {
    let [[u0, a0], [u1, a1], [u2, a2], [u3, a3]] = rows;
    [[u0, u1, u2, u3], [a0, a1, a2, a3]]
}

fn capture_validated(
    model: &UorlV10Model,
    input: &History<'_>,
) -> Result<[Native; 2], &'static str> {
    let b = &model.base;
    let mut state = model.new_state();
    if state.carrier.len() != CHANNELS {
        return Err("state carrier width must equal CHANNELS");
    }
    let experts = V10RoutedExperts(model);
    let mut first = None;
    let mut second = None;
    for (pos, (&tok, &role)) in input.ids.iter().zip(input.roles.iter()).enumerate() {
        let phase = role_to_phase(role)?;
        let start = usize::from(tok) * CHANNELS;
        for (dst, &src) in state
            .carrier
            .iter_mut()
            .zip(&b.embed_q8[start..start + CHANNELS])
        {
            *dst = i32::from(src);
        }
        forward_block_step_exact(b, &experts, 0, &mut state, phase);
        if pos == input.sites[0] {
            let p = consume(&b.blocks[1], &state.carrier)?;
            first = Some([p.q, p.k, p.v]);
        } else if pos == input.sites[1] {
            let p = consume(&b.blocks[1], &state.carrier)?;
            second = Some([p.q, p.k, p.v]);
        }
    }
    match (first, second) {
        (Some(u), Some(a)) => Ok([u, a]),
        _ => Err("missing capture site"),
    }
}

/// Captures first-consumer `[q, k, v]` native responses at `input.sites` from a
/// fresh state through the final site inclusive. Loaded image invariants are caller responsibility.
pub fn capture(model: &UorlV10Model, input: &History<'_>) -> Result<[Native; 2], &'static str> {
    let vocab = validate_model(model)?;
    validate_history(input, vocab)?;
    capture_validated(model, input)
}

/// Captures native responses by site, preserving the supplied quartet order.
/// The caller supplies the history/instruction order (--, -+, +-, ++) and
/// establishes correspondence with the donor. Prefixes at the first site
/// must be distinct. Histories may have different lengths.
pub fn capture_four(
    model: &UorlV10Model,
    inputs: &[History<'_>; 4],
) -> Result<[[Native; 4]; 2], &'static str> {
    let vocab = validate_model(model)?;
    for input in inputs {
        validate_history(input, vocab)?;
    }
    validate_distinct_first_prefixes(inputs)?;
    let r0 = capture_validated(model, &inputs[0])?;
    let r1 = capture_validated(model, &inputs[1])?;
    let r2 = capture_validated(model, &inputs[2])?;
    let r3 = capture_validated(model, &inputs[3])?;
    Ok(transpose_quartet([r0, r1, r2, r3]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_validation_and_ordering() {
        let ok = History {
            ids: &[1, 2, 3],
            roles: &[0, 0, 1],
            sites: [1, 2],
        };
        assert!(validate_history(&ok, 4).is_ok());
        assert!(validate_history(&ok, 3).is_err());
        assert!(validate_history(
            &History {
                ids: &[0, 1],
                roles: &[0, 2],
                sites: [0, 1]
            },
            4
        )
        .is_err());
        assert!(validate_history(
            &History {
                ids: &[0, 1],
                roles: &[1, 1],
                sites: [0, 1]
            },
            4
        )
        .is_err());
        assert!(validate_history(
            &History {
                ids: &[0, 1, 2],
                roles: &[0, 1, 1],
                sites: [0, 1]
            },
            4
        )
        .is_err());
        assert!(validate_history(
            &History {
                ids: &[0, 1],
                roles: &[0, 1],
                sites: [1, 0]
            },
            4
        )
        .is_err());
        let h0 = History {
            ids: &[1, 2],
            roles: &[0, 1],
            sites: [0, 1],
        };
        let h1 = History {
            ids: &[1, 3, 4],
            roles: &[0, 0, 1],
            sites: [1, 2],
        };
        let h2 = History {
            ids: &[2, 3],
            roles: &[0, 1],
            sites: [0, 1],
        };
        let h3 = History {
            ids: &[1, 2, 5, 6],
            roles: &[1, 0, 0, 1],
            sites: [1, 3],
        };
        assert!(validate_distinct_first_prefixes(&[h0, h1, h2, h3]).is_ok());
        let dup = History {
            ids: &[1, 9, 8],
            roles: &[0, 1, 1],
            sites: [0, 2],
        };
        assert!(validate_distinct_first_prefixes(&[h0, dup, h2, h3]).is_err());
        assert_eq!(
            transpose_quartet([[1, 5], [2, 6], [3, 7], [4, 8]]),
            [[1, 2, 3, 4], [5, 6, 7, 8]]
        );
    }
}
