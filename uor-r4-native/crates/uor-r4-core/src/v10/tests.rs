use super::*;
use crate::model::{UorlV2Header, UorlV2Model};
use crate::weight_codes::E8RootTable;
use crate::{TierConfig, TIER_256K, TIER_6M};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn set_q1(m: &mut E8ExpertMatrix, group: usize, k: usize, q1: u8) {
    let byte = &mut m.q[4 * group + (k >> 1)];
    if k & 1 == 0 {
        *byte = (*byte & 0xF0) | q1;
    } else {
        *byte = (*byte & 0x0F) | (q1 << 4);
    }
}

/// Canonical random planes: about 1/8 all-zero groups, 1/4 zero blocks, G = 32767 sometimes.
fn gen_matrix(rows: usize, cols: usize, rng: &mut Rng) -> E8ExpertMatrix {
    let mut m = E8ExpertMatrix::zeros(rows, cols);
    for n in 0..m.num_groups() {
        if rng.below(8) == 0 {
            continue;
        }
        let mut any = false;
        for k in 0..8 {
            if rng.below(4) == 0 && !(k == 7 && !any) {
                continue;
            }
            m.idx[16 * n + k] = rng.below(240) as u8;
            m.idx[16 * n + 8 + k] = rng.below(241) as u8;
            set_q1(&mut m, n, k, 1 + rng.below(15) as u8);
            any = true;
        }
        m.g[n] = if rng.below(16) == 0 {
            32_767
        } else {
            1 + rng.below(32_767) as u16
        };
    }
    m
}

fn tiny_cfg() -> TierConfig {
    let mut c = TIER_256K;
    c.num_blocks = 1;
    c.d_model = 64;
    c.expert_inter = 64;
    c.num_experts = 3;
    c.vocab_size = 64;
    c
}

fn small_cfg() -> TierConfig {
    let mut c = TIER_256K;
    c.vocab_size = 256;
    c
}

const TOKENIZER: &[u8] = br#"{"model":{"type":"BPE","vocab":{"a":0}}}"#;

fn fixture(cfg: TierConfig, seed: u64, trained: bool, tokenizer: Option<&[u8]>) -> UorlV10Model {
    let mut base = UorlV2Model::new_deterministic(cfg, seed);
    for b in &mut base.blocks {
        b.experts_up.clear();
        b.experts_down.clear();
    }
    let manifest = if trained {
        V10Manifest {
            trained: true,
            steps: 50,
            val_nll_x10000: 52_345,
            val_bpb_x10000: 37_715, // 3.7715 -> val_bpb_x1000 3772 (half rounds up)
            trainer_commit: "0123456789abcdef0123456789abcdef01234567".into(),
            run: "unit".into(),
            data: "synthetic".into(),
            tokenizer_sha256: sha256_hex(tokenizer.unwrap_or(TOKENIZER)),
            created_utc: "2026-12-13T00:00:00Z".into(),
        }
    } else {
        V10Manifest {
            trained: false,
            steps: 0,
            val_nll_x10000: 0,
            val_bpb_x10000: 0,
            trainer_commit: "0123456789abcdef0123456789abcdef01234567".into(),
            run: "init".into(),
            data: "none".into(),
            tokenizer_sha256: tokenizer.map(sha256_hex).unwrap_or_default(),
            created_utc: "2026-12-13T00:00:00Z".into(),
        }
    };
    base.header.train_steps = manifest.steps;
    base.header.val_bpb_x1000 = manifest.val_bpb_x1000();
    let h = &base.header;
    let (nb, ne) = (h.num_blocks as usize, h.num_experts as usize);
    let (d, inter) = (h.d_model as usize, h.expert_inter as usize);
    let mut rng = Rng(seed ^ 0x1234);
    let mut e8_up = Vec::new();
    let mut e8_down = Vec::new();
    for _ in 0..nb {
        e8_up.push((0..ne).map(|_| gen_matrix(inter, d, &mut rng)).collect());
        e8_down.push((0..ne).map(|_| gen_matrix(d, inter, &mut rng)).collect());
    }
    UorlV10Model {
        base,
        manifest,
        tokenizer: tokenizer.map(|t| t.to_vec()),
        e8_up,
        e8_down,
        ham2_up: None,
        ham2_down: None,
        tile4_codebooks: None,
        tile4_up: None,
        tile4_down: None,
        mem_mode_recorded: false,
    }
}

fn assert_same(a: &UorlV10Model, b: &UorlV10Model) {
    assert_eq!(a.manifest, b.manifest);
    assert_eq!(a.tokenizer, b.tokenizer);
    assert_eq!(a.e8_up, b.e8_up);
    assert_eq!(a.e8_down, b.e8_down);
    assert_eq!(a.ham2_up, b.ham2_up);
    assert_eq!(a.ham2_down, b.ham2_down);
    assert_eq!(a.tile4_codebooks, b.tile4_codebooks);
    assert_eq!(a.tile4_up, b.tile4_up);
    assert_eq!(a.tile4_down, b.tile4_down);
    assert_eq!(a.base.moe_2i2i, b.base.moe_2i2i);
    assert_eq!(a.base.csr_readout, b.base.csr_readout);
    assert_eq!(a.base.mtp, b.base.mtp);
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    a.base.write_body(&mut ba, false);
    b.base.write_body(&mut bb, false);
    assert_eq!(ba, bb);
}

fn layout_of(bytes: &[u8]) -> (UorlV10Ext, V10Layout) {
    let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
    let mut hb = [0u8; 64];
    hb.copy_from_slice(&bytes[..64]);
    hb[4..8].copy_from_slice(&8u32.to_le_bytes());
    let h = UorlV2Header::from_bytes(&hb).unwrap();
    let lay = v10_layout(
        ext.manifest_bytes as u64,
        ext.tokenizer_bytes as u64,
        ext.body_bytes,
        v10_total_groups(&h).unwrap(),
    );
    (ext, lay)
}

// ---------------------------------------------------------------- V3 round trip

#[test]
fn v10_v3_round_trip() {
    for (cfg, seed, trained, tok) in [
        (small_cfg(), 7u64, false, None),
        (small_cfg(), 8u64, true, Some(TOKENIZER)),
        (small_cfg(), 9u64, true, None),
        (tiny_cfg(), 10u64, true, Some(TOKENIZER)),
    ] {
        let m = fixture(cfg, seed, trained, tok);
        let bytes = m.to_bytes().unwrap();
        let back = UorlV10Model::from_bytes(&bytes).unwrap();
        assert_same(&m, &back);
        assert_eq!(
            back.to_bytes().unwrap(),
            bytes,
            "write -> read -> write must be identical"
        );
        assert_eq!(back.base.header.version, UORL_V10_VERSION);
        let (_, lay) = layout_of(&bytes);
        assert_eq!(bytes.len() as u64, lay.file_bytes);
    }
}

// ---------------------------------------------------------------- V5 size

#[test]
fn v10_v5_size() {
    // 6m tier, as in spec §4.2.
    let h6 = UorlV2Header::from_config(&TIER_6M, 0, 0, 0);
    let total = v10_total_groups(&h6).unwrap();
    assert_eq!(total, 4_423_680);
    assert_eq!(total * 64, 12 * 120 * 2 * 192 * 512);
    let lay = v10_layout(500, 0, 1_000_000, total);
    assert_eq!(lay.i_bytes, 70_778_880);
    assert_eq!(lay.q_bytes, 17_694_720);
    assert_eq!(lay.g_bytes, 8_847_360);
    assert_eq!(
        lay.q_offset,
        lay.i_offset + lay.i_bytes,
        "6m I plane needs no pad"
    );
    assert_eq!(
        lay.g_offset,
        lay.q_offset + lay.q_bytes,
        "6m Q plane needs no pad"
    );
    assert_eq!(lay.expert_bytes, 22 * total);
    assert_eq!(
        lay.expert_bytes * 8,
        total * 64 * 11 / 4,
        "2.75 bits per weight"
    );
    assert_eq!(lay.body_offset, 4096);
    assert_eq!(lay.expert_offset % 4096, 0);

    // A layout whose planes need padding: 384 groups.
    let lay = v10_layout(100, 0, 10, 384);
    assert_eq!(lay.i_bytes, 6144);
    assert_eq!(lay.q_offset - (lay.i_offset + lay.i_bytes), 2048);
    assert_eq!(lay.g_offset - (lay.q_offset + lay.q_bytes), 4096 - 1536);
    assert_eq!(lay.expert_bytes, 22 * 384 + 2048 + 2560);

    // align4096 maps an aligned value to itself.
    assert_eq!(align4096(0), 0);
    assert_eq!(align4096(4096), 4096);
    assert_eq!(align4096(4097), 8192);

    // A real file's size equals the layout's.
    let m = fixture(tiny_cfg(), 3, true, Some(TOKENIZER));
    let bytes = m.to_bytes().unwrap();
    let (ext, lay) = layout_of(&bytes);
    assert_eq!(ext.expert_bytes, 22 * 384 + 2048 + 2560);
    assert_eq!(bytes.len() as u64, lay.file_bytes);
}

// ---------------------------------------------------------------- V7 canonical-form rejects

fn valid_bytes() -> (UorlV10Model, Vec<u8>) {
    let m = fixture(tiny_cfg(), 21, true, Some(TOKENIZER));
    let b = m.to_bytes().unwrap();
    (m, b)
}

/// Group index (within up[0][0], which is first in every plane) with G > 0 and block 0 nonzero.
fn nonzero_group(m: &UorlV10Model) -> usize {
    let u = &m.e8_up[0][0];
    (0..u.num_groups())
        .find(|&n| u.g[n] > 0 && u.q1(n, 0) > 0)
        .unwrap()
}

fn zero_group(m: &UorlV10Model) -> usize {
    let u = &m.e8_up[0][0];
    (0..u.num_groups()).find(|&n| u.g[n] == 0).unwrap()
}

fn set_g(bytes: &mut [u8], lay: &V10Layout, n: usize, g: u16) {
    let p = lay.g_offset as usize + 2 * n;
    bytes[p..p + 2].copy_from_slice(&g.to_le_bytes());
}

fn fault(r: Result<UorlV10Model, V10Error>) -> CanonicalFault {
    match r {
        Err(V10Error::NonCanonical { fault, .. }) => fault,
        other => panic!("expected NonCanonical, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn v10_v7_rejects_sentinel_with_gain() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    let n = nonzero_group(&m);
    b[lay.i_offset as usize + 16 * n] = 240; // idx1[0] = 240 while q1[0] > 0
    assert_eq!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );
}

#[test]
fn v10_v7_rejects_zero_gain_with_index() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    let n = nonzero_group(&m);
    let p = lay.q_offset as usize + 4 * n;
    b[p] &= 0xF0; // q1[0] = 0 while idx1[0] < 240
    assert!(matches!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 } | CanonicalFault::GPositiveAllZero
    ));
}

#[test]
fn v10_v7_rejects_index_241() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    let n = nonzero_group(&m);
    b[lay.i_offset as usize + 16 * n + 8] = 241;
    assert_eq!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::IndexOutOfRange {
            block: 0,
            value: 241
        }
    );
}

#[test]
fn v10_v7_rejects_g_over_32767() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    set_g(&mut b, &lay, nonzero_group(&m), 40_000);
    assert_eq!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::GTooLarge { g: 40_000 }
    );
}

#[test]
fn v10_v7_rejects_g_positive_all_zero() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    set_g(&mut b, &lay, zero_group(&m), 5);
    assert_eq!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::GPositiveAllZero
    );
}

#[test]
fn v10_v7_rejects_g_zero_with_nonzero_block() {
    let (m, mut b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    set_g(&mut b, &lay, nonzero_group(&m), 0);
    assert_eq!(
        fault(UorlV10Model::from_bytes(&b)),
        CanonicalFault::GZeroWithNonzeroBlock { block: 0 }
    );
}

#[test]
fn v10_v7_rejects_nonzero_padding() {
    let (_, b) = valid_bytes();
    let (_, lay) = layout_of(&b);
    for at in [
        lay.body_offset - 1,
        lay.i_offset + lay.i_bytes,
        lay.g_offset - 1,
    ] {
        let mut b2 = b.clone();
        b2[at as usize] = 1;
        assert!(
            matches!(UorlV10Model::from_bytes(&b2), Err(V10Error::NonzeroPadding { offset }) if offset == at),
            "pad byte at {at}"
        );
    }
}

#[test]
fn v10_v7_rejects_trailing_and_truncated() {
    let (_, mut b) = valid_bytes();
    let mut longer = b.clone();
    longer.push(0);
    assert!(matches!(
        UorlV10Model::from_bytes(&longer),
        Err(V10Error::TrailingBytes { .. })
    ));
    b.pop();
    assert!(matches!(
        UorlV10Model::from_bytes(&b),
        Err(V10Error::Truncated { .. })
    ));
}

#[test]
fn v10_v7_rejects_misaligned_body_offset() {
    let (_, mut b) = valid_bytes();
    let mut ext = UorlV10Ext::from_bytes(b[64..128].try_into().unwrap());
    ext.body_offset += 8;
    b[64..128].copy_from_slice(&ext.to_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b),
        Err(V10Error::OffsetMismatch {
            what: "body_offset",
            ..
        })
    ));
}

#[test]
fn v10_v7_rejects_bad_ext_fields() {
    let (_, b) = valid_bytes();
    for (word, value, field) in [
        (1usize, 2u32, "weight_code"),
        (2, 32, "group_size"),
        (3, 16, "gscale_shift"),
        (4, 1 << 21, "flags"),
    ] {
        let mut b2 = b.clone();
        b2[64 + 4 * word..68 + 4 * word].copy_from_slice(&value.to_le_bytes());
        assert!(
            matches!(UorlV10Model::from_bytes(&b2), Err(V10Error::BadExtField { field: f, .. }) if f == field),
            "{field}"
        );
    }
}

#[test]
fn v10_v7_rejects_manifest_mismatches() {
    let (_, b) = valid_bytes();
    // header train_steps (bytes 40..44)
    let mut b2 = b.clone();
    b2[40..44].copy_from_slice(&51u32.to_le_bytes());
    assert_eq!(
        UorlV10Model::from_bytes(&b2).err(),
        Some(V10Error::ManifestMismatch { field: "steps" })
    );
    // extension val_nll_x10000 (ext word 5)
    let mut b2 = b.clone();
    b2[84..88].copy_from_slice(&52_346u32.to_le_bytes());
    assert_eq!(
        UorlV10Model::from_bytes(&b2).err(),
        Some(V10Error::ManifestMismatch { field: "val_nll" })
    );
    // header val_bpb_x1000 (bytes 44..48): 3771 instead of round(3.7715*1000) = 3772
    let mut b2 = b.clone();
    b2[44..48].copy_from_slice(&3771u32.to_le_bytes());
    assert_eq!(
        UorlV10Model::from_bytes(&b2).err(),
        Some(V10Error::ManifestMismatch { field: "val_bpb" })
    );
    // flags.trained cleared
    let mut b2 = b.clone();
    b2[80..84].copy_from_slice(&V10_FLAG_TOKENIZER_EMBEDDED.to_le_bytes());
    assert_eq!(
        UorlV10Model::from_bytes(&b2).err(),
        Some(V10Error::ManifestMismatch { field: "trained" })
    );
}

#[test]
fn v10_v7_rejects_noncanonical_manifest() {
    let (_, b) = valid_bytes();
    let (ext, _) = layout_of(&b);
    let text = std::str::from_utf8(&b[128..128 + ext.manifest_bytes as usize]).unwrap();
    let at = 128 + text.find("\"version\":10").unwrap() + "\"version\":1".len();
    let mut b2 = b.clone();
    b2[at] = b'1'; // "version":11, same length
    assert!(matches!(
        UorlV10Model::from_bytes(&b2),
        Err(V10Error::Manifest(_))
    ));
    let at = 128 + text.find("\"val_nll\":5.2345").unwrap() + "\"val_nll\":".len();
    let mut b2 = b.clone();
    b2[at] = b'X';
    assert!(matches!(
        UorlV10Model::from_bytes(&b2),
        Err(V10Error::Manifest(_))
    ));
}

#[test]
fn v10_v7_rejects_tokenizer_sha_mismatch() {
    let (_, mut b) = valid_bytes();
    let (ext, _) = layout_of(&b);
    let tok_at = 128 + ext.manifest_bytes as usize;
    b[tok_at + 2] ^= 1;
    assert_eq!(
        UorlV10Model::from_bytes(&b).err(),
        Some(V10Error::TokenizerShaMismatch)
    );
}

#[test]
fn v10_v7_v8_reader_rejects_v10() {
    let (_, b) = valid_bytes();
    let err = UorlV2Model::from_bytes(&b)
        .err()
        .expect("a v8 reader must reject version 10");
    assert!(err.contains("Unsupported UORL version 10"), "{err}");
}

#[test]
fn v10_v7_writer_refuses_noncanonical() {
    let mut m = fixture(tiny_cfg(), 5, false, None);
    let n = nonzero_group(&m);
    m.e8_up[0][0].g[n] = 0;
    assert!(matches!(m.to_bytes(), Err(V10Error::NonCanonical { .. })));
    let mut m = fixture(tiny_cfg(), 5, true, None);
    m.manifest.tokenizer_sha256.clear();
    assert!(matches!(
        m.to_bytes(),
        Err(V10Error::ManifestMismatch {
            field: "tokenizer_sha256"
        })
    ));
}

// ---------------------------------------------------------------- roots and the integer weight

#[test]
fn v10_root_table_matches_weight_codes() {
    let t = E8RootTable::build();
    for i in 0..240 {
        assert_eq!(E8_ROOTS_2X[i], t.roots_2x[i], "root {i}");
        let norm2: i32 = E8_ROOTS_2X[i].iter().map(|&x| x as i32 * x as i32).sum();
        assert_eq!(norm2, 8, "|2·root|² = 8 for root {i}");
    }
    assert_eq!(E8_ROOTS_2X[240], [0; 8]);
    // The spec's pair formula: pair = Σ_{a<i}(7−a) + (j−i−1).
    for i in 0..8 {
        for j in i + 1..8 {
            let pair: usize = (0..i).map(|a| 7 - a).sum::<usize>() + (j - i - 1);
            for s in 0..4 {
                let r = E8_ROOTS_2X[4 * pair + s];
                for k in 0..8 {
                    let want = if k == i {
                        if s & 2 != 0 {
                            -2
                        } else {
                            2
                        }
                    } else if k == j {
                        if s & 1 != 0 {
                            -2
                        } else {
                            2
                        }
                    } else {
                        0
                    };
                    assert_eq!(r[k], want, "pair ({i},{j}) s={s}");
                }
            }
        }
    }
}

#[test]
fn v10_w_tilde_formula() {
    let mut m = E8ExpertMatrix::zeros(1, 64);
    // Block 0: idx1 = 0 (coordinates 0,1 = +2), idx2 = 112 (all +1), q1 = 3.
    m.idx[0] = 0;
    m.idx[8] = 112;
    set_q1(&mut m, 0, 0, 3);
    // Block 1: idx1 = 3 (coordinates 0,1 = −2), idx2 = 240, q1 = 15.
    m.idx[1] = 3;
    m.idx[9] = 240;
    set_q1(&mut m, 0, 1, 15);
    m.g[0] = 1;
    m.check_group(0).unwrap();
    let w = m.w_tilde_group(0);
    assert_eq!(&w[0..8], &[15, 15, 3, 3, 3, 3, 3, 3]);
    assert_eq!(&w[8..16], &[-60, -60, 0, 0, 0, 0, 0, 0]);
    assert!(w[16..].iter().all(|&x| x == 0));
    // The extremes: 15·(2·2 + 2) = 90.
    m.idx[2] = 0;
    m.idx[10] = 0;
    set_q1(&mut m, 0, 2, 15);
    assert_eq!(m.w_tilde_group(0)[16], 90);
}

// ---------------------------------------------------------------- sha256 and the v8 pin

#[test]
fn v10_sha256_fips_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

/// The v8 writer refactor (`write_body`/`read_body`) must leave v8 bytes unchanged. The hashes
/// were taken with `shasum -a 256` from origin/main `51dc764` before the refactor.
#[test]
fn v10_v8_bytes_unchanged_by_body_refactor() {
    for (seed, want) in [
        (
            0x554F_524C_2026_0007u64,
            "cd8f48f6c532789442afc917466135857dc3a5cf0280f1487ba2282b12f71834",
        ),
        (
            1u64,
            "8bdd92f08977c02b0b53f6e9e4d134c5a0d82921c4956db012e45cf7fafe78f1",
        ),
    ] {
        let m = UorlV2Model::new_deterministic(small_cfg(), seed);
        let bytes = m.to_bytes();
        assert_eq!(bytes.len(), 12_818_304);
        assert_eq!(sha256_hex(&bytes), want, "seed {seed:#x}");
        let back = UorlV2Model::from_bytes(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
    }
}

// ---------------------------------------------------------------- integer forward (spec §5.3)

/// Reference: w = G·W̃·2^−19 summed per weight in i128, then floor(8·Σ a·w) = floor(Σ/2^16) for
/// up and floor(2·Σ h·w) = floor(Σ/2^18) for down.
fn ref_row(m: &E8ExpertMatrix, row: usize, x: &[i32]) -> i128 {
    let gpr = m.groups_per_row();
    let mut s = 0i128;
    for c in 0..m.cols {
        let n = row * gpr + c / 64;
        let wt = m.w_tilde_group(n)[c % 64] as i128;
        s += x[c] as i128 * m.g[n] as i128 * wt;
    }
    s
}

#[test]
fn v10_forward_matches_reference() {
    let mut rng = Rng(99);
    for trial in 0..20 {
        let (rows, cols) = if trial % 2 == 0 {
            (192, 512)
        } else {
            (512, 192)
        };
        let m = gen_matrix(rows, cols, &mut rng);
        // Up: signed INT4 inputs in [-7, 7].
        let a: Vec<i32> = (0..cols).map(|_| rng.below(15) as i32 - 7).collect();
        let mut hidden = vec![0i32; rows];
        e8_matvec_up(&m, &a, &mut hidden);
        for r in 0..rows {
            let s = ref_row(&m, r, &a);
            let want = if s > 0 {
                s.div_euclid(1 << 16).min(4096) as i32
            } else {
                0
            };
            assert_eq!(hidden[r], want, "up trial {trial} row {r}");
        }
        // Down: magnitudes in [0, 7], a router weight with sign tests.
        let h: Vec<i32> = (0..cols).map(|_| rng.below(8) as i32).collect();
        let w_q15 = rng.below(32_768) as i64;
        let mut out = vec![5i32; rows];
        e8_matvec_down_accum(&m, &h, w_q15, &mut out);
        for i in 0..rows {
            let scaled = ref_row(&m, i, &h).div_euclid(1 << 18);
            let want = 5 + (scaled * w_q15 as i128).div_euclid(1 << 15) as i32;
            assert_eq!(out[i], want, "down trial {trial} row {i}");
        }
    }
}

#[test]
fn v10_forward_floor_on_negative_acc() {
    // One group, one block: W̃ = 15·(2·2 + 2) = 90 on columns 0 and 1; G = 1.
    let mut m = E8ExpertMatrix::zeros(1, 64);
    m.idx[0] = 0;
    m.idx[8] = 0;
    set_q1(&mut m, 0, 0, 15);
    m.g[0] = 1;
    let mut x = vec![0i32; 64];
    x[0] = -1; // acc = -90
    let mut out = vec![0i32];
    e8_matvec_down_accum(&m, &x, 32_767, &mut out);
    // floor(-90 / 2^18) = -1; floor(-1 · 32767 / 2^15) = -1
    assert_eq!(out[0], -1);
}

#[test]
fn v10_int4_planes_round_trip() {
    let vals: Vec<i32> = (0..192).map(|i| (i % 15) - 7).collect();
    // Build planes the way encode_int4_bitplane lays them out (plane-major, 3 planes).
    let wpr = 3;
    let (mut pos, mut neg) = (vec![0u64; 3 * wpr], vec![0u64; 3 * wpr]);
    for (c, &v) in vals.iter().enumerate() {
        let mag = v.unsigned_abs();
        for p in 0..3 {
            if (mag >> p) & 1 == 1 {
                if v > 0 {
                    pos[p * wpr + c / 64] |= 1 << (c % 64);
                } else {
                    neg[p * wpr + c / 64] |= 1 << (c % 64);
                }
            }
        }
    }
    let mut out = vec![0i32; 192];
    int4_from_planes(&pos, &neg, &mut out);
    assert_eq!(out, vals);
    // And against the crate's own encoder on Q8 inputs.
    let x: Vec<i32> = (0..192).map(|i| (i as i32 * 37) % 700 - 350).collect();
    let (mut p2, mut n2) = (vec![0u64; 3 * wpr], vec![0u64; 3 * wpr]);
    crate::model::encode_int4_bitplane(&x, &mut p2, &mut n2);
    let mut a = vec![0i32; 192];
    int4_from_planes(&p2, &n2, &mut a);
    assert!(a.iter().all(|&v| (-7..=7).contains(&v)));
    assert!(a.iter().any(|&v| v < 0) && a.iter().any(|&v| v > 0));
}

#[test]
fn v10_forward_uses_learned_routing_and_is_deterministic() {
    let m = fixture(small_cfg(), 31, true, Some(TOKENIZER));
    let e = V10RoutedExperts(&m);
    for b in 0..m.base.blocks.len() {
        assert_eq!(
            e.num_experts(b),
            m.base.blocks[b].w_gate.rows,
            "block {b} learned gate"
        );
    }
    let p1 = m.parity_probe();
    let back = UorlV10Model::from_bytes(&m.to_bytes().unwrap()).unwrap();
    assert_eq!(back.parity_probe(), p1, "probe survives a write/read");
    assert_ne!(p1, V10_PARITY_SEED);
    // Different expert planes give a different probe (the experts are actually read).
    let mut m2 = m.clone();
    for b in 0..m2.e8_up.len() {
        for e in 0..m2.e8_up[b].len() {
            let (r, c) = (m2.e8_down[b][e].rows, m2.e8_down[b][e].cols);
            m2.e8_down[b][e] = E8ExpertMatrix::zeros(r, c);
        }
    }
    let mut s1 = m.new_state();
    let mut s2 = m2.new_state();
    let mut differs = false;
    for t in 0..8u32 {
        m.forward_step(&mut s1, t * 7 + 3, SpeakerPhase::User, false);
        m2.forward_step(&mut s2, t * 7 + 3, SpeakerPhase::User, false);
        differs |= s1.carrier != s2.carrier;
    }
    assert!(differs, "zeroing the down planes must change the carrier");
}

/// The generic backbone (`forward_backbone_with`) must leave the v8 forward unchanged. Values
/// taken from origin/main `51dc764` before the refactor.
#[test]
fn v10_v8_forward_unchanged_by_generic_backbone() {
    use crate::model::{forward_step_exact, UorlV2State};
    let m = UorlV2Model::new_deterministic(small_cfg(), 0x554F_524C_2026_0007);
    let mut st = UorlV2State::new(&m.header);
    let mut chk: u64 = 0x554F_524C_0008_0000;
    let mut csum: i64 = 0;
    for t in 0..32usize {
        let tok = ((t * 173 + 29) % 256) as u32;
        let ph = if t & 1 == 0 {
            SpeakerPhase::User
        } else {
            SpeakerPhase::Assistant
        };
        let (p, _, _) = forward_step_exact(&m, &mut st, tok, ph, false);
        chk = chk.wrapping_mul(6364136223846793005).wrapping_add(p as u64);
        csum += st.carrier.iter().map(|&v| v as i64).sum::<i64>();
    }
    assert_eq!((chk, csum), (0x5b21b5884576f31a, -16111));
}

// ---- Review fixes (format review of cd9ab2c) ----

#[test]
fn v10_writer_rejects_pre_v8_base() {
    // write_body picks tensors by the base's version; a v7 base would write a body the reader
    // (which always reads the v10 tensor set) cannot read.
    let mut m = fixture(tiny_cfg(), 31, true, Some(TOKENIZER));
    m.base.header.version = 7;
    assert!(matches!(m.to_bytes(), Err(V10Error::WrongVersion(7))));
}

#[test]
fn v10_writer_rejects_empty_tokenizer() {
    let mut m = fixture(tiny_cfg(), 32, true, Some(TOKENIZER));
    m.tokenizer = Some(Vec::new());
    m.manifest.tokenizer_sha256 = sha256_hex(b"");
    assert!(matches!(
        m.to_bytes(),
        Err(V10Error::BadExtField { field: "tokenizer_bytes", value: 0 })
    ));
}

#[test]
fn v10_max_val_bpb_round_trips() {
    // val_bpb 429496.7295 is u32::MAX in x10000; its x1000 rounding must not overflow.
    let mut m = fixture(tiny_cfg(), 33, true, Some(TOKENIZER));
    m.manifest.val_bpb_x10000 = u32::MAX;
    m.base.header.val_bpb_x1000 = 429_496_730;
    let b = m.to_bytes().expect("writer");
    let back = UorlV10Model::from_bytes(&b).expect("reader");
    assert_eq!(back.manifest.val_bpb_x10000, u32::MAX);
}

#[test]
fn v10_v7_rejects_body_bytes_past_eof() {
    let (_, b) = valid_bytes();
    for v in [u64::MAX, u64::MAX - 4095, b.len() as u64 + 1] {
        let mut b2 = b.clone();
        b2[104..112].copy_from_slice(&v.to_le_bytes());
        assert!(
            matches!(
                UorlV10Model::from_bytes(&b2),
                Err(V10Error::BadExtField { field: "body_bytes", .. })
            ),
            "body_bytes={v}"
        );
    }
}

#[test]
fn v10_v7_rejects_group_count_past_file_or_u64() {
    let (_, b) = valid_bytes();
    let header_with = |ne: u32, dim: u32| {
        let mut hb: [u8; 64] = b[..64].try_into().unwrap();
        hb[4..8].copy_from_slice(&8u32.to_le_bytes());
        let mut h = UorlV2Header::from_bytes(&hb).unwrap();
        h.num_experts = ne;
        h.d_model = dim;
        h.expert_inter = dim;
        let mut out = h.to_bytes();
        out[4..8].copy_from_slice(&10u32.to_le_bytes());
        out
    };
    // 1: more groups than the file could hold; 2: a count that overflows u64.
    for (ne, dim) in [(1_000_000u32, 4096u32), (u32::MAX, 0xFFFF_FFC0)] {
        let mut b2 = b.clone();
        b2[..64].copy_from_slice(&header_with(ne, dim));
        assert!(
            matches!(
                UorlV10Model::from_bytes(&b2),
                Err(V10Error::UnsupportedShape { what: "routed-expert group count", .. })
            ),
            "ne={ne} dim={dim}: {:?}",
            UorlV10Model::from_bytes(&b2).err()
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The recorded memory mode (flags bits 7..=15)
// ---------------------------------------------------------------------------------------------

/// A v10 model whose tensors have the shape of `mode`.
fn mode_fixture(mode: u8) -> UorlV10Model {
    let mut m = fixture(small_cfg(), 7, false, None);
    match mode {
        0..=5 => {}
        6 => m.base.to_v11b(7),
        _ => m.base.to_v11c(7),
    }
    m.base.mem_mode = mode;
    m.mem_mode_recorded = true;
    m
}

fn flags_of(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[80..84].try_into().unwrap())
}

#[test]
fn mem_mode_round_trips_in_the_flags() {
    for mode in 0..=V10_MEM_MODE_MAX {
        let m = mode_fixture(mode);
        let b = m.to_bytes().unwrap();
        assert_eq!(flags_of(&b), 0x80 | (mode as u32) << 8, "mode {mode}");
        let back = UorlV10Model::from_bytes(&b).unwrap();
        assert!(back.mem_mode_recorded);
        assert_eq!(back.base.mem_mode, mode);
        assert_eq!(back.to_bytes().unwrap(), b);
        assert_eq!(back.parity_probe(), m.parity_probe());
    }
}

#[test]
fn mem_mode_unrecorded_file_is_unchanged_and_must_be_told_its_mode() {
    let mut m = mode_fixture(10);
    let stamped = m.to_bytes().unwrap();
    (m.mem_mode_recorded, m.base.mem_mode) = (false, 0);
    let old = m.to_bytes().unwrap();
    assert_eq!(flags_of(&old), 0);
    // Recording mode 10 changes exactly bytes 80 and 81.
    let diff: Vec<usize> = (0..old.len()).filter(|&i| old[i] != stamped[i]).collect();
    assert_eq!((old.len(), diff), (stamped.len(), vec![80, 81]));
    let mut back = UorlV10Model::from_bytes(&old).unwrap();
    assert!(!back.mem_mode_recorded);
    assert_eq!(back.to_bytes().unwrap(), old);
    assert_eq!(back.resolve_mem_mode(None), Err(V10Error::MemModeUnknown));
    assert!(matches!(back.resolve_mem_mode(Some(6)), Err(V10Error::ShapeMismatch(_))));
    assert!(matches!(back.resolve_mem_mode(Some(0)), Err(V10Error::ShapeMismatch(_))));
    assert_eq!(back.resolve_mem_mode(Some(10)), Ok(10));
    // A mode that is set but not recorded would be lost on disk.
    assert_eq!(back.to_bytes(), Err(V10Error::MemModeUnknown));
}

#[test]
fn mem_mode_recorded_wins_and_a_conflict_is_an_error() {
    let b = mode_fixture(10).to_bytes().unwrap();
    let mut m = UorlV10Model::from_bytes(&b).unwrap();
    assert_eq!(m.resolve_mem_mode(None), Ok(10));
    assert_eq!(m.resolve_mem_mode(Some(10)), Ok(10));
    assert_eq!(
        m.resolve_mem_mode(Some(9)),
        Err(V10Error::MemModeConflict { recorded: 10, requested: 9 })
    );
    assert_eq!(m.base.mem_mode, 10);
}

#[test]
fn mem_mode_rejects_unknown_misfit_and_half_set_flags() {
    let b = mode_fixture(10).to_bytes().unwrap();
    let with = |flags: u32| {
        let mut x = b.clone();
        x[80..84].copy_from_slice(&flags.to_le_bytes());
        UorlV10Model::from_bytes(&x).err()
    };
    let unknown = V10_MEM_MODE_MAX as u32 + 1;
    let bad = |value: u64| Some(V10Error::BadExtField { field: "flags.mem_mode", value });
    assert_eq!(with(0x80 | unknown << 8), bad(unknown as u64));
    assert_eq!(with(0x80 | 0xFF << 8), bad(255));
    assert_eq!(with(10 << 8), bad(10), "a mode without bit 7");
    assert!(matches!(with(0x80 | 6 << 8), Some(V10Error::ShapeMismatch(_))));
    assert!(matches!(with(0x80), Some(V10Error::ShapeMismatch(_))));
    assert!(matches!(with(1 << 21), Some(V10Error::BadExtField { field: "flags", .. })));
    let mut m = mode_fixture(9);
    m.base.mem_mode = 4;
    assert!(matches!(m.to_bytes(), Err(V10Error::ShapeMismatch(_))));
}

#[test]
fn stage3a_round_trips_in_v10_and_rejects_bad_trailer() {
    let mut cfg = small_cfg();
    cfg.num_blocks = 4;
    let mut m = fixture(cfg, 7, false, None);
    m.base.to_v11c(7);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;
    let d = m.base.header.d_model as usize;
    let w_s3a: Vec<i16> = crate::stage3::init_stage3a_w_q8(d);
    m.base.stage3a = Some(crate::stage3::Stage3AParams {
        split_block: 2,
        b_s3a_q8: -512,
        w_s3a_q8: w_s3a,
    });
    let bytes = m.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes) & V10_FLAG_STAGE3A, 0);
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.stage3a, m.base.stage3a);
    assert_eq!(back.to_bytes().unwrap(), bytes);
    assert_eq!(back.parity_probe(), m.parity_probe());

    // Tampered w_s3a_q8 bytes fail or change deserialized value cleanly.
    let mut bad = m.clone();
    bad.base.stage3a.as_mut().unwrap().split_block = 0;
    assert!(matches!(bad.to_bytes(), Err(V10Error::ShapeMismatch(_))));
    let mut bad2 = m.clone();
    bad2.base.stage3a.as_mut().unwrap().split_block = 4;
    assert!(matches!(bad2.to_bytes(), Err(V10Error::ShapeMismatch(_))));
}

#[test]
fn stage3b_round_trips_in_v10_and_rejects_bad_trailer() {
    let mut cfg = small_cfg();
    cfg.num_blocks = 3;
    let mut m = fixture(cfg, 7, false, None);
    m.base.to_v11c(7);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;
    let d = m.base.header.d_model as usize;
    let w_inj: Vec<i16> = (0..d).map(|i| 128 + ((i as i16 * 13) % 256)).collect();
    m.base.stage3b = Some(crate::stage3::Stage3BParams {
        n_low: 1,
        n_up: 1,
        n_post: 1,
        stride: 4,
        w_up_inj_q10: w_inj.clone(),
    });
    let bytes = m.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes) & V10_FLAG_STAGE3B, 0);
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.stage3b, m.base.stage3b);
    assert_eq!(back.to_bytes().unwrap(), bytes);
    let p_orig = back.parity_probe();
    assert_eq!(p_orig, m.parity_probe());

    // Mutating w_up_inj_q10 changes parity_probe.
    let mut m2 = m.clone();
    m2.base.stage3b.as_mut().unwrap().w_up_inj_q10.fill(512);
    assert_ne!(m2.parity_probe(), p_orig);

    // Invalid block sum / stride rejected cleanly.
    let mut bad = m.clone();
    bad.base.stage3b.as_mut().unwrap().n_up = 0;
    assert!(matches!(bad.to_bytes(), Err(V10Error::ShapeMismatch(_))));
    let mut bad_s = m.clone();
    bad_s.base.stage3b.as_mut().unwrap().stride = 1;
    assert!(matches!(bad_s.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    // Truncated body_bytes with Stage 3B flag set is rejected.
    let mut trunc = mode_fixture(10).to_bytes().unwrap();
    let mut f = flags_of(&trunc) | V10_FLAG_STAGE3B;
    let body_bytes_small = 4u64;
    trunc[80..84].copy_from_slice(&f.to_le_bytes());
    trunc[104..112].copy_from_slice(&body_bytes_small.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&trunc),
        Err(V10Error::BadExtField { field: "body_bytes", .. })
    ));
    let _ = &mut f;
}

#[test]
fn engram_round_trips_in_v10_and_stage3b_guard() {
    use crate::prime_router::{
        next_four_primes, EngramParams, EngramSiteParams, ENGRAM_DIM, ENGRAM_HEAD_DIM,
        ENGRAM_VERSION,
    };
    let mut cfg = small_cfg();
    cfg.num_blocks = 3;
    let mut m = fixture(cfg, 19, false, None);
    m.base.to_v11c(19);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;
    let d = m.base.header.d_model as usize;
    let primes = next_four_primes(17);
    let total_rows: usize = primes.iter().map(|&p| p as usize).sum();
    let w_k = crate::TernaryBitPlaneMatrix::new_deterministic(ENGRAM_DIM, d, 0xE101);
    let w_v = crate::TernaryBitPlaneMatrix::new_deterministic(d, ENGRAM_DIM, 0xE102);
    let tables_i8: Vec<i8> = (0..total_rows * ENGRAM_HEAD_DIM)
        .map(|i| (((i * 23 + 5) % 127) as i32 - 63) as i8)
        .collect();
    m.base.stage3b = Some(crate::stage3::Stage3BParams {
        n_low: 1,
        n_up: 1,
        n_post: 1,
        stride: 4,
        w_up_inj_q10: vec![256; d],
    });
    m.base.engram = Some(EngramParams {
        version: ENGRAM_VERSION,
        d_model: d as u32,
        sites: vec![
            EngramSiteParams {
                after_block: 0,
                primes,
                gate_bias_q8: -128,
                w_k: w_k.clone(),
                w_v: w_v.clone(),
                tables_i8: tables_i8.clone(),
            },
            EngramSiteParams {
                after_block: 2,
                primes,
                gate_bias_q8: 64,
                w_k,
                w_v,
                tables_i8,
            },
        ],
    });
    let bytes = m.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes) & V10_FLAG_ENGRAM, 0);
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.engram, m.base.engram);
    assert_eq!(back.to_bytes().unwrap(), bytes);
    assert_eq!(back.parity_probe(), m.parity_probe());

    // Placing an Engram site inside Stage 3B upper blocks must fail validation.
    let mut bad = m.clone();
    bad.base.engram.as_mut().unwrap().sites[0].after_block = 1;
    assert!(matches!(bad.to_bytes(), Err(V10Error::ShapeMismatch(_))));
}

fn s3_primary_fixture(nb: usize, seed: u64, with_s3b: bool) -> UorlV10Model {
    use crate::hopf2i::Hopf2IGroupAlgebra;
    use crate::s3_harmonics::{
        S3HarmonicTable, S3PrimaryBlockParams, S3PrimaryParams, NUM_2I_CLASSES,
        S3_PRIMARY_DEFAULT_COUPLING_K_Q15, S3_PRIMARY_VERSION, S3_PRIMARY_WINDOW,
    };
    use crate::weight_codes::Hopf2ICodebook;
    use crate::TernaryBitPlaneMatrix;

    let mut cfg = small_cfg();
    cfg.num_blocks = nb;
    cfg.num_experts = 4;
    let mut m = fixture(cfg, seed, false, None);
    m.base.to_v11c(seed);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;

    let d = m.base.header.d_model as usize;
    let nh = m.base.header.num_heads as usize;
    let shm = m.base.header.sh_modes as usize;
    let qk_dim = nh * shm;
    for (bi, blk) in m.base.blocks.iter_mut().enumerate() {
        let mut wq = TernaryBitPlaneMatrix::new_deterministic(
            qk_dim,
            d,
            seed ^ 0x5330_0001 ^ ((bi as u64) << 16),
        );
        wq.row_scale_q15.fill(128);
        blk.w_attn_q = wq;
    }

    let cb = Hopf2ICodebook::build();
    let alg = Hopf2IGroupAlgebra::build(&cb);
    let harm = S3HarmonicTable::build(&cb, &alg);
    let mut rng = Rng(seed ^ 0x5330_5052);
    let mut blocks = Vec::with_capacity(nb);
    for b in 0..nb {
        let w_rotor_q15: Vec<i16> = (0..(nh * 3 * 16))
            .map(|_| (rng.below(1311) as i16) - 655)
            .collect();
        let omega_head_q15: Vec<i16> = (0..nh)
            .map(|h| (655 * (h + 1) + b * 17) as i16)
            .collect();
        let mut class_table_q10 = Vec::with_capacity(nh * NUM_2I_CLASSES);
        for h in 0..nh {
            let mut g = [0.0f64; NUM_2I_CLASSES];
            g[0] = 0.25;
            g[1] = 0.50;
            g[2] = 0.04 * ((h as f64) - 3.5);
            let ct = S3PrimaryBlockParams::quantize_class_table_q10(&harm, &g, 8);
            class_table_q10.extend_from_slice(&ct);
        }
        let gate_s3_q10 = vec![102i16; nh];
        blocks.push(S3PrimaryBlockParams {
            w_rotor_q15,
            omega_head_q15,
            class_table_q10,
            gate_s3_q10,
        });
    }

    m.base.s3_primary = Some(S3PrimaryParams {
        version: S3_PRIMARY_VERSION,
        window: S3_PRIMARY_WINDOW as u32,
        l_max: 8,
        coupling_k_q15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
        blocks,
    });

    if with_s3b {
        let w_inj: Vec<i16> = (0..d).map(|i| 128 + ((i as i16 * 13) % 256)).collect();
        m.base.stage3b = Some(crate::stage3::Stage3BParams {
            n_low: 1,
            n_up: 1,
            n_post: nb - 2,
            stride: 8,
            w_up_inj_q10: w_inj,
        });
    }
    m
}

#[test]
fn s3_primary_round_trips_in_v10_and_rejects_bad_trailer() {
    // 1. Flags-OFF v10 files remain byte-for-byte unchanged
    let plain = mode_fixture(10);
    let plain_bytes = plain.to_bytes().unwrap();
    assert_eq!(flags_of(&plain_bytes) & V10_FLAG_S3_PRIMARY, 0);
    assert!(UorlV10Model::from_bytes(&plain_bytes).unwrap().base.s3_primary.is_none());

    // 2. Standalone S3Primary round-trip
    let m = s3_primary_fixture(3, 19, false);
    let bytes = m.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes) & V10_FLAG_S3_PRIMARY, 0);
    assert_eq!(flags_of(&bytes) & V10_FLAG_STAGE3B, 0);
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.s3_primary, m.base.s3_primary);
    assert_eq!(back.to_bytes().unwrap(), bytes);
    let p_orig = back.parity_probe();
    assert_eq!(p_orig, m.parity_probe());

    // Mutating gate_s3_q10 changes parity_probe (proving S3Primary actually drives inference)
    let mut m_mut = m.clone();
    m_mut.base.s3_primary.as_mut().unwrap().blocks[0].gate_s3_q10.fill(512);
    assert_ne!(m_mut.parity_probe(), p_orig);

    // 3. Combined Stage3B + S3Primary round-trip (trailer order [core] + [Stage3B] + [S3Primary])
    let m_both = s3_primary_fixture(3, 23, true);
    let bytes_both = m_both.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes_both) & V10_FLAG_S3_PRIMARY, 0);
    assert_ne!(flags_of(&bytes_both) & V10_FLAG_STAGE3B, 0);
    let back_both = UorlV10Model::from_bytes(&bytes_both).unwrap();
    assert_eq!(back_both.base.stage3b, m_both.base.stage3b);
    assert_eq!(back_both.base.s3_primary, m_both.base.s3_primary);
    assert_eq!(back_both.to_bytes().unwrap(), bytes_both);
    assert_eq!(back_both.parity_probe(), m_both.parity_probe());

    // 4. Reject invalid l_max, coupling_k_q15, version, window, gate_s3_q10, and w_attn_q.rows != qk_dim
    let mut bad_l = m.clone();
    bad_l.base.s3_primary.as_mut().unwrap().l_max = 3;
    assert!(matches!(bad_l.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    let mut bad_k = m.clone();
    bad_k.base.s3_primary.as_mut().unwrap().coupling_k_q15 = 32_769;
    assert!(matches!(bad_k.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    let mut bad_v = m.clone();
    bad_v.base.s3_primary.as_mut().unwrap().version = 2;
    assert!(matches!(bad_v.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    let mut bad_w = m.clone();
    bad_w.base.s3_primary.as_mut().unwrap().window = 32;
    assert!(matches!(bad_w.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    let mut bad_g = m.clone();
    bad_g.base.s3_primary.as_mut().unwrap().blocks[0].gate_s3_q10[0] = 1025;
    assert!(matches!(bad_g.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    // check_mem_mode rejects mem_mode >= 7 if w_attn_q.rows == num_heads instead of num_heads * sh_modes
    let mut bad_q = m.clone();
    let d = bad_q.base.header.d_model as usize;
    let nh = bad_q.base.header.num_heads as usize;
    bad_q.base.blocks[0].w_attn_q = crate::TernaryBitPlaneMatrix::new_deterministic(nh, d, 77);
    assert!(matches!(bad_q.to_bytes(), Err(V10Error::ShapeMismatch(_))));

    // 5. Truncated body_bytes with V10_FLAG_S3_PRIMARY set is rejected loudly
    let mut trunc = plain_bytes.clone();
    let f = flags_of(&trunc) | V10_FLAG_S3_PRIMARY;
    let body_bytes_small = 128u64;
    trunc[80..84].copy_from_slice(&f.to_le_bytes());
    trunc[104..112].copy_from_slice(&body_bytes_small.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&trunc),
        Err(V10Error::BadExtField { field: "body_bytes", .. })
    ));

    // Unknown flag bit remains rejected
    let mut bad_flag = bytes.clone();
    let uf = flags_of(&bad_flag) | (1 << 21);
    bad_flag[80..84].copy_from_slice(&uf.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&bad_flag),
        Err(V10Error::BadExtField { field: "flags", .. })
    ));
}

#[test]
fn s3_primary_full_model_forward_and_stage3b_cadence_parity() {
    use crate::model::forward_step_exact;
    use crate::SpeakerPhase;

    // 1. Flat S3Primary full-model exact rollout across 140 tokens (crossing W=64 & chunk=64,128)
    let m_flat = s3_primary_fixture(2, 41, false);
    let mut st_a = m_flat.new_state();
    let mut st_b = m_flat.new_state();
    let vocab = m_flat.base.header.vocab_size as usize;
    let mut out_a = Vec::with_capacity(140);
    let mut out_b = Vec::with_capacity(140);
    for t in 0..140usize {
        let tok = ((t * 37 + 5) % vocab) as u32;
        let spk = if (t & 1) == 0 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
        out_a.push(m_flat.forward_step(&mut st_a, tok, spk, false).0);
        out_b.push(m_flat.forward_step(&mut st_b, tok, spk, false).0);
    }
    assert_eq!(out_a, out_b);
    assert_eq!(st_a.s3_primary_states[0].tok_pos, 140);
    assert_eq!(st_a.s3_primary_states[1].tok_pos, 140);

    // 2. Stage3B (stride=8) + S3Primary: upper block steps once every 8 tokens!
    let m_s3b = s3_primary_fixture(3, 55, true);
    let mut st_s3b = m_s3b.new_state();
    for t in 0..24usize {
        let tok = ((t * 19 + 3) % vocab) as u32;
        let _ = m_s3b.forward_step(&mut st_s3b, tok, SpeakerPhase::User, false);
    }
    assert_eq!(st_s3b.s3_primary_states[0].tok_pos, 24); // lower block
    assert_eq!(st_s3b.s3_primary_states[1].tok_pos, 3);  // upper block (24 / 8 = 3)
    assert_eq!(st_s3b.s3_primary_states[2].tok_pos, 24); // post block

    // 3. Direct UorlV2Model::forward_step_exact determinism check
    let mut v2 = m_flat.base.clone();
    for blk in &mut v2.blocks {
        blk.experts_up = (0..4)
            .map(|e| crate::TernaryBitPlaneMatrix::new_deterministic(64, 256, 900 + e))
            .collect();
        blk.experts_down = (0..4)
            .map(|e| crate::TernaryBitPlaneMatrix::new_deterministic(256, 64, 950 + e))
            .collect();
    }
    let mut st_v2 = crate::model::UorlV2State::new(&v2.header);
    let r1 = forward_step_exact(&v2, &mut st_v2, 7, SpeakerPhase::User, false);
    let mut st_v2_2 = crate::model::UorlV2State::new(&v2.header);
    let r2 = forward_step_exact(&v2, &mut st_v2_2, 7, SpeakerPhase::User, false);
    assert_eq!(r1.0, r2.0);
    assert_eq!(r1.1, r2.1);
}

// ---- Stage 2B Phase B: V10_WEIGHT_CODE_HOPF2I_HAM2 = 3 (2.0625 bpw) ----

fn gen_ham2_matrix(rows: usize, cols: usize, rng: &mut Rng) -> Hopf2IHam2ExpertMatrix {
    use crate::hopf2i::{
        hopf2i_ham_quantize_dense_matrix, Hopf2IFibreMode, Hopf2IHamMode,
    };
    use crate::weight_codes::Hopf2ICodebook;
    let cb = Hopf2ICodebook::build();
    let mut weights = vec![0.0f32; rows * cols];
    for w in &mut weights {
        *w = (((rng.next() >> 32) as i32) as f32 / (i32::MAX as f32)) * 0.15;
    }
    // Zero out group 0 to test zero-sentinel canonicalization
    for r in 0..4 {
        for c in 0..64 {
            weights[r * cols + c] = 0.0;
        }
    }
    let (hm, ovf) = hopf2i_ham_quantize_dense_matrix(
        &cb,
        &weights,
        rows,
        cols,
        Hopf2IHamMode::Ham2L21,
        Hopf2IFibreMode::Full,
    );
    assert_eq!(ovf, 0);
    Hopf2IHam2ExpertMatrix::from_ham_matrix(&hm).unwrap()
}

fn ham2_fixture(mut m: UorlV10Model, seed: u64) -> UorlV10Model {
    let nb = m.base.header.num_blocks as usize;
    let ne = m.base.header.num_experts as usize;
    let d = m.base.header.d_model as usize;
    let inter = m.base.header.expert_inter as usize;
    let mut rng = Rng(seed ^ 0x4841_4D32);
    let mut hu = Vec::with_capacity(nb);
    let mut hd = Vec::with_capacity(nb);
    for _ in 0..nb {
        hu.push((0..ne).map(|_| gen_ham2_matrix(inter, d, &mut rng)).collect());
        hd.push((0..ne).map(|_| gen_ham2_matrix(d, inter, &mut rng)).collect());
    }
    m.e8_up.clear();
    m.e8_down.clear();
    m.ham2_up = Some(hu);
    m.ham2_down = Some(hd);
    m
}

#[test]
fn v10_ham2_round_trips_standalone_and_joint_s3_primary_stage3b() {
    // 1. Standalone Ham2 (mem_mode = 10)
    let mut cfg = small_cfg();
    cfg.num_experts = 4;
    let mut base_e8 = fixture(cfg, 7, false, None);
    base_e8.base.to_v11c(7);
    base_e8.base.mem_mode = 10;
    base_e8.mem_mode_recorded = true;
    let e8_bytes = base_e8.to_bytes().unwrap();

    let m_ham2 = ham2_fixture(base_e8, 101);
    assert_eq!(m_ham2.weight_code(), V10_WEIGHT_CODE_HOPF2I_HAM2);
    let ham2_bytes = m_ham2.to_bytes().unwrap();
    assert!(
        ham2_bytes.len() < e8_bytes.len(),
        "Ham2 ({} B) must be smaller than E8 ({} B)",
        ham2_bytes.len(),
        e8_bytes.len()
    );

    let ext = UorlV10Ext::from_bytes(ham2_bytes[64..128].try_into().unwrap());
    assert_eq!(ext.weight_code, V10_WEIGHT_CODE_HOPF2I_HAM2);
    assert_eq!(ext.group_size, V10_HAM_GROUP_SIZE as u32);
    assert_eq!(ext.gscale_shift, V10_GSCALE_SHIFT);
    let total = v10_total_groups_for(&m_ham2.base.header, V10_WEIGHT_CODE_HOPF2I_HAM2).unwrap();
    let lay = v10_layout_for(
        V10_WEIGHT_CODE_HOPF2I_HAM2,
        ext.manifest_bytes as u64,
        ext.tokenizer_bytes as u64,
        ext.body_bytes,
        total,
    );
    assert_eq!(ham2_bytes.len() as u64, lay.file_bytes);
    assert_eq!(lay.i_bytes, 48 * total);
    assert_eq!(lay.q_bytes, 16 * total);
    assert_eq!(lay.g_bytes, 2 * total);

    let man_slice = &ham2_bytes[V10_MANIFEST_OFFSET..V10_MANIFEST_OFFSET + ext.manifest_bytes as usize];
    let man_str = std::str::from_utf8(man_slice).unwrap();
    assert!(man_str.contains("\"weight_code\":\"hopf2i-ham2-l21-g256\",\"expert_bpw\":2.0625"));

    let back = UorlV10Model::from_bytes(&ham2_bytes).unwrap();
    assert_eq!(back.weight_code(), V10_WEIGHT_CODE_HOPF2I_HAM2);
    assert_same(&back, &m_ham2);
    assert_eq!(back.to_bytes().unwrap(), ham2_bytes);
    assert_eq!(back.parity_probe(), m_ham2.parity_probe());

    // 2. Joint Ham2 + V10_FLAG_S3_PRIMARY + V10_FLAG_STAGE3B
    let m_joint = ham2_fixture(s3_primary_fixture(3, 77, true), 77);
    let joint_bytes = m_joint.to_bytes().unwrap();
    assert_ne!(flags_of(&joint_bytes) & V10_FLAG_S3_PRIMARY, 0);
    assert_ne!(flags_of(&joint_bytes) & V10_FLAG_STAGE3B, 0);
    let back_joint = UorlV10Model::from_bytes(&joint_bytes).unwrap();
    assert_same(&back_joint, &m_joint);
    assert_eq!(back_joint.base.s3_primary, m_joint.base.s3_primary);
    assert_eq!(back_joint.base.stage3b, m_joint.base.stage3b);
    assert_eq!(back_joint.to_bytes().unwrap(), joint_bytes);
    assert_eq!(back_joint.parity_probe(), m_joint.parity_probe());
}

#[test]
fn v10_ham2_rejects_noncanonical_and_bad_ext_fields() {
    let mut cfg = small_cfg();
    cfg.num_blocks = 1;
    cfg.num_experts = 2;
    let mut base = fixture(cfg, 13, false, None);
    base.base.to_v11c(13);
    base.base.mem_mode = 10;
    base.mem_mode_recorded = true;
    let m = ham2_fixture(base, 313);
    let bytes = m.to_bytes().unwrap();
    let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
    let total = v10_total_groups_for(&m.base.header, V10_WEIGHT_CODE_HOPF2I_HAM2).unwrap();
    let lay = v10_layout_for(
        V10_WEIGHT_CODE_HOPF2I_HAM2,
        ext.manifest_bytes as u64,
        ext.tokenizer_bytes as u64,
        ext.body_bytes,
        total,
    );

    // Find a nonzero group in block 0 expert 0 up
    let nz_g = m.ham2_up.as_ref().unwrap()[0][0]
        .g
        .iter()
        .position(|&g| g > 0)
        .unwrap();
    let z_g = m.ham2_up.as_ref().unwrap()[0][0]
        .g
        .iter()
        .position(|&g| g == 0)
        .unwrap();

    let parse_fault = |b_mut: Vec<u8>| -> CanonicalFault {
        match UorlV10Model::from_bytes(&b_mut) {
            Err(V10Error::NonCanonical { fault, .. }) => fault,
            other => panic!("expected NonCanonical, got {other:?}"),
        }
    };

    // 1. Index in 120..=239 and 241..=255 rejected
    for bad_idx in [120u8, 239u8, 241u8] {
        let mut b2 = bytes.clone();
        b2[lay.i_offset as usize + 48 * nz_g] = bad_idx;
        assert_eq!(
            parse_fault(b2),
            CanonicalFault::IndexOutOfRange {
                block: 0,
                value: bad_idx
            }
        );
    }

    // 2. q1 > 7 / bit 7 set (0x80) rejected
    let mut b_q = bytes.clone();
    b_q[lay.q_offset as usize + 16 * nz_g] |= 0x80;
    assert!(matches!(
        parse_fault(b_q),
        CanonicalFault::QOutOfRange { block: 0, .. }
    ));

    // 3. Non-canonical Plane 0 zero block (q0 = 0, idx0_1 != 240; q0 = 0, idx0_2 != 240; q0 > 0, idx0_1 = 240)
    let mut b_p0a = bytes.clone();
    b_p0a[lay.q_offset as usize + 16 * z_g] = 0;
    b_p0a[lay.i_offset as usize + 48 * z_g] = 5;
    assert_eq!(
        parse_fault(b_p0a),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );

    let mut b_p0b = bytes.clone();
    b_p0b[lay.i_offset as usize + 48 * z_g + 16] = 5;
    assert_eq!(
        parse_fault(b_p0b),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );

    let mut b_p0c = bytes.clone();
    b_p0c[lay.q_offset as usize + 16 * z_g] = 3;
    b_p0c[lay.i_offset as usize + 48 * z_g] = 240;
    assert_eq!(
        parse_fault(b_p0c),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );

    // 4. Non-canonical Plane 1 zero block (q1 = 0, idx1_1 != 240; q1 > 0, idx1_1 = 240)
    let mut b_p1a = bytes.clone();
    b_p1a[lay.i_offset as usize + 48 * z_g + 32] = 7;
    assert_eq!(
        parse_fault(b_p1a),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );

    let mut b_p1b = bytes.clone();
    b_p1b[lay.q_offset as usize + 16 * z_g] = 0x10; // q1=1, q0=0
    b_p1b[lay.i_offset as usize + 48 * z_g + 32] = 240;
    assert_eq!(
        parse_fault(b_p1b),
        CanonicalFault::NonCanonicalZeroBlock { block: 0 }
    );

    // 5. G > 32767 rejected
    let mut b_gmax = bytes.clone();
    let gpos = lay.g_offset as usize + 2 * nz_g;
    b_gmax[gpos..gpos + 2].copy_from_slice(&40_000u16.to_le_bytes());
    assert_eq!(parse_fault(b_gmax), CanonicalFault::GTooLarge { g: 40_000 });

    // 6. G == 0 with nonzero block rejected
    let mut b_gz = bytes.clone();
    b_gz[gpos..gpos + 2].copy_from_slice(&0u16.to_le_bytes());
    assert!(matches!(
        parse_fault(b_gz),
        CanonicalFault::GZeroWithNonzeroBlock { .. }
    ));

    // 7. G > 0 with all-zero blocks rejected
    let mut b_gallz = bytes.clone();
    let zgpos = lay.g_offset as usize + 2 * z_g;
    b_gallz[zgpos..zgpos + 2].copy_from_slice(&123u16.to_le_bytes());
    assert_eq!(parse_fault(b_gallz), CanonicalFault::GPositiveAllZero);

    // 8. group_size != 256 and unknown weight_code rejected
    let mut b_gs = bytes.clone();
    b_gs[72..76].copy_from_slice(&64u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_gs),
        Err(V10Error::BadExtField { field: "group_size", value: 64 })
    ));

    let mut b_wc = bytes.clone();
    b_wc[68..72].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_wc),
        Err(V10Error::BadExtField { field: "weight_code", value: 99 })
    ));
}

#[test]
fn v10_ham2_matvec_parity_vs_hopf2i_exact_and_i8_ref() {
    use crate::hopf2i::{
        hopf2i_ham_matvec_i8_ref, hopf2i_ham_matvec_zphi_exact, Hopf2IFibreMode,
    };
    use crate::weight_codes::Hopf2ICodebook;

    let cb = Hopf2ICodebook::build();
    let mut rng = Rng(0x2B2B_2026);
    let up_v10 = gen_ham2_matrix(192, 512, &mut rng);
    let down_v10 = gen_ham2_matrix(512, 192, &mut rng);

    let up_ham = up_v10.to_ham_matrix(Hopf2IFibreMode::Full);
    let down_ham = down_v10.to_ham_matrix(Hopf2IFibreMode::Full);

    let a: Vec<i32> = (0..512).map(|i| ((i as i32 * 5) % 15) - 7).collect();
    let acc_zphi = hopf2i_ham_matvec_zphi_exact(&cb, &up_ham, &a);
    let acc_i8 = hopf2i_ham_matvec_i8_ref(&cb, &up_ham, &a);
    assert_eq!(acc_zphi, acc_i8);
    let mut acc_fast = vec![0i64; 192];
    ham2_matvec_acc_zphi(&up_v10, &a, &mut acc_fast);
    assert_eq!(acc_fast, acc_zphi, "ham2_matvec_acc_zphi mismatch on up");

    let mut hidden = vec![0i32; 192];
    ham2_matvec_up(&up_v10, &a, &mut hidden);
    for r in 0..192 {
        let want = if acc_zphi[r] > 0 {
            (acc_zphi[r] >> 16).min(4096) as i32
        } else {
            0
        };
        assert_eq!(hidden[r], want, "ham2_matvec_up mismatch at row {r}");
    }

    let h_mag: Vec<i32> = hidden.iter().map(|&v| hidden_magnitude(v)).collect();
    let down_zphi = hopf2i_ham_matvec_zphi_exact(&cb, &down_ham, &h_mag);
    let down_i8 = hopf2i_ham_matvec_i8_ref(&cb, &down_ham, &h_mag);
    assert_eq!(down_zphi, down_i8);

    let w_q15 = 21_000i64;
    let mut out = vec![17i32; 512];
    ham2_matvec_down_accum(&down_v10, &h_mag, w_q15, &mut out);
    for i in 0..512 {
        let want = 17 + (((down_zphi[i] >> 18) * w_q15) >> 15) as i32;
        assert_eq!(out[i], want, "ham2_matvec_down_accum mismatch at row {i}");
    }

    // Verify expand_group_i8_zphi bounds on v10 matrix
    for gi in 0..up_v10.num_groups() {
        let (w8_a, w8_b) = up_v10.expand_group_i8_zphi(gi, &cb);
        for k in 0..256 {
            assert!(w8_a[k].abs() <= 118);
            assert!(w8_b[k].abs() <= 59);
        }
    }
}

fn gen_tile4_matrix(
    rows: usize,
    cols: usize,
    k_tiles: usize,
    rng: &mut Rng,
) -> UorAddrTile4ExpertMatrix {
    let n = (rows / 4) * (cols / 64);
    let mut idx = vec![0u8; 32 * n];
    let mut q = vec![0u8; 2 * n];
    let mut g = vec![0u16; n];
    for gi in 0..n {
        if rng.below(10) == 0 {
            continue; // canonical zero group
        }
        let mut qmask = 0u16;
        let mut any_nz = false;
        for s in 0..16 {
            let qt = rng.below(8) as u8;
            if qt > 0 {
                any_nz = true;
                let tid = rng.below(k_tiles as u64) as u8;
                let perm = rng.below(24) as u8;
                let sign = rng.below(16) as u8;
                let packed = pack_slot_4x4(tid, perm, sign, qt);
                let lo = (packed & 0xFFFF) as u16;
                idx[32 * gi + 2 * s..32 * gi + 2 * s + 2].copy_from_slice(&lo.to_le_bytes());
                if (qt >> 2) & 1 != 0 {
                    qmask |= 1u16 << s;
                }
            }
        }
        if any_nz {
            q[2 * gi..2 * gi + 2].copy_from_slice(&qmask.to_le_bytes());
            g[gi] = (rng.below(32_000) + 1) as u16;
        }
    }
    UorAddrTile4ExpertMatrix {
        rows,
        cols,
        idx,
        q,
        g,
    }
}

fn tile4_fixture(
    mut m: UorlV10Model,
    k_tiles: usize,
    with_moe_2i2i: bool,
    seed: u64,
) -> UorlV10Model {
    use crate::stage3c::{MoE2I2IBlockParams, MoE2I2IParams, INV_SQRT2_Q15, MOE_2I_SIZE};
    use crate::tilebank::{UorAddrTile4CodebookQat, TILE4_ELEMS};

    if with_moe_2i2i {
        let nb = m.base.header.num_blocks as usize;
        let d = m.base.header.d_model as usize;
        let inter = m.base.header.expert_inter as usize;
        let ne = 2 * MOE_2I_SIZE;
        m.base.header.num_experts = ne as u32;
        for blk in &mut m.base.blocks {
            blk.router_bias = vec![0i16; ne];
            blk.w_gate = crate::TernaryBitPlaneMatrix::new_deterministic(ne, d, seed ^ 0x240);
        }
        let half = d / 2;
        let mut mrng = Rng(seed ^ 0x2121_C0DE);
        let mut moe_blocks = Vec::with_capacity(nb);
        for _ in 0..nb {
            let w1: Vec<i16> = (0..MOE_2I_SIZE * half)
                .map(|_| (mrng.below(4001) as i16) - 2000)
                .collect();
            let w2: Vec<i16> = (0..MOE_2I_SIZE * half)
                .map(|_| (mrng.below(4001) as i16) - 2000)
                .collect();
            let b1: Vec<i32> = (0..MOE_2I_SIZE).map(|i| (i as i32 - 60) * 16).collect();
            let b2: Vec<i32> = (0..MOE_2I_SIZE).map(|i| (60 - i as i32) * 16).collect();
            moe_blocks.push(MoE2I2IBlockParams {
                ro_dim: d,
                w_r1_q12: w1,
                w_r2_q12: w2,
                b1_q12: b1,
                b2_q12: b2,
            });
        }
        m.base.moe_2i2i = Some(MoE2I2IParams {
            version: 1,
            ro_dim: d as u32,
            micro_inter: inter as u32,
            c_base_q15: INV_SQRT2_Q15 as u32,
            c_delta_q15: INV_SQRT2_Q15 as u32,
            blocks: moe_blocks,
        });
    }

    let nb = m.base.header.num_blocks as usize;
    let ne = m.base.header.num_experts as usize;
    let d = m.base.header.d_model as usize;
    let inter = m.base.header.expert_inter as usize;
    let mut up_cb_i8: Vec<Vec<[i8; TILE4_ELEMS]>> = Vec::with_capacity(nb);
    let mut down_cb_i8: Vec<Vec<[i8; TILE4_ELEMS]>> = Vec::with_capacity(nb);
    let mut tu = Vec::with_capacity(nb);
    let mut td = Vec::with_capacity(nb);
    let mut rng = Rng(seed ^ 0xB411_2560);
    for b in 0..nb {
        let cu = UorAddrTile4CodebookQat::init_codebook(k_tiles, seed ^ (b as u64 * 17 + 1));
        let cd = UorAddrTile4CodebookQat::init_codebook(k_tiles, seed ^ (b as u64 * 17 + 2));
        up_cb_i8.push(cu.codebook);
        down_cb_i8.push(cd.codebook);
        tu.push((0..ne).map(|_| gen_tile4_matrix(inter, d, k_tiles, &mut rng)).collect());
        td.push((0..ne).map(|_| gen_tile4_matrix(d, inter, k_tiles, &mut rng)).collect());
    }
    m.e8_up.clear();
    m.e8_down.clear();
    m.ham2_up = None;
    m.ham2_down = None;
    m.tile4_codebooks = Some(UorAddrTile4Codebooks {
        version: 1,
        k_tiles: k_tiles as u32,
        up_cb_i8,
        down_cb_i8,
    });
    m.tile4_up = Some(tu);
    m.tile4_down = Some(td);
    m
}

#[test]
fn v10_tile4_standalone_roundtrip_bpw_and_matvec_parity() {
    use crate::tilebank::{UorAddrTile4CodebookQat, DEFAULT_TILE4_CODEBOOK_K};

    let m = tile4_fixture(mode_fixture(10), 16, false, 0x4444_1111);
    assert_eq!(m.weight_code(), V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    let bytes = m.to_bytes().unwrap();
    let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
    assert_eq!(ext.weight_code, V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    assert_eq!(ext.group_size, V10_TILE4_GROUP_SIZE as u32);
    assert_eq!(ext.flags & V10_FLAG_MOE_2I2I, 0);

    let man_json = std::str::from_utf8(
        &bytes[V10_MANIFEST_OFFSET..V10_MANIFEST_OFFSET + ext.manifest_bytes as usize],
    )
    .unwrap();
    assert!(man_json.contains("\"weight_code\":\"uor-addr-tile4-b4-g256\",\"expert_bpw\":1.125"));

    let restored = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_same(&m, &restored);
    assert_eq!(m.parity_probe(), restored.parity_probe());

    // Exact 1.125 bpw (36 B / 256 weights) & Tile4 matvec parity vs tilebank::matvec_uor_addr4_exact
    let qat = UorAddrTile4CodebookQat::init_codebook(DEFAULT_TILE4_CODEBOOK_K, 0x9999_1234);
    let mut rng = Rng(0x7777_4444);
    let mat_v10 = gen_tile4_matrix(128, 128, DEFAULT_TILE4_CODEBOOK_K, &mut rng);
    let mat_tb = mat_v10.to_tile4_matrix();
    let mat_rt = UorAddrTile4ExpertMatrix::from_tile4_matrix(&mat_tb, DEFAULT_TILE4_CODEBOOK_K).unwrap();
    assert_eq!(mat_v10, mat_rt);
    assert!((mat_tb.raw_bpw() - 1.125).abs() < 1e-12);

    let act_i8: Vec<i8> = (0..128).map(|i| (((i as i32 * 5) % 15) - 7) as i8).collect();
    let act_i32: Vec<i32> = act_i8.iter().map(|&v| v as i32).collect();
    let y_tb = mat_tb.matvec_uor_addr4_exact(&qat.codebook, &act_i8);
    let mut y_v10 = vec![0i64; 128];
    tile4_matvec_acc(&qat.codebook, &mat_v10, &act_i32, &mut y_v10);
    assert_eq!(y_tb, y_v10);
}

#[test]
fn v10_tile4_moe_2i2i_s3_primary_stage3b_joint_roundtrip_and_forward_parity() {
    let base_s3p = s3_primary_fixture(2, 0x533C_3C2D, true);
    let m = tile4_fixture(base_s3p, 32, true, 0x533C_2401);
    let bytes = m.to_bytes().unwrap();
    let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
    assert_eq!(ext.weight_code, V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    assert_ne!(ext.flags & V10_FLAG_MOE_2I2I, 0);
    assert_ne!(ext.flags & V10_FLAG_S3_PRIMARY, 0);
    assert_ne!(ext.flags & V10_FLAG_STAGE3B, 0);
    assert_ne!(ext.flags & V10_FLAG_MEM_MODE, 0);

    let restored = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_same(&m, &restored);
    let p_orig = m.parity_probe();
    let p_rest = restored.parity_probe();
    assert_eq!(p_orig, p_rest);

    // Core body length helper matches write_body identically across V8, V11-F, and S3-Primary
    let mut raw_body = Vec::new();
    m.base.write_body(&mut raw_body, false);
    let nh = m.base.header.num_heads as usize;
    let shm = m.base.header.sh_modes as usize;
    assert_eq!(
        UorlV2Model::core_body_byte_len(&m.base.header, false, nh * shm),
        raw_body.len()
    );
    let e8_m10 = mode_fixture(10);
    let mut raw_m10 = Vec::new();
    e8_m10.base.write_body(&mut raw_m10, false);
    assert_eq!(
        UorlV2Model::core_body_byte_len(&e8_m10.base.header, false, e8_m10.base.header.num_heads as usize),
        raw_m10.len()
    );
}

#[test]
fn v10_tile4_and_moe_2i2i_rejects_noncanonical_and_bad_trailers() {
    let m = tile4_fixture(mode_fixture(10), 16, true, 0xBAD0_4444);
    let bytes = m.to_bytes().unwrap();
    let ext = UorlV10Ext::from_bytes(bytes[64..128].try_into().unwrap());
    let lay = v10_layout_for(
        ext.weight_code,
        ext.manifest_bytes as u64,
        ext.tokenizer_bytes as u64,
        ext.body_bytes,
        v10_total_groups_for(&m.base.header, ext.weight_code).unwrap(),
    );

    // 1. Corrupt non-canonical slot: q_tile == 0 with non-zero tid/perm/sign
    let mut bad_nz = m.clone();
    {
        let tu = bad_nz.tile4_up.as_mut().unwrap();
        let mat = &mut tu[0][0];
        let packed = pack_slot_4x4(1, 3, 2, 0);
        mat.idx[0..2].copy_from_slice(&((packed & 0xFFFF) as u16).to_le_bytes());
        mat.q[0] &= !1;
        assert!(matches!(
            mat.check_group(0, 16),
            Err(CanonicalFault::NonCanonicalZeroBlock { block: 0 })
        ));
    }

    // 2. Corrupt tid >= k_tiles
    {
        let mut bad_tid = m.clone();
        let tu = bad_tid.tile4_up.as_mut().unwrap();
        let mat = &mut tu[0][0];
        let packed = pack_slot_4x4(16, 0, 0, 1);
        mat.idx[0..2].copy_from_slice(&((packed & 0xFFFF) as u16).to_le_bytes());
        mat.q[0] &= !1;
        assert!(matches!(
            mat.check_group(0, 16),
            Err(CanonicalFault::IndexOutOfRange { block: 0, value: 16 })
        ));
    }

    // 3. Corrupt perm_id >= 24
    {
        let mut bad_perm = m.clone();
        let tu = bad_perm.tile4_up.as_mut().unwrap();
        let mat = &mut tu[0][0];
        let packed = pack_slot_4x4(0, 24, 0, 1);
        mat.idx[0..2].copy_from_slice(&((packed & 0xFFFF) as u16).to_le_bytes());
        mat.q[0] &= !1;
        assert!(matches!(
            mat.check_group(0, 16),
            Err(CanonicalFault::IndexOutOfRange { block: 0, value: 24 })
        ));
    }

    // 4. Corrupt group scale > 32767 in serialized bytes
    let mut b_gmax = bytes.clone();
    b_gmax[lay.g_offset as usize..lay.g_offset as usize + 2].copy_from_slice(&32_768u16.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_gmax),
        Err(V10Error::NonCanonical {
            fault: CanonicalFault::GTooLarge { g: 32_768 },
            ..
        })
    ));

    // 5. Wrong group_size for weight_code == 4 rejected
    let mut b_gs = bytes.clone();
    b_gs[72..76].copy_from_slice(&64u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_gs),
        Err(V10Error::BadExtField {
            field: "group_size",
            value: 64
        })
    ));

    // 6. Corrupt B4_TABLES_FNV1A32 in tile4 trailer rejected
    let core_len = UorlV2Model::core_body_byte_len(
        &m.base.header,
        false,
        m.base.header.num_heads as usize,
    ) as u64;
    let t4_off = (lay.body_offset + core_len) as usize;
    let mut b_b4 = bytes.clone();
    b_b4[t4_off + 8] ^= 0x01;
    assert!(matches!(
        UorlV10Model::from_bytes(&b_b4),
        Err(V10Error::BadExtField {
            field: "tile4.b4_fnv1a32",
            ..
        })
    ));

    // 7. Corrupt MOE_QUATS_Q15_FNV1A32 in moe_2i2i trailer rejected
    let m2_off = t4_off + UorAddrTile4Codebooks::trailer_bytes(m.base.header.num_blocks as usize, 16) as usize;
    let mut b_q = bytes;
    b_q[m2_off + 20] ^= 0x01;
    assert!(matches!(
        UorlV10Model::from_bytes(&b_q),
        Err(V10Error::BadExtField {
            field: "moe_2i2i.quats_fnv1a32",
            ..
        })
    ));
}

#[test]
fn v10_csr_readout_roundtrip_standalone_and_all_5_pillars_joint() {
    use crate::p3_csr_distill::{build_csr_readout_from_vocab, csr_trailer_bytes};

    // 1. Standalone E8 + V10_FLAG_CSR_READOUT (also confirms bit-3 OFF bytes stay untouched)
    let m_off = mode_fixture(10);
    let bytes_off = m_off.to_bytes().unwrap();
    let mut m_csr = m_off.clone();
    let csr = build_csr_readout_from_vocab(
        &m_csr.base.vocab_rows,
        &m_csr.base.vocab_bias_q8,
        8,
        0xC5A0_0001,
    )
    .unwrap();
    let expected_csr_len = csr_trailer_bytes(
        m_csr.base.header.vocab_size as usize,
        m_csr.base.header.ro_dim as usize,
    );
    assert_eq!(csr.trailer_bytes(), expected_csr_len);
    m_csr.base.csr_readout = Some(csr);

    let bytes_on = m_csr.to_bytes().unwrap();
    let ext_off = UorlV10Ext::from_bytes(bytes_off[64..128].try_into().unwrap());
    let ext_on = UorlV10Ext::from_bytes(bytes_on[64..128].try_into().unwrap());
    assert_eq!(ext_off.flags & V10_FLAG_CSR_READOUT, 0);
    assert_ne!(ext_on.flags & V10_FLAG_CSR_READOUT, 0);
    assert_eq!(ext_on.body_bytes, ext_off.body_bytes + expected_csr_len as u64);

    let restored = UorlV10Model::from_bytes(&bytes_on).unwrap();
    assert_same(&m_csr, &restored);
    assert_eq!(m_csr.parity_probe(), restored.parity_probe());

    // 2. Full 5-pillar joint stack: Tile4 + MoE 2I×2I + S3Primary + Stage3B + mem_mode=10 + CSR Readout
    let base_s3p = s3_primary_fixture(2, 0x533C_3C2D, true);
    let mut m_joint = tile4_fixture(base_s3p, 16, true, 0x533C_C5A1);
    let csr_joint = build_csr_readout_from_vocab(
        &m_joint.base.vocab_rows,
        &m_joint.base.vocab_bias_q8,
        4,
        0xC5A0_0002,
    )
    .unwrap();
    m_joint.base.csr_readout = Some(csr_joint);
    let bytes_joint = m_joint.to_bytes().unwrap();
    let ext_joint = UorlV10Ext::from_bytes(bytes_joint[64..128].try_into().unwrap());
    assert_eq!(ext_joint.weight_code, V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    assert_ne!(ext_joint.flags & V10_FLAG_CSR_READOUT, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_MOE_2I2I, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_S3_PRIMARY, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_STAGE3B, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_MEM_MODE, 0);

    let restored_joint = UorlV10Model::from_bytes(&bytes_joint).unwrap();
    assert_same(&m_joint, &restored_joint);
    assert_eq!(m_joint.parity_probe(), restored_joint.parity_probe());
}

#[test]
fn v10_csr_readout_rejects_non_permutation_non_monotonic_and_bad_num_cells() {
    use crate::p3_csr_distill::build_csr_readout_from_vocab;

    let mut m = mode_fixture(10);
    let csr = build_csr_readout_from_vocab(
        &m.base.vocab_rows,
        &m.base.vocab_bias_q8,
        4,
        0xBAD0_C5A0,
    )
    .unwrap();
    m.base.csr_readout = Some(csr);
    let bytes = m.to_bytes().unwrap();
    let (_ext, lay) = layout_of(&bytes);
    let csr_len = m.base.csr_readout.as_ref().unwrap().trailer_bytes() as u64;
    let csr_start = (lay.body_offset + lay.body_bytes - csr_len) as usize;

    // 1. Corrupt num_cells (!= 256)
    let mut b_cells = bytes.clone();
    b_cells[csr_start + 4..csr_start + 8].copy_from_slice(&128u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_cells),
        Err(V10Error::ShapeMismatch(_))
    ));

    // 2. Corrupt cell_offsets to be non-monotonic
    let ro_dim = m.base.header.ro_dim as usize;
    let wpr = ro_dim / 64;
    let offsets_off = csr_start + 16 + (2 * 256 * wpr * 8 + 256 * 2) + 256 * 2;
    let mut b_off = bytes.clone();
    b_off[offsets_off + 4..offsets_off + 8].copy_from_slice(&9999u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_off),
        Err(V10Error::ShapeMismatch(_))
    ));

    // 3. Corrupt cell_tokens to create duplicate (non-permutation)
    let tokens_off = offsets_off + 257 * 4;
    let mut b_tok = bytes;
    let t0 = u32::from_le_bytes(b_tok[tokens_off..tokens_off + 4].try_into().unwrap());
    b_tok[tokens_off + 4..tokens_off + 8].copy_from_slice(&t0.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_tok),
        Err(V10Error::ShapeMismatch(_))
    ));
}

fn fixture_mtp(ro_dim: usize, d_model: usize, num_heads: usize, seed: u64) -> crate::p3c_mtp_rlvr::MtpParams {
    use crate::p3c_mtp_rlvr::{MtpParams, MTP_VERSION};
    use crate::TernaryBitPlaneMatrix;
    let proj = (0..num_heads)
        .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d_model, seed + (k as u64) * 131))
        .collect();
    MtpParams {
        version: MTP_VERSION,
        num_heads: num_heads as u32,
        ro_dim: ro_dim as u32,
        d_model: d_model as u32,
        proj,
    }
}

#[test]
fn v10_mtp_roundtrip_standalone_and_all_pillars_joint() {
    use crate::model::{forward_step_exact_with, UorlV2State};
    use crate::p3_csr_distill::build_csr_readout_from_vocab;
    use crate::p3c_mtp_rlvr::{mtp_draft_tokens_exact, mtp_trailer_bytes};
    use crate::SpeakerPhase;

    // 1. Standalone E8 + V10_FLAG_MTP (also checks bit-2-OFF bytes stay untouched)
    let m_off = mode_fixture(10);
    let bytes_off = m_off.to_bytes().unwrap();
    let mut m_mtp = m_off.clone();
    let ro_dim = m_mtp.base.header.ro_dim as usize;
    let d_model = m_mtp.base.header.d_model as usize;
    let mtp = fixture_mtp(ro_dim, d_model, 3, 0x3C3C_0001);
    let expected_mtp_len = mtp_trailer_bytes(3, ro_dim, d_model);
    assert_eq!(mtp.trailer_bytes(), expected_mtp_len);
    m_mtp.base.mtp = Some(mtp);

    let bytes_on = m_mtp.to_bytes().unwrap();
    let ext_off = UorlV10Ext::from_bytes(bytes_off[64..128].try_into().unwrap());
    let ext_on = UorlV10Ext::from_bytes(bytes_on[64..128].try_into().unwrap());
    assert_eq!(ext_off.flags & V10_FLAG_MTP, 0);
    assert_ne!(ext_on.flags & V10_FLAG_MTP, 0);
    assert_eq!(ext_on.body_bytes, ext_off.body_bytes + expected_mtp_len as u64);

    let restored = UorlV10Model::from_bytes(&bytes_on).unwrap();
    assert_same(&m_mtp, &restored);
    assert_eq!(m_mtp.parity_probe(), restored.parity_probe());

    // 2. Full ALL-pillar joint stack: Tile4 + MoE 2I×2I + S3Primary + Stage3B + CSR + MTP + mem_mode=10
    let base_s3p = s3_primary_fixture(2, 0x533C_3C2D, true);
    let mut m_joint = tile4_fixture(base_s3p, 16, true, 0x533C_3C02);
    let csr_joint = build_csr_readout_from_vocab(
        &m_joint.base.vocab_rows,
        &m_joint.base.vocab_bias_q8,
        4,
        0xC5A0_3C02,
    )
    .unwrap();
    m_joint.base.csr_readout = Some(csr_joint);
    let mtp_joint = fixture_mtp(
        m_joint.base.header.ro_dim as usize,
        m_joint.base.header.d_model as usize,
        3,
        0x3C3C_9999,
    );
    m_joint.base.mtp = Some(mtp_joint);

    let bytes_joint = m_joint.to_bytes().unwrap();
    let ext_joint = UorlV10Ext::from_bytes(bytes_joint[64..128].try_into().unwrap());
    assert_eq!(ext_joint.weight_code, V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    assert_ne!(ext_joint.flags & V10_FLAG_MTP, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_CSR_READOUT, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_MOE_2I2I, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_S3_PRIMARY, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_STAGE3B, 0);
    assert_ne!(ext_joint.flags & V10_FLAG_MEM_MODE, 0);

    let restored_joint = UorlV10Model::from_bytes(&bytes_joint).unwrap();
    assert_same(&m_joint, &restored_joint);
    assert_eq!(m_joint.parity_probe(), restored_joint.parity_probe());

    // Exact draft-token parity on restored joint model
    let mut s_orig = UorlV2State::new(&m_joint.base.header);
    let mut s_rest = UorlV2State::new(&restored_joint.base.header);
    let _ = forward_step_exact_with(
        &m_joint.base,
        &V10RoutedExperts(&m_joint),
        &mut s_orig,
        3,
        SpeakerPhase::User,
        false,
    );
    let _ = forward_step_exact_with(
        &restored_joint.base,
        &V10RoutedExperts(&restored_joint),
        &mut s_rest,
        3,
        SpeakerPhase::User,
        false,
    );
    assert_eq!(
        mtp_draft_tokens_exact(&m_joint.base, &s_orig),
        mtp_draft_tokens_exact(&restored_joint.base, &s_rest)
    );
}

#[test]
fn v10_mtp_rejects_bad_headers_and_truncated_trailer() {
    let mut m = mode_fixture(10);
    let ro_dim = m.base.header.ro_dim as usize;
    let d_model = m.base.header.d_model as usize;
    let mtp = fixture_mtp(ro_dim, d_model, 3, 0xBAD0_3C00);
    let mtp_len = mtp.trailer_bytes() as u64;
    m.base.mtp = Some(mtp);
    let bytes = m.to_bytes().unwrap();
    let (_ext, lay) = layout_of(&bytes);
    let mtp_start = (lay.body_offset + lay.body_bytes - mtp_len) as usize;

    // 1. Corrupt mtp.version != 1
    let mut b_ver = bytes.clone();
    b_ver[mtp_start..mtp_start + 4].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_ver),
        Err(V10Error::BadExtField {
            field: "mtp.version",
            value: 2
        })
    ));

    // 2. Corrupt mtp.num_heads = 5 (out of 1..=4)
    let mut b_nh5 = bytes.clone();
    b_nh5[mtp_start + 4..mtp_start + 8].copy_from_slice(&5u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_nh5),
        Err(V10Error::BadExtField {
            field: "mtp.num_heads",
            value: 5
        })
    ));

    // 3. Corrupt mtp.num_heads = 0
    let mut b_nh0 = bytes.clone();
    b_nh0[mtp_start + 4..mtp_start + 8].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_nh0),
        Err(V10Error::BadExtField {
            field: "mtp.num_heads",
            value: 0
        })
    ));

    // 4. Corrupt mtp.ro_dim mismatch
    let mut b_ro = bytes;
    b_ro[mtp_start + 8..mtp_start + 12].copy_from_slice(&((ro_dim as u32) + 64).to_le_bytes());
    assert!(matches!(
        UorlV10Model::from_bytes(&b_ro),
        Err(V10Error::BadExtField {
            field: "mtp.ro_dim",
            ..
        })
    ));
}

#[test]
fn d2048_nh32_sinter512_round_trips_and_steps_deterministically() {
    use crate::hopf2i::Hopf2IGroupAlgebra;
    use crate::model::{default_v5_ro_dim, default_v5_shared_inter, UorlV2State};
    use crate::p3_csr_distill::build_csr_readout_from_vocab;
    use crate::p3c_mtp_rlvr::MtpParams;
    use crate::s3_harmonics::{
        S3HarmonicTable, S3PrimaryBlockParams, S3PrimaryParams, NUM_2I_CLASSES,
        S3_PRIMARY_DEFAULT_COUPLING_K_Q15, S3_PRIMARY_VERSION, S3_PRIMARY_WINDOW,
    };
    use crate::weight_codes::Hopf2ICodebook;
    use crate::{SpeakerPhase, TernaryBitPlaneMatrix, TIER_QWEN4_2048};

    let mut cfg = TIER_QWEN4_2048;
    cfg.num_blocks = 1;
    cfg.num_experts = 4;
    cfg.expert_inter = 64;
    cfg.vocab_size = 256;
    assert_eq!(default_v5_shared_inter(&cfg), 512);
    assert_eq!(default_v5_ro_dim(&cfg), 256);

    let mut m = fixture(cfg, 0x2048_3201, false, None);
    let d = m.base.header.d_model as usize;
    let nh = m.base.header.num_heads as usize;
    let s_inter = m.base.header.shared_inter as usize;
    let ro_dim = m.base.header.ro_dim as usize;
    let shm = 16usize;
    assert_eq!((d, nh, s_inter, ro_dim), (2048, 32, 512, 256));

    m.base.to_v11c(0x2048_3201);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;
    let qk_dim = nh * shm;
    let mut wq = TernaryBitPlaneMatrix::new_deterministic(qk_dim, d, 0x2048_5330);
    wq.row_scale_q15.fill(128);
    m.base.blocks[0].w_attn_q = wq;

    let cb = Hopf2ICodebook::build();
    let alg = Hopf2IGroupAlgebra::build(&cb);
    let harm = S3HarmonicTable::build(&cb, &alg);
    let mut ct_all = Vec::with_capacity(nh * NUM_2I_CLASSES);
    for h in 0..nh {
        let mut g = [0.0f64; NUM_2I_CLASSES];
        g[0] = 0.25;
        g[1] = 0.50;
        g[2] = 0.01 * ((h as f64) - 15.5);
        ct_all.extend_from_slice(&S3PrimaryBlockParams::quantize_class_table_q10(&harm, &g, 8));
    }
    m.base.s3_primary = Some(S3PrimaryParams {
        version: S3_PRIMARY_VERSION,
        window: S3_PRIMARY_WINDOW as u32,
        l_max: 8,
        coupling_k_q15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
        blocks: vec![S3PrimaryBlockParams {
            w_rotor_q15: vec![16i16; nh * 3 * 16],
            omega_head_q15: (0..nh).map(|h| (128 * (h + 1)) as i16).collect(),
            class_table_q10: ct_all,
            gate_s3_q10: vec![102i16; nh],
        }],
    });
    m.base.csr_readout = Some(
        build_csr_readout_from_vocab(&m.base.vocab_rows, &m.base.vocab_bias_q8, 8, 0x2048_C571).unwrap(),
    );
    m.base.mtp = Some(MtpParams {
        version: crate::p3c_mtp_rlvr::MTP_VERSION,
        num_heads: 3,
        ro_dim: ro_dim as u32,
        d_model: d as u32,
        proj: (0..3)
            .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, 0x2048_00F1 ^ (k as u64)))
            .collect(),
    });

    let bytes = m.to_bytes().unwrap();
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.header.d_model, 2048);
    assert_eq!(back.base.header.num_heads, 32);
    assert_eq!(back.base.header.shared_inter, 512);
    assert_eq!(back.base.header.ro_dim, 256);
    assert_eq!(back.parity_probe(), m.parity_probe());

    let mut st1 = UorlV2State::new(&m.base.header);
    let mut st2 = UorlV2State::new(&back.base.header);
    for (i, &tok) in [3u32, 17, 42, 99, 7, 128].iter().enumerate() {
        let ph = if i < 3 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
        let (t1, l1, _) = m.forward_step(&mut st1, tok, ph, false);
        let (t2, l2, _) = back.forward_step(&mut st2, tok, ph, false);
        assert_eq!((t1, l1), (t2, l2));
    }
}

#[test]
fn v10_wigner_d_and_stage3b_cl06_roundtrip_and_checksums() {
    use crate::stage3::{Stage3BCl06FrameSelector, STAGE3B_CL06_BYTES};
    use crate::wigner_d::{
        d1_q15_fnv1a64, d2_q15_fnv1a64, rel_idx_lut_fnv1a32, rel_idx_lut_fnv1a64,
        WignerDParams, WignerDTables, V10_FLAG_WIGNER_D,
    };

    let wt = WignerDTables::global();
    println!(
        "[WIGNER-D-CHECKSUMS] rel_idx_fnv64=0x{:016x} rel_idx_fnv32=0x{:08x} d1_q15_fnv64=0x{:016x} d2_q15_fnv64=0x{:016x}",
        rel_idx_lut_fnv1a64(&wt.rel_idx_lut),
        rel_idx_lut_fnv1a32(&wt.rel_idx_lut),
        d1_q15_fnv1a64(&wt.d1_q15),
        d2_q15_fnv1a64(&wt.d2_q15),
    );

    let mut m = s3_primary_fixture(3, 77, true);
    let nb = m.base.header.num_blocks as usize;
    let nh = m.base.header.num_heads as usize;

    // Missing prerequisites rejected
    let mut m_no_s3 = m.clone();
    m_no_s3.base.s3_primary = None;
    m_no_s3.base.wigner_d = Some(WignerDParams::zeros(nb, nh));
    assert!(m_no_s3.to_bytes().is_err(), "WignerD without s3_primary must fail");
    let mut m_no_s3b = m.clone();
    m_no_s3b.base.stage3b = None;
    m_no_s3b.base.stage3b_cl06 = Some(Stage3BCl06FrameSelector::zeros());
    assert!(m_no_s3b.to_bytes().is_err(), "Stage3BCl06 without stage3b must fail");

    // Full joint roundtrip with s3_primary + stage3b + wigner_d + stage3b_cl06
    let mut wd = WignerDParams::zeros(nb, nh);
    wd.head_mut(0, 0).w1_q12[1] = 300;
    wd.head_mut(0, 0).w1_q12[3] = -300;
    wd.head_mut(0, 0).w2_q12[7] = 200;
    m.base.wigner_d = Some(wd.clone());
    let mut cl06 = Stage3BCl06FrameSelector::zeros();
    for i in 0..16 {
        cl06.w_frame_q8[19 * 16 + i] = 10;
    }
    m.base.stage3b_cl06 = Some(cl06.clone());

    let bytes = m.to_bytes().unwrap();
    assert_ne!(flags_of(&bytes) & V10_FLAG_WIGNER_D, 0);
    assert_ne!(flags_of(&bytes) & V10_FLAG_STAGE3B_CL06, 0);
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert_eq!(back.base.wigner_d.as_ref(), Some(&wd));
    assert_eq!(back.base.stage3b_cl06.as_ref(), Some(&cl06));
    assert_eq!(back.parity_probe(), m.parity_probe());

    // Tamper WignerD header version -> rejected
    let mut bad = bytes.clone();
    let lay_end = (u64::from_le_bytes(bad[96..104].try_into().unwrap())
        + u64::from_le_bytes(bad[104..112].try_into().unwrap())) as usize;
    let wd_off = lay_end - STAGE3B_CL06_BYTES - WignerDParams::trailer_bytes(nb, nh);
    bad[wd_off] ^= 0xFF;
    assert!(UorlV10Model::from_bytes(&bad).is_err());

    // Function preservation: zero WignerD + zero Cl06 selector match absent flags bit-for-bit
    let mut m_zero = m.clone();
    m_zero.base.wigner_d = Some(WignerDParams::zeros(nb, nh));
    m_zero.base.stage3b_cl06 = Some(Stage3BCl06FrameSelector::zeros());
    let mut m_none = m.clone();
    m_none.base.wigner_d = None;
    m_none.base.stage3b_cl06 = None;
    assert_eq!(m_zero.parity_probe(), m_none.parity_probe());
}

#[test]
fn direct_readout_v10_round_trips_skips_ro_proj_and_steps_deterministically() {
    use crate::model::UorlV2State;
    use crate::p3_csr_distill::build_csr_readout_from_vocab;
    use crate::p3c_mtp_rlvr::MtpParams;
    use crate::{SpeakerPhase, TernaryBitPlaneMatrix, TIER_1_5M};

    let mut cfg = TIER_1_5M;
    cfg.num_blocks = 1;
    cfg.num_experts = 4;
    cfg.expert_inter = 64;
    cfg.vocab_size = 256;

    let mut m_off = fixture(cfg, 0xD1EC_7001, false, None);
    let d = m_off.base.header.d_model as usize;
    let ro_dim = d;
    m_off.base.header.ro_dim = ro_dim as u32;
    m_off.base.ro_proj = TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, 0xD1EC_00A0);
    m_off.base.vocab_rows = TernaryBitPlaneMatrix::new_deterministic(256, ro_dim, 0xD1EC_00B0);
    m_off.base.csr_readout = Some(
        build_csr_readout_from_vocab(&m_off.base.vocab_rows, &m_off.base.vocab_bias_q8, 8, 0xD1EC_C571).unwrap(),
    );
    m_off.base.mtp = Some(MtpParams {
        version: crate::p3c_mtp_rlvr::MTP_VERSION,
        num_heads: 3,
        ro_dim: ro_dim as u32,
        d_model: d as u32,
        proj: (0..3)
            .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, 0xD1EC_00F1 ^ (k as u64)))
            .collect(),
    });
    let bytes_off = m_off.to_bytes().unwrap();
    let back_off = UorlV10Model::from_bytes(&bytes_off).unwrap();
    assert!(!back_off.base.direct_readout);
    assert_eq!(back_off.base.ro_proj.rows, ro_dim);

    let mut m_on = m_off.clone();
    m_on.base.direct_readout = true;
    m_on.base.ro_proj = TernaryBitPlaneMatrix {
        rows: 0,
        cols: d,
        words_per_row: (d + 63) / 64,
        pos_bits: Vec::new(),
        neg_bits: Vec::new(),
        row_scale_q15: Vec::new(),
    };
    let bytes_on = m_on.to_bytes().unwrap();
    let ro_proj_bytes = ro_dim * (2 * ((d + 63) / 64) * 8 + 2);
    let body_bytes_off = u64::from_le_bytes(bytes_off[104..112].try_into().unwrap());
    let body_bytes_on = u64::from_le_bytes(bytes_on[104..112].try_into().unwrap());
    assert_eq!(body_bytes_off - body_bytes_on, ro_proj_bytes as u64);

    let back_on = UorlV10Model::from_bytes(&bytes_on).unwrap();
    assert!(back_on.base.direct_readout);
    assert_eq!(back_on.base.ro_proj.rows, 0);
    assert_eq!(back_on.parity_probe(), m_on.parity_probe());

    let mut st1 = UorlV2State::new(&m_on.base.header);
    let mut st2 = UorlV2State::new(&back_on.base.header);
    for (i, &tok) in [1u32, 9, 42, 77, 13, 200].iter().enumerate() {
        let ph = if i < 3 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
        let (t1, l1, _) = m_on.forward_step(&mut st1, tok, ph, false);
        let (t2, l2, _) = back_on.forward_step(&mut st2, tok, ph, false);
        assert_eq!((t1, l1), (t2, l2));
    }

    let mut bad = m_on.clone();
    bad.base.header.ro_dim = (d / 2) as u32;
    assert!(bad.to_bytes().is_err());
}

#[test]
fn direct_readout_d2048_with_csr_and_mtp_round_trips() {
    use crate::hopf2i::Hopf2IGroupAlgebra;
    use crate::model::UorlV2State;
    use crate::p3_csr_distill::build_csr_readout_from_vocab;
    use crate::p3c_mtp_rlvr::MtpParams;
    use crate::s3_harmonics::{
        S3HarmonicTable, S3PrimaryBlockParams, S3PrimaryParams, NUM_2I_CLASSES,
        S3_PRIMARY_DEFAULT_COUPLING_K_Q15, S3_PRIMARY_VERSION, S3_PRIMARY_WINDOW,
    };
    use crate::weight_codes::Hopf2ICodebook;
    use crate::{SpeakerPhase, TernaryBitPlaneMatrix, TIER_QWEN4_2048};

    let mut cfg = TIER_QWEN4_2048;
    cfg.num_blocks = 1;
    cfg.num_experts = 4;
    cfg.expert_inter = 64;
    cfg.vocab_size = 256;

    let mut m = fixture(cfg, 0x2048_D1EC, false, None);
    let d = m.base.header.d_model as usize;
    let nh = m.base.header.num_heads as usize;
    let ro_dim = d;
    let shm = 16usize;
    assert_eq!((d, nh, ro_dim), (2048, 32, 2048));

    m.base.to_v11c(0x2048_D1EC);
    m.base.mem_mode = 10;
    m.mem_mode_recorded = true;
    m.base.header.ro_dim = ro_dim as u32;
    m.base.direct_readout = true;
    m.base.ro_proj = TernaryBitPlaneMatrix {
        rows: 0,
        cols: d,
        words_per_row: (d + 63) / 64,
        pos_bits: Vec::new(),
        neg_bits: Vec::new(),
        row_scale_q15: Vec::new(),
    };
    m.base.vocab_rows = TernaryBitPlaneMatrix::new_deterministic(256, ro_dim, 0x2048_D0B0);
    let mut wq = TernaryBitPlaneMatrix::new_deterministic(nh * shm, d, 0x2048_D330);
    wq.row_scale_q15.fill(128);
    m.base.blocks[0].w_attn_q = wq;

    let cb = Hopf2ICodebook::build();
    let alg = Hopf2IGroupAlgebra::build(&cb);
    let harm = S3HarmonicTable::build(&cb, &alg);
    let mut ct_all = Vec::with_capacity(nh * NUM_2I_CLASSES);
    for h in 0..nh {
        let mut g = [0.0f64; NUM_2I_CLASSES];
        g[0] = 0.25;
        g[1] = 0.50;
        g[2] = 0.01 * ((h as f64) - 15.5);
        ct_all.extend_from_slice(&S3PrimaryBlockParams::quantize_class_table_q10(&harm, &g, 8));
    }
    m.base.s3_primary = Some(S3PrimaryParams {
        version: S3_PRIMARY_VERSION,
        window: S3_PRIMARY_WINDOW as u32,
        l_max: 8,
        coupling_k_q15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
        blocks: vec![S3PrimaryBlockParams {
            w_rotor_q15: vec![16i16; nh * 3 * 16],
            omega_head_q15: (0..nh).map(|h| (128 * (h + 1)) as i16).collect(),
            class_table_q10: ct_all,
            gate_s3_q10: vec![102i16; nh],
        }],
    });
    m.base.csr_readout = Some(
        build_csr_readout_from_vocab(&m.base.vocab_rows, &m.base.vocab_bias_q8, 8, 0x2048_DC57).unwrap(),
    );
    m.base.mtp = Some(MtpParams {
        version: crate::p3c_mtp_rlvr::MTP_VERSION,
        num_heads: 3,
        ro_dim: ro_dim as u32,
        d_model: d as u32,
        proj: (0..3)
            .map(|k| TernaryBitPlaneMatrix::new_deterministic(ro_dim, d, 0x2048_D0F1 ^ (k as u64)))
            .collect(),
    });

    let bytes = m.to_bytes().unwrap();
    let back = UorlV10Model::from_bytes(&bytes).unwrap();
    assert!(back.base.direct_readout);
    assert_eq!(back.base.header.ro_dim, 2048);
    assert_eq!(back.base.header.d_model, 2048);
    assert_eq!(back.parity_probe(), m.parity_probe());

    let mut st1 = UorlV2State::new(&m.base.header);
    let mut st2 = UorlV2State::new(&back.base.header);
    for (i, &tok) in [5u32, 23, 61, 144].iter().enumerate() {
        let ph = if i < 2 { SpeakerPhase::User } else { SpeakerPhase::Assistant };
        let (t1, l1, _) = m.forward_step(&mut st1, tok, ph, false);
        let (t2, l2, _) = back.forward_step(&mut st2, tok, ph, false);
        assert_eq!((t1, l1), (t2, l2));
    }
}
