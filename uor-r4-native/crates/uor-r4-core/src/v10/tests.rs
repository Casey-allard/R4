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
        mem_mode_recorded: false,
    }
}

fn assert_same(a: &UorlV10Model, b: &UorlV10Model) {
    assert_eq!(a.manifest, b.manifest);
    assert_eq!(a.tokenizer, b.tokenizer);
    assert_eq!(a.e8_up, b.e8_up);
    assert_eq!(a.e8_down, b.e8_down);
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
        (4, 4, "flags"),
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
    assert!(matches!(with(1 << 16), Some(V10Error::BadExtField { field: "flags", .. })));
    let mut m = mode_fixture(9);
    m.base.mem_mode = 4;
    assert!(matches!(m.to_bytes(), Err(V10Error::ShapeMismatch(_))));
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
