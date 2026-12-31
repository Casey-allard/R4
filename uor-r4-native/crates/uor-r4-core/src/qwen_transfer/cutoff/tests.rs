use super::{Face, Readout};
use crate::{
    p3_csr_distill::{csr_argmax_vocab_rows_int4, CsrReadoutParams},
    TernaryBitPlaneMatrix,
};

const P: u64 = 0x0000_0000_ffff_ffff;
const N: u64 = 0xffff_ffff_0000_0000;
const POS_A: [u64; 3] = [
    0x0000_0000_0f0f_0f0f,
    0x0000_0000_f0f0_00ff,
    0x0000_0000_3333_cccc,
];
const NEG_A: [u64; 3] = [
    0x0f0f_0f0f_0000_0000,
    0xf0f0_00ff_0000_0000,
    0x3333_cccc_0000_0000,
];

macro_rules! check_iff {
    ($csr:expr, $mat:expr, $bias:expr, $pos:expr, $neg:expr, $tgt:expr) => {{
        let ro = Readout::bind($csr, $mat, $bias).expect("bind");
        let (canon, t) = (
            ro.canonical(),
            ro.targets($pos, $neg, $tgt).expect("targets"),
        );
        let (w8, _) = csr_argmax_vocab_rows_int4($csr, $mat, $bias, $pos, $neg);
        let (w2, _) = csr_argmax_vocab_rows_int4(&canon, $mat, $bias, $pos, $neg);
        assert_eq!(
            t.admission.debt <= 0 && t.ranking.debt <= 0,
            w8 == $tgt && w2 == $tgt
        );
        (t, w8, w2)
    }};
}

macro_rules! tok_score {
    ($mat:expr, $bias:expr, $pos:expr, $neg:expr, $tok:expr) => {{
        let mut cell_tokens = vec![$tok];
        cell_tokens.extend((0..512u32).filter(|&i| i != $tok));
        let (mut cell_offsets, mut cell_bias_q8) = (vec![1u32; 257], vec![0i16; 256]);
        cell_offsets[0] = 0;
        cell_offsets[9..].fill(512);
        cell_bias_q8[..8].fill(100);
        let probe = CsrReadoutParams {
            version: 1,
            num_cells: 256,
            top_k_cells: 8,
            ro_dim: 64,
            centroids: TernaryBitPlaneMatrix::zeros(256, 64),
            cell_bias_q8,
            cell_offsets,
            cell_tokens,
        };
        let (w, s) = csr_argmax_vocab_rows_int4(&probe, $mat, $bias, $pos, $neg);
        assert_eq!(w, $tok);
        i64::from(s)
    }};
}

fn base_csr() -> (CsrReadoutParams, Vec<u32>) {
    let cell_tokens: Vec<u32> = (0..512u32).map(|i| (i * 37 + 19) % 512).collect();
    let (mut cell_offsets, mut home, mut cur) = (Vec::with_capacity(257), vec![0u32; 512], 0u32);
    for c in 0..256u32 {
        cell_offsets.push(cur);
        let len = match c % 4 {
            0 => 0,
            1 => 1,
            2 => 3,
            _ => 4,
        };
        for &tok in &cell_tokens[cur as usize..(cur + len) as usize] {
            home[tok as usize] = c;
        }
        cur += len;
    }
    cell_offsets.push(cur);
    (
        CsrReadoutParams {
            version: 1,
            num_cells: 256,
            top_k_cells: 8,
            ro_dim: 64,
            centroids: TernaryBitPlaneMatrix::zeros(256, 64),
            cell_bias_q8: vec![0; 256],
            cell_offsets,
            cell_tokens,
        },
        home,
    )
}

fn cell_toks(c: &CsrReadoutParams, id: usize) -> &[u32] {
    &c.cell_tokens[c.cell_offsets[id] as usize..c.cell_offsets[id + 1] as usize]
}
fn set_row(m: &mut TernaryBitPlaneMatrix, r: usize, p: u64, n: u64, s: i16) {
    m.pos_bits[r] = p;
    m.neg_bits[r] = n;
    m.row_scale_q15[r] = s;
}

#[test]
fn canonical_clones_params_with_top_k_two() {
    let (mut csr, _) = base_csr();
    set_row(&mut csr.centroids, 3, P, N, 512);
    csr.cell_bias_q8[3] = 77;
    let (mat, bias) = (TernaryBitPlaneMatrix::zeros(512, 64), vec![0; 512]);
    let canon = Readout::bind(&csr, &mat, &bias).expect("bind").canonical();
    assert_eq!((csr.top_k_cells, canon.top_k_cells), (8, 2));
    assert_eq!(
        (canon.version, canon.num_cells, canon.ro_dim),
        (csr.version, csr.num_cells, csr.ro_dim)
    );
    assert_eq!(
        (
            &canon.centroids.pos_bits,
            &canon.centroids.neg_bits,
            &canon.centroids.row_scale_q15
        ),
        (
            &csr.centroids.pos_bits,
            &csr.centroids.neg_bits,
            &csr.centroids.row_scale_q15
        )
    );
    assert_eq!(
        (&canon.cell_bias_q8, &canon.cell_offsets, &canon.cell_tokens),
        (&csr.cell_bias_q8, &csr.cell_offsets, &csr.cell_tokens)
    );
}

#[test]
fn admission_ranks_and_ties() {
    let (mut csr, _) = base_csr();
    let bias = vec![0; 512];
    for (i, c) in [1, 2, 3, 4, 5, 6, 7, 9, 10].into_iter().enumerate() {
        csr.cell_bias_q8[c] = 90 - (i as i16) * 10;
    }
    for (cell, rival, ok) in [
        (1, 3, true),
        (2, 3, true),
        (3, 2, false),
        (9, 2, false),
        (10, 2, false),
    ] {
        let (tgt, mut mat) = (
            cell_toks(&csr, cell)[0],
            TernaryBitPlaneMatrix::zeros(512, 64),
        );
        set_row(&mut mat, tgt as usize, P, N, 20000);
        let (t, _, _) = check_iff!(&csr, &mat, &bias, &POS_A, &NEG_A, tgt);
        assert_eq!(
            (t.admission.wanted, t.admission.rival, t.admission.debt < 0),
            (cell as u32, rival, ok)
        );
    }
    csr.cell_bias_q8[1] = 100;
    csr.cell_bias_q8[2] = 60;
    csr.cell_bias_q8[5] = 80;
    csr.cell_bias_q8[9] = 80;
    for (cell, rival, debt) in [(5, 9, 0), (9, 5, 1)] {
        let (tgt, mut mat) = (
            cell_toks(&csr, cell)[0],
            TernaryBitPlaneMatrix::zeros(512, 64),
        );
        set_row(&mut mat, tgt as usize, P, N, 20000);
        let (t, _, _) = check_iff!(&csr, &mat, &bias, &POS_A, &NEG_A, tgt);
        assert_eq!(
            t.admission,
            Face {
                wanted: cell as u32,
                rival,
                debt
            }
        );
    }
}

#[test]
fn ranking_rivals_ties_and_displaced_extra() {
    let (mut csr, _) = base_csr();
    let (mut mat, bias) = (TernaryBitPlaneMatrix::zeros(512, 64), vec![0; 512]);
    for (i, c) in [2, 1, 3, 4, 5, 6, 7, 9, 10].into_iter().enumerate() {
        csr.cell_bias_q8[c] = 90 - (i as i16) * 10;
    }
    let (a, b) = (cell_toks(&csr, 2)[0], cell_toks(&csr, 2)[1]);
    let ((lo, hi), extra, disp, r9) = (
        if a < b { (a, b) } else { (b, a) },
        cell_toks(&csr, 7)[0],
        cell_toks(&csr, 9)[0],
        cell_toks(&csr, 10)[0],
    );
    set_row(&mut mat, lo as usize, P, N, 12000);
    set_row(&mut mat, hi as usize, P, N, 20000);
    let (t, _, _) = check_iff!(&csr, &mat, &bias, &POS_A, &NEG_A, lo);
    let d_home =
        tok_score!(&mat, &bias, &POS_A, &NEG_A, hi) - tok_score!(&mat, &bias, &POS_A, &NEG_A, lo);
    assert_eq!(
        t.ranking,
        Face {
            wanted: lo,
            rival: hi,
            debt: d_home
        }
    );
    assert!(t.ranking.debt > 0);
    set_row(&mut mat, lo as usize, P, N, 20000);
    for (tgt, riv, debt) in [(lo, hi, 0), (hi, lo, 1)] {
        let (t, _, _) = check_iff!(&csr, &mat, &bias, &POS_A, &NEG_A, tgt);
        assert_eq!(
            t.ranking,
            Face {
                wanted: tgt,
                rival: riv,
                debt
            }
        );
    }
    set_row(&mut mat, hi as usize, 0, 0, 0);
    set_row(&mut mat, extra as usize, P, N, 26000);
    let (t, w8, w2) = check_iff!(&csr, &mat, &bias, &POS_A, &NEG_A, lo);
    let d_ex = tok_score!(&mat, &bias, &POS_A, &NEG_A, extra)
        - tok_score!(&mat, &bias, &POS_A, &NEG_A, lo)
        + i64::from(extra < lo);
    assert_eq!(
        (w2, w8, t.ranking),
        (
            lo,
            extra,
            Face {
                wanted: lo,
                rival: extra,
                debt: d_ex
            }
        )
    );
    let mut mat2 = TernaryBitPlaneMatrix::zeros(512, 64);
    set_row(&mut mat2, disp as usize, P, N, 28000);
    set_row(&mut mat2, r9 as usize, P, N, 20000);
    set_row(&mut mat2, lo as usize, P, N, 12000);
    let (t, w8, _) = check_iff!(&csr, &mat2, &bias, &POS_A, &NEG_A, r9);
    let d_r9 = tok_score!(&mat2, &bias, &POS_A, &NEG_A, lo)
        - tok_score!(&mat2, &bias, &POS_A, &NEG_A, r9)
        + i64::from(lo < r9);
    assert_eq!(
        (w8, t.ranking),
        (
            disp,
            Face {
                wanted: r9,
                rival: lo,
                debt: d_r9
            }
        )
    );
    assert!(t.admission.debt > 0 && t.ranking.debt < 0);
}

#[test]
fn all_targets_match_native_across_two_bitplane_cases() {
    let (mut csr, home) = base_csr();
    let (mut mat, bias) = (TernaryBitPlaneMatrix::zeros(512, 64), vec![0; 512]);
    for c in 0..256 {
        set_row(
            &mut csr.centroids,
            c,
            1u64 << (c % 32),
            1u64 << (32 + (c % 32)),
            ((c % 5) as i16 - 2) * 16,
        );
    }
    for r in 0..512 {
        set_row(
            &mut mat,
            r,
            1u64 << (r % 32),
            1u64 << (32 + (r % 32)),
            ((r % 7) as i16 - 3) * 100,
        );
    }
    let (tok_a, tok_b) = (cell_toks(&csr, 3)[0], cell_toks(&csr, 6)[0]);
    set_row(&mut csr.centroids, 3, P, N, 16000);
    csr.cell_bias_q8[3] = 4000;
    csr.cell_bias_q8[2] = 3000;
    csr.cell_bias_q8[6] = 2000;
    set_row(&mut mat, tok_a as usize, P, N, 24000);
    set_row(&mut mat, tok_b as usize, N, P, 24000);
    let ro = Readout::bind(&csr, &mat, &bias).expect("bind");
    let (canon, mut winners) = (ro.canonical(), [0u32; 2]);
    for (idx, (pos, neg)) in [(POS_A, NEG_A), (NEG_A, POS_A)].into_iter().enumerate() {
        let ((w8, _), (w2, _)) = (
            csr_argmax_vocab_rows_int4(&csr, &mat, &bias, &pos, &neg),
            csr_argmax_vocab_rows_int4(&canon, &mat, &bias, &pos, &neg),
        );
        winners[idx] = w8;
        if idx == 0 {
            assert_eq!(w8, w2);
        }
        for target in 0..512u32 {
            let t = ro.targets(&pos, &neg, target).expect("targets");
            assert_eq!(
                (t.admission.wanted, t.ranking.wanted),
                (home[target as usize], target)
            );
            assert!(t.admission.rival != t.admission.wanted && t.ranking.rival != target);
            assert_eq!(
                t.admission.debt <= 0 && t.ranking.debt <= 0,
                w8 == target && w2 == target
            );
        }
    }
    assert_ne!(winners[0], winners[1]);
}

#[test]
fn invalid_inputs_are_rejected() {
    let ((csr, _), mat, bias) = (
        base_csr(),
        TernaryBitPlaneMatrix::zeros(512, 64),
        vec![0; 512],
    );
    let bad_csrs: [fn(&mut CsrReadoutParams); 8] = [
        |c| c.version = 2,
        |c| c.top_k_cells = 1,
        |c| c.centroids = TernaryBitPlaneMatrix::zeros(255, 64),
        |c| {
            c.cell_bias_q8.pop();
        },
        |c| {
            c.cell_offsets.pop();
        },
        |c| c.cell_offsets[3] = 0,
        |c| c.cell_tokens[1] = c.cell_tokens[0],
        |c| c.cell_tokens[0] = 512,
    ];
    for edit in bad_csrs {
        let (mut c, _) = base_csr();
        edit(&mut c);
        assert!(Readout::bind(&c, &mat, &bias).is_err());
    }
    assert!(
        Readout::bind(&csr, &TernaryBitPlaneMatrix::zeros(511, 64), &bias).is_err()
            && Readout::bind(&csr, &TernaryBitPlaneMatrix::zeros(512, 128), &bias).is_err()
    );
    assert!(Readout::bind(&csr, &mat, &bias[..511]).is_err());
    let ro = Readout::bind(&csr, &mat, &bias).expect("bind");
    let mut overlap = NEG_A;
    overlap[1] |= POS_A[1];
    assert!(
        ro.targets(&POS_A[..2], &NEG_A, 0).is_err() && ro.targets(&POS_A, &NEG_A[..2], 0).is_err()
    );
    assert!(ro.targets(&POS_A, &overlap, 0).is_err() && ro.targets(&POS_A, &NEG_A, 512).is_err());
}

#[test]
fn empty_selected_cells_do_not_get_credit_for_full_scan() {
    let (mut csr, _) = base_csr();
    let mat = TernaryBitPlaneMatrix::zeros(512, 64);
    let bias = vec![0; 512];
    csr.cell_bias_q8[0] = 9;
    csr.cell_bias_q8[4] = 8;
    let r = Readout::bind(&csr, &mat, &bias).unwrap();
    let (winner, _) = csr_argmax_vocab_rows_int4(&r.canonical(), &mat, &bias, &POS_A, &NEG_A);
    assert_eq!(winner, 0);
    assert_eq!(
        r.targets(&POS_A, &NEG_A, winner),
        Err("dense vocabulary fallback")
    );
    csr.cell_bias_q8[1] = 10;
    let r = Readout::bind(&csr, &mat, &bias).unwrap();
    assert_eq!(
        r.targets(&POS_A, &NEG_A, winner).unwrap().selected_rows,
        [1, 16]
    );
}

#[test]
fn serialized_partition_and_cross_plane_signs() {
    let (csr, _) = base_csr();
    let mut mat = TernaryBitPlaneMatrix::zeros(512, 64);
    let bias = vec![0; 512];
    let r = Readout::bind(&csr, &mat, &bias).unwrap();
    let mut bytes = csr.to_bytes();
    bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(r.canonical().to_bytes(), bytes);
    let decoded = CsrReadoutParams::from_bytes(&bytes, 512, 64).unwrap();
    assert_eq!(decoded.to_bytes(), bytes);
    assert!(r.targets(&[0, 1, 0], &[1, 0, 0], 0).is_err());
    mat.pos_bits[511] = 1;
    mat.neg_bits[511] = 1;
    assert!(Readout::bind(&csr, &mat, &bias).is_err());
    mat.neg_bits.pop();
    assert!(Readout::bind(&csr, &mat, &bias).is_err());
}
