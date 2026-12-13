#!/usr/bin/env python3
"""CPU reference check of the R4 v8 temporal-mixer carrier backward (uor_r4_gate1.cu, c641a6c).

Ports, in integer arithmetic, pack_rms_int4_kernel's centered RMS norm and hopf_sh_seq_fwd_kernel's
carrier update (conv ±512, mix ±512, v ±2048, k/q ±256 clamps), chains 2 blocks
[N1 -> mixer -> N2 -> + fixed residual], and compares directional central finite differences of
L = sum(g * carrier_out / 256) against four analytic backwards:
  v19            : hopf_sh_seq_bwd_kernel as written (conv factor 0.5, no clamp masks) + norm scale from the
                   normed output (= 1)
  v19+norm       : same mixer backward, norm backward scaled by 256 / rms(norm input)
  exact          : conv factor 1.0 and zero derivative where a forward clamp saturates (proposed kernel)
  exact+norm     : both
The rotor -> spherical-harmonic path is switched off (w_rotor = 0, w_sh_k = w_sh_q = 0) because the
trainer has no backward through it by design; q/k/v are fixed inputs (in the trainer they come through
int4 straight-through projections, which finite differences cannot check).
"""
import math
import sys

import numpy as np

DECAY = [128, 176, 208, 224, 236, 244, 250, 254]
M = 8  # SH_MODES


def trunc_div(a, b):
    return np.trunc(a / b).astype(np.int64) if np.ndim(a) else int(a / b)


def norm_fwd(x):
    """pack_rms_int4_kernel: returns (xn, rms_int). x: int64 [N, d]."""
    d = x.shape[1]
    s = x.sum(axis=1)
    mean = np.array([int(v / d) if v >= 0 else -int(-v // d) for v in s], dtype=np.int64)  # C truncation
    xc = x - mean[:, None]
    msq = (xc * xc).sum(axis=1) // d + 64
    rms = np.array([max(1, math.isqrt(int(v))) for v in msq], dtype=np.int64)
    inv = (256 << 16) // rms
    xn = np.clip((xc * inv[:, None]) >> 16, -2048, 2047)
    return xn, rms


def norm_bwd(y_out, g, in_rms=None):
    """centered_rmsnorm_bwd_kernel (vecs = normed output). in_rms -> scale 256/in_rms (proposed)."""
    d = y_out.shape[1]
    yf = y_out.astype(np.float64)
    c = yf - yf.mean(axis=1, keepdims=True)
    rms = np.sqrt((c * c).mean(axis=1, keepdims=True) + 64.0)
    y = c / np.maximum(rms, 1.0)
    gc = g - g.mean(axis=1, keepdims=True)
    dot = (gc * y).sum(axis=1, keepdims=True) / d
    if in_rms is None:
        scale = np.clip(256.0 / np.maximum(rms, 1.0), 0.25, 2.0)
    else:
        scale = np.clip(256.0 / in_rms[:, None].astype(np.float64), 1 / 16, 16)
    return np.clip((gc - dot * y) * scale, -4, 4)


def mixer_fwd(xn, qin, kin, vin, wconv, wout, B, T, d, nh):
    """hopf_sh_seq_fwd_kernel carrier update with ks = qs = 0. xn [B,T,d]; qin/kin [B,T,nh*M]; vin [B,T,d]."""
    dh = d // nh
    head = np.arange(d) // dh
    didx = [((h * 2 + 1) & 7) if nh <= 4 else (h & 7) for h in head]
    decay = np.array([DECAY[i] for i in didx], dtype=np.int64)
    out = np.zeros((B, T, d), dtype=np.int64)
    kv_all = np.clip(kin, -256, 256)
    qv_all = np.clip(qin, -256, 256)
    hmem = np.zeros((B, d, M), dtype=np.int64)
    hsave = np.zeros((B, T, d, M), dtype=np.int64)
    ch = [np.zeros((B, d), dtype=np.int64) for _ in range(3)]
    for t in range(T):
        x0 = xn[:, t, :]
        v0 = np.clip(vin[:, t, :], -2048, 2048)
        acc = x0 * wconv[0] + ch[0] * wconv[1] + ch[1] * wconv[2] + ch[2] * wconv[3]
        conv = np.clip(acc >> 10, -512, 512)
        ch = [x0.copy(), ch[0], ch[1]]
        kv = kv_all[:, t, :].reshape(B, nh, M)[:, head, :]  # [B, d, M]
        qv = qv_all[:, t, :].reshape(B, nh, M)[:, head, :]
        dec = (hmem * decay[None, :, None]) >> 8
        beta = np.abs(kv)
        wr = (kv * v0[:, :, None]) >> 6
        nxt = np.clip(((dec * (256 - beta)) >> 8) + wr, -16384, 16384)
        hmem = nxt
        hsave[:, t] = nxt
        a = ((qv * nxt) >> 12).sum(axis=2)
        mix = np.clip((a * wout[None, :]) >> 10, -512, 512)
        out[:, t, :] = np.clip(x0 + conv + mix, -32767, 32767)
    return out, kv_all, qv_all, hsave


def mixer_bwd(xn, vin, kv_all, qv_all, hsave, wconv, wout, dcar, B, T, d, nh, exact):
    """hopf_sh_seq_bwd_kernel (exact=False) or the proposed exact kernel (exact=True), float64."""
    dh = d // nh
    head = np.arange(d) // dh
    didx = [((h * 2 + 1) & 7) if nh <= 4 else (h & 7) for h in head]
    decay_f = np.array([DECAY[i] for i in didx], dtype=np.float64) / 256.0
    wout_f = wout / 1024.0
    wc = [w / 1024.0 for w in wconv]
    inv_sqrt_dh = 1.0 / math.sqrt(dh)
    dhmem = np.zeros((B, d, M))
    gw = [np.zeros(d) for _ in range(4)]
    lag = [np.zeros((B, d)) for _ in range(3)]
    g_wout = np.zeros(d)
    d_in = np.zeros((B, T, d))
    dq_out = np.zeros((B, T, nh * M))
    dk_out = np.zeros((B, T, nh * M))
    dv_out = np.zeros((B, T, d))
    for t in range(T - 1, -1, -1):
        xi = [xn[:, t - k, :] if t - k >= 0 else np.zeros((B, d), dtype=np.int64) for k in range(4)]
        val = xi[0] / 256.0
        v_raw = vin[:, t, :]
        val_v = np.clip(v_raw / 256.0, -8, 8)
        km = kv_all[:, t, :].reshape(B, nh, M)[:, head, :] / 256.0
        qm = qv_all[:, t, :].reshape(B, nh, M)[:, head, :] / 256.0
        hm = hsave[:, t] / 1024.0
        hm_prev = hsave[:, t - 1] / 1024.0 if t > 0 else np.zeros_like(hm)
        dc = dcar[:, t, :]
        if exact:
            acc_i = sum(xi[k] * wconv[k] for k in range(4))
            conv_live = np.abs(acc_i >> 10) <= 512
            qv_i = qv_all[:, t, :].reshape(B, nh, M)[:, head, :]
            a_i = ((qv_i * hsave[:, t]) >> 12).sum(axis=2)
            mix_live = np.abs((a_i * wout[None, :]) >> 10) <= 512
            dcc = np.where(conv_live, dc, 0.0)
            dcm = np.where(mix_live, dc, 0.0)
            conv_factor = 1.0
        else:
            dcc = dc
            dcm = dc
            conv_factor = 0.5
        for k in range(4):
            gw[k] += (dcc * (xi[k] / 256.0)).sum(axis=0)
        d_from_conv = dcc * wc[0] + lag[0]
        lag = [lag[1] + dcc * wc[1], lag[2] + dcc * wc[2], dcc * wc[3]]
        acc_read = (qm * hm).sum(axis=2)
        d_acc = (dcm * wout_f[None, :] * 0.25)[:, :, None]
        d_qm = d_acc * hm
        dhmem = np.clip(dhmem + d_acc * qm, -4, 4)
        ks = np.sign(km)
        d_km = dhmem * (val_v[:, :, None] - ks * decay_f[None, :, None] * hm_prev)
        d_val_v = (dhmem * km).sum(axis=2)
        dhmem = dhmem * decay_f[None, :, None] * (1 - np.abs(km))
        # sum over channels of each head
        sdq = d_qm.reshape(B, nh, dh, M).sum(axis=2).reshape(B, nh * M) * inv_sqrt_dh
        sdk = d_km.reshape(B, nh, dh, M).sum(axis=2).reshape(B, nh * M) * inv_sqrt_dh
        sdq = np.clip(sdq, -4, 4)
        sdk = np.clip(sdk, -4, 4)
        if exact:
            sdq = np.where(np.abs(qv_all[:, t, :]) < 256, sdq, 0.0)
            sdk = np.where(np.abs(kv_all[:, t, :]) < 256, sdk, 0.0)
            d_val_v = np.where(np.abs(v_raw) <= 2048, d_val_v, 0.0)
        dq_out[:, t] = sdq
        dk_out[:, t] = sdk
        if exact:  # d mix_f / d wout_f = acc_int / 256: the integer read the forward actually used
            g_wout += (dcm * a_i / 256.0).sum(axis=0)
        else:
            g_wout += (dcm * 0.25 * acc_read).sum(axis=0)
        dv_out[:, t] = np.clip(d_val_v, -4, 4)
        d_in[:, t] = np.clip(dc + d_from_conv * conv_factor, -4, 4)
    return d_in, dq_out, dk_out, dv_out, np.stack(gw), g_wout


class Chain:
    def __init__(self, rng, B, T, d, nh, scenario):
        self.B, self.T, self.d, self.nh = B, T, d, nh
        self.blocks = []
        sat = scenario == "saturated"
        for _ in range(2):
            if sat:  # resembles the v19 control near step 5,000: top block w_conv at its 2.0 cap
                wconv = np.stack([rng.integers(900, 2049, d), rng.integers(-300, 700, d),
                                  rng.integers(-300, 500, d), rng.integers(-200, 400, d)]).astype(np.int64)
                wout = rng.integers(900, 1800, d).astype(np.int64)
                vin = (rng.standard_normal((B, T, d)) * 1400).astype(np.int64)
                kin = (rng.standard_normal((B, T, nh * M)) * 170).astype(np.int64)
                qin = (rng.standard_normal((B, T, nh * M)) * 170).astype(np.int64)
            else:
                wconv = (rng.standard_normal((4, d)) * 150).astype(np.int64)
                wout = rng.integers(300, 900, d).astype(np.int64)
                vin = (rng.standard_normal((B, T, d)) * 300).astype(np.int64)
                kin = (rng.standard_normal((B, T, nh * M)) * 60).astype(np.int64)
                qin = (rng.standard_normal((B, T, nh * M)) * 60).astype(np.int64)
            resid = (rng.standard_normal((B, T, d)) * 120).astype(np.int64)  # stands in for the expert add
            self.blocks.append(dict(wconv=wconv, wout=wout, vin=vin, kin=kin, qin=qin, resid=resid))
        self.x0 = (rng.standard_normal((B, T, d)) * 140).astype(np.int64)  # embedding rms ~140
        self.g = rng.standard_normal((B, T, d)) * 0.05

    def forward(self, x, override=None):
        B, T, d, nh = self.B, self.T, self.d, self.nh
        tape = []
        for bi, blk in enumerate(self.blocks):
            p = dict(blk)
            if override and override[0] == bi:
                p[override[1]] = override[2]
            xn, rms_pre = norm_fwd(x.reshape(B * T, d))
            xn = xn.reshape(B, T, d)
            car, kv, qv, hs = mixer_fwd(xn, p["qin"], p["kin"], p["vin"], p["wconv"], p["wout"], B, T, d, nh)
            y, rms_mid = norm_fwd(car.reshape(B * T, d))
            tape.append(dict(xn=xn, rms_pre=rms_pre, car=car, kv=kv, qv=qv, hs=hs, y=y, rms_mid=rms_mid, p=p))
            x = y.reshape(B, T, d) + p["resid"]
        return x, tape

    def loss(self, x, override=None):
        out, _ = self.forward(x, override)
        return float((self.g * out / 256.0).sum())

    def backward(self, tape, exact, true_norm):
        B, T, d, nh = self.B, self.T, self.d, self.nh
        dd = self.g.copy()
        grads = [None, None]
        stats = []
        for bi in (1, 0):
            tp = tape[bi]
            p = tp["p"]
            dd = norm_bwd(tp["y"], dd.reshape(B * T, d), tp["rms_mid"] if true_norm else None).reshape(B, T, d)
            rms_in = np.sqrt((dd ** 2).mean())
            d_in, dq, dk, dv, gw, gwo = mixer_bwd(tp["xn"], p["vin"], tp["kv"], tp["qv"], tp["hs"], p["wconv"],
                                                  p["wout"], dd, B, T, d, nh, exact)
            stats.append((bi, rms_in, np.sqrt((d_in ** 2).mean())))
            dd = norm_bwd(tp["xn"].reshape(B * T, d), d_in.reshape(B * T, d),
                          tp["rms_pre"] if true_norm else None).reshape(B, T, d)
            grads[bi] = dict(wconv=gw, wout=gwo, vin=dv, kin=dk, qin=dq)
        return dd, grads, stats


def saturation(chain, tape):
    rows = []
    for bi, tp in enumerate(tape):
        p = tp["p"]
        xn = tp["xn"]
        B, T, d = xn.shape
        conv_sat = 0
        for t in range(T):
            xi = [xn[:, t - k, :] if t - k >= 0 else 0 for k in range(4)]
            acc = sum(xi[k] * p["wconv"][k] for k in range(4))
            conv_sat += int((np.abs(acc >> 10) > 512).sum())
        head = np.arange(d) // (d // chain.nh)
        mix_sat = 0
        for t in range(T):
            qv = tp["qv"][:, t, :].reshape(B, chain.nh, M)[:, head, :]
            a = ((qv * tp["hs"][:, t]) >> 12).sum(axis=2)
            mix_sat += int((np.abs((a * p["wout"][None, :]) >> 10) > 512).sum())
        n = B * T * d
        rows.append((bi, 100.0 * conv_sat / n, 100.0 * mix_sat / n,
                     100.0 * (np.abs(p["vin"]) > 2048).mean(), 100.0 * (np.abs(tp["kv"]) >= 256).mean(),
                     100.0 * (np.abs(tp["qv"]) >= 256).mean()))
    return rows


def directional(chain, base_loss_fn, grad_dot_fn, shape, delta, n_dirs, rng):
    a_list, f_list = [], []
    for _ in range(n_dirs):
        u = rng.choice([-1, 1], size=shape).astype(np.int64)
        lp = base_loss_fn(delta * u)
        lm = base_loss_fn(-delta * u)
        f_list.append((lp - lm) / 2.0)
        a_list.append(grad_dot_fn(delta * u))
    a = np.array(a_list)
    f = np.array(f_list)
    slope = float((a * f).sum() / max((f * f).sum(), 1e-30))
    corr = float(np.corrcoef(a, f)[0, 1]) if n_dirs > 2 else float("nan")
    return slope, corr


def main():
    B, T, d, nh = 4, 32, 64, 2
    n_dirs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    for scenario in ("unsaturated", "saturated"):
        rng = np.random.default_rng(7)
        ch = Chain(rng, B, T, d, nh, scenario)
        _, tape = ch.forward(ch.x0)
        print(f"\n=== scenario: {scenario} (B={B} T={T} d={d} heads={nh}) ===")
        for bi, cs, ms, vs, ks, qs in saturation(ch, tape):
            print(f"  block {bi}: conv ±512 sat {cs:5.1f}% | mix ±512 sat {ms:5.1f}% | v ±2048 sat {vs:5.1f}% | k ±256 {ks:5.1f}% | q ±256 {qs:5.1f}%")
        arms = {name: ch.backward(tape, ex, tn) for name, ex, tn in
                (("v19", False, False), ("v19+norm", False, True), ("exact", True, False), ("exact+norm", True, True))}
        checks = [("input carrier", None, None, 8, 1.0 / 256.0)]
        for bi in (0, 1):
            checks += [(f"b{bi} w_conv", bi, "wconv", 8, 1.0 / 1024.0), (f"b{bi} w_sh_out", bi, "wout", 128, 1.0 / 1024.0),
                       (f"b{bi} v_in", bi, "vin", 256, 1.0 / 256.0), (f"b{bi} k_in", bi, "kin", 32, 1.0 / 256.0),
                       (f"b{bi} q_in", bi, "qin", 32, 1.0 / 256.0)]
        print(f"  slope = analytic / finite-difference over {n_dirs} random ±1 directions (1.00 = exact); corr in ()")
        print("  " + "check".ljust(16) + "".join(n.rjust(20) for n in arms))
        for label, bi, key, delta, unit in checks:
            if bi is None:
                shape = ch.x0.shape
                lf = lambda du: ch.loss(ch.x0 + du)
            else:
                base = ch.blocks[bi][key]
                shape = base.shape
                lf = lambda du, bi=bi, key=key, base=base: ch.loss(ch.x0, (bi, key, base + du))
            cells = []
            for name, (dd, grads, _) in arms.items():
                if bi is None:
                    gd = lambda du, dd=dd: float((dd * du * unit).sum())
                else:
                    gk = grads[bi][key]
                    gd = lambda du, gk=gk: float((gk * du * unit).sum())
                drng = np.random.default_rng(11)
                s, c = directional(ch, lf, gd, shape, delta, n_dirs, drng)
                cells.append(f"{s:7.3f} ({c:+.2f})")
            print("  " + label.ljust(16) + "".join(x.rjust(20) for x in cells))
        print("  carrier-grad rms into / out of each mixer (gain):")
        for name, (_, _, stats) in arms.items():
            print("   " + name.ljust(11) + "  ".join(f"b{bi}: {a:.4f}->{b:.4f} ({b / max(a, 1e-30):.2f}x)" for bi, a, b in stats))
    print(f"\n  expected for k_in/q_in in every arm: 1/sqrt(d_head) = {1 / math.sqrt(d // nh):.3f} (fixed damping, not changed)")


if __name__ == "__main__":
    main()
