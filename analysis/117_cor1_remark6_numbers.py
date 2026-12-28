"""Corollary 1 과 Remark 6 의 숫자와 식의 점검 (재투고본 1차 심사 심1-M5, 심3-5; 2026-12-25).

원고 draft_v12 의 3.6절: Corollary 1 (진술과 Proof) 과 Remark 6 에 적힌 숫자를 다시 계산하고, 진술의 식과 부등식을 수치로 확인한다.
등록 대상이 아니다(사후 계산). 등록 스크립트(experiments/expR1_5_sim.py)는 고치지 않고 import 만 한다 (shapes() 와 상수).

  1. REML 로 고른 lambda 의 반복 중앙값 (Remark 6 (b))
       results/expR1/sim/metrics.csv 의 lam_med; P-spline(PS), 무작위 손실 r = 0, Gaussian noise, 학습 오염 p = 0, mixed anomalies, 크기 2.
  2. C_bias = lambda theta_m' P theta_m / (4 sigma^2) 의 평균 (Remark 6 (c))
       simulation 의 normal curve (생성식 그대로: AMP f + NODE_VAR AMP b; node level 은 t 에 대해 상수라 빠진다), sigma = 1.
  3. 손실 없는 행(모든 칸의 관측 수 c = 창 수)에서 beta_ref^2 / {(1 - 1/T) sigma^2 / c} 의 평균 (Remark 6 (c))
  4. P-spline 의 (H2): 무작위 관측 패턴에서
       c_t Var(mhat_t) <= sigma^2 (관측된 step),   sum_t c_t b_t^2 <= (lambda / 4) theta_m' P theta_m   (Corollary 1 의 Proof)
  5. unit fill 의 정확한 식 (Corollary 1 의 Proof)
       E V_e = (1 - 1/T){sigma^2 nu_c + r^c (1 - r^c) b_ref} + r^2c Var_t(m),  b_ref = g^2 + Var_t(m)
       패턴을 뽑고 noise 는 적분해서 견준다.
  6. 한계에 쓴 부등식 (Corollary 1 의 Proof; 정확한 이항 합)
       nu_c <= 2 / ((1 - r) c),   c r^c <= 1 / (exp(1) ln(1/r)),
       P(c_t = 0 | A2) <= r^c,   E[1/c_t; c_t >= 1 | A2] <= E[1/c_t | c_t >= 1]
  7. simulation 생성식 수준에서 unit fill 의 E V_e (12 nodes x 4 rows, unit-level centre 를 자료에서 추정) 와 저장된 출력의 rmse_empty

사용법: python analysis/117_cor1_remark6_numbers.py [--curves 200000] [--patterns 200000] [--reps 2000]
출력: analysis/out/117_cor1_remark6_numbers.txt
"""
import argparse
import sys
import time
from math import comb, exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import expR1_5_sim as sim  # noqa: E402  (등록 스크립트, 수정하지 않음)
from src.model.pspline import bspline_basis, diff_matrix  # noqa: E402

OUT = ROOT / "analysis" / "out" / "117_cor1_remark6_numbers.txt"
T = K = sim.T
M_NODES, S = sim.M_NODES, sim.S
AMP, NODE_SD, NODE_VAR = sim.AMP, sim.NODE_SD, sim.NODE_VAR
B = bspline_basis(T, K)
D2 = diff_matrix(K, 2)
P = D2.T @ D2
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def nu_c(c, r):
    """E[1/c_t; c_t >= 1], c_t ~ Binomial(c, 1 - r)."""
    return float(sum(comb(c, j) * (1 - r) ** j * r ** (c - j) / j for j in range(1, c + 1)))


def curves(rng, L, n):
    """simulation 의 normal curve 에서 node level 을 뺀 것: AMP f + NODE_VAR AMP b (experiments/expR1_5_sim.py 의 replicate())."""
    return AMP * sim.shapes(rng, L, n) + NODE_VAR * AMP * sim.shapes(rng, L, n)


def roughness(M):
    th = np.linalg.solve(B, M.T).T
    return np.einsum("ij,jk,ik->i", th, P, th)


def full_row_bias(M, lam, c):
    """손실 없는 행, 관측 수 c: bias b = (S_lambda - I) m. 반환: beta^2 (산포), mean_t b_t^2."""
    H = c * B.T @ B + lam * P
    A = B @ np.linalg.solve(H, c * B.T) - np.eye(T)
    bm = M @ A.T
    return ((bm - bm.mean(1, keepdims=True)) ** 2).mean(1), (bm ** 2).mean(1)


# ---------------------------------------------------------------- 1
def part1():
    out("=" * 110)
    out("1. REML-selected lambda: median over replicates of lam_med (results/expR1/sim/metrics.csv)")
    out("   selection: ref = PS, miss = MCAR, r = 0, noise = G, p = 0, atype = mix, mag = 2")
    df = pd.read_csv(ROOT / "results" / "expR1" / "sim" / "metrics.csv", encoding="utf-8-sig")
    ps = df[(df.ref == "PS") & (df.miss == "MCAR") & (df.r == 0.0) & (df.noise == "G") & (df.p == 0.0)
            & (df.atype == "mix") & (df.mag == 2.0)]
    med = {}
    for (L, N), g in ps.groupby(["L", "N"]):
        x = g.lam_med.to_numpy()
        med[(L, int(N))] = float(np.median(x))
        out(f"   profile {L}  windows {int(N):2d}  replicates {len(x):3d}  median {np.median(x):.6g}   quartiles {np.quantile(x, .25):.6g} - {np.quantile(x, .75):.6g}")
    return med


# ---------------------------------------------------------------- 2, 3
def part23(med, n):
    out("=" * 110)
    out(f"2-3. normal curves of the simulation ({n} per profile and seed), sigma = 1, fully observed row with equal counts c = windows")
    out("     C_bias = lambda theta'P theta / 4;  ratio = beta_ref^2 / ((1 - 1/T) / c);  bound/actual = [lambda theta'P theta / (4 c T)] / mean_t b_t^2")
    res = {}
    for seed in (3, 4):
        rng = np.random.default_rng(seed)
        out(f"   seed {seed}")
        for L, cs in (("L1", (3, 5, 10, 20)), ("L2", (10,))):
            M = curves(rng, L, n)
            rough = roughness(M)
            vm = ((M - M.mean(1, keepdims=True)) ** 2).mean()
            out(f"     profile {L}: mean Var_t(m) = {vm:.4f};  mean roughness theta'P theta = {rough.mean():.4f}")
            for c in cs:
                lam = med[(L, c)]
                beta2, msb = full_row_bias(M, lam, c)
                ratio = beta2 / ((1 - 1 / T) / c)
                cb = lam * rough / 4
                bound = lam * rough / (4 * c * T)
                out(f"       windows {c:2d}  lambda {lam:.4f}:  C_bias mean {cb.mean():7.3f} (median {np.median(cb):7.3f}, 5-95 % {np.quantile(cb, .05):.3f}-{np.quantile(cb, .95):.3f})"
                    f"   ratio mean {100 * ratio.mean():6.2f} % (median {100 * np.median(ratio):6.2f} %, 5-95 % {100 * np.quantile(ratio, .05):.2f}-{100 * np.quantile(ratio, .95):.2f} %)"
                    f"   bound/actual {bound.mean() / msb.mean():6.2f}")
                res[(seed, L, c)] = (float(cb.mean()), float(100 * ratio.mean()))
    return res


# ---------------------------------------------------------------- 4
def part4():
    out("=" * 110)
    out("4. P-spline, (H2) on random patterns: c_t Var(mhat_t)/sigma^2 at observed steps, and sum_t c_t b_t^2 / ((lambda/4) theta'P theta)")
    out("   counts c_t ~ Binomial(c, 1 - r) independently; patterns with fewer than 2 observed steps are skipped (A2 with d = 2)")
    rng = np.random.default_rng(41)
    worst_var = worst_bias = 0.0
    n_pat = 0
    n_empty = 0
    M = np.vstack([curves(rng, "L1", 100), curves(rng, "L2", 100)])
    th = np.linalg.solve(B, M.T).T
    rough = np.einsum("ij,jk,ik->i", th, P, th)
    for lam in (1e-3, 1e-2, 0.1, 1.0, 10.0, 1e2, 1e4):
        w_var = w_bias = 0.0
        for c, r in ((1, 0.3), (3, 0.5), (5, 0.5), (5, 0.7), (10, 0.7), (20, 0.9), (10, 0.0)):
            for _ in range(300):
                cnt = rng.binomial(c, 1 - r, T).astype(float)
                if (cnt > 0).sum() < 2:
                    continue
                n_pat += 1
                n_empty += int((cnt == 0).sum())
                H = (B.T * cnt) @ B + lam * P
                Sm = B @ np.linalg.solve(H, B.T)                    # mhat = Sm C ybar
                var = np.einsum("tj,j,tj->t", Sm, cnt, Sm)          # diag(Sm C Sm') with sigma = 1
                obs = cnt > 0
                w_var = max(w_var, float((cnt[obs] * var[obs]).max()))
                bias = M @ ((Sm * cnt) - np.eye(T)).T                # (curves, T)
                lhs = (bias ** 2 * cnt).sum(1)
                w_bias = max(w_bias, float((lhs / (lam * rough / 4)).max()))
        out(f"   lambda {lam:8g}:  max c_t Var(mhat_t) = {w_var:.6f}   max sum c_t b_t^2 / ((lambda/4) theta'P theta) = {w_bias:.6f}")
        worst_var, worst_bias = max(worst_var, w_var), max(worst_bias, w_bias)
    out(f"   patterns used {n_pat} (empty steps in total {n_empty}), curves {len(M)};  largest ratios: variance {worst_var:.6f}, bias {worst_bias:.6f}")
    return worst_var, worst_bias


# ---------------------------------------------------------------- 5
def part5(npat):
    out("=" * 110)
    out(f"5. unit fill with a fixed fill value: exact formula against sampled patterns ({npat} rows per case, noise integrated out), sigma = 1")
    out("   new = (1 - 1/T){nu_c + p(1 - p)(g^2 + Var_t(m))} + p^2 Var_t(m), p = r^c  (draft_v12, Proof of Corollary 1)")
    out("   v11 formula = (1 - 1/T)/c + p g^2  (Corollary 1 of draft_v11 with a_ref = 1 - 1/T, b_ref = g^2, beta_ref = 0)")
    rng = np.random.default_rng(20261225)
    t = np.arange(T)
    profiles = {
        "flat": np.zeros(T),
        "sine amp 2, phase 0.7": 2 * np.sin(2 * np.pi * t / T + 0.7),
        "sine amp 1 + 3 cycles amp 0.5": np.sin(2 * np.pi * t / T + 0.2) + 0.5 * np.sin(6 * np.pi * t / T + 1.1),
        "linear trend -1.5..1.5": np.linspace(-1.5, 1.5, T),
    }
    conds = [(3, 0.5), (5, 0.5), (5, 0.7), (10, 0.7), (3, 0.3), (20, 0.9)]
    worst = 0.0
    out(f"   {'profile':30s} {'g':>4s} {'c':>3s} {'r':>4s} {'sampled':>10s} {'se':>8s} {'new':>10s} {'(MC-new)/se':>12s} {'v11 formula':>12s} {'v11/MC':>7s}")
    for name, m in profiles.items():
        vm = float(((m - m.mean()) ** 2).mean())
        for g in (0.0, 1.0, 2.0):
            for c, r in conds:
                cnt = rng.binomial(c, 1 - r, size=(npat, T))
                emp = cnt == 0
                v = np.where(emp, 0.0, 1.0 / np.maximum(cnt, 1))
                mu = np.where(emp, (g + m.mean()) - m[None, :], 0.0)
                val = (1 - 1 / T) * v.mean(1) + ((mu - mu.mean(1, keepdims=True)) ** 2).mean(1)
                mc, se = float(val.mean()), float(val.std(ddof=1) / np.sqrt(npat))
                p = r ** c
                new = (1 - 1 / T) * (nu_c(c, r) + p * (1 - p) * (g * g + vm)) + p * p * vm
                old = (1 - 1 / T) / c + p * g * g
                z = (mc - new) / se
                worst = max(worst, abs(z))
                if (c, r) in ((5, 0.7), (3, 0.5)):
                    out(f"   {name:30s} {g:4.1f} {c:3d} {r:4.1f} {mc:10.5f} {se:8.5f} {new:10.5f} {z:12.2f} {old:12.5f} {old / mc:7.3f}")
    out(f"   largest |sampled - new| / se over {len(profiles) * 3 * len(conds)} cases: {worst:.2f}")
    return worst


# ---------------------------------------------------------------- 6
def part6():
    out("=" * 110)
    out("6. inequalities used for the bound of item 1 (exact binomial sums)")

    def tail(n, q, k):
        return float(sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(max(k, 0), n + 1)))

    w_nu = w_cr = w_p = w_inv = 0.0
    ncase = 0
    for c in list(range(1, 31)) + [40, 60, 100]:
        for r in (0.05, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            p = r ** c
            nu = nu_c(c, r)
            w_nu = max(w_nu, nu / (2 / ((1 - r) * c)))
            w_cr = max(w_cr, c * p / (1 / (exp(1) * log(1 / r))))
            inv_given_obs = nu / (1 - p)
            for tt in (4, 8, 12, 24):
                for d in (1, 2, 3):
                    pa2 = tail(tt, 1 - p, d)
                    if pa2 <= 0:
                        continue
                    w_p = max(w_p, (p * tail(tt - 1, 1 - p, d) / pa2) / p)
                    w_inv = max(w_inv, (nu * tail(tt - 1, 1 - p, d - 1) / pa2) / inv_given_obs)
                    ncase += 1
    out(f"   max nu_c / (2/((1-r)c)) = {w_nu:.6f};   max c r^c / (1/(e ln(1/r))) = {w_cr:.6f}")
    out(f"   conditional on A2 ({ncase} cases, T in 4, 8, 12, 24 and d in 1, 2, 3):  max P(c_t = 0 | A2) / r^c = {w_p:.6f};"
        f"  max E[1/c_t; c_t >= 1 | A2] / E[1/c_t | c_t >= 1] = {w_inv:.6f}")
    return max(w_nu, w_cr, w_p, w_inv)


# ---------------------------------------------------------------- 7
def part7(nrep):
    out("=" * 110)
    out(f"7. unit fill at the level of the simulation generator ({M_NODES} nodes x {S} rows, level SD {NODE_SD:g}, curve = {AMP:g} f + {NODE_VAR * AMP:g} b;"
        f" unit-level centre estimated from the training data; {nrep} units per case)")
    out("   E V_e by brute force against the formula with each row's own g and Var_t(m) (fill value treated as fixed)")
    rng = np.random.default_rng(20261226)
    for L, N, r in (("L1", 5, 0.5), ("L1", 3, 0.7), ("L1", 10, 0.7), ("L0", 5, 0.7), ("L2", 10, 0.7)):
        sums = np.zeros(5)
        sq_emp = 0.0
        n_emp = 0.0
        for _ in range(nrep):
            a = rng.normal(0.0, NODE_SD, (M_NODES, S))
            f = sim.shapes(rng, L, S)
            b = sim.shapes(rng, L, M_NODES * S).reshape(M_NODES, S, T)
            m = a[..., None] + AMP * f[None] + NODE_VAR * AMP * b
            y = m[:, None] + rng.standard_normal((M_NODES, N, S, T))
            keep = rng.random(y.shape) >= r
            cen = (y * keep).sum((0, 1, 3)) / np.maximum(keep.sum((0, 1, 3)), 1)      # (S,) unit-level training mean of the row
            cnt = keep.sum(1)
            mhat = np.where(cnt > 0, (y * keep).sum(1) / np.maximum(cnt, 1), cen[None, :, None])
            e = mhat - m
            ve = ((e - e.mean(2, keepdims=True)) ** 2).mean(2)
            msq = ((cen[None, :, None] - m) ** 2).mean(2)                               # g^2 + Var_t(m) per row
            vm = ((m - m.mean(2, keepdims=True)) ** 2).mean(2)
            p = r ** N
            nu = nu_c(N, r)
            new = (1 - 1 / T) * (nu + p * (1 - p) * msq) + p * p * vm
            old = (1 - 1 / T) * (nu + p * (1 - p) * (msq - vm))
            sums += np.array([ve.mean(), new.mean(), old.mean(), (msq - vm).mean(), vm.mean()])
            emp = cnt == 0
            sq_emp += float((e[emp] ** 2).sum())
            n_emp += float(emp.sum())
        ve_mc, new, old, g2, vm = sums / nrep
        out(f"   {L} windows {N:2d} r {r}:  brute force {ve_mc:.4f}   formula {new:.4f} ({new / ve_mc - 1:+.2%})   with g^2 only {old:.4f} ({old / ve_mc - 1:+.2%})"
            f"   | mean g^2 {g2:.3f}, mean Var_t(m) {vm:.3f}, sum {g2 + vm:.3f}; mean squared error at empty cells {sq_emp / max(n_emp, 1.0):.3f}")
    out(f"   generator value: E g^2 = NODE_SD^2 (1 - 1/M) = {NODE_SD ** 2 * (1 - 1 / M_NODES):.4f}")
    out("   stored simulation output: rmse_empty of the cell mean with unit fill (CG), Gaussian noise, random loss, replicates with empty fraction >= 0.02")
    for rel in ("results/expR1/sim/metrics.csv", "results/expR3/sim/metrics.csv"):
        df = pd.read_csv(ROOT / rel, encoding="utf-8-sig")
        sub = df[(df.ref == "CG") & (df.miss == "MCAR") & (df.r > 0) & (df.p == 0.0) & (df.noise == "G") & (df.empty_frac >= 0.02)]
        for (L, N, r, at, mag), gdf in sub.groupby(["L", "N", "r", "atype", "mag"]):
            x = gdf.rmse_empty.to_numpy()
            okx = np.isfinite(x)
            w = gdf.empty_frac.to_numpy()[okx]
            x = x[okx]
            msq = float(np.sum(w * x ** 2) / np.sum(w))
            out(f"   {rel.split('/')[1]} {L} windows {int(N):2d} r {r} {at} size {mag:g}: replicates {len(x)}, empty fraction {gdf.empty_frac.mean():.4f},"
                f" mean squared error at empty cells {msq:.3f} (root {np.sqrt(msq):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", type=int, default=200000)
    ap.add_argument("--patterns", type=int, default=200000)
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    out("Corollary 1 and Remark 6 (draft_v12, Section 3.6): numbers and numerical checks")
    med = part1()
    res = part23(med, args.curves)
    w_var, w_bias = part4()
    w5 = part5(args.patterns)
    w6 = part6()
    part7(args.reps)

    out("=" * 110)
    out("Values written in the manuscript (Remark 6) against the values above")
    checks = []
    ms_lam = {3: "1.02", 5: "1.08", 10: "1.17", 20: "1.28"}
    for n_win, s in ms_lam.items():
        v = med[("L1", n_win)]
        checks.append((f"{v:.2f}" == s, f"median lambda, smooth profile, {n_win} windows: {v:.4f} -> manuscript {s}"))
    checks.append((med[("L0", 10)] > 1e7, f"median lambda, flat profile, 10 windows: {med[('L0', 10)]:.3g} -> manuscript 'above 10^7'"))
    checks.append((f"{med[('L2', 10)]:.3f}" == "0.105", f"median lambda, rough profile, 10 windows: {med[('L2', 10)]:.4f} -> manuscript 0.105"))
    ms_ratio = {("L1", 3): "3.7", ("L1", 5): "3.2", ("L1", 10): "2.6", ("L1", 20): "2.2", ("L2", 10): "33"}
    for (L, c), s in ms_ratio.items():
        vals = [res[(seed, L, c)][1] for seed in (3, 4)]
        fmt = "{:.0f}" if L == "L2" else "{:.1f}"
        checks.append((all(fmt.format(v) == s for v in vals), f"beta_ref^2 ratio, {L}, {c} windows: {vals[0]:.2f} %, {vals[1]:.2f} % (two seeds) -> manuscript {s} %"))
    cb_smooth = [res[(seed, "L1", c)][0] for seed in (3, 4) for c in (3, 5, 10, 20)]
    cb_rough = [res[(seed, "L2", 10)][0] for seed in (3, 4)]
    checks.append((0.5 <= min(cb_smooth) and max(cb_smooth) < 1.5, f"C_bias, smooth profile: {min(cb_smooth):.2f}-{max(cb_smooth):.2f} over 3-20 windows -> manuscript 'about 1'"))
    checks.append((15 <= min(cb_rough) and max(cb_rough) < 25, f"C_bias, rough profile, 10 windows: {min(cb_rough):.1f}-{max(cb_rough):.1f} -> manuscript 'about 20'"))
    checks.append((w_var <= 1 + 1e-9 and w_bias <= 1 + 1e-9, f"(H2) for the P-spline on random patterns: largest ratios {w_var:.6f} (variance), {w_bias:.6f} (bias) -> at most 1"))
    checks.append((w5 < 4.0, f"unit fill, exact formula: largest |sampled - formula| / se = {w5:.2f}"))
    checks.append((w6 <= 1 + 1e-9, f"inequalities of the bound: largest ratio {w6:.6f} -> at most 1"))
    all_ok = True
    for ok, msg in checks:
        all_ok = all_ok and ok
        out(("   ok    " if ok else "   DIFF  ") + msg)
    out()
    out(f"ALL CHECKS PASSED: {all_ok}   time {time.time() - t0:.0f} s")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
