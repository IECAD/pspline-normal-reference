"""평활 매개변수 λ 를 REML 로 고를 때의 분산 팽창과 1차 보정 (2026-12-23, 재투고본 1차 심사 — 심3-6, 새 계산 E4).

원고 Remark 3 (i) 은 창 5개·손실 50 % 한 조건에서 "REML λ̂ 을 쓰면 경험 분산이 고정 λ 식보다 중앙값 1.11–1.13 배"라고 적었다.
이 스크립트는 같은 설정(행 하나, T = 12, K = T, 2차 차분, L1 모양, 가우스 σ = 1; experiments/expR1_5_sim.py 의 predvar_study)을
창 수 N ∈ {3, 5, 10, 20} × 손실률 r ∈ {0, 0.3, 0.5, 0.7} 로 넓혀 다음을 잰다. 등록 대상이 아니다(사후 계산).

  (A) 분산 비 = Var_emp[ m̂_λ̂(t) ] / mean_draw[ 식(λ̂) ]  — 원고의 통계량을 조건별로. 관측 칸 / 빈 칸.
  (B) E V_e 비 = E V_e(REML, 경험) / mean_draw[ 식(λ̂) ],  V_e = T⁻¹ Σ_t (e_t − ē)²,
      식 = [T⁻¹ tr C − T⁻² 1ᵀC1] + T⁻¹ Σ (b_t − b̄)²,  C = B H⁻¹ A H⁻¹ Bᵀ,  b = B H⁻¹ Bᵀ C_n m − m.
  (C) 1차 보정:  m̂(λ̂) ≈ m̂(λ) + D·(ρ̂ − ρ),  ρ = log λ,  D = ∂m̂/∂ρ = −λ B H⁻¹ P H⁻¹ Bᵀ C_n ȳ.
      보정 분산 = 식(λ̂) + D(λ̂)² · V_ρ,  V_ρ = 2 / ∂²_ρ[−2 ℓ_R,prof] (REML 윤곽 가능도의 관측 정보; 차분으로 계산).
      −2 ℓ_R,prof(ρ) = (n − 2) log( yᵀy − zᵀH⁻¹z ) + log|H| − (K − 2) ρ,  H = BᵀC_nB + λP (+ 구현과 같은 ridge),  z = BᵀC_nȳ.
      함께 본다: (C1) 실현된 ρ̂ 을 넣은 1차 전개 m̂(λ0) + D0(ρ̂ − ρ0) 의 분산이 REML 분산을 얼마나 재현하는가(전개 자체의 정확도),
      (C2) 보정 분산 대비 경험 분산의 비 — 1 에 가까워지는가.

마스크는 조건마다 20개(관측 칸이 2개 이상이면 채택; 등록 함수와 달리 빈 칸이 있어야 한다는 조건은 두지 않는다 — r = 0 을 넣으려면 필요),
마스크마다 잡음 500회. REML 적합은 구현 그대로(SurfaceFit.fit). 등록 스크립트는 고치지 않고 import 만 한다.
시작할 때 등록 함수 predvar_study() 를 기본값으로 다시 돌려 저장된 results/expR1/sim/m5_predvar.csv 와 같은지 확인한다.

사용법: python analysis/101_lambda_uncertainty.py [--masks 20] [--draws 500] [--workers 8] [--skip-check]
출력: analysis/out/101_lambda_uncertainty.csv (조건·마스크·칸별), analysis/out/101_lambda_uncertainty.txt (요약)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import expR1_5_sim as m  # noqa: E402  (등록 스크립트, 수정하지 않음)

OUT = ROOT / "analysis" / "out"
T, AMP = m.T, m.AMP
NS, RS = (3, 5, 10, 20), (0.0, 0.3, 0.5, 0.7)
H_RHO = 0.1                                                      # REML 윤곽 가능도 2차 차분의 폭 (ρ = log λ)
LAM_LO, LAM_HI = 1e-7, 1e7                                       # 구현의 경계 (1e-8, 1e8) 근처면 '경계'로 센다


def study(task):
    N, r, n_masks, n_draw, seed = task
    rng = np.random.default_rng(seed)
    B = m.bspline_basis(T, T)
    Dt = m.diff_matrix(T, 2)
    P = m.kron_penalties(1, T, Dt, {})
    spec = m.PenaltySpectrum(1, T, Dt, {})
    Pt = Dt.T @ Dt
    K, q, p0 = T, T - 2, 2
    tt = np.arange(T)
    I = np.eye(K)
    one = np.ones(T)
    rows, per_mask = [], []
    for k in range(n_masks):
        mtrue = AMP * np.sin(2 * np.pi * tt / T + rng.uniform(0, 2 * np.pi))
        while True:
            O = rng.random((N, 1, T)) >= r
            cnt = O.sum(0)[0]
            if (cnt > 0).sum() >= 2:
                break
        Of = O.astype(float)
        Cn = np.diag(cnt.astype(float))
        A = B.T @ Cn @ B
        ridge = 1e-6 * max(np.trace(A) / T, 1e-12)
        n = float(cnt.sum())

        def parts(lam):
            H = A + lam * Pt + ridge * I
            Hi = np.linalg.inv(H)
            return H, Hi

        def ve_formula(Hi):
            Cm = B @ Hi @ A @ Hi @ B.T
            bias = B @ Hi @ (B.T @ (cnt * mtrue)) - mtrue
            return float(np.trace(Cm) / T - one @ Cm @ one / T**2 + np.mean((bias - bias.mean()) ** 2))

        def neg2reml(rho, z, yy):
            H, Hi = parts(np.exp(rho))
            rsp = max(yy - float(z @ Hi @ z), 1e-300)
            return (n - p0) * np.log(rsp) + np.linalg.slogdet(H)[1] - q * rho

        lam_a = np.empty(n_draw)
        pred = np.empty((n_draw, T))
        Z = np.empty((n_draw, K))
        Vf = np.empty((n_draw, T))
        Dd = np.empty((n_draw, T))
        Vrho = np.full(n_draw, np.nan)
        grad = np.full(n_draw, np.nan)
        vef = np.empty(n_draw)
        for i in range(n_draw):
            Y = mtrue[None, None, :] + rng.standard_normal((N, 1, T))
            fit = m.SurfaceFit(B, P, spectrum=spec)
            fit.fit(Y, Of)
            lam = float(fit.lam["t"])
            lam_a[i] = lam
            pred[i] = fit.predict()[0]
            z = B.T @ (Of * Y).sum(0)[0]
            yy = float((Of * Y * Y).sum())
            Z[i] = z
            _, Hi = parts(lam)
            Vf[i] = np.diag(B @ Hi @ A @ Hi @ B.T)
            Dd[i] = -lam * (B @ Hi @ Pt @ Hi @ z)
            vef[i] = ve_formula(Hi)
            rho = np.log(lam)
            f0, fp, fm = neg2reml(rho, z, yy), neg2reml(rho + H_RHO, z, yy), neg2reml(rho - H_RHO, z, yy)
            d2 = (fp - 2 * f0 + fm) / H_RHO**2
            grad[i] = (fp - fm) / (2 * H_RHO)
            if d2 > 0 and LAM_LO < lam < LAM_HI:
                Vrho[i] = 2.0 / d2
        rho_a = np.log(lam_a)
        rho0 = float(rho_a.mean())
        lam0 = float(np.exp(rho0))
        _, H0i = parts(lam0)
        pred0 = Z @ (B @ H0i).T
        D0 = -lam0 * (Z @ (B @ H0i @ Pt @ H0i).T)
        dlt = D0 * (rho_a - rho0)[:, None]                         # 1차 항 D0 (ρ̂ − ρ0)
        lin = pred0 + dlt
        var_dd = dlt.var(0, ddof=1)
        cov2 = 2.0 * np.array([np.cov(pred0[:, t], dlt[:, t], ddof=1)[0, 1] for t in range(T)])
        var_simple = np.diag(B @ H0i @ A @ H0i @ B.T) + (D0 ** 2).mean(0) * rho_a.var(ddof=1)
        ok = np.isfinite(Vrho)
        var_emp = pred.var(0, ddof=1)
        var_plug = Vf.mean(0)
        var_corr = (Vf[ok] + Dd[ok] ** 2 * Vrho[ok, None]).mean(0) if ok.any() else np.full(T, np.nan)
        var_fix_formula = np.diag(B @ H0i @ A @ H0i @ B.T)
        var_fix_emp = pred0.var(0, ddof=1)
        var_lin = lin.var(0, ddof=1)
        e = pred - mtrue[None]
        ve_reml = float(np.mean(np.var(e, axis=1)))
        e0 = pred0 - mtrue[None]
        ve_fix_emp = float(np.mean(np.var(e0, axis=1)))
        ve_plug = float(vef.mean())
        ve_corr = float((vef[ok] + Vrho[ok] * np.var(Dd[ok], axis=1)).mean()) if ok.any() else np.nan
        per_mask.append(dict(N=N, r=r, mask=k, n_obs=int(n), n_empty=int((cnt == 0).sum()), lam0=lam0,
                             rho_sd=float(rho_a.std(ddof=1)), lam_med=float(np.median(lam_a)),
                             at_bound=float(((lam_a <= LAM_LO) | (lam_a >= LAM_HI)).mean()),
                             vrho_valid=float(ok.mean()), vrho_med=float(np.nanmedian(Vrho)) if ok.any() else np.nan,
                             grad_abs_med=float(np.nanmedian(np.abs(grad))),
                             ve_reml=ve_reml, ve_plug=ve_plug, ve_corr=ve_corr, ve_fix_emp=ve_fix_emp,
                             ve_fix_formula=ve_formula(H0i)))
        for t in range(T):
            rows.append(dict(N=N, r=r, mask=k, t=t, count=int(cnt[t]), empty=bool(cnt[t] == 0),
                             var_emp=float(var_emp[t]), var_plug=float(var_plug[t]), var_corr=float(var_corr[t]),
                             var_fix_formula=float(var_fix_formula[t]), var_fix_emp=float(var_fix_emp[t]),
                             var_lin=float(var_lin[t]), var_dd=float(var_dd[t]), cov2=float(cov2[t]),
                             var_simple=float(var_simple[t])))
    return rows, per_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", type=int, default=20)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    L = []

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    out("Variance inflation from REML-selected lambda and a first-order correction (post hoc, not registered)")
    out(f"one row, T = {T}, K = T, second-order penalty, L1 shape, Gaussian sigma = 1; {args.masks} masks x {args.draws} draws per condition")
    if not args.skip_check:
        t0 = time.perf_counter()
        new = m.predvar_study()
        old = pd.read_csv(ROOT / "results/expR1/sim/m5_predvar.csv")
        same = (len(new) == len(old)) and bool(np.allclose(new[["var_emp", "var_formula", "ratio", "bias"]].to_numpy(),
                                                            old[["var_emp", "var_formula", "ratio", "bias"]].to_numpy(),
                                                            rtol=1e-9, atol=1e-12))
        sap = new[new.lam == "sap"]
        out(f"registered predvar_study() rerun: identical to the stored m5_predvar.csv = {same} "
            f"(median ratio with REML lambda: observed {sap[~sap['empty']].ratio.median():.4f}, "
            f"empty {sap[sap['empty']].ratio.median():.4f}; {time.perf_counter() - t0:.0f} s)")
    tasks = [(N, r, args.masks, args.draws, 20261223 + 1000 * i + 10 * j)
             for i, N in enumerate(NS) for j, r in enumerate(RS)]
    t0 = time.perf_counter()
    rows, pm = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rr, pp in ex.map(study, tasks):
            rows += rr
            pm += pp
    D = pd.DataFrame(rows)
    PM = pd.DataFrame(pm)
    D.to_csv(OUT / "101_lambda_uncertainty.csv", index=False, encoding="utf-8", lineterminator="\n")
    PM.to_csv(OUT / "101_lambda_uncertainty_masks.csv", index=False, encoding="utf-8", lineterminator="\n")
    out(f"grid run: {len(tasks)} conditions, {time.perf_counter() - t0:.0f} s; seeds 20261223 + 1000 i_N + 10 j_r")
    D["r_plug"] = D.var_emp / D.var_plug
    D["r_corr"] = D.var_emp / D.var_corr
    D["r_lin"] = D.var_lin / D.var_emp
    D["r_fix"] = D.var_fix_emp / D.var_fix_formula

    def med(x):
        return float(np.median(x)) if len(x) else np.nan

    out()
    out("(A) pointwise variance: empirical variance with REML lambda / mean plug-in formula (median over masks and steps)")
    out("    'fixed' = same ratio with lambda fixed at the mask's geometric-mean lambda (check of the formula itself)")
    out(" N    r    cells obs/empty   observed: ratio  [q25, q75]      empty: ratio  [q25, q75]      fixed (all cells)")
    for N in NS:
        for r in RS:
            d = D[(D.N == N) & (D.r == r)]
            o, e = d[~d["empty"]], d[d["empty"]]
            es = (f"{med(e.r_plug):6.3f}  [{e.r_plug.quantile(.25):.3f}, {e.r_plug.quantile(.75):.3f}]"
                  if len(e) else "   -                  ")
            out(f"{N:2d}  {r:3.1f}   {len(o):4d}/{len(e):<4d}         {med(o.r_plug):6.3f}  "
                f"[{o.r_plug.quantile(.25):.3f}, {o.r_plug.quantile(.75):.3f}]         {es}       {med(d.r_fix):6.3f}")
    out()
    out("(B) E V_e: REML (empirical) against the formula; and the REML fit itself")
    out(" N    r    lambda med  sd(log lambda)  at bound  E V_e REML  formula(plug-in)  ratio   formula(fixed)  emp(fixed)")
    for N in NS:
        for r in RS:
            p = PM[(PM.N == N) & (PM.r == r)]
            out(f"{N:2d}  {r:3.1f}   {p.lam_med.median():8.3f}    {p.rho_sd.median():6.3f}        {p.at_bound.mean():6.4f}   "
                f"{p.ve_reml.mean():.4f}      {p.ve_plug.mean():.4f}          {p.ve_reml.mean() / p.ve_plug.mean():.3f}   "
                f"{p.ve_fix_formula.mean():.4f}          {p.ve_fix_emp.mean():.4f}")
    out()
    out("(C) first-order correction in rho = log lambda")
    out("    C1 = Var[ m(lam0) + D0 (rho_hat - rho0) ] / Var[ m(lam_hat) ]  (accuracy of the first-order expansion, realised rho_hat)")
    out("    C2 = Var_emp / mean[ formula(lam_hat) + D(lam_hat)^2 V_rho ], V_rho from the REML profile curvature (computable from one data set)")
    out(" N    r    C1 median   A (uncorrected) obs/empty   C2 (corrected) obs/empty   E V_e ratio: uncorrected  corrected   V_rho valid  median V_rho  sd(rho)^2")
    for N in NS:
        for r in RS:
            d = D[(D.N == N) & (D.r == r)]
            p = PM[(PM.N == N) & (PM.r == r)]
            o, e = d[~d["empty"]], d[d["empty"]]
            fe = (lambda x: f"{med(x):.3f}" if len(x) else "  -  ")
            out(f"{N:2d}  {r:3.1f}   {med(d.r_lin):6.3f}      {med(o.r_plug):.3f} / {fe(e.r_plug)}            "
                f"{med(o.r_corr):.3f} / {fe(e.r_corr)}            {p.ve_reml.mean() / p.ve_plug.mean():.3f}                 "
                f"{p.ve_reml.mean() / p.ve_corr.mean():.3f}       {p.vrho_valid.mean():.3f}        {p.vrho_med.median():.3f}       "
                f"{(p.rho_sd ** 2).median():.3f}")
    out()
    out("(D) where the inflation comes from: Var[m(lam_hat)] ~ Var[m(lam0)] + Var[D0 d] + 2 Cov[m(lam0), D0 d], d = rho_hat - rho0")
    out("    medians over masks and steps of each term divided by Var[m(lam0)] (formula at lam0);")
    out("    'simple' = Var_emp / ( formula(lam0) + E[D0^2] Var(rho_hat) ) with the empirical Var(rho_hat)")
    out(" N    r    Var[D0 d]/V0   2Cov/V0    Var_emp/V0 - 1   simple (obs)  simple (empty)   mean_t E[D0^2]   Var(rho_hat)")
    D["s_dd"] = D.var_dd / D.var_fix_formula
    D["s_cov"] = D.cov2 / D.var_fix_formula
    D["s_tot"] = D.var_emp / D.var_fix_formula - 1.0
    D["r_simple"] = D.var_emp / D.var_simple
    D["d2"] = (D.var_simple - D.var_fix_formula)
    for N in NS:
        for r in RS:
            d = D[(D.N == N) & (D.r == r)]
            p = PM[(PM.N == N) & (PM.r == r)]
            o, e = d[~d["empty"]], d[d["empty"]]
            vr = float((p.rho_sd ** 2).median())
            fe = (lambda x: f"{med(x):.3f}" if len(x) else "  -  ")
            out(f"{N:2d}  {r:3.1f}   {med(d.s_dd):8.4f}     {med(d.s_cov):+8.4f}    {med(d.s_tot):+8.4f}       "
                f"{med(o.r_simple):.3f}         {fe(e.r_simple)}           {float((d.d2 / vr).mean()):.5f}        {vr:.4f}")
    out()
    out(f"REML stationarity check: median |d(-2 l_R,prof)/d rho| at the selected lambda = {PM.grad_abs_med.median():.2e} "
        f"(max over masks {PM.grad_abs_med.max():.2e})")
    with open(OUT / "101_lambda_uncertainty.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
