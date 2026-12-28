"""Huber 적합의 목적함수 J_H 를 바깥 반복 상한별로 남긴다 (E1 의 덧붙임, 2026-12-25; 심3-8, 심1-M6).

심사자 3 의 요구는 "최대 반복 수를 바꿔 가며 objective function, parameter estimates, smoothing parameter 의 변화를 보고"다.
E1(analysis/102)은 곡면과 lambda 는 상한별로 남겼지만, 목적함수는 합성 점검의 다섯 seed 에서 표준화 잔차의 Huber 손실만
남겼다(penalty 항과 척도의 제곱이 빠져 있다). 이 스크립트는 E1 과 같은 적합을 상한 50 으로 다시 돌리면서 원고 3.5절의
정의대로 J_H 를 계산해 둔다. 사후 진단이고 등록 대상이 아니다. 지표와 판정은 건드리지 않고, E1 의 출력 파일도 건드리지 않는다
(새 폴더 results/resubmit_r1/E1_huber_cap/objective/ 에만 쓴다). 지표는 E1 의 값과 같은지 확인하는 데에만 다시 계산한다.

정의 (원고 3.5절; 적합 단위)
  J_H(theta; s, lam) = sum_obs rho_kappa(r) + (lam / 2) theta' P theta,   kappa_s = delta * s_s,  delta = 1.345,
  s_s = 그 반복의 잔차의 행별 1.4826 MAD,  rho_kappa(r) = r^2 / 2 (|r| <= kappa), kappa |r| - kappa^2 / 2 (그 밖).
  MAD 가 0 인 행은 구현대로 가중을 주지 않으므로 kappa = 무한대(제곱 손실)로 둔다. 구현이 푸는 가중 최소제곱 문제는
  이것의 majoriser 의 2배이고, 식별용의 아주 작은 ridge 는 넣지 않았다.
상한 c 의 결과 = 상한 50 의 실행에서 min(c, 멈춘 반복) 번째 반복의 상태다(같은 연산을 같은 순서로 하므로).
  이 대응은 E1 기록의 lambda(상한 5 / 10 / 20 / 50)와 같은지로 검증한다.

적합마다 남기는 것 (k = 5, 10, 20, stop)
  lam_k, loss_k, pen_k      k 번째 반복의 (theta, s, lam) 으로 계산한 J_H 의 두 항. J_k = loss_k + pen_k (상한 k 의 목적함수 값).
  lossF_k, penF_k           멈춘 때의 (s, lam) 을 고정하고 k 번째 반복의 theta 에서 계산한 두 항. JF_k = lossF_k + penF_k.
                            JF_stop = J_stop. "끝의 목적함수로 보면 5회 곡면이 얼마나 덜 내려갔는가"를 본다.
합성 점검의 seed 0-4 는 반복마다의 값도 남긴다(synthetic_objective_trace.csv).

사용법: python analysis/118_huber_objective_by_cap.py synthetic | d6 | hymn | sim | summarize | all [--workers 12]
출력: results/resubmit_r1/E1_huber_cap/objective/ (단계별 csv, summary.txt)
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")            # analysis/102 와 같은 설정 (numpy 를 부르기 전에)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e1_102", ROOT / "analysis" / "102_huber_cap_sensitivity.py")
M = importlib.util.module_from_spec(_spec)
sys.modules["e1_102"] = M
_spec.loader.exec_module(M)                    # Composer 척도 받기와 sys.path 설정이 여기서 된다
PSP = M.PSP
E1 = M.OUT                                     # E1 의 출력 폴더 (읽기만)
OUT = E1 / "objective"
CAP = 50
KS = (5, 10, 20)
DELTA = M.DELTA
REC = []                                       # 이 프로세스의 적합 기록
TRC = []                                       # 반복별 기록 (TRACE 가 켜졌을 때만)
TRACE = False


def _terms(fit, X, Wb, Theta, scale, lam_t, delta):
    """J_H 의 두 항 (손실, penalty). scale 의 무한대는 제곱 손실."""
    pred = Theta @ fit.Bt.T
    a = np.abs(np.where(Wb > 0, np.nan_to_num(X) - pred[None], 0.0))
    kap = delta * scale[None, :, None]
    with np.errstate(invalid="ignore", over="ignore"):
        rho = np.where(a <= kap, 0.5 * a * a, kap * a - 0.5 * kap * kap)
    loss = float(np.where(Wb > 0, rho, 0.0).sum())
    S, K = Theta.shape
    Pt = fit.P["t"][np.ix_(np.arange(K) * S, np.arange(K) * S)]
    pen = 0.5 * lam_t * float(np.einsum("sk,kl,sl->", Theta, Pt, Theta))
    return loss, pen


def _traced3(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None):
    """analysis/102 의 `_traced` 와 같은 계산(같은 순서의 같은 연산)이고, 반복의 상태(theta, 척도, lambda)를 받아 둔다."""
    if robust is None:
        return M._ORIG(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None)
    _, delta, n_outer = robust
    Wb = (W > 0).astype(float)
    wts, lam_cur = Wb.copy(), lam
    states, change = {}, np.nan
    for outer in range(n_outer):
        self._fit_blocks_w(X, Wb, wts, lam_cur, sap, max_iter, tol, lam_bounds, n_obs=float(Wb.sum()))
        lam_cur = self.lam
        pred = self.predict()
        r = np.where(Wb > 0, np.nan_to_num(X) - pred[None], np.nan)                 # (N, S, T)
        flat = np.moveaxis(r, 1, 0).reshape(r.shape[1], -1)
        with np.errstate(all="ignore"):
            scale = 1.4826 * np.nanmedian(np.abs(flat - np.nanmedian(flat, 1)[:, None]), 1)   # (S,)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.inf)
        u = np.abs(np.nan_to_num(r)) / (delta * scale[None, :, None])
        new_w = Wb * np.minimum(1.0, 1.0 / np.maximum(u, 1e-12))
        change = float(np.abs(new_w - wts).max())
        if TRACE or (outer + 1) in KS:
            states[outer + 1] = (self.Theta.copy(), scale.copy(), float(self.lam["t"]), change)
        wts = new_w
        if change < 1e-3:
            break
    self.info["robust_outer"] = outer + 1
    self.info["robust_weight_mean"] = float(wts[Wb > 0].mean())

    n_it = outer + 1
    fin = (self.Theta.copy(), scale.copy(), float(self.lam["t"]), change)
    rec = dict(cap=int(n_outer), n_iter=n_it, tol_stop=int(change < 1e-3), last_change=change, dorder=M._dorder(self),
               n_win=int(Wb.shape[0]), n_obs=int(Wb.sum()), rows_deg=int((~np.isfinite(scale) & (Wb.sum((0, 2)) > 0)).sum()))
    for k in KS + ("stop",):
        th, sc, lm, _ = fin if (k == "stop" or k >= n_it) else states[k]
        lo, pe = _terms(self, X, Wb, th, sc, lm, delta)
        lf, pf = _terms(self, X, Wb, th, fin[1], fin[2], delta)
        rec.update({f"lam_{k}": lm, f"loss_{k}": lo, f"pen_{k}": pe, f"lossF_{k}": lf, f"penF_{k}": pf})
    REC.append(rec)
    if TRACE:
        for it in sorted(states):
            th, sc, lm, ch = states[it]
            lo, pe = _terms(self, X, Wb, th, sc, lm, delta)
            lf, pf = _terms(self, X, Wb, th, fin[1], fin[2], delta)
            fs = sc[np.isfinite(sc)]
            TRC.append(dict(iteration=it, max_weight_change=ch, lam=lm, loss=lo, pen=pe, J=lo + pe, lossF=lf, penF=pf, JF=lf + pf,
                            scale_med=float(np.median(fs)) if fs.size else np.nan))
    return self


# ---------------------------------------------------------------- 단계
def stage_synthetic():
    """analysis/102 의 stage_synthetic 과 같은 자료(analysis/61 의 합성 점검; seed 0-4 가 원고의 것)."""
    global TRACE
    from src.model.pspline import SurfaceFit, bspline_basis, diff_matrix, kron_penalties
    PSP.SurfaceFit._fit_blocks = _traced3
    S, T, N, K = 4, 12, 19, 12
    rows, traces = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        t = np.arange(T) / (T - 1)
        truth = np.stack([np.sin(2 * np.pi * (t + rng.uniform(0, 1))) * rng.uniform(0.3, 1.0) for _ in range(S)])
        X = truth[None] + rng.normal(0, 0.1, (N, S, T))
        outl = rng.random((N, S, T)) < 0.07
        X[outl] += rng.choice([-1, 1], outl.sum()) * rng.uniform(1, 3, outl.sum())
        W = np.ones((N, S, T))
        Bt = bspline_basis(T, K)
        pen = kron_penalties(S, K, diff_matrix(K, 2), {})
        REC.clear()
        TRC.clear()
        TRACE = seed < 5
        f = SurfaceFit(Bt, pen).fit(X, W, robust=("huber", DELTA, CAP))
        TRACE = False
        rows.append(dict(seed=seed, original_seed=seed < 5, rmse_psh=float(np.sqrt(np.mean((f.predict() - truth) ** 2))), **REC[-1]))
        traces += [dict(seed=seed, **d) for d in TRC]
    pd.DataFrame(rows).to_csv(OUT / "synthetic_objective.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT / "synthetic_objective_trace.csv", index=False)
    print(f"synthetic done: {len(rows)} fits", flush=True)


def d6_task(scan):
    PSP.SurfaceFit._fit_blocks = _traced3
    REC.clear()
    rows, _ = M.d6_task((CAP, 0, scan))
    return scan, rows, list(REC)


def stage_d6(workers):
    recs, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for scan, r, rc in ex.map(d6_task, range(1, 13)):
            recs += [dict(scan=scan, fit=i, **d) for i, d in enumerate(rc)]
            rows += r
    pd.DataFrame(recs).to_csv(OUT / "d6_objective.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "d6_metrics_cap50_recheck.csv", index=False)
    print(f"d6 done: {len(recs)} fits", flush=True)


def hymn_task(cap):
    PSP.SurfaceFit._fit_blocks = _traced3
    REC.clear()
    m, _ = M.hymn_task(cap)
    return m, list(REC)


def stage_hymn():
    with ProcessPoolExecutor(max_workers=1) as ex:
        m, rc = list(ex.map(hymn_task, [CAP]))[0]
    pd.DataFrame([dict(fit=i, **d) for i, d in enumerate(rc)]).to_csv(OUT / "hymn_objective.csv", index=False)
    m.to_csv(OUT / "hymn_metrics_cap50_recheck.csv", index=False)
    print(f"hymn done: {len(rc)} fits", flush=True)


def sim_task(task):
    PSP.SurfaceFit._fit_blocks = _traced3
    REC.clear()
    keep, _ = M.sim_task(task)
    return task[0]["id"], task[1], keep, list(REC)


def stage_sim(workers, reps=100):
    import expR1_5_sim as m
    cells = [c for c in m.design() if c["id"] in M.SIM_CELLS]
    tasks = [(c, rep, CAP) for c in cells for rep in range(reps)]
    recs, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for cid, rep, keep, rc in ex.map(sim_task, tasks, chunksize=10):
            recs += [dict(cell=cid, rep=rep, fit=i, **d) for i, d in enumerate(rc)]
            rows += keep
    pd.DataFrame(recs).to_csv(OUT / "sim_objective.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "sim_metrics_cap50_recheck.csv", index=False)
    print(f"sim done: {len(recs)} fits", flush=True)


# ---------------------------------------------------------------- 집계
def qq(x, fmt="+.2e"):
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan).dropna()
    if not len(x):
        return "n/a"
    return (f"{x.median():{fmt}} / {x.quantile(.05):{fmt}} / {x.quantile(.95):{fmt}} / {x.min():{fmt}} / {x.max():{fmt}}")


def add_cols(F):
    F = F.copy()
    for k in KS + ("stop",):
        F[f"J_{k}"] = F[f"loss_{k}"] + F[f"pen_{k}"]
        F[f"JF_{k}"] = F[f"lossF_{k}"] + F[f"penF_{k}"]
    return F


def check_log(F, ref, out, name):
    """E1 의 적합 기록(상한 5 / 10 / 20 / 50, 같은 순서)과 같은 적합인가."""
    r50 = ref[ref.cap == CAP].reset_index(drop=True)
    if len(r50) != len(F):
        out(f"  check against the E1 log ({name}): the fit lists do not line up ({len(r50)} logged, {len(F)} here)")
        return
    msg = (f"  check against the E1 log ({name}), {len(F)} fits in the same order: iterations equal in"
           f" {int((r50.outer.to_numpy() == F.n_iter.to_numpy()).sum())}; last weight change bitwise equal in"
           f" {int((r50.last_change.to_numpy() == F.last_change.to_numpy()).sum())}; lambda at stop bitwise equal in"
           f" {int((r50.lam.to_numpy() == F.lam_stop.to_numpy()).sum())}")
    out(msg)
    for k in KS:
        rk = ref[ref.cap == k].reset_index(drop=True)
        same_it = int((rk.outer.to_numpy() == np.minimum(F.n_iter.to_numpy(), k)).sum())
        rel = np.abs(rk.lam.to_numpy() / F[f"lam_{k}"].to_numpy() - 1.0)
        out(f"    state after iteration min({k}, stop) against the cap-{k} log: iterations equal in {same_it}; lambda bitwise equal in"
            f" {int((rk.lam.to_numpy() == F[f'lam_{k}'].to_numpy()).sum())}; max relative difference of lambda {float(np.nanmax(rel)):.1e}")


def obj_lines(F, out, groups=None):
    out("  (a) objective of each cap, J_c = loss + penalty with that cap's own scale and lambda; relative change against cap 5, (J_c - J_5) / J_5")
    out("      cap    median / 5% / 95% / min / max                                   share with |change| > 1 % / > 10 %")
    for k in (10, 20, "stop"):
        d = F[f"J_{k}"] / F["J_5"] - 1.0
        out(f"      {str(k).replace('stop', '50'):>3s}    {qq(d)}      {np.mean(d.abs() > 0.01):.3f} / {np.mean(d.abs() > 0.10):.3f}")
    out(f"      share of the penalty term in J at cap 5 / cap 50 (median): {(F.pen_5 / F.J_5).median():.2e} / {(F.pen_stop / F.J_stop).median():.2e}")
    out("  (b) the final objective (scale and lambda at the stop of cap 50) evaluated at the surface of cap c; relative excess over its value")
    out("      at the final surface, (JF_c - J_50) / J_50")
    out("      cap    median / 5% / 95% / min / max                                   share below zero / above 1 % / above 10 %")
    for k in KS:
        d = F[f"JF_{k}"] / F["J_stop"] - 1.0
        out(f"      {k:>3d}    {qq(d)}      {np.mean(d < -1e-12):.3f} / {np.mean(d > 0.01):.3f} / {np.mean(d > 0.10):.3f}")
    out("  (c) smoothing parameter, log10(lambda_c / lambda_5): median / 5% / 95% / min / max; share with a change above a factor of 10")
    for k in (10, 20, "stop"):
        d = np.log10(F[f"lam_{k}"] / F["lam_5"])
        out(f"      {str(k).replace('stop', '50'):>3s}    {qq(d, '+.3f')}      {np.mean(d.abs() > 1):.3f}")
    out(f"      lambda at cap 5 / cap 50: median {F.lam_5.median():.4g} / {F.lam_stop.median():.4g};"
        f" at the upper bound 1e8: {np.mean(F.lam_5 >= 0.99e8):.3f} / {np.mean(F.lam_stop >= 0.99e8):.3f}")
    if groups is not None:
        out("  by group: fits; share that reached the tolerance at cap 50; (a) cap 50 median / 5% / 95%; (b) cap 5 median / 95% / max;"
            " (c) cap 50 median / 5% / 95%")
        for g, f in F.groupby(groups, observed=True):
            a = f.J_stop / f.J_5 - 1.0
            b = f.JF_5 / f.J_stop - 1.0
            c = np.log10(f.lam_stop / f.lam_5)
            out(f"    {str(g):48s} {len(f):6d}   {f.tol_stop.mean():.3f}   {a.median():+.2e} / {a.quantile(.05):+.2e} / {a.quantile(.95):+.2e}"
                f"   {b.median():+.2e} / {b.quantile(.95):+.2e} / {b.max():+.2e}   {c.median():+.3f} / {c.quantile(.05):+.3f} / {c.quantile(.95):+.3f}")


def stage_summarize():
    L = []

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    out("Objective function of the Huber fits by outer-iteration cap (post hoc; addition to E1 for the reviewers' request, 2026-12-25)")
    out("J_H(theta; s, lambda) = sum over observations of rho_kappa(r) + (lambda / 2) theta' P theta, kappa = 1.345 s, s = row-wise 1.4826 MAD;")
    out("fit units. The result of cap c is the state after iteration min(c, stop) of the run with cap 50.")

    p = OUT / "synthetic_objective.csv"
    if p.exists():
        F = add_cols(pd.read_csv(p))
        out()
        out(f"== Synthetic check of Remark 4 ({len(F)} seeds; seeds 0-4 are those of the manuscript)")
        ref = pd.read_csv(E1 / "synthetic.csv")
        check_log(F, ref, out, "synthetic.csv")
        for lab, f in (("seeds 0-4", F[F.original_seed]), ("seeds 0-199", F)):
            out(f"  -- {lab}: iterations min / median / max = {f.n_iter.min()} / {f.n_iter.median():.0f} / {f.n_iter.max()};"
                f" reached the tolerance {f.tol_stop.mean():.3f}")
            obj_lines(f, out)
        T = pd.read_csv(OUT / "synthetic_objective_trace.csv")
        out("  per-iteration values, seeds 0-4 (J = loss + penalty with the scale and lambda of that iteration; JF = with those at the stop)")
        for sd in range(5):
            t = T[T.seed == sd]
            out(f"    seed {sd}")
            for r in t.itertuples():
                out(f"      it {r.iteration:2d}  weight change {r.max_weight_change:.2e}  lambda {r.lam:8.4f}  scale (median row) {r.scale_med:.4f}"
                    f"  loss {r.loss:9.4f}  penalty {r.pen:8.4f}  J {r.J:9.4f}   JF {r.JF:9.4f}")
        monoJ = [bool(np.all(np.diff(T[T.seed == sd].J.to_numpy()) <= 1e-9)) for sd in range(5)]
        monoF = [bool(np.all(np.diff(T[T.seed == sd].JF.to_numpy()) <= 1e-9)) for sd in range(5)]
        out(f"  J non-increasing over the iterations, seeds 0-4: {monoJ};  JF non-increasing: {monoF}")

    p = OUT / "d6_objective.csv"
    if p.exists():
        F = add_cols(pd.read_csv(p))
        out()
        out(f"== D6, test split fits (Tables 11 and 12): {len(F)} Huber fits")
        ref = pd.read_csv(E1 / "d6_fits.csv")
        ref = ref[~ref.excl.astype(bool)]
        check_log(F, ref, out, "d6_fits.csv")
        met = pd.read_csv(E1 / "d6_metrics.csv")
        met = met[(met.cap == CAP) & (~met.excl.astype(bool))]
        new = pd.read_csv(OUT / "d6_metrics_cap50_recheck.csv")
        new = new[new.model.isin(["PSH", "PS1H"])]
        key = ["scan", "scenario", "seed", "cond", "cond_seed", "model"]
        j = met.merge(new, on=key, suffixes=("", "_new"))
        out(f"  check against d6_metrics.csv (cap 50, SD evaluation): {len(j)} of {len(met)} rows matched;"
            f" max |AUC-PR difference| = {float((j.auc_pr - j.auc_pr_new).abs().max()):.1e}")
        F["group"] = (np.where(F.dorder == 1, "PS1H", "PSH") + np.where(F.n_win <= 2, ", training 1/10", ", full training")
                      + np.where(F.tol_stop == 1, ", reached", ", not reached"))
        obj_lines(F, out, groups="group")
        F["group2"] = np.where(F.dorder == 1, "PS1H", "PSH") + np.where(F.n_win <= 2, ", training 1/10", ", full training")
        out("  the same by penalty order and training size only")
        obj_lines(F, out, groups="group2")

    p = OUT / "hymn_objective.csv"
    if p.exists():
        F = add_cols(pd.read_csv(p))
        out()
        out(f"== HYMN, test split fits (Table 13): {len(F)} Huber fits")
        check_log(F, pd.read_csv(E1 / "hymn_fits.csv"), out, "hymn_fits.csv")
        met = pd.read_csv(E1 / "hymn_metrics.csv")
        met = met[met.cap == CAP].reset_index(drop=True)
        new = pd.read_csv(OUT / "hymn_metrics_cap50_recheck.csv")
        if len(met) == len(new) and "auc_pr" in new.columns:
            out(f"  check against hymn_metrics.csv (cap 50): {len(new)} rows in the same order;"
                f" max |AUC-PR difference| = {float(np.nanmax(np.abs(met.auc_pr.to_numpy() - new.auc_pr.to_numpy()))):.1e}")
        else:
            out(f"  check against hymn_metrics.csv: not comparable ({len(met)} logged, {len(new)} here)")
        F["group"] = np.where(F.dorder == 1, "PS1H", "PSH") + np.where(F.tol_stop == 1, ", reached", ", not reached")
        obj_lines(F, out, groups="group")

    p = OUT / "sim_objective.csv"
    if p.exists():
        F = add_cols(pd.read_csv(p))
        out()
        out(f"== Simulation (Table 14 and the text of Section 4.8; nine cells, 100 replicates): {len(F)} Huber fits")
        check_log(F, pd.read_csv(E1 / "sim_fits.csv"), out, "sim_fits.csv")
        met = pd.read_csv(E1 / "sim_metrics.csv")
        met = met[met.cap == CAP].reset_index(drop=True)
        new = pd.read_csv(OUT / "sim_metrics_cap50_recheck.csv")
        if len(met) == len(new):
            out(f"  check against sim_metrics.csv (cap 50): {len(new)} rows in the same order;"
                f" max |AUC-PR difference| = {float(np.nanmax(np.abs(met.auc_pr.to_numpy() - new.auc_pr.to_numpy()))):.1e}")
        else:
            out(f"  check against sim_metrics.csv: not comparable ({len(met)} logged, {len(new)} here)")
        F["group"] = np.where(F.dorder == 1, "PS1H", "PSH")
        obj_lines(F, out, groups="group")

    with open(OUT / "summary.txt", "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["synthetic", "d6", "hymn", "sim", "summarize", "all"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.stage in ("synthetic", "all"):
        stage_synthetic()
    if a.stage in ("sim", "all"):
        stage_sim(a.workers)
    if a.stage in ("hymn", "all"):
        stage_hymn()
    if a.stage in ("d6", "all"):
        stage_d6(a.workers)
    if a.stage in ("summarize", "all"):
        stage_summarize()
    print(f"finished {a.stage} in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
