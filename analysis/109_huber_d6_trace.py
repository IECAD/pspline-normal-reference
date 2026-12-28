"""D6 의 Huber 적합이 상한 50 에서 멈추지 않을 때 무슨 일이 일어나는지 (E1 의 덧붙임, 2026-12-23 밤; 심1-M6, 심3-8).

E1(analysis/102) 은 D6 적합의 21 % 가 상한 50 에서도 허용오차(최대 가중 변화 < 1e-3)에 닿지 않는다는 것까지만 기록했다.
"진동한다"는 말은 확인한 것이 아니었다. 이 스크립트는 상한 50 의 D6 적합 3,840 개(스캔 12개, 테스트 분할, 학습 전체와
학습 1/10)를 같은 계산으로 다시 돌리며 반복마다 곡면과 lambda 를 받아 두고, 멈추지 않은 적합에서 곡면이 실제로 어떻게
움직이는지를 센다. 사후 진단이고 등록 대상이 아니다. 지표와 판정은 건드리지 않는다.

검증: 적합마다 (반복 수, 마지막 가중 변화, lambda, 5회 곡면과의 거리) 가 E1 셋째 실행의 기록(d6_fits.csv, 상한 50)과 같아야
하고, 지표 행이 d6_metrics.csv 의 상한 50·SD 평가 행과 같아야 한다.

기록 (적합마다 한 줄, d6_trace_cap50.csv; 거리는 곡면 전체의 최대 절댓값, m)
  step1_m, step1_obs_m   마지막 두 반복 사이의 곡면 차이 (전체 / 학습 관측이 있는 칸만)
  cyc{p}_m               마지막 곡면과 p 반복 전 곡면의 차이 (p = 2..8)
  step_med_last10/prev10 마지막 10 반복 / 그 앞 10 반복의 한 반복 곡면 변화의 중앙값
  lam_min/max_last10     마지막 10 반복의 lambda 의 최소·최대
  cell_*                 마지막 두 반복 사이에 가장 많이 움직인 칸: 학습 관측 수, 관측값의 범위, 그 행의 척도 등
곡면 기준 분류 (허용오차로 멈추지 않은 적합; 위에서부터 차례로 해당하는 첫 항목)
  settled      마지막 한 반복의 곡면 변화가 1 mm 이하: 곡면은 멈췄고 가중만 움직인다
  period p     마지막 곡면이 p 반복 전 곡면과 (마지막 한 반복 변화의 10 % 안에서) 같다, p = 2..8 가운데 가장 작은 것
  decreasing   마지막 10 반복의 곡면 변화 중앙값이 그 앞 10 반복의 절반 이하
  irregular    위 셋이 아님
사용법: python analysis/109_huber_d6_trace.py [--workers 12]
출력: results/resubmit_r1/E1_huber_cap/d6_trace_cap50.csv, d6_trace_iterations.csv, d6_trace_summary.txt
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
OUT = M.OUT
CAP = 50
PERIODS = tuple(range(2, 9))
LAM_HI = 1e8                                    # pspline 의 lambda 상한
TR = []                                         # 이 프로세스의 적합 기록
IT = []                                         # 멈추지 않은 적합의 반복별 기록


def _traced2(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None):
    """analysis/102 의 `_traced` 와 같은 계산(같은 순서의 같은 연산)이고 반복마다 곡면을 받아 둔다."""
    if robust is None:
        return M._ORIG(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None)
    _, delta, n_outer = robust
    Wb = (W > 0).astype(float)
    wts, lam_cur = Wb.copy(), lam
    preds, changes, lams = [], [], []
    w_hist, scale = [], None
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
        preds.append(pred.copy())
        changes.append(change)
        lams.append(float(self.lam["t"]))
        w_hist = (w_hist + [new_w])[-2:]
        wts = new_w
        if change < 1e-3:
            break
    self.info["robust_outer"] = outer + 1
    self.info["robust_weight_mean"] = float(wts[Wb > 0].mean())

    K = len(preds)
    us = M.COMP["scale"]
    us = np.asarray(us, float) if us is not None and len(us) == preds[-1].shape[0] else np.ones(preds[-1].shape[0])
    seen_cell = Wb.sum(0) > 0                                                        # (S, T)

    def dist(i, j, only_seen=False):
        d = np.abs(preds[i] - preds[j]) * us[:, None]
        if only_seen:
            return float(d[seen_cell].max()) if seen_cell.any() else 0.0
        return float(d.max())

    steps = [np.nan] + [dist(k, k - 1) for k in range(1, K)]
    rec = dict(n_iter=K, tol_stop=int(changes[-1] < 1e-3), last_change=changes[-1], lam=lams[-1],
               dorder=M._dorder(self), n_win=int(Wb.shape[0]), n_obs=int(Wb.sum()),
               empty_share=float(1.0 - seen_cell.mean()))
    rec["step1_m"] = steps[-1] if K >= 2 else 0.0
    rec["step1_obs_m"] = dist(K - 1, K - 2, True) if K >= 2 else 0.0
    for p in PERIODS:
        rec[f"cyc{p}_m"] = dist(K - 1, K - 1 - p) if K > p else np.nan
    for k in (20, 30, 40, 50):
        rec[f"ch{k}"] = changes[k - 1] if K >= k else np.nan
    rec["step_med_last10"] = float(np.median(steps[-10:])) if K >= 21 else np.nan
    rec["step_med_prev10"] = float(np.median(steps[-20:-10])) if K >= 21 else np.nan
    rec["lam_min_last10"] = float(np.min(lams[-10:]))
    rec["lam_max_last10"] = float(np.max(lams[-10:]))
    rec["lam_last4"] = "/".join(f"{v:.4g}" for v in lams[-4:])
    rec["d5_m"] = dist(K - 1, 4) if K > 5 else 0.0
    rec["d5_obs_m"] = dist(K - 1, 4, True) if K > 5 else 0.0
    if K >= 2:
        dm = np.abs(preds[-1] - preds[-2]) * us[:, None]
        s, t = np.unravel_index(int(np.argmax(dm)), dm.shape)
        seen = Wb[:, s, t] > 0
        obs = np.nan_to_num(X)[seen, s, t] * us[s]
        rec["cell_n"] = int(seen.sum())
        rec["cell_range_m"] = float(obs.max() - obs.min()) if obs.size else np.nan
        rec["cell_row_scale_m"] = float(scale[s] * us[s]) if np.isfinite(scale[s]) else np.inf
        rec["cell_wmin_last"] = float(w_hist[-1][seen, s, t].min()) if obs.size else np.nan
        rec["cell_wmin_prev"] = float(w_hist[-2][seen, s, t].min()) if obs.size and len(w_hist) == 2 else np.nan
        rec["cell_gap_last_m"] = float(np.abs(obs - preds[-1][s, t] * us[s]).max()) if obs.size else np.nan
    sc = scale * us
    fin = sc[np.isfinite(sc)]
    rec["row_scale_min_m"] = float(fin.min()) if fin.size else np.nan
    rec["row_scale_med_m"] = float(np.median(fin)) if fin.size else np.nan
    TR.append(rec)
    if not rec["tol_stop"]:
        fid = len(TR) - 1
        for k in range(K):
            IT.append(dict(fit=fid, iteration=k + 1, change=changes[k], lam=lams[k], step_m=steps[k],
                           back2_m=dist(k, k - 2) if k >= 2 else np.nan))
    return self


def task(scan):
    PSP.SurfaceFit._fit_blocks = _traced2
    TR.clear()
    IT.clear()
    rows, _ = M.d6_task((CAP, 0, scan))
    return scan, rows, list(TR), list(IT)


def classify(f):
    """허용오차로 멈추지 않은 적합 한 줄의 곡면 기준 분류."""
    if f.tol_stop:
        return "stopped by tolerance"
    s1 = f.step1_m
    if s1 <= 1e-3:
        return "settled (step <= 1 mm)"
    for p in PERIODS:
        c = f[f"cyc{p}_m"]
        if np.isfinite(c) and c <= 0.1 * s1:
            return f"period {p}"
    if np.isfinite(f.step_med_last10) and f.step_med_last10 <= 0.5 * f.step_med_prev10:
        return "decreasing"
    return "irregular"


def q(x, fmt=".4f"):
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan).dropna()
    if not len(x):
        return "nan"
    return f"{x.median():{fmt}} / {x.quantile(0.95):{fmt}} / {x.max():{fmt}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    fits, its, rows = [], [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for scan, r, tr, it in ex.map(task, range(1, 13)):
            for i, d in enumerate(tr):
                fits.append(dict(scan=scan, fit=i, **d))
            its += [dict(scan=scan, **d) for d in it]
            rows += r
    F = pd.DataFrame(fits)
    F["group"] = np.where(F.dorder == 1, "PS1H", "PSH") + np.where(F.n_win <= 2, ", training 1/10", ", full training")
    F["kind"] = F.apply(classify, axis=1)
    F["periodic"] = F.kind.str.startswith("period")
    F["lam_swing"] = np.log10(F.lam_max_last10 / F.lam_min_last10)
    F.to_csv(OUT / "d6_trace_cap50.csv", index=False)
    I = pd.DataFrame(its)
    I.to_csv(OUT / "d6_trace_iterations.csv", index=False)

    L = []

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    out("D6, cap 50: what the Huber fits that do not stop by tolerance do (post hoc diagnostic added to E1)")
    out(f"  Huber fits traced: {len(F)}; not stopped by tolerance (maximum weight change < 1e-3): {int((F.tol_stop == 0).sum())}")
    # --- 검증: E1 셋째 실행의 기록과 같은 적합인가
    ref = pd.read_csv(OUT / "d6_fits.csv")
    ref = ref[(ref.cap == CAP) & (~ref.excl.astype(bool))].reset_index(drop=True)
    if len(ref) == len(F) and (ref.scan.to_numpy() == F.scan.to_numpy()).all():
        out(f"  check against the E1 log (d6_fits.csv, cap 50), {len(F)} fits in the same order: iterations equal in"
            f" {int((ref.outer.to_numpy() == F.n_iter.to_numpy()).sum())}; last weight change bitwise equal in"
            f" {int((ref.last_change.to_numpy() == F.last_change.to_numpy()).sum())}; lambda bitwise equal in"
            f" {int((ref.lam.to_numpy() == F.lam.to_numpy()).sum())};"
            f" max |distance from the iteration-5 surface - logged value| = {float(np.abs(ref.d5_orig.to_numpy() - F.d5_m.to_numpy()).max()):.1e} m")
    else:
        out(f"  check against the E1 log: the fit lists do not line up ({len(ref)} logged, {len(F)} traced)")
    met = pd.read_csv(OUT / "d6_metrics.csv")
    met = met[(met.cap == CAP) & (~met.excl.astype(bool))]
    new = pd.DataFrame([r for r in rows if r["model"] in ("PSH", "PS1H")])
    key = ["scan", "scenario", "seed", "cond", "cond_seed", "model"]
    j = met.merge(new, on=key, suffixes=("", "_new"))
    out(f"  check against d6_metrics.csv (cap 50, SD evaluation): {len(j)} of {len(met)} rows matched;"
        f" max |AUC-PR difference| = {float((j.auc_pr - j.auc_pr_new).abs().max()):.1e}")
    out()
    N = F[F.tol_stop == 0]
    S = F[F.tol_stop == 1]
    out("  (1) classification of the fits not stopped at iteration 50, by what the surface does (first matching class)")
    out("      settled: last one-iteration change of the surface <= 1 mm;  period p: the surface equals the one p iterations earlier")
    out("      (within 10 % of the last step), smallest p in 2..8;  decreasing: median step of iterations 41-50 at most half that of 31-40")
    N2 = N.assign(cls=np.where(N.periodic, "periodic (p = 2..8)", N.kind))
    tab = N2.groupby(["group", "cls"]).size().unstack(fill_value=0)
    tab["all"] = tab.sum(1)
    tab.loc["all"] = tab.sum(0)
    out("      " + tab.to_string().replace("\n", "\n      "))
    out(f"      periods among the periodic fits: {N[N.periodic].kind.value_counts().sort_index().to_dict()}")
    out()
    out("  (2) size of the movement (m; median / 95% / max): last one-iteration step, the same on cells with training observations,")
    out("      and the distance from the iteration-5 surface")
    for k, f in N2.groupby("cls"):
        out(f"      {k:24s} fits {len(f):4d}   step {q(f.step1_m)}   observed cells {q(f.step1_obs_m)}   from iteration 5 {q(f.d5_m)}")
    out(f"      {'stopped by tolerance':24s} fits {len(S):4d}   step {q(S.step1_m)}   observed cells {q(S.step1_obs_m)}   from iteration 5 {q(S.d5_m)}")
    out(f"      share of the not-stopped fits whose last step is <= 1 mm / <= 1 cm / > 10 cm: {np.mean(N.step1_m <= 1e-3):.3f} /"
        f" {np.mean(N.step1_m <= 1e-2):.3f} / {np.mean(N.step1_m > 0.1):.3f}")
    out()
    out("  (3) the smoothing parameter in the last ten iterations: log10(max lambda / min lambda); share above 1 (a factor of ten) and above 3;")
    out(f"      share with lambda at the upper bound {LAM_HI:g} at some point of the last ten iterations")
    for name, f in (("not stopped", N), ("stopped by tolerance (>= 10 iterations)", S[S.n_iter >= 10])):
        out(f"      {name:40s} fits {len(f):4d}   swing median / 95% / max {q(f.lam_swing, '.2f')}   > 1: {np.mean(f.lam_swing > 1):.3f}"
            f"   > 3: {np.mean(f.lam_swing > 3):.3f}   at the bound: {np.mean(f.lam_max_last10 >= 0.99 * LAM_HI):.3f}")
    for g, f in N.groupby("group"):
        out(f"      not stopped, {g:24s} fits {len(f):4d}   swing {q(f.lam_swing, '.2f')}   > 1: {np.mean(f.lam_swing > 1):.3f}   > 3: {np.mean(f.lam_swing > 3):.3f}")
    out(f"      lambda at the end, median (all fits by group): {F.groupby('group').lam.median().round(1).to_dict()}")
    out()
    out("  (4) the cell that moves most between the last two iterations (fits not stopped)")
    cn = N.cell_n.clip(upper=3).map({0: "none", 1: "one", 2: "two", 3: "three or more"}).value_counts()
    out(f"      training observations in that cell: {cn.to_dict()};  share of empty cells in the fit (median): {N.empty_share.median():.3f}"
        f" (stopped fits: {S.empty_share.median():.3f})")
    has = N[N.cell_n >= 2]
    out(f"      cells with two or more observations: {len(has)}; range of the observations in the cell (m): {q(has.cell_range_m)};"
        f" share with range > 0.1 / 1 m: {np.mean(has.cell_range_m > 0.1):.3f} / {np.mean(has.cell_range_m > 1.0):.3f}")
    out(f"      smallest weight of the cell's observations, last / previous iteration (median): {N.cell_wmin_last.median():.3f} / {N.cell_wmin_prev.median():.3f};"
        f" share where one is below 0.5 and the other above 0.9: "
        f"{np.mean(((N.cell_wmin_last < 0.5) & (N.cell_wmin_prev > 0.9)) | ((N.cell_wmin_prev < 0.5) & (N.cell_wmin_last > 0.9))):.3f}")
    out(f"      smallest finite row scale in the fit (m), not stopped: {q(N.row_scale_min_m)};  stopped: {q(S.row_scale_min_m)}")
    out(f"      share of fits with a row scale below 1 mm: not stopped {np.mean(N.row_scale_min_m < 1e-3):.3f}, stopped {np.mean(S.row_scale_min_m < 1e-3):.3f}")
    out()
    out("  (5) example trajectories (first fit of each class): iteration, maximum weight change, lambda, step (m), distance to two iterations back (m)")
    for k in ["settled (step <= 1 mm)", "period 2", "decreasing", "irregular"]:
        f = N[(N.kind == k)].sort_values(["scan", "fit"]).head(1)
        if not len(f):
            continue
        sc, fid = int(f.scan.iloc[0]), int(f.fit.iloc[0])
        tr = I[(I.scan == sc) & (I.fit == fid)]
        out(f"      {k} - scan {sc}, fit {fid}, {f.group.iloc[0]}")
        for r in tr[tr.iteration.isin([1, 2, 3, 5, 10, 20, 30, 40, 45, 46, 47, 48, 49, 50])].itertuples():
            out(f"        it {r.iteration:2d}  change {r.change:.3e}  lambda {r.lam:10.4g}  step {r.step_m:.5f}  two back {r.back2_m:.5f}")
    out()
    out(f"finished in {time.time() - t0:.0f} s")
    with open(OUT / "d6_trace_summary.txt", "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
