"""Huber 바깥 반복 상한의 민감도 (2026-12-23, 재투고본 1차 심사 — 심1-M6, 새 계산 E1).
사후 민감도 분석이며 등록 대상이 아니다. 등록된 값과 판정은 상한 5 의 것이고 이 계산으로 바꾸지 않는다.

무엇을 하나
  구현(src/model/pspline.py `_fit_blocks`)의 Huber 바깥 반복 상한은 5 (src/model/bank.py 80행)이고, 어느 실험도 실제 반복 수를
  저장하지 않았다. 상한을 5 / 10 / 20 / 50 으로 바꿔 원고의 Huber 값이 나온 네 곳을 다시 계산한다.
    synthetic  Remark 4 의 합성 점검(analysis/61 과 같은 자료, seed 0–4; 분포를 보려고 seed 5–199 를 덧붙임)
    d6         표 11·12 (experiments/exp10_d6.py 의 run_scan, 테스트 분할, SD 평가와 이상값 제외 평가, 학습 1/10 포함)
    hymn       표 13 (experiments/expR1_7_hymn.py 의 run, 테스트 분할)
    sim        표 14 와 4.8절 문장 (experiments/expR1_5_sim.py 의 replicate; 칸 0, 22, 23, 39–42, 44, 45 × 반복 100)
  실험 스크립트와 src/ 는 고치지 않는다. 이 스크립트가 import 한 뒤 (가) 상한만 다른 Huber 설정을 넣고 (나) `_fit_blocks` 를
  같은 계산을 하면서 반복 기록을 남기는 판으로 바꿔 끼운다. 상한 5 에서 저장된 값이 그대로 다시 나오는지로 이 바꿔 끼우기를 검증한다.
  Huber 가 아닌 참조(PS, CMI, 노드 중앙값 등)는 상한과 무관하므로 저장된 값을 쓴다. 테스트 분할을 다시 보는 것은 저자 승인(2026-12-23).

'바뀌었다'의 기준 (실행 전에 정함 — 이 머리말을 결과보다 먼저 썼다)
  수준 0  원고 표에 적힌 Huber 값(소수 셋째 자리)이 상한 5 와 같다.
  수준 1  적힌 값은 달라지지만(반올림한 셋째 자리가 다름), 그 값으로 만든 대비의 부호와 판정이 그대로다.
          판정 규칙은 각 실험이 쓴 것: 시뮬레이션 max(0.01, 2 SE), HYMN tolerance.json 의 tol, D6 0.0171.
  수준 2  대비 하나라도 부호나 판정이 바뀐다. 또는 Remark 4 의 수치(RMSE 0.091 → 0.020, 평균 가중 0.90, λ 0.25–0.60)가
          적힌 자리에서 달라진다.
  어느 수준이든 등록된 값과 판정은 그대로 두고 이 표를 보충 자료에 사후 민감도로 싣는다. 수준 2 면 해당 문장에 두 값을 함께 적는다.
  본문을 어떻게 고칠지는 저자가 정한다.
  값과 별개로 그대로 보고하는 수렴 진단: 상한 50 에서 허용오차(최대 가중 변화 < 1e-3)로 멈춘 적합의 비율, 멈춘 반복 수의 분포,
  상한 5 에서 멈춘 곡면과 끝까지 돈 곡면의 최대 차이(노드의 잔차 MAD 척도 = 행 척도의 중앙값 대비).

2026-12-23 밤 덧붙임 (첫 실행 뒤에 더한 기록 항목 — 위 기준과 지표 계산과 적합은 그대로)
  첫 실행의 곡면 차이는 '행 척도의 중앙값' 단위뿐이었다. D6 처럼 관측이 적어 MAD 가 아주 작은 행이 많은 자료에서는 그 단위가
  읽히지 않는다. 그래서 같은 적합에서 다음을 함께 남긴다: 자료 단위의 곡면 차이(전체 최대, RMS, 학습 관측이 있는 칸만의 최대),
  마지막 두 반복 사이의 곡면 변화(자료 단위), 노드 전체 잔차의 합동 척도(1.4826·MAD), 창 수, 관측 수, 관측이 있는 행 수,
  척도가 0 이어서 가중이 1 로 고정된 행 수, 시간 penalty 의 차분 차수. 지표 파일(synthetic, d6/hymn/sim_metrics)은 첫 실행과
  같아야 하며 그것으로 재실행을 검증한다.
  단위 (둘째 실행 뒤에 바로잡음): 곡면은 '적합 단위'에서 적합된다. 합성 점검은 자료 그대로(잡음 SD 0.1)이고, D6·HYMN 은 행마다
  학습 자료의 평균을 빼고 표준편차로 나눈 값(src/model/compose.py 의 S1), 시뮬레이션도 행을 표준화한 값이다(잡음 SD 1 이 약 0.34).
  둘째 실행의 요약은 D6·HYMN 의 적합 단위를 m 로 잘못 적었다. 셋째 실행부터는 Composer.fit 을 감싸 행별 척도를 받아 두고
  (계산은 그대로) 곡면 차이·잔차 척도를 원래 단위(D6·HYMN 의 거리 행은 m)로도 남긴다.

사용법: python analysis/102_huber_cap_sensitivity.py synthetic | d6 | hymn | sim | summarize [--workers 12]
출력: results/resubmit_r1/E1_huber_cap/ (단계별 csv, summary.txt)
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.model.compose as CMP  # noqa: E402
import src.model.pspline as PSP  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)       # 빈 행의 nanmedian 경고 표시만 끔 (계산은 그대로)

OUT = ROOT / "results" / "resubmit_r1" / "E1_huber_cap"
CAPS = (5, 10, 20, 50)
DELTA = 1.345
SIM_CELLS = (0, 22, 23, 39, 40, 41, 42, 44, 45)
FITLOG = []                                                       # 이 프로세스에서 한 Huber 적합의 기록
COMP = {"scale": None}                                            # 가장 최근에 적합된 Composer 의 행별 척도 (적합 단위 1 = 원래 단위로 이 값)
_CFIT = CMP.Composer.fit


def _comp_fit(self, *a, **k):
    """Composer.fit 을 그대로 부르고 행별 척도(정렬된 행 순서)만 받아 둔다."""
    out = _CFIT(self, *a, **k)
    COMP["scale"] = np.asarray(self.d[self.order] / self.block_weight, float)
    return out


CMP.Composer.fit = _comp_fit
TRACE = False                                                     # True 면 반복별 기록을 info["robust_trace"] 에 남김
_ORIG = PSP.SurfaceFit._fit_blocks


def _ref_scale(scale):
    """노드의 기준 척도 = 유한한 행 척도(1.4826·MAD)의 중앙값. 관측이 거의 없는 행의 0 에 가까운 MAD 로 나누지 않으려는 것."""
    fin = scale[np.isfinite(scale)]
    return float(np.median(fin)) if fin.size else np.nan


def _dorder(fit):
    """시간 penalty 의 차분 차수. kron(D'D, I_S) 의 (S, S) 원소가 2 면 1차, 5 면 2차 (K >= 4)."""
    P = fit.P.get("t")
    if P is None:
        return 0
    S = P.shape[0] // fit.K
    return {2: 1, 5: 2}.get(int(round(float(P[S, S]))), -1)


def _traced(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None):
    """pspline.py `_fit_blocks` 99–118행과 같은 계산(같은 순서의 같은 연산) + 기록. 적합 결과를 바꾸지 않는다."""
    if robust is None:
        return _ORIG(self, X, W, lam, sap, max_iter, tol, lam_bounds, robust=None)
    _, delta, n_outer = robust
    Wb = (W > 0).astype(float)
    wts, lam_cur = Wb.copy(), lam
    snap5, prev, trace = None, None, []
    step_abs = step_rms = np.nan                                      # 마지막 두 반복 사이의 곡면 변화 (적합 단위)
    dstep = diff = seen = None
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
        if TRACE:
            uu = np.abs(np.nan_to_num(r)) / scale[None, :, None]
            rho = np.where(uu <= delta, 0.5 * uu**2, delta * uu - 0.5 * delta**2) * Wb
            ds = np.nan if prev is None else float(np.max(np.abs(pred - prev))) / _ref_scale(scale)
            trace.append(dict(iteration=outer + 1, max_weight_change=change, lam=float(self.lam["t"]),
                              surface_change=ds, huber_loss=float(rho.sum()), weight_mean=float(new_w[Wb > 0].mean())))
        if outer + 1 == 5:
            snap5 = pred.copy()
        if prev is not None:
            dstep = np.abs(pred - prev)
            step_abs, step_rms = float(dstep.max()), float(np.sqrt(np.mean(dstep ** 2)))
        prev = pred
        wts = new_w
        if change < 1e-3:
            break
    self.info["robust_outer"] = outer + 1
    self.info["robust_weight_mean"] = float(wts[Wb > 0].mean())
    d5 = d5_abs = d5_rms = d5_abs_obs = 0.0
    if snap5 is not None and outer + 1 > 5:
        diff = np.abs(pred - snap5)                                   # (S, T), 자료 단위
        d5_abs = float(np.max(diff))
        d5 = d5_abs / _ref_scale(scale)
        d5_rms = float(np.sqrt(np.mean(diff ** 2)))
        seen = Wb.sum(0) > 0                                          # 학습 관측이 하나라도 있는 칸
        d5_abs_obs = float(diff[seen].max()) if seen.any() else 0.0
    rr = r[Wb > 0]
    res_scale = float(1.4826 * np.median(np.abs(rr - np.median(rr)))) if rr.size else np.nan
    row_n = Wb.sum((0, 2))
    u = COMP["scale"]                                                 # 원래 단위로의 환산 (Composer 를 거친 적합만)
    d5_orig = d5_orig_rms = d5_orig_obs = step_orig = res_orig = unit_med = np.nan
    if u is not None and len(u) == pred.shape[0]:
        d5_orig = d5_orig_rms = d5_orig_obs = 0.0
        if diff is not None:
            dm = diff * u[:, None]
            d5_orig, d5_orig_rms = float(dm.max()), float(np.sqrt(np.mean(dm ** 2)))
            d5_orig_obs = float(dm[seen].max()) if seen.any() else 0.0
        if dstep is not None:
            step_orig = float((dstep * u[:, None]).max())
        ro = (r * u[None, :, None])[Wb > 0]
        res_orig = float(1.4826 * np.median(np.abs(ro - np.median(ro)))) if ro.size else np.nan
        unit_med = float(np.median(u[row_n > 0])) if (row_n > 0).any() else np.nan
    if TRACE:
        self.info["robust_trace"] = trace
    FITLOG.append((int(n_outer), outer + 1, int(change < 1e-3), change, float(self.lam["t"]),
                   self.info["robust_weight_mean"], d5, d5_abs, d5_rms, d5_abs_obs, step_abs, step_rms, res_scale,
                   int(Wb.shape[0]), int(Wb.sum()), int((row_n > 0).sum()),
                   int(((row_n > 0) & ~np.isfinite(scale)).sum()), _dorder(self),
                   d5_orig, d5_orig_rms, d5_orig_obs, step_orig, res_orig, unit_med))
    return self


PSP.SurfaceFit._fit_blocks = _traced
LOGCOLS = ["cap", "outer", "tol_stop", "last_change", "lam", "weight_mean", "d5",
           "d5_abs", "d5_rms", "d5_abs_obs", "step_abs", "step_rms", "res_scale", "n_win", "n_obs", "rows_obs", "rows_deg", "dorder",
           "d5_orig", "d5_orig_rms", "d5_orig_obs", "step_orig", "res_orig", "unit_med"]


# ---------------------------------------------------------------- synthetic (Remark 4)
def stage_synthetic():
    global TRACE
    from src.model.pspline import SurfaceFit, bspline_basis, diff_matrix, kron_penalties
    S, T, N, K = 4, 12, 19, 12
    rows, traces, eq = [], [], 0.0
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
        f0 = SurfaceFit(Bt, pen).fit(X, W)
        rmse_ps, lam_ps = float(np.sqrt(np.mean((f0.predict() - truth) ** 2))), float(f0.lam["t"])
        for cap in CAPS:
            FITLOG.clear()
            TRACE = cap == 50 and seed < 5
            f = SurfaceFit(Bt, pen).fit(X, W, robust=("huber", DELTA, cap))
            TRACE = False
            lg = dict(zip(LOGCOLS, FITLOG[-1]))
            rows.append(dict(seed=seed, original_seed=seed < 5, outlier_frac=float(outl.mean()), rmse_ps=rmse_ps, lam_ps=lam_ps,
                             rmse_psh=float(np.sqrt(np.mean((f.predict() - truth) ** 2))), **lg))
            if cap == 50 and seed < 5:
                traces += [dict(seed=seed, **tr) for tr in f.info["robust_trace"]]
            if cap == 5:                                         # 바꿔 끼운 함수 = 원래 함수 (비트 단위)
                g = SurfaceFit(Bt, pen)
                _ORIG(g, X, W, None, True, 100, 1e-4, (1e-8, 1e8), robust=("huber", DELTA, 5))
                eq = max(eq, float(np.abs(g.Theta - f.Theta).max()))
    pd.DataFrame(rows).to_csv(OUT / "synthetic.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT / "synthetic_trace.csv", index=False)
    print(f"synthetic done; max |Theta(traced) - Theta(original)| at cap 5 over 200 seeds = {eq:.1e}")


# ---------------------------------------------------------------- D6 (표 11·12)
def d6_task(task):
    cap, excl, scan = task
    import yaml

    import exp10_d6 as X10
    from src.data.config import load_config
    X10.CFG.update(calib="val", excl=bool(excl), anchors=False, tag="_e1", models=["PS", "cell", "PSH", "PS1H"],
                   comparators=False, f01_models=["PSH", "PS1H"])
    for k in ("PSH", "PS1H"):
        X10.BASES[k] = {**X10.BASES[k], "robust": ("huber", DELTA, cap)}
    ecfg = yaml.safe_load((ROOT / "configs/exp3.yaml").read_text(encoding="utf-8"))
    FITLOG.clear()
    rows = X10.run_scan(scan, ecfg, load_config(), ["test"])
    rows = [dict(cap=cap, excl=bool(excl), **r) for r in rows if r["model"] in ("PSH", "PS1H")]
    return rows, [(scan, bool(excl)) + lg for lg in FITLOG]


def stage_d6(workers):
    tasks = [(cap, excl, scan) for cap in CAPS for excl in (0, 1) for scan in range(1, 13)]
    rows, logs = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, lg in ex.map(d6_task, tasks):
            rows += r
            logs += lg
    pd.DataFrame(rows).to_csv(OUT / "d6_metrics.csv", index=False)
    pd.DataFrame(logs, columns=["scan", "excl"] + LOGCOLS).to_csv(OUT / "d6_fits.csv", index=False)


# ---------------------------------------------------------------- HYMN (표 13)
def hymn_task(cap):
    import expR1_4_robust as R4
    import expR1_7_hymn as H
    for k in ("PSH", "PS1H"):
        R4.SPEC[k] = {**R4.SPEC[k], "robust": ("huber", DELTA, cap)}
    H.REFS = ["PSH", "PS1H"]
    H.OUT = OUT / f"hymn_cap{cap}"
    FITLOG.clear()
    out_dir = H.run("test")
    m = pd.read_csv(out_dir / "metrics_test.csv")
    m.insert(0, "cap", cap)
    assert out_dir.parent == OUT and out_dir.name == f"hymn_cap{cap}"
    shutil.rmtree(out_dir, ignore_errors=True)                    # 이 스크립트가 만든 중간 폴더(점수 npz 포함)만 지움
    return m, list(FITLOG)


def stage_hymn(workers):
    ms, logs = [], []
    with ProcessPoolExecutor(max_workers=min(workers, len(CAPS))) as ex:
        for m, lg in ex.map(hymn_task, CAPS):
            ms.append(m)
            logs += lg
    pd.concat(ms).to_csv(OUT / "hymn_metrics.csv", index=False)
    pd.DataFrame(logs, columns=LOGCOLS).to_csv(OUT / "hymn_fits.csv", index=False)


# ---------------------------------------------------------------- 시뮬레이션 (표 14)
def sim_task(task):
    cell, rep, cap = task
    import expR1_5_sim as m
    if not hasattr(m, "_make_bank_registered"):
        m._make_bank_registered = m.make_bank

    def make_bank(ref):
        if ref in ("PSH", "PS1H"):
            return m.NormalSurfaceBank(m.T, K_t=m.T, time_basis="pspline", diff_order=1 if ref == "PS1H" else 2,
                                       robust=("huber", DELTA, cap))
        return m._make_bank_registered(ref)

    m.make_bank = make_bank
    m.REFS = ["PSH", "PS1H"]
    FITLOG.clear()
    rows = m.replicate((cell, rep))
    keep = [dict(cap=cap, cell=r["cell"], rep=r["rep"], ref=r["ref"], auc_pr=r["auc_pr"], lam_med=r["lam_med"]) for r in rows]
    return keep, [(cell["id"], rep) + lg for lg in FITLOG]


def stage_sim(workers, reps):
    import expR1_5_sim as m
    cells = [c for c in m.design() if c["id"] in SIM_CELLS]
    tasks = [(c, rep, cap) for cap in CAPS for c in cells for rep in range(reps)]
    rows, logs = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, lg in ex.map(sim_task, tasks, chunksize=10):
            rows += r
            logs += lg
    pd.DataFrame(rows).to_csv(OUT / "sim_metrics.csv", index=False)
    pd.DataFrame(logs, columns=["cell", "rep"] + LOGCOLS).to_csv(OUT / "sim_fits.csv", index=False)


# ---------------------------------------------------------------- 집계
def verdict(d, tol):
    return "win" if d > tol else ("loss" if d < -tol else "tie")


def _q(x, fmt=".4f"):
    x = pd.Series(x).dropna()
    if not len(x):
        return "n/a"
    return f"{x.median():{fmt}} / {x.quantile(.95):{fmt}} / {x.max():{fmt}}"


def unit_lines(F, unit, orig=None, split_windows=None):
    """첫 실행 뒤에 더한 기록. unit: 적합 단위의 설명. orig: 원래 단위의 이름(Composer 를 거친 적합만; 없으면 None).
    split_windows: 적합의 창 수가 이 값 이하인 것과 넘는 것을 나눠 본다(D6: 학습 1/10 과 전체 학습)."""
    if "d5_abs" not in F.columns:
        return []
    has_o = orig is not None and "d5_orig" in F.columns and F.d5_orig.notna().any()
    L = [f"  surface at stop minus surface after iteration 5 (added after the first run); median / 95% / max over fits",
         f"  fit units = {unit}; 'ratio' = max |diff| divided by the pooled residual scale (1.4826 MAD) of the same fit",
         "  cap   whole surface, max |diff|        RMS diff                       cells with training observations       ratio to residual scale"
         "        pooled residual scale, median"]
    for c in CAPS[1:]:
        f = F[F.cap == c]
        L.append(f"  {c:3d}   {_q(f.d5_abs):28s}   {_q(f.d5_rms):28s}   {_q(f.d5_abs_obs):28s}           {_q(f.d5_abs / f.res_scale, '.2f'):22s}         "
                 f"{f.res_scale.median():.4f}")
    if has_o:
        L.append(f"  the same in the original unit ({orig}); one fit unit = {F.unit_med.median():.2f} {orig} (median over fits of the median row scale)")
        L.append("  cap   whole surface, max |diff|        RMS diff                       cells with training observations       pooled residual scale, median")
        for c in CAPS[1:]:
            f = F[F.cap == c]
            L.append(f"  {c:3d}   {_q(f.d5_orig):28s}   {_q(f.d5_orig_rms):28s}   {_q(f.d5_orig_obs):28s}           {f.res_orig.median():.4f}")
    f = F[F.cap == 50]
    nc, cv = f[f.tol_stop == 0], f[f.tol_stop == 1]
    col, cu = ("step_orig", orig) if has_o else ("step_abs", "fit units")
    dcol = "d5_orig" if has_o else "d5_abs"
    L.append(f"  at cap 50: fits not stopped by tolerance = {len(nc)} of {len(f)}")
    if len(nc):
        L.append(f"    surface change in their last iteration, max abs ({cu}): {_q(nc[col])};  share above 0.01 / 0.1 {cu}: "
                 f"{(nc[col] > 0.01).mean():.3f} / {(nc[col] > 0.1).mean():.3f}")
        L.append(f"    their distance from the iteration-5 surface, max abs ({cu}): {_q(nc[dcol])};  fits stopped by tolerance: {_q(cv[dcol])}")
        L.append(f"    last maximum weight change among them: median {nc.last_change.median():.3f}, share above 0.1 = {(nc.last_change > 0.1).mean():.3f},"
                 f" share above 0.5 = {(nc.last_change > 0.5).mean():.3f}")
        L.append(f"    observations per fit (median): not stopped {nc.n_obs.median():.0f}, stopped {cv.n_obs.median():.0f};"
                 f"  windows per fit (median): {nc.n_win.median():.0f} vs {cv.n_win.median():.0f};"
                 f"  fits with a row of zero MAD scale: {(nc.rows_deg > 0).mean():.3f} vs {(cv.rows_deg > 0).mean():.3f}")
    g = F.copy()
    g["variant"] = g.dorder.map({1: "first-order (PS1H)", 2: "second-order (PSH)"}).fillna("other")
    if split_windows is not None:
        g["grp"] = np.where(g.n_win <= split_windows, f"windows <= {split_windows}", f"windows > {split_windows}")
        head = "by penalty order and training size"
    else:
        try:
            g["grp"] = pd.qcut(g.n_obs, 2, duplicates="drop").astype(str)
        except ValueError:
            g["grp"] = "all"
        head = "by penalty order and number of observations in the fit (halves)"
    L.append(f"  {head}: share stopped by tolerance at cap 5 / 10 / 20 / 50; at cap 50 the distance from the iteration-5 surface "
             f"({cu}; median / 95% / max), its ratio to the residual scale (median / 95%), iterations used (median)")
    for (var, grp), x in g.groupby(["variant", "grp"], observed=True):
        x50 = x[x.cap == 50]
        stops = " / ".join(f"{x[x.cap == c].tol_stop.mean():.3f}" for c in CAPS)
        L.append(f"    {var:20s} {grp:22s} fits {len(x50):5d}   {stops}   {_q(x50[dcol]):26s}   "
                 f"{(x50.d5_abs / x50.res_scale).median():.2f} / {(x50.d5_abs / x50.res_scale).quantile(.95):.2f}   {x50.outer.median():.0f}")
    return L


def conv_lines(name, F):
    L = [f"{name}: Huber fits per cap = " + ", ".join(f"{c}: {int((F.cap == c).sum())}" for c in CAPS)]
    L.append("  cap   stopped by tolerance   iterations used: median / 90% / max   max weight change at stop: median / max"
             "   surface vs cap 5 (max abs difference / node MAD scale): median / 95% / max")
    for c in CAPS:
        f = F[F.cap == c]
        L.append(f"  {c:3d}   {f.tol_stop.mean():6.3f}                 {f.outer.median():4.0f} / {f.outer.quantile(.9):4.0f} / {f.outer.max():3d}"
                 f"                    {f.last_change.median():.2e} / {f.last_change.max():.2e}"
                 f"                 {f.d5.median():.4f} / {f.d5.quantile(.95):.4f} / {f.d5.max():.4f}")
    f = F[F.cap == 50]
    L.append(f"  at cap 50: share of fits needing more than 5 / 10 / 20 iterations = "
             f"{(f.outer > 5).mean():.3f} / {(f.outer > 10).mean():.3f} / {(f.outer > 20).mean():.3f}")
    return L


def stage_summarize():
    L, printed_change, verdict_change = [], [], []

    def out(s=""):
        L.append(s)

    def cmp(tag, name, vals, tol=None, is_contrast=False):
        """vals: {cap: 값}. 적힌 자리(소수 셋째) 변화와 판정 변화를 모은다."""
        base = vals[5]
        line = f"  {name:58s}" + "  ".join(f"{vals[c]:+.4f}" if is_contrast else f"{vals[c]:.4f}" for c in CAPS)
        if is_contrast and tol is not None:
            vs = [verdict(vals[c], tol) for c in CAPS]
            line += "   " + " / ".join(vs)
            if len(set(vs)) > 1 or any(np.sign(vals[c]) != np.sign(base) for c in CAPS):
                verdict_change.append(f"{tag}: {name}")
        if any(round(vals[c], 3) != round(base, 3) for c in CAPS):
            printed_change.append(f"{tag}: {name} ({', '.join(f'{vals[c]:.3f}' for c in CAPS)})")
        out(line)

    out("Sensitivity of the Huber results to the outer-iteration cap (post hoc; registered values are those of cap 5)")
    out("caps: " + ", ".join(str(c) for c in CAPS) + "; tolerance on the maximum weight change 1e-3; delta 1.345")

    # ---- synthetic
    if (OUT / "synthetic.csv").exists():
        s = pd.read_csv(OUT / "synthetic.csv")
        out()
        out("== Remark 4: synthetic check (analysis/61 data; seeds 0-4 are the runs in the manuscript, 0-199 the extension)")
        out("  seeds  cap   RMSE PS   RMSE PSH  ratio   iterations (min/median/max)  stopped by tolerance  mean weight   lambda PSH (min-max)   lambda PS (min-max)")
        for lab, d in (("0-4", s[s.original_seed]), ("0-199", s)):
            for c in CAPS:
                x = d[d.cap == c]
                out(f"  {lab:5s}  {c:3d}   {x.rmse_ps.mean():.4f}    {x.rmse_psh.mean():.4f}    {x.rmse_ps.mean() / x.rmse_psh.mean():4.1f}    "
                    f"{x.outer.min():2d} / {x.outer.median():4.1f} / {x.outer.max():2d}              {x.tol_stop.mean():.3f}"
                    f"                 {x.weight_mean.mean():.3f}         {x.lam.min():.3f}-{x.lam.max():.3f}            {x.lam_ps.min():.2f}-{x.lam_ps.max():.2f}")
        o = s[s.original_seed]
        r5, r50 = o[o.cap == 5], o[o.cap == 50]
        for nm, a, b, nd in (("RMSE PSH (mean of 5 seeds)", r5.rmse_psh.mean(), r50.rmse_psh.mean(), 3),
                             ("mean weight", r5.weight_mean.mean(), r50.weight_mean.mean(), 2),
                             ("lambda PSH min", r5.lam.min(), r50.lam.min(), 2), ("lambda PSH max", r5.lam.max(), r50.lam.max(), 2)):
            if round(a, nd) != round(b, nd):
                verdict_change.append(f"Remark 4: {nm} {a:.{nd}f} -> {b:.{nd}f}")
        tr = pd.read_csv(OUT / "synthetic_trace.csv")
        out("  per-iteration trace at cap 50, seed 0 (max weight change, lambda, surface change vs previous iteration in MAD units, Huber loss):")
        for _, q in tr[tr.seed == 0].iterrows():
            out(f"    it {int(q.iteration):2d}  {q.max_weight_change:.2e}  lam {q['lam']:.4f}  dsurf {q.surface_change:.2e}  loss {q.huber_loss:.4f}")
        mono = all(np.all(np.diff(tr[tr.seed == k].huber_loss.to_numpy()) <= 1e-9) for k in range(5))
        out(f"  Huber loss non-increasing over iterations in all five seeds: {mono} (scale and lambda are re-estimated each iteration)")
        if "d5_abs" in s.columns:
            x50 = s[s.cap == 50]
            out(f"  surface at stop minus surface after iteration 5 at cap 50, data units (noise SD 0.1), 200 seeds: max abs median / 95% / max = "
                f"{_q(x50.d5_abs, '.5f')};  pooled residual scale median {x50.res_scale.median():.4f}")

    # ---- D6
    if (OUT / "d6_metrics.csv").exists():
        d = pd.read_csv(OUT / "d6_metrics.csv")
        d["main"] = ~d.scenario.astype(str).str.contains("x")
        key = ["scan", "scenario", "seed", "cond", "cond_seed", "model"]
        out()
        out("== D6, test split (Tables 11 and 12)")
        worst = 0.0
        for excl, fn in ((False, "metrics_design_test.csv"), (True, "metrics_excl_design_test.csv")):
            st = pd.read_csv(ROOT / "results/exp10/design" / fn, encoding="utf-8-sig")
            st = st[st.model.isin(["PSH", "PS1H"])].set_index(key)
            mine = d[(d.cap == 5) & (d.excl == excl)].set_index(key)
            j = st[["auc_pr", "hitrate"]].join(mine[["auc_pr", "hitrate"]], rsuffix="_new", how="inner")
            worst = max(worst, float((j.auc_pr - j.auc_pr_new).abs().max()), float((j.hitrate - j.hitrate_new).abs().max()))
            out(f"  reproduction at cap 5 ({'excluded' if excl else 'SD'} evaluation): {len(j)} of {len(st)} stored rows matched")
        out(f"  max |stored - recomputed| over AUC-PR and HitRate at cap 5 = {worst:.1e}")
        cmpf = pd.read_csv(ROOT / "results/exp10/design/compare_test.csv", encoding="utf-8-sig")
        rob = pd.read_csv(ROOT / "results/expR1/robust/metrics_d6_test.csv", encoding="utf-8-sig")
        rob["main"] = ~rob.scenario.astype(str).str.contains("x")
        out("  value / contrast" + " " * 44 + "  ".join(f"cap {c:<3d}" for c in CAPS) + "   verdict by cap (tol 0.0171)")
        for excl, en, ev in ((False, "SD", "full"), (True, "excluded", "excl")):
            for main, sn in ((True, "main"), (False, "x3")):
                row = cmpf[(cmpf["eval"] == ("이상값 제외" if excl else "SD")) & (cmpf.scen == ("주" if main else "×3"))].iloc[0]
                for mdl in ("PSH", "PS1H"):
                    v = {c: float(d[(d.cap == c) & (d.excl == excl) & (d.main == main) & (d.cond == "full") & (d.model == mdl)].auc_pr.mean())
                         for c in CAPS}
                    cmp("D6", f"{en}, {sn}: {mdl} AUC-PR", v)
                    if main:
                        ref = "PS" if mdl == "PSH" else "Z1"
                        cmp("D6", f"{en}, {sn}: {mdl} - {'PS' if ref == 'PS' else 'node mean'} (Table 11)",
                            {c: v[c] - float(row[ref]) for c in CAPS}, tol=0.0171, is_contrast=True)
                        r2 = "CMI" if mdl == "PSH" else "NMed"
                        base = float(rob[(rob["eval"] == ev) & rob.main & (rob.ref == r2)].auc_pr.mean())
                        cmp("D6", f"{en}, {sn}: {mdl} - {'CMI' if r2 == 'CMI' else 'node median'} (Table 12)",
                            {c: v[c] - base for c in CAPS}, tol=0.0171, is_contrast=True)
        ex = d[(d.excl == True) & d.main]                      # noqa: E712
        cmp("D6", "excluded, main, training 1/10: PS1H AUC-PR",
            {c: float(ex[(ex.cap == c) & (ex.cond == "f0.1") & (ex.model == "PS1H")].auc_pr.mean()) for c in CAPS})
        cmp("D6", "excluded, main: PS1H HitRate",
            {c: float(ex[(ex.cap == c) & (ex.cond == "full") & (ex.model == "PS1H")].hitrate.mean()) for c in CAPS})
        fd = pd.read_csv(OUT / "d6_fits.csv")
        for ln in conv_lines("  convergence", fd) + unit_lines(fd, "rows standardised by their training SD", orig="m", split_windows=2):
            out(ln)

    # ---- HYMN
    if (OUT / "hymn_metrics.csv").exists():
        import json
        h = pd.read_csv(OUT / "hymn_metrics.csv")
        st = pd.read_csv(ROOT / "results/expR1/hymn/metrics_test.csv", encoding="utf-8-sig")
        tol = float(json.loads((ROOT / "results/expR1/hymn/tolerance.json").read_text(encoding="utf-8"))["tol"])
        key = ["cond", "cond_seed", "scenario", "size", "seed", "ref", "eval"]
        j = st[st.ref.isin(["PSH", "PS1H"])].set_index(key)[["auc_pr"]].join(h[h.cap == 5].set_index(key)[["auc_pr"]], rsuffix="_new", how="inner")
        out()
        out("== HYMN, test split (Table 13)")
        out(f"  reproduction at cap 5: {len(j)} stored rows matched; max |stored - recomputed| AUC-PR = {float((j.auc_pr - j.auc_pr_new).abs().max()):.1e}")
        out("  value / contrast" + " " * 44 + "  ".join(f"cap {c:<3d}" for c in CAPS) + f"   verdict by cap (tol {tol:.4f})")

        def mean_of(df, cond, size, ev, ref):
            return float(df[(df.cond == cond) & (df["size"] == size) & (df["eval"] == ev) & (df.ref == ref)].auc_pr.mean())

        for cond, size, ev, nm in (("N", "x1", "full", "complete, main"), ("N", "x3", "full", "complete, x3"),
                                   ("N", "x1", "excl", "excluded, main"), ("M", "x1", "full", "70 % loss, complete, main")):
            v = {mdl: {c: mean_of(h[h.cap == c], cond, size, ev, mdl) for c in CAPS} for mdl in ("PSH", "PS1H")}
            for mdl in ("PSH", "PS1H"):
                cmp("HYMN", f"{nm}: {mdl} AUC-PR", v[mdl])
            if ev == "full":
                for a, b in (("PSH", "PS"), ("PSH", "CMI"), ("PS1H", "NMed")):
                    base = mean_of(st, cond, size, ev, b)
                    cmp("HYMN", f"{nm}: {a} - {b}", {c: v[a][c] - base for c in CAPS}, tol=tol, is_contrast=True)
        fh_ = pd.read_csv(OUT / "hymn_fits.csv")
        for ln in conv_lines("  convergence", fh_) + unit_lines(fh_, "rows standardised by their training SD", orig="m"):
            out(ln)

    # ---- 시뮬레이션
    if (OUT / "sim_metrics.csv").exists():
        s = pd.read_csv(OUT / "sim_metrics.csv")
        st = pd.concat([pd.read_csv(ROOT / "results/expR1/sim/metrics.csv"), pd.read_csv(ROOT / "results/expR1/sim/cells43_metrics.csv")])
        st = st[st.cell.isin(SIM_CELLS)]
        key = ["cell", "rep", "ref"]
        j = st[st.ref.isin(["PSH", "PS1H"])].set_index(key)[["auc_pr"]].join(s[s.cap == 5].set_index(key)[["auc_pr"]], rsuffix="_new", how="inner")
        out()
        out("== Simulation (Table 14 and the text of Section 4.8); 100 replicates per cell")
        out(f"  reproduction at cap 5: {len(j)} stored rows matched; max |stored - recomputed| AUC-PR = {float((j.auc_pr - j.auc_pr_new).abs().max()):.1e}")
        out("  contrast (mean paired difference)" + " " * 27 + "  ".join(f"cap {c:<3d}" for c in CAPS) + "   verdict by cap, tol = max(0.01, 2 SE)")
        for cell, a, b, nm in ((23, "PSH", "PS", "contaminated normal"), (23, "PSH", "CMI", "contaminated normal"),
                               (22, "PSH", "PS", "t3"), (22, "PSH", "CMI", "t3"),
                               (44, "PS1H", "NMed", "flat profile, t3"), (45, "PS1H", "NMed", "flat profile, contaminated normal")):
            base = st[(st.cell == cell) & (st.ref == b)].set_index("rep").auc_pr
            vals, vs = {}, []
            for c in CAPS:
                x = (s[(s.cap == c) & (s.cell == cell) & (s.ref == a)].set_index("rep").auc_pr - base).dropna()
                se = float(x.std(ddof=1) / np.sqrt(len(x)))
                vals[c] = float(x.mean())
                vs.append(verdict(vals[c], max(0.01, 2 * se)))
            name = f"cell {cell} ({nm}): {a} - {b}"
            out(f"  {name:58s}" + "  ".join(f"{vals[c]:+.4f}" for c in CAPS) + "   " + " / ".join(vs))
            if len(set(vs)) > 1 or any(np.sign(vals[c]) != np.sign(vals[5]) for c in CAPS):
                verdict_change.append(f"simulation: {name}")
            if any(round(vals[c], 3) != round(vals[5], 3) for c in CAPS):
                printed_change.append(f"simulation: {name} ({', '.join(f'{vals[c]:+.3f}' for c in CAPS)})")
        out("  mean AUC-PR by cell (rows: cell, reference)")
        for cell in SIM_CELLS:
            for mdl in ("PSH", "PS1H"):
                v = {c: float(s[(s.cap == c) & (s.cell == cell) & (s.ref == mdl)].auc_pr.mean()) for c in CAPS}
                out(f"    cell {cell:2d} {mdl:5s}" + " " * 42 + "  ".join(f"{v[c]:.4f}" for c in CAPS))
        out("  training contamination (statement 'changed every reference by less than 0.01'): mean AUC-PR(p) - mean AUC-PR(p = 0)")
        for base_cell, cs in ((22, (39, 40)), (23, (41, 42))):
            for cc in cs:
                for mdl in ("PSH", "PS1H"):
                    v = {c: float(s[(s.cap == c) & (s.cell == cc) & (s.ref == mdl)].auc_pr.mean()
                                  - s[(s.cap == c) & (s.cell == base_cell) & (s.ref == mdl)].auc_pr.mean()) for c in CAPS}
                    out(f"    cell {cc} vs {base_cell}, {mdl:5s}" + " " * 36 + "  ".join(f"{v[c]:+.4f}" for c in CAPS))
                    if any(abs(v[c]) >= 0.01 for c in CAPS) != (abs(v[5]) >= 0.01):
                        verdict_change.append(f"simulation: contamination statement, cell {cc} {mdl}")
        fs = pd.read_csv(OUT / "sim_fits.csv")
        for ln in conv_lines("  convergence", fs) + unit_lines(fs, "rows standardised (one noise SD is about 0.34 fit units)"):
            out(ln)

    out()
    out("== Classification by the criteria fixed before the run")
    out(f"  printed third-decimal values that differ from cap 5 at some cap: {len(printed_change)}")
    for x in printed_change:
        out(f"    {x}")
    out(f"  contrasts or Remark 4 figures whose sign, verdict or printed value changes: {len(verdict_change)}")
    for x in verdict_change:
        out(f"    {x}")
    level = 2 if verdict_change else (1 if printed_change else 0)
    out(f"  level = {level}")
    txt = "\n".join(L) + "\n"
    with open(OUT / "summary.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["synthetic", "d6", "hymn", "sim", "summarize"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.stage == "synthetic":
        stage_synthetic()
    elif args.stage == "d6":
        stage_d6(args.workers)
    elif args.stage == "hymn":
        stage_hymn(args.workers)
    elif args.stage == "sim":
        stage_sim(args.workers, args.reps)
    else:
        stage_summarize()
    print(f"{args.stage} finished in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
