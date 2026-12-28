"""D1 동치류 안 회귀를 '공통 원점'으로 다시 본다 — 사후 재분석 (2026-12-24; analysis/111 의 결과를 본 뒤에 정한 분석이다).

92·92b 의 x 는 각 기준이 '자기 자신의 결측 없는 상태'에서 얼마나 늘었는지다: x_b = (σ_R(b, 조건) / σ_R(b, 기준))² − 1.
그래서 기준들 사이의 출발점 차이(결측 없는 상태의 기준 오차)는 x 에 들어가지 않고 기준 더미로 간다.
여기서는 모든 기준을 셀 평균의 결측 없는 상태에 대해 잰다: x'_b = (σ_R(b, 조건) / σ_R(cell, 기준))² − 1  (행별 비의 기하평균, 92 와 같은 방식).
x'_b = (1 + x_b) · c_b − 1,  c_b = exp(2 · 행 평균[log σ_R(b, 기준) − log σ_R(cell, 기준)]).
σ_R 은 깨끗한 검증 창의 잔차 표준편차다(테스트 분할은 쓰지 않는다). 지표는 110 이 받아 적은 값이다. 새로 채점하는 것은 없다.
출력: results/resubmit_r1/D1_loss_auroc/class_regression_common_origin.txt
"""
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from exp6_conditions import spec_for  # noqa: E402
from exp6_imputation import BASES  # noqa: E402
from node_model_eval import build, full_spec  # noqa: E402
from src.data.config import load_config  # noqa: E402
from src.data.load import load_windows  # noqa: E402

PTS = ROOT / "analysis/out/92_theorem1_d1_points.csv"
MET = ROOT / "results/resubmit_r1/D1_loss_auroc/metrics_imputation_d1_test.csv"
OUT = ROOT / "results/resubmit_r1/D1_loss_auroc/class_regression_common_origin.txt"
CLASS = ["cellfill", "cellinterp", "PS"]
KEY = ["space", "family", "level", "cond_seed", "basis"]


def baseline_sd():
    """방마다 결측 없는 학습 자료로 cell 과 PS 를 적합하고 행별 σ_R(깨끗한 검증 잔차의 SD)을 돌려준다 (92 의 measure 와 같은 호출)."""
    dcfg = load_config()
    ecfg = yaml.safe_load((ROOT / "configs/exp3.yaml").read_text(encoding="utf-8"))
    code = ecfg["ids"]["F01"]
    out = {}
    for unit, sp in ecfg["datasets"]["d1"]["spaces"].items():
        full = load_windows("d1", sp["normal"], dcfg)
        X, rows, meta = full["X"], full["rows"], full["meta"]
        split = meta["split"].to_numpy()
        nodes = np.array([f"{unit}/{n.split('/')[-1]}" for n in meta["node"]])
        W = np.isfinite(X).astype(float)
        tr, va = split == "train", split == "val"
        for bid in ("cell", "PS"):
            comp, bank, K = build(code, full_spec(spec_for(bid, 12, BASES), ecfg), ecfg, "d1", X[tr], W[tr], rows, nodes[tr], X[va], W[va], nodes[va])
            out[(unit, bid)] = np.maximum(np.asarray(bank.sd, float), 1e-12)
    return out


def ols(y, X):
    X, y = np.asarray(X, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return coef, float(r @ r), len(y) - X.shape[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sd = baseline_sd()
    R = pd.read_csv(PTS)
    R["level"] = R.level.astype(str)
    M = pd.read_csv(MET)
    M["level"] = M.level.astype(str)
    R = R.merge(M.groupby(KEY)[["auc_pr", "auroc"]].mean().reset_index(), on=KEY, how="left").dropna(subset=["auc_test"])
    L = ["D1 동치류 안 회귀, 공통 원점 (analysis/112_d1_common_origin.py; 사후 재분석 — 111 의 결과를 본 뒤에 정함)", "",
         "x  = (σ_R(b, 조건) / σ_R(b, 기준))² − 1      : 92·92b 와 원고 표 1 의 정의 (각 기준 자신의 결측 없는 상태가 원점)",
         "x' = (σ_R(b, 조건) / σ_R(cell, 기준))² − 1   : 셀 평균의 결측 없는 상태가 공통 원점", ""]
    for sp in sorted({k[0] for k in sd}):
        a, b = sd[(sp, "cell")], sd[(sp, "PS")]
        c = float(np.exp(2.0 * np.mean(np.log(b) - np.log(a))))
        chk = R[(R.space == sp) & (R.family == "base") & (R.basis == "cell")].sd_mean.iloc[0]
        L.append(f"{sp}: 결측 없는 상태의 σ_R 평균 cell {a.mean():.5f} (92 의 저장값 {chk:.5f}), PS {b.mean():.5f}; "
                 f"c_PS = {c:.4f}, 곧 P-spline 의 출발점은 x' = {c - 1:+.4f}")
        R.loc[(R.space == sp), "c"] = np.where(R[R.space == sp].basis == "PS", c, 1.0)
    R["xc"] = (1.0 + R.x) * R.c - 1.0
    L.append("")
    hdr = f"{'방':<10}{'지표':<8}{'원점':<6}{'κ':>9}{'R²':>7}{'잔차 SD':>9}{'PS 더미':>9}{'보간 더미':>10}{'F':>7}{'p':>10}{'단위 채움 평균 잔차':>12}"
    L.append(hdr)
    for sp, sub in R.groupby("space"):
        cls = sub[sub.basis.isin(CLASS)]
        for col, nm in (("auc_pr", "AUC-PR"), ("auroc", "AUROC")):
            for xn, on in (("x", "자기"), ("xc", "공통")):
                y = cls[col].to_numpy()
                X0 = np.column_stack([np.ones(len(cls)), cls[xn]])
                c0, rss0, d0 = ols(y, X0)
                D = pd.get_dummies(cls.basis).reindex(columns=["cellinterp", "PS"], fill_value=0).to_numpy(float)
                c1, rss1, d1 = ols(y, np.column_stack([X0, D]))
                F = ((rss0 - rss1) / (d0 - d1)) / (rss1 / d1)
                p = 1.0 - stats.f.cdf(F, d0 - d1, d1)
                cell = sub[(sub.basis == "cell") & (sub[xn] < 2.0)]
                res = float((cell[col] - (c0[0] + c0[1] * cell[xn])).mean())
                L.append(f"{sp:<10}{nm:<8}{on:<6}{c0[1]:>+9.4f}{1 - rss0 / float(((y - y.mean()) ** 2).sum()):>7.3f}{np.sqrt(rss0 / d0):>9.4f}"
                         f"{c1[3]:>+9.4f}{c1[2]:>+10.4f}{F:>7.2f}{p:>10.3g}{res:>+12.4f}")
    # 결측 없는 상태의 PS − cell: 관측과 공통 원점 직선이 주는 값
    L += ["", "결측 없는 상태의 PS − 셀 평균: 관측과 κ' · (c_PS − 1) (공통 원점 직선의 기울기 × 출발점 차)"]
    for sp, sub in R.groupby("space"):
        cls = sub[sub.basis.isin(CLASS)]
        b0 = sub[sub.family == "base"].set_index("basis")
        for col, nm in (("auc_pr", "AUC-PR"), ("auroc", "AUROC")):
            c0, *_ = ols(cls[col].to_numpy(), np.column_stack([np.ones(len(cls)), cls.xc]))
            L.append(f"{sp:<10}{nm:<8}관측 {b0.loc['PS', col] - b0.loc['cell', col]:+.4f}   직선 {c0[1] * (b0.loc['PS', 'xc'] - b0.loc['cell', 'xc']):+.4f}")
    # 표 1 셋째 행의 D1 부분(교실, 무작위 r = 0.7, 조건 시드 0–2): PS − 보간의 관측 차와 κ · Δx, 두 원점에서
    L += ["", "교실, 무작위 r = 0.7: PS − 보간의 관측 차와 직선이 주는 값 (조건 시드 0 / 1 / 2)"]
    sub = R[R.space == "classroom"]
    cls = sub[sub.basis.isin(CLASS)]
    for col, nm in (("auc_pr", "AUC-PR"), ("auroc", "AUROC")):
        g = sub[(sub.level == "r=0.7") & sub.basis.isin(["cellinterp", "PS"])].pivot_table(index="cond_seed", columns="basis", values=["x", "xc", col])
        obs = (g[(col, "PS")] - g[(col, "cellinterp")]).to_numpy()
        L.append(f"{nm:<8}관측          " + " / ".join(f"{v:+.4f}" for v in obs))
        for xn, on in (("x", "자기"), ("xc", "공통")):
            c0, *_ = ols(cls[col].to_numpy(), np.column_stack([np.ones(len(cls)), cls[xn]]))
            pred = (-c0[1] * (g[(xn, "cellinterp")] - g[(xn, "PS")])).to_numpy()
            L.append(f"{'':<8}직선, 원점 {on}  " + " / ".join(f"{v:+.4f}" for v in pred) + f"   최대 |차| {float(np.abs(pred - obs).max()):.4f}")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
