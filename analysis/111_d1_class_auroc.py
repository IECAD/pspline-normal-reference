"""표 1 의 D1 회고 점검(analysis/92, 92b)을 AUROC 로 다시 본다 — 사후 (심사 의견 심3-4, 2026-12-24).

점은 92 가 저장한 것 그대로다(방 × 조건 × 조건 시드 × 기준; x = σ_R 비율² − 1, 방마다 상수배의 V_e).
지표만 analysis/110 이 다시 채점해 받아 적은 값(results/resubmit_r1/D1_loss_auroc/metrics_imputation_d1_test.csv)의 평균으로 바꾼다.
새로 채점하는 것은 없다. 회귀와 F 검정은 92b 와 같은 식이다.
실행 전에 적어 둔 것: paper/mathematics/resubmit_r1/대응_심사자3.md 의 "표 1 의 D1 회고 점검을 AUROC 로".
출력: results/resubmit_r1/D1_loss_auroc/class_regression.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PTS = ROOT / "analysis/out/92_theorem1_d1_points.csv"
MET = ROOT / "results/resubmit_r1/D1_loss_auroc/metrics_imputation_d1_test.csv"
OUT = ROOT / "results/resubmit_r1/D1_loss_auroc/class_regression.txt"
CLASS = ["cellfill", "cellinterp", "PS"]
KEY = ["space", "family", "level", "cond_seed", "basis"]


def ols(y, X):
    X, y = np.asarray(X, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return coef, r, float(r @ r), len(y) - X.shape[1]


def f_test(rss0, dof0, rss1, dof1):
    F = ((rss0 - rss1) / (dof0 - dof1)) / (rss1 / dof1)
    return F, 1.0 - stats.f.cdf(F, dof0 - dof1, dof1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = pd.read_csv(PTS)
    R["level"] = R.level.astype(str)
    M = pd.read_csv(MET)
    M = M[M.scenario.str.match(r"^SC\d$")]
    M["level"] = M.level.astype(str)
    a = M.groupby(KEY)[["auc_pr", "auroc"]].mean().reset_index()
    R = R.merge(a, on=KEY, how="left").dropna(subset=["auc_test"])
    L = ["표 1 의 D1 회고 점검을 AUROC 로 (analysis/111_d1_class_auroc.py; 사후)", "",
         f"점 {len(R)}개. 다시 채점한 AUC-PR 평균과 92 의 저장값의 최대 차 {float((R.auc_pr - R.auc_test).abs().max()):.1e}; AUROC 결측 {int(R.auroc.isna().sum())}.", ""]
    for col, name in (("auc_test", "AUC-PR (92b 의 재현)"), ("auroc", "AUROC")):
        L += [f"== {name}: 동치류(채움·보간·PS) 안 회귀 지표 = Φ0 + κ x, 기준 더미의 F 검정 ==",
              f"{'방':<10}{'점':>4} {'x 범위':>14} {'Φ0':>8} {'κ':>9} {'R²':>7} {'잔차 SD':>9} {'PS 더미':>9} {'보간 더미':>10} {'F':>7} {'p':>9} {'단위 채움 점의 평균 잔차':>14} {'(점 수)':>7}"]
        for sp, sub in R.groupby("space"):
            cls = sub[sub.basis.isin(CLASS)]
            y = cls[col].to_numpy()
            X0 = np.column_stack([np.ones(len(cls)), cls.x])
            c0, r0, rss0, dof0 = ols(y, X0)
            D = pd.get_dummies(cls.basis).reindex(columns=["cellinterp", "PS"], fill_value=0).to_numpy(float)
            c1, r1, rss1, dof1 = ols(y, np.column_stack([X0, D]))
            F, p = f_test(rss0, dof0, rss1, dof1)
            r2 = 1 - rss0 / float(((y - y.mean()) ** 2).sum())
            cell = sub[(sub.basis == "cell") & (sub.x < 2.0)]
            res = cell[col] - (c0[0] + c0[1] * cell.x)
            L.append(f"{sp:<10}{len(cls):>4} {cls.x.min():>6.2f}–{cls.x.max():<6.2f} {c0[0]:>8.4f} {c0[1]:>+9.4f} {r2:>7.3f} {np.sqrt(rss0 / dof0):>9.4f} "
                     f"{c1[3]:>+9.4f} {c1[2]:>+10.4f} {F:>7.2f} {p:>9.3g} {res.mean():>+14.4f} {len(cell):>7}")
        L.append("")
    # 교실: PS − 보간의 관측 차와 κ·Δx (r = 0.7, 조건 시드 0–2) — 표 1 의 셋째 행과 같은 비교
    L += ["== 교실, 무작위 r = 0.7: PS − 보간의 관측 차와 κ·Δx (조건 시드 0 / 1 / 2) =="]
    sub = R[R.space == "classroom"]
    cls = sub[sub.basis.isin(CLASS)]
    for col, name in (("auc_test", "AUC-PR"), ("auroc", "AUROC")):
        c0, *_ = ols(cls[col].to_numpy(), np.column_stack([np.ones(len(cls)), cls.x]))
        g = sub[(sub.level == "r=0.7") & sub.basis.isin(["cellinterp", "PS"])].pivot_table(index="cond_seed", columns="basis", values=["x", col])
        obs = (g[(col, "PS")] - g[(col, "cellinterp")]).to_numpy()
        pred = (-c0[1] * (g[("x", "cellinterp")] - g[("x", "PS")])).to_numpy()
        L.append(f"{name:<7} 예측 " + " / ".join(f"{v:+.4f}" for v in pred) + "   관측 " + " / ".join(f"{v:+.4f}" for v in obs)
                 + f"   최대 |차| {float(np.abs(pred - obs).max()):.4f}")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
