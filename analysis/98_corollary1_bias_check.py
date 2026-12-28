"""따름정리 1 의 편향 항 확인 (2026-12-23, 재투고본 1차 심사 — 심사자 1 주요 5, 심사자 3 의 5번).

모두 관측된 행(C = c·I)에서 P-spline 의 평활 편향은 b = E m̂ − m = (B H⁻¹ BᵀC − I) m = −λ B H⁻¹ P θ_m,  H = BᵀCB + λP.
K = T 이고 B 가 비특이면 ‖b‖ ≤ (λ/c)·‖B⁻ᵀ P θ_m‖ (아래 'bound' 열). 편향의 행 내 산포 β² = T⁻¹ Σ (b_t − b̄)².
확인하는 것
  (1) λ 고정에서 c 가 늘 때 β² 가 σ²(1 − 1/T)/c (셀 평균의 E V_e) 에 견주어 어떻게 줄어드는가 — 매끄러운/거친 프로파일.
  (2) REML 이 고른 λ 가 학습 창 수 N 에 따라 유계인가 (R1-5 저장 출력 results/expR1/sim/metrics.csv 의 lam_med; 시뮬레이션 출력만 읽는다).
사용법: python analysis/98_corollary1_bias_check.py      출력: analysis/out/98_corollary1_bias_check.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.pspline import bspline_basis, diff_matrix  # noqa: E402

OUT = ROOT / "analysis/out/98_corollary1_bias_check.txt"
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def main():
    T = K = 12
    B = bspline_basis(T, K)
    D = diff_matrix(K, 2)
    P = D.T @ D
    t = np.arange(T)
    out(f"basis: cubic, K = T = {T}, d = 2;  cond(B) = {np.linalg.cond(B):.1f};  noise variance sigma^2 = 1")
    for name, m in (("sine, 1 cycle, amplitude 2 (smooth; base condition of Section 4.8)", 2.0 * np.sin(2 * np.pi * t / T)),
                    ("sine, 3 cycles, amplitude 2 (rough)", 2.0 * np.sin(2 * np.pi * 3 * t / T))):
        theta = np.linalg.solve(B, m)
        cnorm = float(np.linalg.norm(np.linalg.solve(B.T, P @ theta)))           # ‖B⁻ᵀ P θ_m‖
        out()
        out(f"profile: {name};  ||B^-T P theta_m|| = {cnorm:.3f}")
        out("lambda    c   rms(b)     bound (lam/c)*||.||/sqrt(T)   beta2      cellmean EV_e = (1-1/T)/c   beta2 / cellmean")
        for lam in (0.1, 0.5, 1.2, 2.0, 5.0):               # REML 중앙값: 매끄러운 L1 약 1.0–1.3, 거친 L2 약 0.1 (아래 표)
            for c in (3, 5, 10, 20, 40, 80):
                H = c * B.T @ B + lam * P
                b = B @ np.linalg.solve(H, c * B.T @ m) - m
                rms = float(np.sqrt(np.mean(b**2)))
                beta2 = float(np.mean((b - b.mean()) ** 2))
                cm = (1 - 1 / T) / c
                out(f"{lam:5.1f}  {c:3d}   {rms:.3e}  {lam / c * cnorm / np.sqrt(T):.3e}                  {beta2:.3e}  {cm:.3e}                   {beta2 / cm:.4f}")

    df = pd.read_csv(ROOT / "results/expR1/sim/metrics.csv", encoding="utf-8-sig")
    ps = df[(df.ref == "PS") & (df.miss == "MCAR") & (df.r == 0.0) & (df.noise == "G") & (df.p == 0.0)
            & (df.atype == "mix") & (df.mag == 2.0)]
    out()
    out("REML-selected lambda for PS (lam_med = median over the 12 nodes of a replicate), no missingness, Gaussian noise")
    out("quartiles over 100 replicates, by profile L and number of training windows N:")
    out(ps.groupby(["L", "N"]).lam_med.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
