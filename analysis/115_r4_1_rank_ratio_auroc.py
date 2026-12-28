"""R4-1 (1000 반복)에서 '순서는 V_e 를 따른다'와 '단위 채움의 비율(A2)'을 AUROC 로도 본다 — 등록 밖, 사후 (2026-12-24).

원고 Remark 5(c)·표 1 여섯째 행·4.8절의 고친 문안에 넣을 값이다(paper/mathematics/resubmit_r1/대응_심사자3.md 2026-12-24 낮 덧붙임).
  (가) 같은 칸의 두 기준 a, b 가 V(a) ≤ 0.9 V(b) 이고 차가 0.01 이상일 때(V = 반복 평균 V_e / s², s 는 잡음 척도)
       지표(a) > 지표(b) 인지. 어긋나는 쌍을 모두 적는다. 차와 SE 는 반복마다 짝지은 값이다.
       등록 판정 P4(analysis/106)는 적용 범위 안의 쌍만 판정했고, 범위 없는 쌍은 수만 적었다(1607쌍 가운데 1600).
  (나) R3-1 묶음 A(칸 100–105)의 κ 없는 비율 A1 = (PS − CF)/(PS − CI), A2 = (PS − CG)/(PS − CI) 를 두 지표로.
       등록 예측(R3-1)은 A1 1.23, A2 1.56 이다. R3-1 의 판정은 AUC-PR 로 했다(analysis/out/106_r4_1_r3rules.md).
판정 규칙은 없다.
출력: analysis/out/115_r4_1_rank_ratio_auroc.txt
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/expR4/r4-1"
OUT = ROOT / "analysis/out/115_r4_1_rank_ratio_auroc.txt"
REFS_SKIP = ("ORACLE",)


def scale(noise):
    return float(noise.split("@")[1]) if "@" in noise else 1.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = pd.read_parquet(RUN / "metrics.parquet")
    design = json.loads((RUN / "design.json").read_text(encoding="utf-8"))
    s2 = {c["id"]: scale(c["cfg"]["noise"]) ** 2 for c in design}
    cfg = {c["id"]: c["cfg"] for c in design}
    D = D[~D.ref.isin(REFS_SKIP)].copy()
    M = D.groupby(["cell", "ref"], as_index=False)[["auroc", "auc_pr", "Ve", "c4"]].mean()
    M["V"] = M.Ve / M.cell.map(s2)

    L = ["R4-1 (1000 반복): 순서와 κ 없는 비율을 두 지표로 (analysis/115_r4_1_rank_ratio_auroc.py; 등록 밖, 사후)", ""]

    # (가) 순서
    L.append("== (가) 같은 칸에서 V(a) ≤ 0.9 V(b), V(b) − V(a) ≥ 0.01 인 쌍: 지표(a) > 지표(b) 인가 ==")
    L.append("V = 반복 평균 V_e / s². 차 = 지표(b) − 지표(a) 의 반복별 짝 평균, 괄호는 SE. 어긋남 = 차 ≥ 0.")
    pairs = []
    for cell, g in M.groupby("cell"):
        rows = list(g.itertuples(index=False))
        for a, b in itertools.permutations(rows, 2):
            if a.V <= 0.9 * b.V and (b.V - a.V) >= 0.01:
                pairs.append((cell, a, b))
    L.append(f"쌍의 수: {len(pairs)} (61칸, 기준 10개; 값이 같은 기준끼리는 쌍이 아니다)")
    for col, nm in (("auroc", "AUROC"), ("auc_pr", "AUC-PR")):
        bad = [(cell, a, b) for cell, a, b in pairs if not (getattr(a, col) > getattr(b, col))]
        L.append("")
        L.append(f"-- {nm}: 어긋나는 쌍 {len(bad)}개 ({len(pairs) - len(bad)}/{len(pairs)} 이 순서대로) --")
        L.append("칸 | 설계 | a | b | V(a) | V(b) | c4(a) | c4(b) | 차 (SE)")
        for cell, a, b in bad:
            da = D[(D.cell == cell) & (D.ref == a.ref)].set_index("rep")[col]
            db = D[(D.cell == cell) & (D.ref == b.ref)].set_index("rep")[col]
            d = (db - da).dropna()
            se = d.std(ddof=1) / np.sqrt(len(d))
            g = cfg[cell]
            des = f"N {g['N']}, {g['miss']} {g['r']:g}, {g['atype']} {g['mag']:g}"
            L.append(f"{cell} | {des} | {a.ref} | {b.ref} | {a.V:.3f} | {b.V:.3f} | {a.c4:.2f} | {b.c4:.2f} | {d.mean():+.4f} ({se:.4f})")

    # (나) 묶음 A 의 비율
    L.append("")
    L.append("== (나) R3-1 묶음 A (칸 100–105, N 5, MCAR 0.5): κ 없는 비율 ==")
    L.append("A1 = (PS − CF)/(PS − CI), A2 = (PS − CG)/(PS − CI). 등록 예측 A1 1.23, A2 1.56. 'V_e 로' = 반복 평균 V_e 의 차의 비.")
    L.append("칸 | 이상 | 크기 | AUC-PR A1 | AUC-PR A2 | AUROC A1 | AUROC A2 | V_e 로 A1 | V_e 로 A2")
    lo = {}
    for cell in range(100, 106):
        g = M[M.cell == cell].set_index("ref")
        r = {}
        for col in ("auc_pr", "auroc"):
            den = g.loc["PS", col] - g.loc["CI", col]
            r[col] = ((g.loc["PS", col] - g.loc["CF", col]) / den, (g.loc["PS", col] - g.loc["CG", col]) / den)
        denv = g.loc["CI", "V"] - g.loc["PS", "V"]
        rv = ((g.loc["CF", "V"] - g.loc["PS", "V"]) / denv, (g.loc["CG", "V"] - g.loc["PS", "V"]) / denv)
        c = cfg[cell]
        L.append(f"{cell} | {c['atype']} | {c['mag']:g} | {r['auc_pr'][0]:.2f} | {r['auc_pr'][1]:.2f} | {r['auroc'][0]:.2f} | {r['auroc'][1]:.2f} | {rv[0]:.2f} | {rv[1]:.2f}")
        for k, v in (("AUC-PR A1", r["auc_pr"][0]), ("AUC-PR A2", r["auc_pr"][1]), ("AUROC A1", r["auroc"][0]), ("AUROC A2", r["auroc"][1])):
            lo.setdefault(k, []).append(v)
    L.append("")
    L.append("범위: " + "; ".join(f"{k} {min(v):.2f}–{max(v):.2f}" for k, v in lo.items()))
    big = [i for i, cell in enumerate(range(100, 106)) if cfg[cell]["mag"] == 3.0]
    L.append("크기 3 인 칸만: " + "; ".join(f"{k} {min(v[i] for i in big):.2f}–{max(v[i] for i in big):.2f}" for k, v in lo.items()))

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
