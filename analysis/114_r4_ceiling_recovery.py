"""R4-1 의 완벽한 기준(ORACLE)으로 본 '이득의 천장'과 P-spline 이 그 가운데 가져가는 몫 — 등록 밖, 사후 요약 (2026-12-24).

심2-2 의 제안("얻을 수 있는 이득의 천장", paper/mathematics/resubmit_r1/대응_심사자2.md 2026-12-23 저녁)에 넣을 값이다.
  천장(단순한 기준) = 지표(ORACLE) − 지표(단순한 기준)      : 그 기준을 어떤 기준으로 바꾸든 얻을 수 있는 최대
  이득(PS)          = 지표(PS) − 지표(단순한 기준)
  회수율            = 이득 / 천장
모두 반복마다 짝지은 차의 1000 반복 평균이다. 판정 규칙은 없다. R4-1 의 등록 판정은 analysis/106 이다.
대상: 가우스 잡음, 오염 없음, 매끈한 프로파일(L1), 혼합 이상 크기 2 인 칸(창 수 × 결측).
출력: analysis/out/114_r4_ceiling_recovery.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/expR4/r4-1"
OUT = ROOT / "analysis/out/114_r4_ceiling_recovery.txt"
SIMPLE = [("CG", "칸 평균(단위 채움)"), ("CF", "칸 평균 + 채움"), ("CI", "칸 평균 + 보간")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = pd.read_parquet(RUN / "metrics.parquet")
    design = json.loads((RUN / "design.json").read_text(encoding="utf-8"))
    rows = []
    for c in design:
        g = c["cfg"]
        if c["id"] > 45 or g["noise"] != "G" or g["p"] != 0.0 or g["L"] != "L1" or g["atype"] != "mix" or g["mag"] != 2.0:
            continue
        rows.append((c["id"], g["N"], g["miss"], g["r"]))
    rows.sort(key=lambda x: (x[2], x[3], x[1]))
    L = ["R4-1 (1000 반복): 완벽한 기준과의 차(천장)와 P-spline 의 이득 (analysis/114_r4_ceiling_recovery.py; 등록 밖, 사후 요약)", "",
         "천장 = 지표(ORACLE) − 지표(단순한 기준), 이득 = 지표(PS) − 지표(단순한 기준), 회수율 = 이득 / 천장. 괄호는 SE.",
         "가우스 잡음·오염 없음·매끈한 프로파일·혼합 이상 크기 2 인 칸.", ""]
    for col, nm in (("auroc", "AUROC"), ("auc_pr", "AUC-PR")):
        L.append(f"== {nm} ==")
        L.append("칸 | 창 | 결측 | 단순한 기준 | V_e(단순) | V_e(PS) | 천장 (SE) | 이득 (SE) | 회수율 | PS 와 ORACLE 의 차 (SE)")
        for cid, N, miss, r in rows:
            sub = D[D.cell == cid]
            w = sub.pivot(index="rep", columns="ref", values=col)
            v = sub.pivot(index="rep", columns="ref", values="Ve")
            seen = []
            for ref, label in SIMPLE:
                key = (round(float(w[ref].mean()), 10), round(float(v[ref].mean()), 10))
                if key in seen:                                   # 결측 없는 칸에서는 세 기준이 같다
                    continue
                seen.append(key)
                ceil = (w["ORACLE"] - w[ref]).to_numpy()
                gain = (w["PS"] - w[ref]).to_numpy()
                rest = (w["PS"] - w["ORACLE"]).to_numpy()
                se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
                rec = gain.mean() / ceil.mean() if abs(ceil.mean()) > 1e-9 else float("nan")
                L.append(f"{cid} | {N} | {miss} {r} | {label} | {v[ref].mean():.3f} | {v['PS'].mean():.3f} | {ceil.mean():+.4f} ({se(ceil):.4f}) | "
                         f"{gain.mean():+.4f} ({se(gain):.4f}) | {100 * rec:.0f} % | {rest.mean():+.4f} ({se(rest):.4f})")
        L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
