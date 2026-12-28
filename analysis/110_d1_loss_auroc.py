"""D1 결측 조건(원고 4.3절, 표 5)의 AUROC — 사후 지표 (심사 의견 심3-4 (나), 저자 승인 2026-12-24).

등록된 평가(experiments/exp6_conditions.run 과 그것을 부르는 세 스크립트)를 고치지 않고 그대로 다시 부른다. 덧붙이는 것은
평가 함수(src.metrics.anomaly.evaluate)를 감싸, AUC-PR 에 들어간 것과 같은 시점 점수·라벨로 AUROC 를 받아 적는 것뿐이다.
구성·문턱·시드는 저장된 실행과 같고 무엇도 고르거나 조정하지 않는다. 테스트 분할을 한 번 더 채점한다.
실행 전에 적어 둔 것(무엇을, 지위, 예상, 어긋남으로 볼 것): paper/mathematics/resubmit_r1/대응_심사자3.md 의 "심3-9, 심3-4 (E2)" 절.

점검  다시 계산한 AUC-PR·문턱이 저장값(results/exp6/<실험>/metrics_d1_test.csv)과 같은지,
      요약한 AUC-PR 의 평균 차와 군집 부트스트랩 구간이 원고에 쓴 값(results/expR1/inference/cluster_ci.csv)과 같은지.
출력  results/resubmit_r1/D1_loss_auroc/metrics_<실험>_d1_test.csv, summary.csv, summary.txt
사용법 python analysis/110_d1_loss_auroc.py
"""
import importlib.util
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):   # 등록 스크립트와 같게, numpy 보다 먼저
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import exp6_conditions as C6  # noqa: E402
import exp6_imputation as IM  # noqa: E402
import exp6_missing_patterns as MP  # noqa: E402
import exp6_phy_masks as PH  # noqa: E402
from src.data.config import load_config  # noqa: E402
from src.metrics import anomaly as AN  # noqa: E402

OUT = ROOT / "results/resubmit_r1/D1_loss_auroc"
KEY = ["space", "scenario", "seed", "family", "level", "cond_seed"]

_eval0 = C6.evaluate


def _eval(seqs, thr, level="time", **kw):
    """등록된 evaluate 를 그대로 부르고, 같은 탐지 단위(시점: 앵커 점수의 최댓값·이상 앵커가 하나라도 있으면 1)로 AUROC 를 덧붙인다."""
    res = _eval0(seqs, thr, level, **kw)
    det = [(s[None], y[None]) for s, y in (AN.to_time(s, y) for s, y in seqs)] if level == "time" else seqs
    s, y = AN._flatten(det)
    res["auroc"] = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan
    return res


C6.evaluate = _eval

RUNS = {  # 이름: (조건, 적용 함수, 수준 이름 함수, 기저) — 각 스크립트의 __main__ 이 run 에 넘기는 것과 같다
    "conditions": ([c for c in C6.CONDS if c[0] in ("base", "C")], None, None, None),   # 결측 조건만 (학습량 A·윈도우 길이 B 는 다시 채점하지 않는다)
    "missing_patterns": (MP.CONDS, MP.apply_pattern, MP.level_of, None),
    "imputation": (IM.CONDS, IM.apply_any, IM.level_of, IM.BASES),
    "phy_masks": (PH.CONDS, PH.apply_phy, PH.level_of, IM.BASES),
}
TABLE5 = [  # (표 5 의 행, 실험, 계열, 수준) — analysis/67_math_tables.py 의 table5 와 같은 대응
    ("none", "conditions", "base", "기준"),
    ("i.i.d. r=0.3", "conditions", "C", "0.3"), ("i.i.d. r=0.5", "conditions", "C", "0.5"), ("i.i.d. r=0.7", "conditions", "C", "0.7"),
    ("burst pi=0.3,L=4", "missing_patterns", "D", "pi=0.3,L=4"), ("burst pi=0.5,L=4", "missing_patterns", "D", "pi=0.5,L=4"),
    ("burst pi=0.5,L=8", "missing_patterns", "D", "pi=0.5,L=8"), ("burst pi=0.7,L=4", "missing_patterns", "D", "pi=0.7,L=4"),
    ("real loss P1", "phy_masks", "P", "P1"), ("real loss P2", "phy_masks", "P", "P2"), ("real loss P3", "phy_masks", "P", "P3"),
    ("anchor outage q=0.3", "missing_patterns", "E", "q=0.3"), ("anchor outage q=0.5", "missing_patterns", "E", "q=0.5"),
]
IMPUTE_FROM = {"conditions": ("imputation", lambda lev: f"r={lev}"), "missing_patterns": ("imputation", lambda lev: lev),
               "phy_masks": ("phy_masks", lambda lev: lev)}   # 채움·보간 기준이 들어 있는 실험과 그 수준 이름


def load_mod(name, rel):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    ecfg = yaml.safe_load((ROOT / "configs/exp3.yaml").read_text(encoding="utf-8"))
    dcfg = load_config()
    L = ["D1 결측 조건의 AUROC (사후 지표; analysis/110_d1_loss_auroc.py)", ""]
    M = {}
    for name, (conds, apply, level_of, bases) in RUNS.items():
        t0 = time.perf_counter()
        PH.STATS.clear()
        rows = C6.run("d1", ecfg, dcfg, ["test"], conds=conds, apply=apply, level_of=level_of, bases=bases)
        m = pd.DataFrame(rows)
        m.to_csv(OUT / f"metrics_{name}_d1_test.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        m["level"] = m.level.astype(str)
        st = pd.read_csv(ROOT / f"results/exp6/{name}/metrics_d1_test.csv")
        st["level"] = st.level.astype(str)
        j = m.set_index(KEY + ["basis"]).join(st.set_index(KEY + ["basis"])[["auc_pr", "threshold", "hitrate"]], rsuffix="_stored", how="left")
        miss = int(j.auc_pr_stored.isna().sum())
        d_ap = float((j.auc_pr - j.auc_pr_stored).abs().max())
        d_th = float((j.threshold - j.threshold_stored).abs().max())
        d_hr = float((j.hitrate - j.hitrate_stored).abs().max())
        L.append(f"[{name}] {len(m)} 행, {time.perf_counter() - t0:.0f} s. 저장값과 대조: 짝이 없는 행 {miss}, "
                 f"max |AUC-PR 차| {d_ap:.1e}, max |문턱 차| {d_th:.1e}, max |HitRate 차| {d_hr:.1e}. AUROC 결측 {int(m.auroc.isna().sum())} 행.")
        print(L[-1], flush=True)
        M[name] = m

    B76 = load_mod("b76", "analysis/76_cluster_bootstrap.py")
    cci = pd.read_csv(ROOT / "results/expR1/inference/cluster_ci.csv")
    cci["condition"] = cci.condition.fillna("")
    out = []
    for label, name, fam, lev in TABLE5:
        for base in ("cell", "cellfill", "cellinterp"):
            src, levname = (name, lev)
            if base != "cell":
                if fam in ("base", "E"):
                    continue
                src, f = IMPUTE_FROM[name]
                levname = f(lev)
            m = M[src]
            sel = m[(m.family == fam) & (m.level == levname)]
            ps, bs = sel[sel.basis == "PS"].set_index(KEY), sel[sel.basis == base].set_index(KEY)
            common = ps.index.intersection(bs.index)
            cl = np.array([ix[0] for ix in common])                 # 군집 = 방(space)
            cond = f"{fam} {levname}"
            seed = zlib.crc32(f"exp6/{src}|PS − {base}|d1|{cond}".encode("utf-8"))   # analysis/63·76 과 같은 규칙
            r = dict(row=label, baseline=base, source=f"exp6/{src}", condition=cond, n=len(common))
            for col in ("auc_pr", "auroc"):
                d = (ps.loc[common, col] - bs.loc[common, col]).to_numpy()
                bc, _, k = B76.boot(d, cl, seed)
                lo, hi = np.percentile(bc, [2.5, 97.5])
                um = pd.Series(d).groupby(cl).mean()
                r.update({f"{col}_ps": float(ps.loc[common, col].mean()), f"{col}_base": float(bs.loc[common, col].mean()),
                          f"{col}_delta": float(d.mean()), f"{col}_lo": float(lo), f"{col}_hi": float(hi),
                          f"{col}_fracpos": float((d > 0).mean()), f"{col}_rooms": " / ".join(f"{k_}: {v:+.4f}" for k_, v in um.items())})
            ref = cci[(cci.group == f"exp6/{src}") & (cci.contrast == f"PS − {base}") & (cci.dataset == "d1") & (cci.condition == cond)]
            if len(ref):
                r["paper_mean"], r["paper_lo"], r["paper_hi"] = float(ref["mean"].iloc[0]), float(ref.cl_lo.iloc[0]), float(ref.cl_hi.iloc[0])
            out.append(r)
    S = pd.DataFrame(out)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    chk = S.dropna(subset=["paper_mean"])
    L += ["", f"요약 점검: AUC-PR 의 평균 차와 군집 구간을 원고에 쓴 값(results/expR1/inference/cluster_ci.csv)과 대조 — {len(chk)}/{len(S)} 대비, "
              f"max |평균 차| {float((chk.auc_pr_delta - chk.paper_mean).abs().max()):.1e}, "
              f"max |구간 끝 차| {float(np.maximum((chk.auc_pr_lo - chk.paper_lo).abs(), (chk.auc_pr_hi - chk.paper_hi).abs()).max()):.1e}.", ""]
    for base, title in (("cell", "PS − 셀 평균(단위 채움)"), ("cellfill", "PS − 셀 평균 + 채움"), ("cellinterp", "PS − 셀 평균 + 보간")):
        x = S[S.baseline == base]
        L += [f"== {title} ==",
              f"{'조건':<22}{'n':>4}  {'AUC-PR: 기준':>12} {'PS':>7} {'차 [군집 95 %]':>26} {'양수':>5}   {'AUROC: 기준':>11} {'PS':>7} {'차 [군집 95 %]':>26} {'양수':>5}"]
        for r in x.itertuples():
            L.append(f"{r.row:<22}{r.n:>4}  {r.auc_pr_base:>12.4f} {r.auc_pr_ps:>7.4f} {r.auc_pr_delta:>+8.4f} [{r.auc_pr_lo:+.4f}, {r.auc_pr_hi:+.4f}] {r.auc_pr_fracpos:>5.2f}   "
                     f"{r.auroc_base:>11.4f} {r.auroc_ps:>7.4f} {r.auroc_delta:>+8.4f} [{r.auroc_lo:+.4f}, {r.auroc_hi:+.4f}] {r.auroc_fracpos:>5.2f}")
        L.append("")
    L += ["== 방별 평균 차 (PS − 셀 평균) ==", f"{'조건':<22}{'AUC-PR':<58}{'AUROC'}"]
    for r in S[S.baseline == "cell"].itertuples():
        L.append(f"{r.row:<22}{r.auc_pr_rooms:<58}{r.auroc_rooms}")
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L[len(RUNS) + 2:]))


if __name__ == "__main__":
    main()
