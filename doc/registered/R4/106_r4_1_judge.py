"""실험 R4-1 판정 (doc/실험R4-1_계획.md 3–4절의 규칙). 초안 — 등록 전. 규칙을 바꾸려면 계획서를 먼저 바꾼다.

입력  results/expR4/r4-1/metrics.parquet, design.json   (python experiments/expR4_sim.py --group r4-1 의 출력)
      results/expR1/sim/contrasts.csv                    (등록된 100 반복의 대비 43개: 칸, a, b, 평균, 판정)
      analysis/out/103_r4_predictions.json               (Φ0, κ, AP0, κ_PR — 식과 수치 적분)
      analysis/105_r4_tolerance_check.py 의 curve        (잡음 분산을 1 + v 로 키운 모집단 AUROC·AUC-PR)
      analysis/94_r3_judge.py                            (R3-1 의 판정 코드. 고치지 않고 입력·출력 경로만 바꿔 부른다)
      analysis/104_r4_2_predictions.py 의 scale_predictions  (S2: 잡음 척도에 따른 P-spline 의 V_e — 식)
출력  analysis/out/106_r4_1_judge.md, 106_r4_1_points.csv, 106_r4_1_r3rules.md
사용법 python analysis/106_r4_1_judge.py [--workers 12]
       python analysis/106_r4_1_judge.py --selftest      (모형으로 만든 가짜 표로 코드만 점검한다. 실험 결과를 읽지 않고,
                                                          analysis/out 에 쓰지 않는다. 가짜 표는 모집단 곡선 + 난수이고 생성기·참조·적합을 부르지 않는다)

용어 (계획서 2절)
  점 = (칸, 참조). D_A = AUROC(참조) − AUROC(ORACLE), D_P = AUC-PR 의 같은 차 (반복마다 짝지음; 평균과 SE = SD/√n).
  V = V_e/σ² (σ = 그 칸의 잡음 척도), c4 = mean(d⁴)/mean(d²)², q4 = |c̄4 − 3| · V̄².
  곡선 예측 D̂ = 반복 평균[C(V) − C(0)], 선형 예측 = κ · V̄.
  범위 R_A: V̄ ≤ 0.5 이고 q4 ≤ 0.15.  R_P: V̄ ≤ 0.5 이고 q4 ≤ 0.03.  (기준 오차만으로 정해지고 탐지 결과를 쓰지 않는다.)
  한 칸 안에서 반복마다 AUROC·AUC-PR·V_e 가 모두 같은 참조들은 한 점으로 센다(결측 없는 칸의 CF·CG·CI).
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/expR4/r4-1"
OUTDIR = ROOT / "analysis/out"
REFS = ["CG", "CF", "CI", "CMI", "NM", "NMed", "PS", "PS1", "PSH", "PS1H"]

# ---- 계획서 3–4절의 수 (여기서만 정한다) ----
RA_V, RA_Q4 = 0.5, 0.15            # AUROC 범위
RP_V, RP_Q4 = 0.5, 0.03            # AUC-PR 범위
P0_TOL = 0.003                     # ORACLE 평균 AUROC 대 Φ0
P1_TOL, P1_SHARE, P1_MAX, P1_MIN_POINTS = 0.005, 0.90, 0.015, 100
P2_TOL, P2_SHARE, P2_VMAX = 0.005, 0.90, 0.15
P3_TOL, P3_SHARE = 0.01, 0.90
P4_RATIO, P4_GAP, P4_SHARE = 0.9, 0.01, 0.95
P6_BAND = 0.003                    # 100 반복 평균이 ±0.01 에서 이 안이면 '경계' (예측하지 않음)
S1_Q4, S1_V_AUROC, S1_V_AP, S1_SIZE = 0.3, 1.0, 0.5, 2.0
SEC_VMAX = 0.15                    # 3.7 보조: t3·오염 정규 칸
S2_CELLS = ((111, 0.5, 2), (112, 2.0, 2), (113, 0.5, 7), (114, 2.0, 7))   # (칸, 잡음 척도 s, s = 1 인 기준 칸)
S2_REFS = (("CI", None), ("PS", 2), ("PS1", 1))                           # (참조, 차분 차수)
NSE = 3.0                          # 허용 오차 = max(δ, NSE · SE)
P5_EXPECT = dict(A1=True, A2=False, A3=True, A4=True, B1=True, B2=True, B3=True, C1=True, C2=True)
NGRID, VCAP = 49, 8.0              # 곡선 격자 (v = vmax · u², u 균등)


def load_mod(name, rel):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 설계
def cell_info(design):
    """{칸: dict(atype, mag, s, gauss, rel, key, tags, cfg)}. s = 가우스 잡음의 척도(G → 1, G@s → s), rel = mag / s."""
    info = {}
    for c in design:
        cfg = c["cfg"]
        nz = str(cfg["noise"])
        gauss = nz == "G" or nz.startswith("G@")
        s = float(nz.split("@")[1]) if nz.startswith("G@") else 1.0
        rel = float(cfg["mag"]) / s
        atype = str(cfg["atype"])
        nzname = "G" if gauss else nz
        info[int(c["id"])] = dict(atype=atype, mag=float(cfg["mag"]), s=s, gauss=gauss, rel=rel, noise=nz,
                                  key=f"{nzname}|{atype}|{rel:g}", tags="+".join(c["tags"]), cfg=cfg)
    return info


# ---------------------------------------------------------------- 곡선
_P105 = None


def _curve(args):
    global _P105
    if _P105 is None:
        _P105 = load_mod("p105", "analysis/105_r4_tolerance_check.py")
    atype, rel, v = args
    return _P105.curve(v, atype, rel)


class Curves:
    """(이상 종류, 상대 크기)마다 C_A(v), C_P(v) 를 격자에서 계산해 3차 스플라인으로 잇는다 (u = √(v / vmax) 에 대해 균등 격자)."""

    def __init__(self, vmax_by_combo, workers):
        self.vmax, self.sp = {}, {}
        u = np.linspace(0.0, 1.0, NGRID)
        tasks, keys = [], []
        for (atype, rel), vmax in sorted(vmax_by_combo.items()):
            vmax = float(min(max(vmax, 1.0), VCAP))
            self.vmax[(atype, rel)] = vmax
            for uu in u:
                tasks.append((atype, rel, vmax * uu * uu))
                keys.append((atype, rel))
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_curve, tasks, chunksize=4))
        else:
            res = [_curve(t) for t in tasks]
        for k in self.vmax:
            vals = np.array([r for r, kk in zip(res, keys) if kk == k])
            bc = ((1, 0.0), "not-a-knot")                           # v = vmax·u² 이므로 u = 0 에서 dC/du = 0
            self.sp[k] = (CubicSpline(u, vals[:, 0], bc_type=bc), CubicSpline(u, vals[:, 1], bc_type=bc),
                          float(vals[0, 0]), float(vals[0, 1]))

    def _u(self, k, v):
        return np.sqrt(np.clip(np.asarray(v, float), 0.0, self.vmax[k]) / self.vmax[k])

    def auroc(self, k, v):
        return self.sp[k][0](self._u(k, v))

    def ap(self, k, v):
        return self.sp[k][1](self._u(k, v))

    def zero(self, k):
        return self.sp[k][2], self.sp[k][3]


# ---------------------------------------------------------------- 점 표
def point_table(D, info, curves, const):
    """점마다 요약. 반환: (표, {(칸, 참조): 반복 순서의 AUROC 배열})."""
    rows, series = [], {}
    for cell, g in D.groupby("cell", sort=True):
        inf = info[int(cell)]
        k = (inf["atype"], inf["rel"])
        orc = g[g.ref == "ORACLE"].set_index("rep").sort_index()
        seen = {}
        for ref in REFS:
            x = g[g.ref == ref].set_index("rep").sort_index()
            j = x.join(orc[["auroc", "auc_pr"]], rsuffix="_o", how="inner")
            n = len(j)
            if n == 0:
                continue
            sig = (j.auroc.to_numpy().tobytes(), j.auc_pr.to_numpy().tobytes(), j.Ve.to_numpy().tobytes())
            same_as = seen.get(sig, "")
            seen.setdefault(sig, ref)
            dA, dP = (j.auroc - j.auroc_o).to_numpy(), (j.auc_pr - j.auc_pr_o).to_numpy()
            V = j.Ve.to_numpy() / inf["s"] ** 2
            vbar, c4 = float(V.mean()), float(np.nanmean(j.c4.to_numpy()))
            row = dict(cell=int(cell), ref=ref, same_as=same_as, gauss=inf["gauss"], atype=inf["atype"], rel=inf["rel"], n=n,
                       V=vbar, c4=c4, q4=abs(c4 - 3.0) * vbar ** 2,
                       auroc=float(j.auroc.mean()), auc_pr=float(j.auc_pr.mean()),
                       auroc_se=float(j.auroc.std(ddof=1) / np.sqrt(n)), auc_pr_se=float(j.auc_pr.std(ddof=1) / np.sqrt(n)),
                       DA=float(dA.mean()), DA_se=float(dA.std(ddof=1) / np.sqrt(n)),
                       DP=float(dP.mean()), DP_se=float(dP.std(ddof=1) / np.sqrt(n)),
                       kappa=float(const[inf["key"]]["kappa"]) if inf["key"] in const else np.nan,
                       hatA=np.nan, hatP=np.nan)
            if inf["gauss"]:
                a0, p0 = curves.zero(k)
                row["hatA"] = float(np.mean(curves.auroc(k, V) - a0))
                row["hatP"] = float(np.mean(curves.ap(k, V) - p0))
            row["lin"] = row["kappa"] * vbar
            rows.append(row)
            series[(int(cell), ref)] = j.auroc.to_numpy()
    P = pd.DataFrame(rows)
    P["uniq"] = P.same_as == ""
    P["inRA"] = P.gauss & P.uniq & (P.V <= RA_V) & (P.q4 <= RA_Q4)
    P["inRP"] = P.gauss & P.uniq & (P.V <= RP_V) & (P.q4 <= RP_Q4)
    P["errA"] = P.DA - P.hatA
    P["errP"] = P.DP - P.hatP
    P["errL"] = P.DA - P.lin
    P["tolA"] = np.maximum(P1_TOL, NSE * P.DA_se)
    P["tolP"] = np.maximum(P3_TOL, NSE * P.DP_se)
    P["tolL"] = np.maximum(P2_TOL, NSE * P.DA_se)
    return P, series


# ---------------------------------------------------------------- 규칙
def rule_p0(D, info, curves):
    rows = []
    for cell, inf in sorted(info.items()):
        if not inf["gauss"]:
            continue
        x = D[(D.cell == cell) & (D.ref == "ORACLE")].auroc.to_numpy()
        phi0 = curves.zero((inf["atype"], inf["rel"]))[0]
        se = float(x.std(ddof=1) / np.sqrt(len(x)))
        tol = max(P0_TOL, NSE * se)
        rows.append(dict(cell=cell, atype=inf["atype"], rel=inf["rel"], phi0=phi0, oracle=float(x.mean()), se=se,
                         diff=float(x.mean() - phi0), tol=tol, ok=abs(float(x.mean()) - phi0) <= tol))
    T = pd.DataFrame(rows)
    return bool(T.ok.all()), T


def rule_share(P, mask, err, tol, share, vmax=None):
    x = P[mask]
    if not len(x):
        return None, 0, 0, np.nan
    ok = x[err].abs() <= x[tol]
    frac = float(ok.mean())
    passed = frac >= share and (vmax is None or float(x[err].abs().max()) <= vmax)
    return bool(passed), int(ok.sum()), int(len(x)), float(x[err].abs().max())


def rule_p4(P, series, restrict):
    """같은 칸의 쌍 (a, b): V̄(a) ≤ 0.9 V̄(b) 이고 V̄(b) − V̄(a) ≥ 0.01 → 짝지은 평균 AUROC(a) − AUROC(b) > 0."""
    tot, hit, bad = 0, 0, []
    for cell, g in P[P.gauss & P.uniq].groupby("cell"):
        if restrict:
            g = g[g.inRA]
        g = g.sort_values("V")
        recs = list(zip(g.ref.tolist(), g.V.tolist()))
        for i in range(len(recs)):
            for jx in range(i + 1, len(recs)):
                (ra, va), (rb, vb) = recs[i], recs[jx]
                if va <= P4_RATIO * vb and vb - va >= P4_GAP:
                    d = float(np.mean(series[(cell, ra)] - series[(cell, rb)]))
                    tot += 1
                    hit += d > 0
                    if d <= 0:
                        bad.append((int(cell), ra, rb, float(va), float(vb), d))
    return tot, hit, bad


def rule_p5(D, info, out_md, tmp):
    """R3-1 의 판정 코드(analysis/94_r3_judge.py)를 그대로 부른다. 입력만 이번 1000 반복 표로 바꾼다."""
    J94 = load_mod("j94", "analysis/94_r3_judge.py")
    tmp.mkdir(parents=True, exist_ok=True)
    x = D[(D.ref != "ORACLE")][["cell", "rep", "ref", "auc_pr", "sdR", "lam_med"]].copy()
    for col in ("N", "miss", "r", "atype", "mag", "noise"):
        x[col] = x.cell.map(lambda c, col=col: info[int(c)]["cfg"][col])
    x["tags"] = x.cell.map(lambda c: info[int(c)]["tags"])
    new, old = x[(x.cell >= 100) & (x.cell <= 114)], x[x.cell.isin([2, 7])]
    new.to_csv(tmp / "r3_format_new.csv", index=False)
    old.to_csv(tmp / "r3_format_base.csv", index=False)
    J94.NEW, J94.OLD, J94.OUT = tmp / "r3_format_new.csv", tmp / "r3_format_base.csv", out_md
    J94.main()
    txt = out_md.read_text(encoding="utf-8")
    (tmp / "r3_format_new.csv").unlink()
    (tmp / "r3_format_base.csv").unlink()
    got = {}
    mm = re.search(r"맞음: A1 (\d+)/(\d+), A2 (\d+)/(\d+), A3 (\d+)/(\d+), A4 (\d+)/(\d+)\.", txt)
    for i, nm in enumerate(("A1", "A2", "A3", "A4")):
        got[nm] = (int(mm.group(2 * i + 1)) == int(mm.group(2 * i + 2)), f"{mm.group(2 * i + 1)}/{mm.group(2 * i + 2)}")
    lines = {ln[:2]: ln for ln in txt.split("\n") if re.match(r"^(B1|B2|B3|C1|C2):", ln)}
    got["B1"] = (lines["B1"].rstrip().endswith("맞음."), lines["B1"])
    got["B2"] = ("단조 감소 맞음" in lines["B2"] and "부호 일치 맞음" in lines["B2"], lines["B2"])
    for nm in ("B3", "C1", "C2"):
        got[nm] = (lines[nm].rstrip().endswith("맞음."), lines[nm])
    return got


def rule_p6(D, contrasts):
    rows = []
    for c in contrasts.itertuples():
        g = D[D.cell == c.cell]
        a = g[g.ref == c.a].set_index("rep").auc_pr
        b = g[g.ref == c.b].set_index("rep").auc_pr
        d = (a - b).dropna()
        mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        tol = max(0.01, 2.0 * se)
        v = "이김" if mean > tol else ("짐" if mean < -tol else "대등")
        rows.append(dict(cell=int(c.cell), a=c.a, b=c.b, mean100=float(c.mean), verdict100=c.verdict, n=len(d), mean=mean, se=se,
                         lo=mean - 1.96 * se, hi=mean + 1.96 * se, verdict=v,
                         boundary=abs(abs(float(c.mean)) - 0.01) < P6_BAND, same=v == c.verdict))
    T = pd.DataFrame(rows)
    return bool(T[~T.boundary].same.all()), T


# ---------------------------------------------------------------- 보고서
def fmt(x, nd=4, sign=True):
    return "n/a" if x is None or not np.isfinite(x) else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def judge(D, design, contrasts, out_md, out_csv, out_r3, tmp, workers, title_note=""):
    info = cell_info(design)
    const = json.loads((OUTDIR / "103_r4_predictions.json").read_text(encoding="utf-8"))
    D = D[D.cell.isin(list(info))].copy()
    L = [f"# 실험 R4-1 판정 (doc/실험R4-1_계획.md 3–4절){title_note}", ""]
    reps = D.groupby(["cell", "ref"]).size()
    L += [f"자료: 칸 {D.cell.nunique()}개, 참조 {D[D.ref != 'ORACLE'].ref.nunique()}종 + ORACLE, 칸·참조마다 반복 {int(reps.min())}–{int(reps.max())}. "
          f"생성 재현 일치 비율 {float(D.replay_ok.mean()):.4f}. AUROC 결측 {int(D.auroc.isna().sum())}행, AUC-PR 결측 {int(D.auc_pr.isna().sum())}행.",
          f"허용 오차는 max(δ, {NSE:g} SE). 범위 R_A: V̄ ≤ {RA_V}, q4 ≤ {RA_Q4}; R_P: V̄ ≤ {RP_V}, q4 ≤ {RP_Q4}.", ""]

    vmax = {}
    for cell, inf in info.items():
        if inf["gauss"]:
            k = (inf["atype"], inf["rel"])
            v = float((D[(D.cell == cell)].Ve / inf["s"] ** 2).max())
            vmax[k] = max(vmax.get(k, 0.0), v)
    curves = Curves(vmax, workers)
    P, series = point_table(D, info, curves, const)
    P.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    G = P[P.gauss & P.uniq]
    verdict = {}

    # ---- P0
    ok0, T0 = rule_p0(D, info, curves)
    verdict["P0"] = ok0
    L += ["## P0. 기준점: ORACLE 의 평균 AUROC = Φ0", "",
          f"가우스 잡음 {len(T0)}칸 가운데 {int(T0.ok.sum())}칸이 허용 max({P0_TOL}, {NSE:g} SE) 안. "
          f"차의 범위 {fmt(T0['diff'].min())} ~ {fmt(T0['diff'].max())}. → **{'맞음' if ok0 else '틀림'}**", "",
          "| 칸 | 이상 | 크기/σ | Φ0 | ORACLE 평균 | SE | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T0.itertuples():
        L.append(f"| {r.cell} | {r.atype} | {r.rel:g} | {r.phi0:.4f} | {r.oracle:.4f} | {r.se:.4f} | {r.diff:+.4f} | {r.tol:.4f} | {'✓' if r.ok else '✗'} |")
    L.append("")

    # ---- 범위
    out_ra = G[~G.inRA].sort_values(["cell", "ref"])
    L += ["## 범위", "",
          f"가우스 잡음 칸의 점 {len(G)}개(같은 값 묶음을 하나로 센 뒤; 묶인 참조 {int((P.gauss & ~P.uniq).sum())}개). "
          f"R_A 안 {int(G.inRA.sum())}개, R_P 안 {int(G.inRP.sum())}개.", "",
          "R_A 밖의 점 (참조별 개수): " + ", ".join(f"{k} {v}" for k, v in out_ra.ref.value_counts().sort_index().items()) + ".", "",
          "<details><summary>R_A 밖의 점 목록 (칸, 참조, V̄, c̄4, q4)</summary>", "",
          "| 칸 | 참조 | V̄ | c̄4 | q4 |", "|---|---|---|---|---|"]
    L += [f"| {r.cell} | {r.ref} | {r.V:.3f} | {r.c4:.2f} | {r.q4:.3f} |" for r in out_ra.itertuples()]
    L += ["", "</details>", ""]

    # ---- P1
    ok1, n_ok, n_all, worst = rule_share(G, G.inRA, "errA", "tolA", P1_SHARE, vmax=P1_MAX)
    if n_all < P1_MIN_POINTS:
        verdict["P1"] = None
        v1 = f"판정 불가 (R_A 안의 점 {n_all}개 < {P1_MIN_POINTS})"
    else:
        verdict["P1"] = ok1
        v1 = "맞음" if ok1 else "틀림"
    L += ["## P1. 곡선 (맞춘 상수 없음): R_A 안에서 D_A = D̂_A", "",
          f"R_A 안의 점 {n_all}개 가운데 {n_ok}개({(n_ok / n_all if n_all else float('nan')):.1%})가 허용 max({P1_TOL}, {NSE:g} SE) 안 (규칙 ≥ {P1_SHARE:.0%}). "
          f"|D_A − D̂_A| 의 최댓값 {worst:.4f} (규칙 ≤ {P1_MAX}). → **{v1}**", ""]
    x = G[G.inRA]
    if len(x):
        L += [f"D_A − D̂_A 의 분포(R_A 안): 평균 {fmt(x.errA.mean())}, 중앙값 {fmt(x.errA.median())}, 5 % {fmt(x.errA.quantile(.05))}, 95 % {fmt(x.errA.quantile(.95))}. "
              f"D_A 의 범위 {fmt(x.DA.min())} ~ {fmt(x.DA.max())}, SE 중앙값 {x.DA_se.median():.4f}.", "",
              "가장 크게 어긋난 점 15개:", "", "| 칸 | 참조 | V̄ | c̄4 | q4 | D_A | D̂_A | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in x.reindex(x.errA.abs().sort_values(ascending=False).index).head(15).itertuples():
            L.append(f"| {r.cell} | {r.ref} | {r.V:.3f} | {r.c4:.2f} | {r.q4:.3f} | {r.DA:+.4f} | {r.hatA:+.4f} | {r.errA:+.4f} | {r.tolA:.4f} | {'✓' if abs(r.errA) <= r.tolA else '✗'} |")
        L.append("")

    # ---- P2
    m2 = G.inRA & (G.V <= P2_VMAX)
    ok2, n_ok, n_all, worst = rule_share(G, m2, "errL", "tolL", P2_SHARE)
    verdict["P2"] = ok2
    L += [f"## P2. 정리 1 의 1차식: R_A 안이고 V̄ ≤ {P2_VMAX} 인 점에서 D_A = κ V̄", "",
          f"해당 점 {n_all}개 가운데 {n_ok}개({(n_ok / n_all if n_all else float('nan')):.1%})가 허용 max({P2_TOL}, {NSE:g} SE) 안 (규칙 ≥ {P2_SHARE:.0%}). "
          f"최대 어긋남 {worst:.4f}. → **{'맞음' if ok2 else ('해당 점 없음' if ok2 is None else '틀림')}**", ""]
    x = G[m2]
    if len(x):
        sl = float((x.DA * x.V).sum() / (x.V ** 2).sum())
        L += [f"참고(판정 아님): 이 점들에서 D_A/V̄ 의 중앙값 {fmt((x.DA / x.V).median())}, 원점을 지나는 최소제곱 기울기 {fmt(sl)}; κ 의 범위 {fmt(x.kappa.min())} ~ {fmt(x.kappa.max())}.", ""]

    # ---- P3
    ok3, n_ok, n_all, worst = rule_share(G, G.inRP, "errP", "tolP", P3_SHARE)
    verdict["P3"] = ok3
    L += ["## P3. AUC-PR: R_P 안에서 D_P = D̂_P", "",
          f"R_P 안의 점 {n_all}개 가운데 {n_ok}개({(n_ok / n_all if n_all else float('nan')):.1%})가 허용 max({P3_TOL}, {NSE:g} SE) 안 (규칙 ≥ {P3_SHARE:.0%}). "
          f"최대 어긋남 {worst:.4f}. → **{'맞음' if ok3 else ('해당 점 없음' if ok3 is None else '틀림')}**", ""]
    x = G[G.inRP]
    if len(x):
        L += [f"D_P − D̂_P 의 분포(R_P 안): 평균 {fmt(x.errP.mean())}, 중앙값 {fmt(x.errP.median())}, 5 % {fmt(x.errP.quantile(.05))}, 95 % {fmt(x.errP.quantile(.95))}.", "",
              "가장 크게 어긋난 점 10개:", "", "| 칸 | 참조 | V̄ | c̄4 | D_P | D̂_P | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|---|"]
        for r in x.reindex(x.errP.abs().sort_values(ascending=False).index).head(10).itertuples():
            L.append(f"| {r.cell} | {r.ref} | {r.V:.3f} | {r.c4:.2f} | {r.DP:+.4f} | {r.hatP:+.4f} | {r.errP:+.4f} | {r.tolP:.4f} | {'✓' if abs(r.errP) <= r.tolP else '✗'} |")
        L.append("")

    # ---- P4
    tot, hit, bad = rule_p4(P, series, restrict=True)
    tot_all, hit_all, _ = rule_p4(P, series, restrict=False)
    ok4 = None if tot == 0 else hit / tot >= P4_SHARE
    verdict["P4"] = ok4
    L += [f"## P4. 순서: 같은 칸에서 V̄(a) ≤ {P4_RATIO} V̄(b) 이고 차가 {P4_GAP} 이상이면 AUROC(a) > AUROC(b)", "",
          f"두 점이 모두 R_A 안인 쌍 {tot}개 가운데 {hit}개({(hit / tot if tot else float('nan')):.1%}) (규칙 ≥ {P4_SHARE:.0%}). "
          f"→ **{'맞음' if ok4 else ('해당 쌍 없음' if ok4 is None else '틀림')}**",
          f"참고(판정 아님): 범위를 두지 않은 모든 쌍 {tot_all}개 가운데 {hit_all}개({(hit_all / tot_all if tot_all else float('nan')):.1%}).", ""]
    if bad:
        L += ["어긋난 쌍:", "", "| 칸 | a | b | V̄(a) | V̄(b) | AUROC(a) − AUROC(b) |", "|---|---|---|---|---|---|"]
        L += [f"| {c} | {a} | {b} | {va:.3f} | {vb:.3f} | {d:+.4f} |" for c, a, b, va, vb, d in bad[:40]]
        L.append("")

    # ---- P5
    got = rule_p5(D, info, out_r3, tmp)
    same5 = {k: got[k][0] == P5_EXPECT[k] for k in P5_EXPECT}
    verdict["P5"] = all(same5.values())
    L += ["## P5. R3-1 의 등록 규칙을 반복 1000 에 (AUC-PR)", "",
          f"R3-1 의 판정 코드를 그대로 불렀다(전문: `{out_r3.name}`). 기준 칸 2·7 도 이번 실행의 평균이다.", "",
          "| 규칙 | 이번 결과 | 계획서의 기대 | 기대와 |", "|---|---|---|---|"]
    for k in P5_EXPECT:
        L.append(f"| {k} | {'맞음' if got[k][0] else '틀림'} ({got[k][1] if k.startswith('A') else got[k][1].split(':', 1)[1].strip()}) | "
                 f"{'맞음' if P5_EXPECT[k] else '틀림'} | {'같음' if same5[k] else '**다름**'} |")
    L += ["", f"→ 기대와 모두 같음: **{'예' if verdict['P5'] else '아니오'}**", ""]

    # ---- P6
    ok6, T6 = rule_p6(D, contrasts)
    verdict["P6"] = ok6
    nb = T6[~T6.boundary]
    L += ["## P6. 표 14 와 등록 대비 43개 (규칙 max(0.01, 2 SE), AUC-PR)", "",
          f"경계 밖 {len(nb)}개 가운데 판정이 같은 것 {int(nb.same.sum())}개. → **{'맞음' if ok6 else '틀림'}**", ""]
    if not ok6:
        L += ["판정이 바뀐 대비:", ""] + [f"- 칸 {r.cell} {r.a} − {r.b}: 100 반복 {r.mean100:+.4f} ({r.verdict100}) → {r.mean:+.4f} ± {r.se:.4f} ({r.verdict})"
                                       for r in nb[~nb.same].itertuples()] + [""]
    L += ["경계의 대비 (예측하지 않음; 값만):", "", "| 칸 | 대비 | 100 반복 평균 (판정) | 이번 평균 | SE | 95 % 구간 | 이번 판정 |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.cell} | {r.a} − {r.b} | {r.mean100:+.4f} ({r.verdict100}) | {r.mean:+.4f} | {r.se:.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.verdict} |"
          for r in T6[T6.boundary].itertuples()]
    L += ["", "<details><summary>대비 43개 전체</summary>", "", "| 칸 | 대비 | 100 반복 | 판정 | 이번 평균 | SE | 판정 | 경계 |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.cell} | {r.a} − {r.b} | {r.mean100:+.4f} | {r.verdict100} | {r.mean:+.4f} | {r.se:.4f} | {r.verdict} | {'경계' if r.boundary else ''} |" for r in T6.itertuples()]
    L += ["", "</details>", ""]

    # ---- S1
    sA = G[(G.q4 >= S1_Q4) & (G.V <= S1_V_AUROC) & (G.rel <= S1_SIZE)]
    sP = G[(G.q4 >= S1_Q4) & (G.V <= S1_V_AP)]
    hA = int((np.sign(sA.errA) == np.sign(sA.c4 - 3.0)).sum())
    hP = int((np.sign(sP.errP) == -np.sign(sP.c4 - 3.0)).sum())
    L += ["## S1. 범위 밖, 방향만 (통과·실패 없음)", "",
          f"AUROC (q4 ≥ {S1_Q4}, V̄ ≤ {S1_V_AUROC}, 크기 ≤ {S1_SIZE:g}): {len(sA)}점 가운데 D_A − D̂_A 의 부호가 c̄4 − 3 의 부호와 같은 것 {hA}점.",
          f"AUC-PR (q4 ≥ {S1_Q4}, V̄ ≤ {S1_V_AP}): {len(sP)}점 가운데 D_P − D̂_P 의 부호가 −(c̄4 − 3) 의 부호와 같은 것 {hP}점.", ""]
    both = G[(G.q4 >= S1_Q4) & (G.V <= S1_V_AUROC)].sort_values(["cell", "ref"])
    if len(both):
        L += ["<details><summary>해당 점</summary>", "", "| 칸 | 참조 | V̄ | c̄4 | q4 | D_A − D̂_A | D_P − D̂_P |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r.cell} | {r.ref} | {r.V:.3f} | {r.c4:.2f} | {r.q4:.3f} | {r.errA:+.4f} | {r.errP:+.4f} |" for r in both.itertuples()]
        L += ["", "</details>", ""]

    # ---- S2
    P104 = load_mod("p104", "analysis/104_r4_2_predictions.py")
    sp5 = P104.scale_predictions(5)
    ve_ci5 = (1.0 / 5) * (1.0 - 1.0 / (P104.M * P104.T))
    PX = P.set_index(["cell", "ref"])
    rows2, n_sign, n_sign_ok, n_ci, n_ci_ok = [], 0, 0, 0, 0
    for cell, sc, base in S2_CELLS:
        for ref, order in S2_REFS:
            a, b = PX.loc[(cell, ref)], PX.loc[(base, ref)]
            dp, dp_se = a.auc_pr - b.auc_pr, float(np.hypot(a.auc_pr_se, b.auc_pr_se))
            da, da_se = a.auroc - b.auroc, float(np.hypot(a.auroc_se, b.auroc_se))
            if base == 2:                                           # N 5, 결측 없음: 식이 있다
                fv = ve_ci5 if order is None else sp5[(order, sc)]["ve"]
                fb = ve_ci5 if order is None else sp5[(order, 1.0)]["ve"]
                fp = 0.0 if order is None else sp5[(order, sc)]["ap"] - sp5[(order, 1.0)]["ap"]
                fa = 0.0 if order is None else sp5[(order, sc)]["auroc"] - sp5[(order, 1.0)]["auroc"]
                ftxt = (f"{fv:.4f}", f"{fb:.4f}", f"{fp:+.4f}", f"{fa:+.4f}")
            else:
                ftxt = ("", "", "", "")
            if order is None:
                n_ci += 2
                n_ci_ok += int(abs(dp) <= NSE * dp_se) + int(abs(da) <= NSE * da_se)
            else:
                want = -1.0 if sc < 1.0 else 1.0                    # s < 1 이면 덜 평활해 V_e/σ² 가 커지고 지표가 낮아진다
                n_sign += 2
                n_sign_ok += int(np.sign(dp) == want) + int(np.sign(da) == want)
            rows2.append(f"| {cell} | {sc:g} | {base} | {ref} | {a.V:.4f} | {ftxt[0]} | {b.V:.4f} | {ftxt[1]} | {dp:+.4f} | {dp_se:.4f} | {ftxt[2]} | "
                         f"{da:+.4f} | {da_se:.4f} | {ftxt[3]} |")
    L += ["## S2. 잡음 척도 (방향만; 통과·실패 없음)", "",
          "잡음 SD 를 s 로 바꾸고 프로파일은 그대로 둔 칸(111–114)과 s = 1 인 기준 칸(2, 7)의 차. 칸 평균은 식으로 s 와 무관하고, "
          "P-spline 은 REML 의 λ 가 달라져 s = 0.5 에서 낮고 s = 2 에서 높다(식은 N 5·결측 없음인 칸 111·112 에만 있다).", "",
          f"CI 의 차가 {NSE:g} SE 안인 것 {n_ci_ok}/{n_ci}. PS·PS1 의 차의 부호가 식과 같은 것 {n_sign_ok}/{n_sign}.", "",
          "| 칸 | s | 기준 칸 | 참조 | V̄_e/s² | 식 | 기준 칸의 V̄_e | 식 | AUC-PR 차 | SE | 식 | AUROC 차 | SE | 식 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows2 + [""]

    # ---- 3.7 보조
    N_ = P[~P.gauss & P.uniq & (P.V <= SEC_VMAX)].sort_values(["cell", "ref"])
    L += [f"## 보조 (판정에 넣지 않음): t₃·오염 정규 칸, V̄ ≤ {SEC_VMAX} 인 점의 D_A 와 κ V̄", "",
          "| 칸 | 잡음 | 참조 | V̄ | D_A | SE | κ V̄ | 차 |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.cell} | {info[r.cell]['noise']} | {r.ref} | {r.V:.3f} | {r.DA:+.4f} | {r.DA_se:.4f} | {r.lin:+.4f} | {r.errL:+.4f} |" for r in N_.itertuples()]
    if len(N_):
        L += ["", f"|차| 의 중앙값 {N_.errL.abs().median():.4f}, 최댓값 {N_.errL.abs().max():.4f}."]
    L.append("")

    # ---- 종합
    word = {True: "맞음", False: "틀림", None: "판정 불가"}
    L += ["## 종합", ""] + [f"- {k}: {word[v] if k != 'P5' else ('기대와 같음' if v else '기대와 다름')}" for k, v in verdict.items()] + [""]
    out_md.write_text("\n".join(L), encoding="utf-8", newline="\n")
    extra = dict(s1=(len(sA), hA, len(sP), hP), s2=(n_ci_ok, n_ci, n_sign_ok, n_sign), p4=(tot, hit, tot_all, hit_all),
                 p6=(len(nb), int(nb.same.sum())),
                 p5={k: got[k][0] for k in P5_EXPECT})
    return verdict, P, extra


# ---------------------------------------------------------------- 가짜 표 (코드 점검용)
def fake_table(design, reps, seed, curves, const, shift=0.0, heavy=()):
    """모집단 곡선 + 난수로 만든 표. 생성기·참조·적합을 부르지 않는다.
    shift: 가우스 칸의 참조 AUROC 에 더하는 값(규칙이 틀림을 잡는지 보려는 것).
    heavy: 오차가 몰린 것으로 꾸밀 참조(c4 = 12, AUROC 는 곡선보다 덜 떨어지고 AUC-PR 은 더 떨어지게)."""
    rng = np.random.default_rng(seed)
    info = cell_info(design)
    base = dict(CG=0.30, CF=0.22, CI=0.12, CMI=0.135, NM=2.2, NMed=2.3, PS=0.05, PS1=0.066, PSH=0.057, PS1H=0.075)
    rows, rep = [], np.arange(reps)
    for cell, inf in sorted(info.items()):
        cfg, s = inf["cfg"], inf["s"]
        k = (inf["atype"], inf["rel"])
        fac = (10.0 / cfg["N"]) * (1.0 + (2.0 * cfg["r"] if cfg["miss"] != "END" else 0.6 * cfg["r"]))
        full = cfg["r"] == 0.0 and cfg["miss"] == "MCAR"            # 결측 없는 칸: CF = CG = CI
        cst = const.get(inf["key"])
        a0, p0 = curves.zero(k) if inf["gauss"] else (float(cst["phi0"]), float(cst["ap0"]))
        eA, eP = rng.normal(0, 0.02, reps), rng.normal(0, 0.05, reps)

        def make(ref):
            hv = ref in heavy
            V = base[ref] * fac * np.exp(0.08 * rng.standard_normal(reps))
            c4 = (12.0 if hv else 3.2) + 0.3 * rng.standard_normal(reps)
            if inf["gauss"]:
                au = curves.auroc(k, V) + eA + rng.normal(0, 0.004, reps) + shift
                ap = curves.ap(k, V) + eP + rng.normal(0, 0.008, reps)
                if hv:
                    au, ap = au + 0.02 * 9.0 * V ** 2, ap - 0.15 * 9.0 * V ** 2
            else:
                au = a0 + float(cst["kappa"]) * V + eA + rng.normal(0, 0.004, reps)
                ap = p0 + float(cst["kappa_pr"]) * V + eP + rng.normal(0, 0.008, reps)
            return V, c4, au, ap

        made = {"CI": make("CI")}
        for ref in REFS:
            if ref != "CI":
                made[ref] = made["CI"] if (full and ref in ("CF", "CG")) else make(ref)
        for ref in REFS:
            V, c4, au, ap = made[ref]
            rows.append(pd.DataFrame(dict(cell=cell, rep=rep, ref=ref, auc_pr=ap, auroc=au, sdR=s * np.sqrt(1.0 + V), lam_med=1.1,
                                          Ve=V * s * s, c4=c4, replay_ok=True)))
        rows.append(pd.DataFrame(dict(cell=cell, rep=rep, ref="ORACLE", auc_pr=p0 + eP, auroc=a0 + eA, sdR=s, lam_med=np.nan,
                                      Ve=0.0, c4=np.nan, replay_ok=True)))
    return pd.concat(rows, ignore_index=True)


def selftest(workers):
    sys.path.insert(0, str(ROOT / "experiments"))
    import expR4_sim as R4                                        # 설계 목록만 쓴다 (아무것도 돌리지 않는다)
    design = R4.design("r4-1")
    info = cell_info(design)
    const = json.loads((OUTDIR / "103_r4_predictions.json").read_text(encoding="utf-8"))
    contrasts = pd.read_csv(ROOT / "results/expR1/sim/contrasts.csv", encoding="utf-8-sig")
    tmp = ROOT / "results/expR4/_judge_selftest_r4_1"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        combos = {(inf["atype"], inf["rel"]): 6.0 for inf in info.values() if inf["gauss"]}
        curves = Curves(combos, workers)
        # 스플라인 정확도: 격자 밖의 점에서 직접 계산과 비교
        worst = 0.0
        for (atype, rel), v in ((("mix", 2.0), 0.037), (("mix", 2.0), 0.41), (("spike", 1.0), 0.13), (("drift", 3.0), 1.7), (("shift", 2.0), 4.4)):
            a, p = _curve((atype, rel, v))
            worst = max(worst, abs(float(curves.auroc((atype, rel), v)) - a), abs(float(curves.ap((atype, rel), v)) - p))
        print(f"curve spline vs direct evaluation, max abs difference at 5 off-grid points: {worst:.1e}")
        assert worst < 2e-5, worst
        # 상수 대조: 격자의 0 점 = 103 의 Φ0·AP0, 0 에서의 기울기 = κ
        for (atype, rel) in combos:
            key = f"G|{atype}|{rel:g}"
            a0, p0 = curves.zero((atype, rel))
            assert abs(a0 - const[key]["phi0"]) < 1e-7 and abs(p0 - const[key]["ap0"]) < 1e-7, key
            sl = float(curves.auroc((atype, rel), 1e-3) - a0) / 1e-3
            assert abs(sl - const[key]["kappa"]) < 2e-3, (key, sl, const[key]["kappa"])
        print("curve at v = 0 equals Phi0 and AP0 of analysis/103 for all combinations; slope at 0 equals kappa within 2e-3")

        res = {}
        for name, kw in (("faithful", {}), ("shifted", dict(shift=0.02)), ("concentrated", dict(heavy=("CG", "CF")))):
            D = fake_table(design, 300, 20261223, curves, const, **kw)
            v, P, extra = judge(D, design, contrasts, tmp / f"judge_{name}.md", tmp / f"points_{name}.csv", tmp / f"r3_{name}.md", tmp,
                                workers, title_note=f" — 가짜 표 '{name}' (코드 점검)")
            res[name] = (v, P, extra)
            G = P[P.gauss & P.uniq]
            print(f"fake table '{name}': verdicts {v}; points {len(G)}, in R_A {int(G.inRA.sum())}, in R_P {int(G.inRP.sum())}, "
                  f"merged duplicates {int((P.gauss & ~P.uniq).sum())}; P4 pairs {extra['p4']}; S1 {extra['s1']}; P6 {extra['p6']}")
        v = res["faithful"][0]
        assert v["P0"] and v["P1"] and v["P2"] and v["P3"] and v["P4"], v
        v = res["shifted"][0]
        assert v["P0"] and v["P1"] is False and v["P2"] is False, v
        v, Pc, extra = res["concentrated"]
        heavy = Pc[Pc.gauss & Pc.uniq & Pc.ref.isin(["CG", "CF"]) & (Pc.c4 > 6)]
        assert len(heavy) and not heavy.inRA.any() and not heavy.inRP.any()   # 몰린 점은 범위 밖
        assert v["P1"] and v["P3"], v                                        # 나머지 점으로 판정
        nA, hA, nP, hP = extra["s1"]
        assert nA > 0 and hA == nA and nP > 0 and hP == nP, extra["s1"]      # 방향 진술(S1)이 꾸민 대로 세어진다
        print("self-test passed: faithful table passes P0-P4; a +0.02 AUROC shift fails P1 and P2; concentrated points leave the ranges "
              "and are counted by S1")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            tmp.parent.rmdir()                                   # 비어 있을 때만 지워진다
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    if args.selftest:
        selftest(args.workers)
        return
    if not (RUN / "metrics.parquet").exists():
        sys.exit(f"{RUN / 'metrics.parquet'} 이 없다. 먼저 python experiments/expR4_sim.py --group r4-1")
    D = pd.read_parquet(RUN / "metrics.parquet")
    design = json.loads((RUN / "design.json").read_text(encoding="utf-8"))
    contrasts = pd.read_csv(ROOT / "results/expR1/sim/contrasts.csv", encoding="utf-8-sig")
    v, _, _ = judge(D, design, contrasts, OUTDIR / "106_r4_1_judge.md", OUTDIR / "106_r4_1_points.csv", OUTDIR / "106_r4_1_r3rules.md",
                 RUN / "_judge_tmp", args.workers)
    shutil.rmtree(RUN / "_judge_tmp", ignore_errors=True)
    print("written analysis/out/106_r4_1_judge.md", v)


if __name__ == "__main__":
    main()
