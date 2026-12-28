"""실험 R4-2 판정 (doc/실험R4-2_계획.md 3–4절의 규칙). 초안 — 등록 전. 규칙을 바꾸려면 계획서를 먼저 바꾼다.

입력  results/expR4/r4-2/metrics.parquet                 (python experiments/expR4_sim.py --group r4-2 의 출력)
      results/expR4/r4-1/metrics.parquet 의 칸 0, 28     (ρ = 0 기준. R4-1 을 먼저 돌려야 한다)
      analysis/104_r4_2_predictions.py                    (식: ar_predictions, placement_formula, het_formula, p_abs_le)
      analysis/106_r4_1_judge.py                          (곡선 Curves, 범위 R_A 의 문턱)
출력  analysis/out/107_r4_2_judge.md, 107_r4_2_points.csv
사용법 python analysis/107_r4_2_judge.py [--workers 12]
       python analysis/107_r4_2_judge.py --selftest      (모형으로 만든 가짜 표로 코드만 점검한다. 실험 결과를 읽지 않고,
                                                          analysis/out 에 쓰지 않는다. 생성기·참조·적합을 부르지 않는다)

칸 (experiments/expR4_sim.py design("r4-2"))
  D 200–203  AR(1) ρ = 0.3, 0.6 × {(N 10, 결측 없음), (N 5, MCAR 0.5)}, 혼합 이상 크기 2
  E 204–209  END-1 마스크, 길이 1 spike 를 U / END / FRONT 에, 크기 1 (204–206), 3 (207–209)
  F 210–211  시점 0–2 의 잡음 SD 2: spike 크기 2 (210), shift 크기 2 (211)
용어  D_A = AUROC(참조) − AUROC(ORACLE), D_P = AUC-PR 의 같은 차 (반복마다 짝지음), SE = SD/√n. 두 칸의 차의 SE = √(SE₁² + SE₂²).
      판정에 쓰는 참조: E·F 는 PS, PS1, CI. 나머지는 값과 식을 함께 보고만 한다.
"""
import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/expR4/r4-2"
RUN1 = ROOT / "results/expR4/r4-1"
OUTDIR = ROOT / "analysis/out"
REFS = ["CG", "CF", "CI", "CMI", "NM", "NMed", "PS", "PS1", "PSH", "PS1H"]
JREFS = ["PS", "PS1", "CI"]                                       # 판정에 쓰는 참조 (E, F)

# ---- 계획서 4절의 수 (여기서만 정한다) ----
NSE = 3.0
D0_TOL, D1_TOL, D1_SHARE = 0.003, 0.005, 0.90
D2_TOL, D3_REL = 0.003, 0.20
D4_TOL_A, D4_TOL_P = 0.003, 0.005
E2_TOL, E2_MIN, E3_TOL, E4_GAP = 0.01, 16, 0.01, 0.01
F1_TOL, F2_TOL, F3_LO, F3_HI = 0.003, 0.005, -0.14, -0.08
D_CELLS = {200: (0.3, "full"), 201: (0.6, "full"), 202: (0.3, "miss"), 203: (0.6, "miss")}
E_CELLS = {204: ("U", 1.0), 205: ("END", 1.0), 206: ("FRONT", 1.0), 207: ("U", 3.0), 208: ("END", 3.0), 209: ("FRONT", 3.0)}
F_CELLS = {210: "spike", 211: "shift"}
BASE_CELLS = {"full": 0, "miss": 28}                              # R4-1 의 ρ = 0 칸


def load_mod(name, rel):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


J106 = load_mod("j106", "analysis/106_r4_1_judge.py")
P104 = load_mod("p104", "analysis/104_r4_2_predictions.py")
MIX2 = ("mix", 2.0)


# ---------------------------------------------------------------- 점 표
def points(D, cells):
    rows, ser = [], {}
    for cell in cells:
        g = D[D.cell == cell]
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
            V, c4 = float(j.Ve.mean()), float(np.nanmean(j.c4.to_numpy()))
            rows.append(dict(cell=int(cell), ref=ref, same_as=same_as, n=n, V=V, c4=c4, q4=abs(c4 - 3.0) * V ** 2,
                             Vrest=float(j.Vrest.mean()), Vlast=float(j.Vlast.mean()), VA=float(j.VA.mean()),
                             VH=float(j.VH.mean()), VL=float(j.VL.mean()),
                             auroc=float(j.auroc.mean()), auc_pr=float(j.auc_pr.mean()),
                             DA=float(dA.mean()), DA_se=float(dA.std(ddof=1) / np.sqrt(n)),
                             DP=float(dP.mean()), DP_se=float(dP.std(ddof=1) / np.sqrt(n))))
            ser[(int(cell), ref)] = dict(auroc=j.auroc.to_numpy(), auc_pr=j.auc_pr.to_numpy(), Ve=j.Ve.to_numpy())
    return pd.DataFrame(rows).set_index(["cell", "ref"]), ser


def paired(ser, cell, a, b, col):
    d = ser[(cell, a)][col] - ser[(cell, b)][col]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def base_gaps(D1):
    """R4-1 의 칸 0, 28 에서 PS − CI 의 짝지은 차 (AUROC, AUC-PR)."""
    out = {}
    for name, cell in BASE_CELLS.items():
        g = D1[D1.cell == cell]
        a = g[g.ref == "PS"].set_index("rep").sort_index()
        b = g[g.ref == "CI"].set_index("rep").sort_index()
        out[name] = {}
        for col in ("auroc", "auc_pr"):
            d = (a[col] - b[col]).dropna().to_numpy()
            out[name][col] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d))
    return out


def tick(ok):
    return "✓" if ok else "✗"


# ---------------------------------------------------------------- 판정
def judge(D, D1, out_md, out_csv, workers, title_note=""):
    P, ser = points(D, list(D_CELLS) + list(E_CELLS) + list(F_CELLS))
    P.reset_index().to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    reps = D.groupby(["cell", "ref"]).size()
    L = [f"# 실험 R4-2 판정 (doc/실험R4-2_계획.md 3–4절){title_note}", "",
         f"자료: 칸 {D.cell.nunique()}개, 칸·참조마다 반복 {int(reps.min())}–{int(reps.max())}. 생성 재현 일치 비율 {float(D.replay_ok.mean()):.4f}. "
         f"AUROC 결측 {int(D.auroc.isna().sum())}행. 허용 오차는 max(δ, {NSE:g} SE).", ""]
    V = {}

    # ================= D
    vmax = float(D[D.cell.isin(list(D_CELLS))].Ve.max())
    curves = J106.Curves({MIX2: vmax}, workers)
    a0, p0 = curves.zero(MIX2)
    pred = P104.ar_predictions(10)
    L += ["## D. 행 안 자기상관 AR(1) (칸 200–203)", ""]
    # D0
    rows, ok0 = [], True
    for cell in D_CELLS:
        x = D[(D.cell == cell) & (D.ref == "ORACLE")].auroc.to_numpy()
        se = float(x.std(ddof=1) / np.sqrt(len(x)))
        tol = max(D0_TOL, NSE * se)
        ok = abs(float(x.mean()) - a0) <= tol
        ok0 &= ok
        rows.append(f"| {cell} | {D_CELLS[cell][0]} | {a0:.4f} | {x.mean():.4f} | {se:.4f} | {x.mean() - a0:+.4f} | {tol:.4f} | {tick(ok)} |")
    V["D0"] = bool(ok0)
    L += [f"**D0** ORACLE 의 평균 AUROC = Φ0 (독립일 때와 같은 값). → **{'맞음' if ok0 else '틀림'}**", "",
          "| 칸 | ρ | Φ0 | ORACLE 평균 | SE | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|"] + rows + [""]
    # D1
    rows, n_in, n_ok = [], 0, 0
    for cell in D_CELLS:
        for ref in REFS:
            r = P.loc[(cell, ref)]
            if r.same_as:
                continue
            hat = float(np.mean(curves.auroc(MIX2, ser[(cell, ref)]["Ve"]) - a0))
            inra = r.V <= J106.RA_V and r.q4 <= J106.RA_Q4
            tol = max(D1_TOL, NSE * r.DA_se)
            ok = abs(r.DA - hat) <= tol
            if inra:
                n_in += 1
                n_ok += ok
            rows.append(f"| {cell} | {ref} | {r.V:.4f} | {r.c4:.2f} | {r.DA:+.4f} | {hat:+.4f} | {r.DA - hat:+.4f} | {tol:.4f} | "
                        f"{'범위 밖' if not inra else tick(ok)} |")
    V["D1"] = None if n_in == 0 else bool(n_ok / n_in >= D1_SHARE)
    L += [f"**D1** R_A 안의 점에서 D_A = 곡선 예측: {n_in}점 가운데 {n_ok}점 (규칙 ≥ {D1_SHARE:.0%}). → "
          f"**{'맞음' if V['D1'] else ('해당 점 없음' if V['D1'] is None else '틀림')}**", "",
          "| 칸 | 참조 | V̄_e | c̄4 | D_A | D̂_A | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    # D2, D3
    rows, ok2, ok3 = [], True, True
    for cell, rho in ((200, 0.3), (201, 0.6)):
        ci, ps = P.loc[(cell, "CI")].V, P.loc[(cell, "PS")].V
        o2 = abs(ci - pred[rho]["ve_ci"]) <= D2_TOL
        o3 = abs(ps - pred[rho]["ve_ps"]) <= D3_REL * pred[rho]["ve_ps"]
        ok2 &= o2
        ok3 &= o3
        lam = float(D[(D.cell == cell) & (D.ref == "PS")].lam_med.median())
        rows.append(f"| {cell} | {rho} | {ci:.4f} | {pred[rho]['ve_ci']:.4f} | {tick(o2)} | {ps:.4f} | {pred[rho]['ve_ps']:.4f} | "
                    f"{ps / pred[rho]['ve_ps'] - 1:+.1%} | {tick(o3)} | {lam:.2f} | {pred[rho]['lam']:.2f} |")
    V["D2"], V["D3"] = bool(ok2), bool(ok3)
    L += [f"**D2** 칸 평균(CI)의 V̄_e = 식 ± {D2_TOL}. → **{'맞음' if ok2 else '틀림'}**   "
          f"**D3** P-spline 의 V̄_e = 식 ± {D3_REL:.0%}. → **{'맞음' if ok3 else '틀림'}**", "",
          "| 칸 | ρ | CI V̄_e | 식 | | PS V̄_e | 식 | 상대 차 | | λ̂ 중앙값 | 식의 λ |", "|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    # D4
    bg = base_gaps(D1)
    rows, ok4 = [], True
    obs = {0.0: bg["full"]}
    for cell, rho in ((200, 0.3), (201, 0.6)):
        obs[rho] = {"auroc": paired(ser, cell, "PS", "CI", "auroc"), "auc_pr": paired(ser, cell, "PS", "CI", "auc_pr")}
    for rho in (0.0, 0.3, 0.6):
        ma, sa = obs[rho]["auroc"][:2]
        mp, sp_ = obs[rho]["auc_pr"][:2]
        ta, tp = max(D4_TOL_A, NSE * sa), max(D4_TOL_P, NSE * sp_)
        oa, op = abs(ma - pred[rho]["auroc_gap"]) <= ta, abs(mp - pred[rho]["ap_gap"]) <= tp
        if rho > 0:
            ok4 &= oa and op
        rows.append(f"| {rho} | {ma:+.4f} | {sa:.4f} | {pred[rho]['auroc_gap']:+.4f} | {ta:.4f} | {tick(oa) if rho > 0 else '(R4-1 칸 0)'} | "
                    f"{mp:+.4f} | {sp_:.4f} | {pred[rho]['ap_gap']:+.4f} | {tp:.4f} | {tick(op) if rho > 0 else '(R4-1 칸 0)'} |")
    mono = all(obs[0.0][c][0] > obs[0.3][c][0] > obs[0.6][c][0] for c in ("auroc", "auc_pr"))
    V["D4"] = bool(ok4 and mono)
    L += [f"**D4** PS − CI 의 짝지은 차 = 식 (AUROC ± max({D4_TOL_A}, {NSE:g} SE), AUC-PR ± max({D4_TOL_P}, {NSE:g} SE)), 그리고 ρ 에 따라 줄어든다 "
          f"(단조: {'예' if mono else '아니오'}). → **{'맞음' if V['D4'] else '틀림'}**", "",
          "| ρ | AUROC 차 | SE | 식 | 허용 | | AUC-PR 차 | SE | 식 | 허용 | |", "|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    # D5
    seq = {c: [bg["miss"][c][0], paired(ser, 202, "PS", "CI", c)[0], paired(ser, 203, "PS", "CI", c)[0]] for c in ("auroc", "auc_pr")}
    ok5 = all(s[0] > s[1] > s[2] > 0 for s in seq.values())
    V["D5"] = bool(ok5)
    L += [f"**D5** (N 5, MCAR 0.5) PS − CI 가 ρ = 0 (R4-1 칸 28) > 0.3 > 0.6 > 0 (두 지표 모두). → **{'맞음' if ok5 else '틀림'}**", "",
          "| 지표 | ρ = 0 (칸 28) | ρ = 0.3 (칸 202) | ρ = 0.6 (칸 203) |", "|---|---|---|---|",
          f"| AUROC | {seq['auroc'][0]:+.4f} | {seq['auroc'][1]:+.4f} | {seq['auroc'][2]:+.4f} |",
          f"| AUC-PR | {seq['auc_pr'][0]:+.4f} | {seq['auc_pr'][1]:+.4f} | {seq['auc_pr'][2]:+.4f} |", ""]

    # ================= E
    L += ["## E. 이상의 비균일 배치 (END-1 마스크, 칸 204–209)", ""]
    phi0 = {d: P104.p_abs_le(0.0, 0.0, d) for d in (1.0, 3.0)}
    form, flat, rows = {}, {}, []
    for cell, (place, delta) in E_CELLS.items():
        for ref in REFS:
            r = P.loc[(cell, ref)]
            form[(cell, ref)] = P104.placement_formula(place, r.Vrest, r.Vlast, r.VA, delta) - phi0[delta]
            flat[(cell, ref)] = P104.p_abs_le(r.V, r.V, delta) - phi0[delta]
            rows.append(f"| {cell} | {delta:g} | {place} | {ref} | {r.Vrest:.3f} | {r.Vlast:.3f} | {r.VA:.3f} | {r.V:.3f} | {r.DA:+.4f} | {r.DA_se:.4f} | "
                        f"{form[(cell, ref)]:+.4f} | {r.DA - form[(cell, ref)]:+.4f} | {flat[(cell, ref)]:+.4f} | {'판정' if ref in JREFS else ''} |")
    # E1
    r1, ok1 = [], True
    for delta, (cu, ce) in ((1.0, (204, 205)), (3.0, (207, 208))):
        for ref in JREFS:
            d = P.loc[(ce, ref)].DA - P.loc[(cu, ref)].DA
            se = float(np.hypot(P.loc[(ce, ref)].DA_se, P.loc[(cu, ref)].DA_se))
            ok = (d > 0 if delta == 1.0 else d < 0) and abs(d) > NSE * se
            ok1 &= ok
            r1.append(f"| {delta:g} | {ref} | {d:+.4f} | {se:.4f} | {'+' if delta == 1.0 else '−'} | {tick(ok)} |")
    V["E1"] = bool(ok1)
    # E2
    n2 = sum(abs(P.loc[(cell, ref)].DA - form[(cell, ref)]) <= max(E2_TOL, NSE * P.loc[(cell, ref)].DA_se) for cell in E_CELLS for ref in JREFS)
    V["E2"] = bool(n2 >= E2_MIN)
    # E3
    r3, ok3e = [], True
    for delta, (cu, cf) in ((1.0, (204, 206)), (3.0, (207, 209))):
        for ref in JREFS:
            d = P.loc[(cf, ref)].DA - P.loc[(cu, ref)].DA
            se = float(np.hypot(P.loc[(cf, ref)].DA_se, P.loc[(cu, ref)].DA_se))
            tol = max(E3_TOL, NSE * se)
            ok = abs(d) <= tol
            ok3e &= ok
            r3.append(f"| {delta:g} | {ref} | {d:+.4f} | {se:.4f} | {tol:.4f} | {tick(ok)} |")
    V["E3"] = bool(ok3e)
    # E4
    r4, ok4e = [], True
    for delta, ce in ((1.0, 205), (3.0, 208)):
        for ref in JREFS:
            d = P.loc[(ce, ref)].DA - flat[(ce, ref)]
            ok = d >= E4_GAP if delta == 1.0 else d <= -E4_GAP
            ok4e &= ok
            r4.append(f"| {delta:g} | {ref} | {P.loc[(ce, ref)].DA:+.4f} | {flat[(ce, ref)]:+.4f} | {d:+.4f} | {'≥ +' if delta == 1.0 else '≤ −'}{E4_GAP} | {tick(ok)} |")
    V["E4"] = bool(ok4e)
    # E5
    r5 = P.loc[(205, "PS")]
    V["E5"] = bool(r5.DA > NSE * r5.DA_se)
    L += [f"**E1** END − U 의 부호: 크기 1 에서 +, 크기 3 에서 −, |차| > {NSE:g} SE (PS, PS1, CI). → **{'맞음' if V['E1'] else '틀림'}**", "",
          "| 크기 | 참조 | D_A(END) − D_A(U) | SE | 예측 부호 | |", "|---|---|---|---|---|---|"] + r1 + ["",
          f"**E2** D_A = 묶음 식 (잰 V_rest, V_last, V_A 를 넣음), ± max({E2_TOL}, {NSE:g} SE): 18점 가운데 {n2}점 (규칙 ≥ {E2_MIN}). → "
          f"**{'맞음' if V['E2'] else '틀림'}**", "",
          f"**E3** FRONT 는 U 와 구별되지 않는다: |D_A(FRONT) − D_A(U)| ≤ max({E3_TOL}, {NSE:g} SE). → **{'맞음' if V['E3'] else '틀림'}**", "",
          "| 크기 | 참조 | D_A(FRONT) − D_A(U) | SE | 허용 | |", "|---|---|---|---|---|---|"] + r3 + ["",
          f"**E4** V_e 하나만 쓴 곡선은 END 칸에서 크기 1 이면 {E4_GAP} 넘게 낮게, 크기 3 이면 {E4_GAP} 넘게 높게 예측한다. → **{'맞음' if V['E4'] else '틀림'}**", "",
          "| 크기 | 참조 | D_A | V_e 하나만 쓴 곡선 | 차 | 규칙 | |", "|---|---|---|---|---|---|---|"] + r4 + ["",
          f"**E5** 크기 1·END·PS 에서 D_A > {NSE:g} SE (오차가 있는 기준이 완벽한 기준보다 AUROC 가 높다): D_A = {r5.DA:+.4f}, SE {r5.DA_se:.4f}. → "
          f"**{'맞음' if V['E5'] else '틀림'}**", "",
          "모든 참조의 값과 식:", "",
          "| 칸 | 크기 | 배치 | 참조 | V_rest | V_last | V_A | V̄_e | D_A | SE | 묶음 식 | 차 | V_e 하나만 | |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]

    # ================= F
    L += ["## F. 행 안 이분산 (시점 0–2 의 SD 2; 칸 210–211)", ""]
    kap = -0.1749                                                   # 등분산, 크기 2 의 κ (analysis/out/103: G|spike|2 = G|shift|2)
    rows, okf1, okf2, okf3, rf1 = [], True, True, True, []
    for cell, atype in F_CELLS.items():
        h0 = P104.het_formula(atype, 0.0, 0.0)
        x = D[(D.cell == cell) & (D.ref == "ORACLE")].auroc.to_numpy()
        se = float(x.std(ddof=1) / np.sqrt(len(x)))
        tol = max(F1_TOL, NSE * se)
        ok = abs(float(x.mean()) - h0) <= tol
        okf1 &= ok
        rf1.append(f"| {cell} | {atype} | {h0:.4f} | {x.mean():.4f} | {se:.4f} | {x.mean() - h0:+.4f} | {tol:.4f} | {tick(ok)} |")
        for ref in REFS:
            r = P.loc[(cell, ref)]
            f = P104.het_formula(atype, r.VH, r.VL) - h0
            tol = max(F2_TOL, NSE * r.DA_se)
            ratio, rse = r.DA / r.V, r.DA_se / r.V
            o2 = abs(r.DA - f) <= tol
            o3 = (F3_LO <= ratio <= F3_HI) and abs(ratio - kap) > NSE * rse
            if ref in JREFS:
                okf2 &= o2
                okf3 &= o3
            rows.append(f"| {cell} | {atype} | {ref} | {r.VH:.3f} | {r.VL:.3f} | {r.V:.3f} | {r.DA:+.4f} | {r.DA_se:.4f} | {f:+.4f} | {r.DA - f:+.4f} | "
                        f"{tick(o2) if ref in JREFS else ''} | {ratio:+.3f} | {rse:.3f} | {tick(o3) if ref in JREFS else ''} |")
    V["F1"], V["F2"], V["F3"] = bool(okf1), bool(okf2), bool(okf3)
    L += [f"**F1** ORACLE 의 AUROC = 이분산 식. → **{'맞음' if okf1 else '틀림'}**", "",
          "| 칸 | 이상 | 식 | ORACLE 평균 | SE | 차 | 허용 | |", "|---|---|---|---|---|---|---|---|"] + rf1 + ["",
          f"**F2** D_A = 이분산 식(V_H, V_L) − 식(0, 0), ± max({F2_TOL}, {NSE:g} SE) (PS, PS1, CI). → **{'맞음' if okf2 else '틀림'}**   "
          f"**F3** D_A / V̄_e 가 [{F3_LO}, {F3_HI}] 안이고 등분산의 κ = {kap} 와 {NSE:g} SE 넘게 다르다. → **{'맞음' if okf3 else '틀림'}**", "",
          "| 칸 | 이상 | 참조 | V_H | V_L | V̄_e | D_A | SE | 식 | 차 | F2 | D_A / V̄_e | SE | F3 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]

    word = {True: "맞음", False: "틀림", None: "해당 점 없음"}
    L += ["## 종합", ""] + [f"- {k}: {word[v]}" for k, v in V.items()] + [""]
    out_md.write_text("\n".join(L), encoding="utf-8", newline="\n")
    return V, P


# ---------------------------------------------------------------- 가짜 표 (코드 점검용)
def fake_tables(reps, seed, curves, mode="faithful"):
    """식 + 난수로 만든 표 두 개(R4-2 꼴, R4-1 의 칸 0·28 꼴). 생성기·참조·적합을 부르지 않는다.
    mode: faithful = 계획서의 예측대로 / noar = P-spline 의 V_e 가 ρ 에 따라 늘지 않음 / flat = 배치·이분산이 없는 것처럼(V_e 하나의 곡선)."""
    rng = np.random.default_rng(seed)
    rep = np.arange(reps)
    pred = P104.ar_predictions(10)
    a0, p0 = curves.zero(MIX2)
    other = dict(CG=1.0, CF=1.0, CMI=1.12, NM=22.0, NMed=23.0, PS1=0.0, PSH=0.0, PS1H=0.0)   # CI 대비 배수 (0 이면 PS 대비)
    psx = dict(PS1=1.25, PSH=1.1, PS1H=1.4)
    rows, rows1 = [], []

    def emit(store, cell, ref, V, au, ap, extra=None, c4=3.2):
        d = dict(cell=cell, rep=rep, ref=ref, auc_pr=ap, auroc=au, sdR=np.sqrt(1.0 + V), lam_med=1.1, Ve=V, c4=c4 + 0.0 * V,
                 VA=V, VN=V, VH=V, VL=V, Vlast=V, Vrest=V, replay_ok=True)
        if extra:
            d.update(extra)
        store.append(pd.DataFrame(d))

    def mix_cell(store, cell, v_ci, v_ps, full):
        eA, eP = rng.normal(0, 0.02, reps), rng.normal(0, 0.05, reps)
        made = {}
        for ref in REFS:
            vb = v_ci if ref == "CI" else (v_ps if ref == "PS" else (other[ref] * v_ci if other[ref] else psx[ref] * v_ps))
            if not full and ref == "CG":
                vb = 1.6 * v_ci
            if full and ref in ("CF", "CG"):
                made[ref] = made["CI"] if "CI" in made else None
                continue
            Vr = vb * np.exp(0.05 * rng.standard_normal(reps))
            made[ref] = (Vr, curves.auroc(MIX2, Vr) + eA + rng.normal(0, 0.003, reps), curves.ap(MIX2, Vr) + eP + rng.normal(0, 0.006, reps))
        for ref in REFS:
            if made[ref] is None:
                made[ref] = made["CI"]
            emit(store, cell, ref, *made[ref])
        emit(store, cell, "ORACLE", np.zeros(reps), a0 + eA, p0 + eP, c4=np.nan)

    for cell, (rho, kind) in D_CELLS.items():
        v_ps = pred[rho]["ve_ps"] if mode != "noar" else pred[0.0]["ve_ps"]
        if kind == "full":
            mix_cell(rows, cell, pred[rho]["ve_ci"], v_ps, True)
        else:
            mix_cell(rows, cell, 0.25, 2.0 * v_ps, False)
    mix_cell(rows1, 0, pred[0.0]["ve_ci"], pred[0.0]["ve_ps"], True)
    mix_cell(rows1, 28, 0.25, 2.0 * pred[0.0]["ve_ps"], False)

    ev = dict(PS=(0.086, 0.823), PS1=(0.10, 0.80), CI=(0.200, 0.794), CF=(0.21, 1.1), CG=(0.23, 1.6), CMI=(0.22, 0.80),
              NM=(2.2, 2.2), NMed=(2.3, 2.3), PSH=(0.09, 0.83), PS1H=(0.105, 0.81))
    for cell, (place, delta) in E_CELLS.items():
        ph = P104.p_abs_le(0.0, 0.0, delta)
        eA = rng.normal(0, 0.03, reps)
        for ref in REFS:
            vr, vl = ev[ref]
            ve = (11.0 * vr + vl) / 12.0
            va = {"U": ve, "END": vl, "FRONT": 0.98 * vr}[place]
            dA = (P104.p_abs_le(ve, ve, delta) if mode == "flat" else P104.placement_formula(place, vr, vl, va, delta)) - ph
            j = np.exp(0.03 * rng.standard_normal(reps))
            emit(rows, cell, ref, ve * j, ph + dA + eA + rng.normal(0, 0.004, reps), 0.05 + 0.2 * dA + rng.normal(0, 0.01, reps),
                 extra=dict(Vrest=vr * j, Vlast=vl * j, VA=va * j, VN=ve * j), c4=8.0)
        emit(rows, cell, "ORACLE", np.zeros(reps), ph + eA, 0.05 + rng.normal(0, 0.01, reps), c4=np.nan)

    hv = dict(CI=(0.40, 0.10), CF=(0.40, 0.10), CG=(0.40, 0.10), CMI=(0.45, 0.11), PS=(0.12, 0.05), PS1=(0.15, 0.06), PSH=(0.13, 0.055),
              PS1H=(0.16, 0.065), NM=(2.2, 2.2), NMed=(2.3, 2.3))
    for cell, atype in F_CELLS.items():
        h0 = P104.het_formula(atype, 0.0, 0.0)
        eA = rng.normal(0, 0.03, reps)
        for ref in REFS:
            vh, vl = hv[ref]
            ve = 0.25 * vh + 0.75 * vl
            dA = (-0.1749 * ve) if mode == "flat" else (P104.het_formula(atype, vh, vl) - h0)
            j = np.exp(0.03 * rng.standard_normal(reps))
            emit(rows, cell, ref, ve * j, h0 + dA + eA + rng.normal(0, 0.004, reps), 0.2 + 0.5 * dA + rng.normal(0, 0.01, reps),
                 extra=dict(VH=vh * j, VL=vl * j))
        emit(rows, cell, "ORACLE", np.zeros(reps), h0 + eA, 0.2 + rng.normal(0, 0.01, reps), c4=np.nan)
    return pd.concat(rows, ignore_index=True), pd.concat(rows1, ignore_index=True)


def selftest(workers):
    tmp = ROOT / "results/expR4/_judge_selftest_r4_2"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        curves = J106.Curves({MIX2: 4.0}, workers)
        res = {}
        for mode in ("faithful", "noar", "flat"):
            D, D1 = fake_tables(400, 20261223, curves, mode)
            V, _ = judge(D, D1, tmp / f"judge_{mode}.md", tmp / f"points_{mode}.csv", workers, title_note=f" — 가짜 표 '{mode}' (코드 점검)")
            res[mode] = V
            print(f"fake table '{mode}': {V}")
        assert all(v is True for v in res["faithful"].values()), res["faithful"]
        v = res["noar"]
        assert v["D0"] and v["D1"] and v["D2"] and not v["D3"] and not v["D4"], v
        v = res["flat"]
        assert not v["E1"] and not v["E2"] and not v["E4"] and not v["E5"] and v["F1"] and not v["F2"] and not v["F3"], v
        print("self-test passed: the faithful table passes every rule; without the autocorrelation effect D3 and D4 fail; "
              "without the placement and heteroscedasticity effects E1, E2, E4, E5, F2, F3 fail")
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
    for p in (RUN / "metrics.parquet", RUN1 / "metrics.parquet"):
        if not p.exists():
            sys.exit(f"{p} 이 없다. 먼저 python experiments/expR4_sim.py --group r4-1 과 --group r4-2")
    D = pd.read_parquet(RUN / "metrics.parquet")
    D1 = pd.read_parquet(RUN1 / "metrics.parquet")
    D1 = D1[D1.cell.isin(list(BASE_CELLS.values()))]
    V, _ = judge(D, D1, OUTDIR / "107_r4_2_judge.md", OUTDIR / "107_r4_2_points.csv", args.workers)
    print("written analysis/out/107_r4_2_judge.md", V)


if __name__ == "__main__":
    main()
