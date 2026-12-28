"""원고 표 1 의 시뮬레이션 행(회고 검증 analysis/91)을 R4-1 의 1000 반복 자료로 다시 본다 — 등록 밖, 사후 (2026-12-24).

91 은 R1-5 의 100 반복 저장값에서 (a) 칸 안 순서, (b) AUC-PR = Φ0 + κ V_e 의 한 직선과 참조 더미, (c) 오차의 자리, (d) PS − CI 와 κ ΔV_e 를 봤다.
여기서는 같은 계산을 세 가지로 한다.
  [원고]  AUC-PR, V_e 추정 = sdR² − 1 (91 과 같은 정의; 반복만 1000)
  [참값]  AUC-PR, V_e = 참 곡면으로 잰 값
  [AUROC] AUROC,  V_e = 참 곡면으로 잰 값  (정리 1 의 지표. 식의 값 Φ0 = 0.8250, κ = −0.1710 과 견준다)
R4-1 의 등록 판정(analysis/106)은 따로 있다. 이 파일은 원고의 문장이 1000 반복과 AUROC 에서도 서는지 보려는 것이고 판정 규칙이 없다.
빈 칸 비율은 R4-1 이 저장하지 않아 등록 실행(100 반복)의 칸 평균을 쓴다(마스크의 성질이라 반복 수와 무관).
출력: analysis/out/113_r4_1_table1_recheck.txt

확인용 선택 인자: `python analysis/113_r4_1_table1_recheck.py 100` 은 앞 100 반복만으로 같은 계산을 해서
analysis/out/113_r4_1_table1_recheck_first100.txt 에 쓴다. R4-1 의 앞 100 반복은 R1-5·R3-1 의 등록 실행과 같은 시드이므로,
이 계산이 91 과 같다면 [원고] 줄에 원고 표 1 의 값(115점, 0.410 − 0.278 V_e, R² 0.973, 더미 F 0.56, 자리 항 p 0.12)이 그대로 나와야 한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/expR4/r4-1"
OUT = ROOT / "analysis/out/113_r4_1_table1_recheck.txt"
REFS_MAIN = ["CG", "CF", "CI", "PS", "PS1", "NM"]
PHI0, KAPPA = 0.8250, -0.1710                                   # analysis/out/103: 가우스, 혼합 이상, 크기 2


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
    D = pd.read_parquet(RUN / "metrics.parquet")
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else None            # 확인용: 앞 nrep 반복만
    if nrep is not None:
        D = D[D.rep < nrep].copy()
    design = json.loads((RUN / "design.json").read_text(encoding="utf-8"))
    cfg = pd.DataFrame([dict(cell=c["id"], tags="+".join(c["tags"]), **{k: c["cfg"][k] for k in ("N", "L", "miss", "r", "atype", "mag", "noise", "p")})
                        for c in design])
    st = pd.concat([pd.read_csv(ROOT / "results/expR1/sim/metrics.csv", encoding="utf-8-sig"),
                    pd.read_csv(ROOT / "results/expR1/sim/cells43_metrics.csv", encoding="utf-8-sig")])
    empty = st.groupby("cell").empty_frac.mean().rename("empty")
    df = D[(D.cell <= 45) & (D.ref != "ORACLE")].merge(cfg, on="cell").merge(empty, on="cell", how="left")
    df["Ve_est"] = df.sdR ** 2 - 1.0
    g = df[(df.noise == "G") & (df.p == 0.0)]
    per = (g[g.ref.isin(REFS_MAIN)].groupby(["cell", "N", "L", "miss", "r", "atype", "mag", "ref"], as_index=False)
           .agg(auc_pr=("auc_pr", "mean"), auroc=("auroc", "mean"), Ve_est=("Ve_est", "mean"), Ve=("Ve", "mean"), c4=("c4", "mean"),
                rmse_obs=("rmse_obs", "mean"), rmse_empty=("rmse_empty", "mean"), empty=("empty", "mean"), n=("auc_pr", "size")))
    per["empty"] = per["empty"].fillna(0.0)
    per["mse"] = (1 - per["empty"]) * per.rmse_obs ** 2 + per["empty"] * per.rmse_empty.fillna(0) ** 2
    VIEWS = [("원고", "auc_pr", "Ve_est"), ("참값", "auc_pr", "Ve"), ("AUROC", "auroc", "Ve")]
    head = "원고 표 1 의 시뮬레이션 행을 R4-1 의 1000 반복으로 (analysis/113_r4_1_table1_recheck.py; 등록 밖, 사후)"
    if nrep is not None:
        head += f" — 확인용: 앞 {nrep} 반복만 썼다. 아래에서 '1000 반복'이라 적힌 값도 앞 {nrep} 반복의 값이다"
    L = [head, "",
         f"가우스 잡음·오염 없음 칸 {per.cell.nunique()}개(91 이 쓴 35칸 + 칸 43), 참조 {', '.join(REFS_MAIN)}; 칸·참조마다 반복 {int(per.n.min())}.",
         "[원고] AUC-PR 대 sdR² − 1   [참값] AUC-PR 대 참값 V_e   [AUROC] AUROC 대 참값 V_e", ""]

    # (a) 칸 안 순서 — 표 1 첫 행 (원고: 35/35 칸, Spearman 중앙값 +1.00, 최소 +0.94)
    L.append("== (a) 칸 안에서 지표의 순서 = V_e 의 역순 (참조 6종) — 표 1 첫 행: 35/35 칸, Spearman 중앙값 +1.00, 최소 +0.94 ==")
    for name, m, v in VIEWS:
        rho = []
        for cell, sub in per[per.cell <= 42].groupby("cell"):
            rho.append((cell, stats.spearmanr(sub[m], -sub[v])[0]))
        r = np.array([x[1] for x in rho])
        low = ", ".join(f"칸 {c} {x:+.2f}" for c, x in rho if x < 0.999)
        L.append(f"[{name}] 35칸: Spearman 중앙값 {np.median(r):+.2f}, 최소 {r.min():+.2f}, ρ = 1 인 칸 {int((r > 0.999).sum())}/35" + (f"; 1 이 아닌 칸: {low}" if low else ""))
    # 위의 값은 평균을 소수 끝자리까지 견준 것이다. 빈 칸이 거의 없는 칸에서는 CG·CF·CI 가 사실상 같은 기준이라(반복 평균의 차 1e-6 대)
    # 순위가 반올림 오차로 갈린다. 그래서 (i) 평균을 넷째 자리로 반올림해 동점으로 두고 다시 세고, (ii) 순서가 뒤집힌 짝 가운데
    # 짝지은 차가 3 SE 를 넘는 것(지표와 V_e 둘 다)만 따로 적는다.
    L.append("-- 동점 처리: 평균을 넷째 자리로 반올림(지표와 V_e 둘 다) --")
    for name, m, v in VIEWS:
        rho = []
        for cell, sub in per[per.cell <= 42].groupby("cell"):
            rho.append((cell, stats.spearmanr(sub[m].round(4), -sub[v].round(4))[0]))
        r = np.array([x[1] for x in rho])
        low = ", ".join(f"칸 {c} {x:+.2f}" for c, x in rho if x < 0.999)
        L.append(f"[{name}] 35칸: Spearman 중앙값 {np.median(r):+.2f}, 최소 {r.min():+.2f}, ρ = 1 인 칸 {int((r > 0.999).sum())}/35" + (f"; 1 이 아닌 칸: {low}" if low else ""))
    L.append("-- 뒤집힌 짝(V_e 가 작은 쪽의 지표가 더 낮음) 가운데 짝지은 차가 지표·V_e 모두 3 SE 를 넘는 것 --")
    gm = g[g.ref.isin(REFS_MAIN) & (g.cell <= 42)]
    for name, m, v in VIEWS:
        inv = []
        for cell, sub in gm.groupby("cell"):
            wm = sub.pivot(index="rep", columns="ref", values=m)
            wv = sub.pivot(index="rep", columns="ref", values=v)
            for i, a in enumerate(REFS_MAIN):
                for b in REFS_MAIN[i + 1:]:
                    dm_, dv_ = (wm[a] - wm[b]).to_numpy(), (wv[a] - wv[b]).to_numpy()
                    sm_, sv_ = dm_.std(ddof=1) / np.sqrt(len(dm_)), dv_.std(ddof=1) / np.sqrt(len(dv_))
                    if abs(dm_.mean()) > 3 * sm_ and abs(dv_.mean()) > 3 * sv_ and np.sign(dm_.mean()) == np.sign(dv_.mean()):
                        lo, hi = (a, b) if dv_.mean() < 0 else (b, a)          # lo: V_e 가 작은 쪽
                        inv.append(f"칸 {cell} {lo}(V_e {wv[lo].mean():.3f}, {wm[lo].mean():.4f}) < {hi}(V_e {wv[hi].mean():.3f}, {wm[hi].mean():.4f})")
        L.append(f"[{name}] {len(inv)}짝" + (": " + "; ".join(inv) if inv else ""))
    L.append("")

    # (b) 한 직선 — 표 1 둘째 행 (원고: 115점, 0.410 − 0.278 V_e, R² 0.973, 더미 F 0.56)
    pool = per[(per.atype == "mix") & (per.mag == 2.0) & (per.cell <= 42)].copy()
    L.append("== (b) 혼합·크기 2 칸의 (칸, 참조) 점: 지표 = Φ0 + κ V_e (V_e < 0.5), 참조 더미 F — 표 1 둘째 행: 115점, 0.410 − 0.278 V_e, R² 0.973, F 0.56 ==")
    fits = {}
    for name, m, v in VIEWS:
        small = pool[pool[v] < 0.5]
        y = small[m].to_numpy()
        X0 = np.column_stack([np.ones(len(small)), small[v]])
        c0, r0, rss0, d0 = ols(y, X0)
        dm = pd.get_dummies(small.ref, drop_first=True)
        c1, r1, rss1, d1 = ols(y, np.column_stack([X0, dm.to_numpy(float)]))
        F, p = f_test(rss0, d0, rss1, d1)
        c2, r2_, rss2, d2 = ols(y, np.column_stack([X0, small[v] ** 2]))
        F2, p2 = f_test(rss0, d0, rss2, d2)
        c3, r3_, rss3, d3 = ols(y, np.column_stack([X0, (small.c4 - 3.0) * small[v] ** 2]))
        F3, p3 = f_test(rss0, d0, rss3, d3)
        r2 = 1 - rss0 / float(((y - y.mean()) ** 2).sum())
        fits[name] = (c0, small)
        L.append(f"[{name}] 점 {len(small)}: Φ0 {c0[0]:.4f}, κ {c0[1]:+.4f}, R² {r2:.4f}, 잔차 SD {np.sqrt(rss0 / d0):.4f}; "
                 f"참조 더미 F {F:.2f} (p {p:.3g}; " + ", ".join(f"{k} {x:+.4f}" for k, x in zip(dm.columns, c1[2:])) + "); "
                 f"V_e² 항 계수 {c2[2]:+.4f}, F {F2:.1f} (p {p2:.3g}); (c4 − 3)·V_e² 항 계수 {c3[2]:+.4f}, F {F3:.1f} (p {p3:.3g})")
        res = pd.Series(r0, index=small.index).groupby(small.ref).agg(["mean", "min", "max"])
        L.append("        참조별 잔차 평균(최소 ~ 최대): " + "; ".join(f"{k} {x['mean']:+.4f} ({x['min']:+.4f} ~ {x['max']:+.4f})" for k, x in res.iterrows()))
    L += [f"식의 값(가우스, 혼합, 크기 2): AUROC 의 Φ0 = {PHI0:.4f}, κ = {KAPPA:+.4f} (접선). AUC-PR 은 AP0 0.4185, κ_PR −0.374 (접선).", ""]

    # (c) 오차의 자리 — 표 1 둘째 행 (원고: p 0.12)
    L.append("== (c) 같은 V_e 에서 '빈 칸 오차 몫'이 설명력을 더하는가 (빈 칸이 있는 점, V_e < 0.5) — 표 1 둘째 행: p 0.12 ==")
    for name, m, v in VIEWS:
        sm = pool[(pool[v] < 0.5) & (pool["empty"] > 0)]
        y = sm[m].to_numpy()
        Xa = np.column_stack([np.ones(len(sm)), sm[v]])
        share = (sm["empty"] * sm.rmse_empty.fillna(0) ** 2) / sm.mse.replace(0, np.nan)
        ca, ra, rssa, da = ols(y, Xa)
        cb, rb, rssb, db = ols(y, np.column_stack([Xa, share.fillna(0)]))
        F, p = f_test(rssa, da, rssb, db)
        L.append(f"[{name}] 점 {len(sm)}: 계수 {cb[2]:+.4f}, F {F:.2f}, p {p:.3g}")
    L.append("")

    # (d) PS − CI 와 κ ΔV_e — 표 1 셋째 행 (원고: 21칸(c_eff ≥ 3) 모두 ±0.01 안)
    L.append("== (d) PS − CI 의 차와 κ · ΔV_e (c_eff ≥ 3 인 칸) — 표 1 셋째 행: 21칸 모두 ±0.01 안 ==")
    for name, m, v in VIEWS + [("AUROC·식", "auroc", "Ve")]:
        kap = KAPPA if name == "AUROC·식" else fits[name][0][1]
        cls = pool[pool.ref.isin(["CI", "PS"])]
        piv = cls.pivot_table(index=["cell", "N", "miss", "r"], columns="ref", values=[m, v]).reset_index()
        piv.columns = ["_".join(c).strip("_") for c in piv.columns]
        piv["gap"] = piv[f"{m}_PS"] - piv[f"{m}_CI"]
        piv["pred"] = -kap * (piv[f"{v}_CI"] - piv[f"{v}_PS"])
        piv["c_eff"] = piv.N * (1 - piv.r.where(piv.miss == "MCAR", 0.5))
        x = piv[piv.c_eff >= 3]
        err = (x.gap - x.pred).abs()
        worst = x.loc[err.idxmax()]
        L.append(f"[{name}] κ = {kap:+.4f}{' (식, 맞춘 값 아님)' if name == 'AUROC·식' else ' (위의 적합)'}: {len(x)}칸 가운데 |차| ≤ 0.01 인 칸 {int((err <= 0.01).sum())}, "
                 f"최대 |차| {err.max():.4f} (칸 {int(worst.cell)}: 관측 {worst.gap:+.4f}, 예측 {worst.pred:+.4f}); c_eff < 3 인 {len(piv) - len(x)}칸의 최대 |차| "
                 f"{float((piv[piv.c_eff < 3].gap - piv[piv.c_eff < 3].pred).abs().max()):.4f}")
    L.append("")

    # (e) 1/c — 표 1 다섯째 행 (원고: +0.048 / +0.033 / +0.016 / +0.007 at c = 3 / 5 / 10 / 20)
    L.append("== (e) 결측 없는 칸의 PS − CI (창 3 / 5 / 10 / 20 = 칸 1 / 2 / 0 / 3) — 표 1 다섯째 행: +0.048 / +0.033 / +0.016 / +0.007 ==")
    for m, nm in (("auc_pr", "AUC-PR"), ("auroc", "AUROC")):
        out = []
        for cell in (1, 2, 0, 3):
            a = D[(D.cell == cell) & (D.ref == "PS")].set_index("rep")[m]
            b = D[(D.cell == cell) & (D.ref == "CI")].set_index("rep")[m]
            d = (a - b).to_numpy()
            out.append(f"{d.mean():+.4f} (SE {d.std(ddof=1) / np.sqrt(len(d)):.4f})")
        L.append(f"{nm}: " + " / ".join(out))
    for v, nm in (("Ve", "참값 V_e"),):
        out = []
        for cell in (1, 2, 0, 3):
            a = D[(D.cell == cell) & (D.ref == "CI")][v].mean()
            b = D[(D.cell == cell) & (D.ref == "PS")][v].mean()
            out.append(f"{a:.4f} − {b:.4f} = {a - b:+.4f}")
        L.append(f"{nm} (CI − PS): " + " / ".join(out))
    L.append("")

    # 끝 간격 묶음 B: 참값 V_e 와 식 (93 의 예측) — 표 1 일곱째 행 (원고: g ≤ 3 에서 0.04 안, g = 4 에서 0.20)
    L.append("== R3-1 묶음 B (칸 106–110, g = 0–4): V_e 의 식(93 의 등록 예측)과 관측 — 표 1 일곱째 행: g ≤ 3 에서 0.04 안, g = 4 에서 0.20 ==")
    P93 = json.loads((ROOT / "analysis/out/93_r3_predictions.json").read_text(encoding="utf-8"))
    L.append("93 의 예측 파일 키: " + ", ".join(sorted(P93.keys()))[:300])
    for ref in ("PS", "CI"):
        est = [float((D[(D.cell == c) & (D.ref == ref)].sdR ** 2 - 1.0).mean()) for c in range(106, 111)]
        tru = [float(D[(D.cell == c) & (D.ref == ref)].Ve.mean()) for c in range(106, 111)]
        frm = [float(e[f"Ve_{ref}"]) for e in sorted(P93["end_gap"], key=lambda e: e["g"])]
        r3 = pd.read_csv(ROOT / "results/expR3/sim/metrics.csv", encoding="utf-8-sig")
        old = [float((r3[(r3.cell == c) & (r3.ref == ref)].sdR ** 2 - 1.0).mean()) for c in range(106, 111)]
        L.append(f"{ref}: 식 = " + " / ".join(f"{x:.3f}" for x in frm) + "   등록 실행(100 반복) sdR² − 1 = " + " / ".join(f"{x:.3f}" for x in old))
        L.append(f"{ref}: sdR² − 1 = " + " / ".join(f"{x:.3f}" for x in est) + "   참값 V_e = " + " / ".join(f"{x:.3f}" for x in tru))
        L.append(f"{ref}: 관측 − 식: 100 반복 " + " / ".join(f"{a - b:+.3f}" for a, b in zip(old, frm)) + "   1000 반복 sdR² − 1 " + " / ".join(f"{a - b:+.3f}" for a, b in zip(est, frm))
                 + "   1000 반복 참값 " + " / ".join(f"{a - b:+.3f}" for a, b in zip(tru, frm)))
    L.append("")

    # 잡음 척도(R3-1 묶음 C): 등록 판정의 S2 는 짝 없는 칸 평균의 차(SE 0.0024)다. 여기서는 ORACLE 과 짝지은 차 D 를 칸끼리 견준다(SE 가 작다).
    L.append("== R3-1 묶음 C (칸 111–114 대 기준 칸 2·7): V_e/s² 와, ORACLE 과 짝지은 차 D_A·D_P 의 칸 사이 차 — 4.8절 'Theorem 1 predicts unchanged AUC-PR' ==")
    L.append("칸 s 기준 참조 | V_e/s² (SE) 기준 (SE) 차 z | D_A 차 (SE) z | D_P 차 (SE) z")

    def _pair(cell, ref, col):
        a = D[(D.cell == cell) & (D.ref == ref)].set_index("rep")[col]
        o = D[(D.cell == cell) & (D.ref == "ORACLE")].set_index("rep")[col]
        d = (a - o).to_numpy()
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d))

    def _ve(cell, ref, s):
        x = D[(D.cell == cell) & (D.ref == ref)].Ve.to_numpy() / s ** 2
        return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

    for c, (s, b) in {111: (0.5, 2), 112: (2.0, 2), 113: (0.5, 7), 114: (2.0, 7)}.items():
        for ref in ("CI", "PS", "PS1"):
            v1, sv1 = _ve(c, ref, s)
            v0, sv0 = _ve(b, ref, 1.0)
            a1, sa1 = _pair(c, ref, "auroc")
            a0, sa0 = _pair(b, ref, "auroc")
            p1, sp1 = _pair(c, ref, "auc_pr")
            p0, sp0 = _pair(b, ref, "auc_pr")
            dv, sdv, da, sda, dp, sdp = v1 - v0, np.hypot(sv1, sv0), a1 - a0, np.hypot(sa1, sa0), p1 - p0, np.hypot(sp1, sp0)
            L.append(f"{c} {s} {b} {ref:4s}| {v1:.4f} ({sv1:.4f}) {v0:.4f} ({sv0:.4f}) {dv:+.4f} z {dv / sdv:+.1f} | {da:+.4f} ({sda:.4f}) z {da / sda:+.1f} | {dp:+.4f} ({sdp:.4f}) z {dp / sdp:+.1f}")
    out = OUT if nrep is None else OUT.with_name(f"113_r4_1_table1_recheck_first{nrep}.txt")
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
