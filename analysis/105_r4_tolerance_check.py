"""등록 실험 R4-1·R4-2 의 판정 허용 오차를 정하는 근거 — 식과 모형 표본만 (2026-12-23, 등록 전).

실험의 생성기(experiments/expR1_5_sim.py)·참조·적합은 부르지 않는다. 저장된 결과도 읽지 않는다.

(A) 적용 범위. 가우스 잡음에서 기준 오차가 칸들에 걸쳐 가우스꼴로 퍼져 있으면 AUROC 는 잡음 분산을 σ² + V_e 로 키운 값(곡선)과 정확히 같다.
    오차가 몇 칸에 몰려 있으면 얼마나 어긋나는가를, 모양을 정해 두고 정확한 모집단 값(수치 적분)과 곡선의 차이로 잰다.
    모양: 모든 칸 ±a (c4 = 1) / 고른 간격 (c4 = 1.8) / 칸의 비율 q 에만 ±a, 나머지 0 (c4 = 1/q; q = 1/3, 1/6, 1/12, 1/30).
    c4 = mean(d⁴)/mean(d²)² (가우스 3). V_e = mean(d²) (중심화됨).
(B) AUC-PR 의 유한 표본 기댓값. 모집단 점수 모형(정상 |N(이동, 1 + V)|)에서 한 반복 크기(창 60개 × 48칸)의 표본을 4.8절의 사건 규칙
    (창마다 확률 0.5, 행 하나, 종류·길이·자리)으로 뽑아 평균 정밀도의 기댓값을 구하고, 모집단 값 AP0(1 + V) 와의 차이(치우침)가
    V 에 따라 얼마나 달라지는지 본다. AUROC 는 불편이어야 하므로 같은 표본으로 확인한다.
사용법: python analysis/105_r4_tolerance_check.py [--reps 20000] [--workers 12]
출력: analysis/out/105_r4_tolerance_check.txt
"""
import argparse
import importlib.util
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out/105_r4_tolerance_check.txt"
_spec = importlib.util.spec_from_file_location("p103", ROOT / "analysis/103_r4_predictions.py")
P103 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P103)
G = P103.NOISE["G"]
S, T, NWIN, P_EVENT = 4, 12, 60, 0.5
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


# ---------------------------------------------------------------- (A)
def shapes():
    """[(이름, 평균 0·평균제곱 1 인 벡터)]. 벡터의 성분은 같은 비중의 칸."""
    L = [("all cells +-a", np.array([1.0, -1.0])),
         ("evenly spaced", np.linspace(-1.0, 1.0, 12))]
    for q in (3, 6, 12, 30):
        d = np.zeros(2 * q)
        d[0], d[1] = 1.0, -1.0
        L.append((f"+-a on 1/{q} of cells", d))
    return [(n, (d - d.mean()) / np.sqrt(np.mean((d - d.mean()) ** 2))) for n, d in L]


def curve(v, atype, mag):
    normal, anom, pi = P103.populations(atype, mag / np.sqrt(1.0 + v))
    mx = P103.Mix(G, normal, anom, np.zeros(T))
    return mx.auroc(), mx.ap(pi)


def part_a():
    out("(A) concentrated reference errors, Gaussian noise: exact population value minus the noise-inflation curve at the same V_e")
    out("    (the curve is exact when the errors are Gaussian-spread across cells; c4 = mean(d^4)/mean(d^2)^2, Gaussian 3)")
    worst = {}
    for atype, mag in (("mix", 2.0), ("spike", 1.0), ("spike", 3.0), ("shift", 2.0), ("drift", 2.0)):
        normal, anom, pi = P103.populations(atype, mag)
        out(f"  {atype}, size {mag:g} (pi = {pi:.4f})")
        out("    shape                     c4      " + "".join(f"V_e={v:<5.2f}          " for v in (0.05, 0.15, 0.30, 0.50, 1.00)))
        out("                                      " + "AUROC    AUC-PR    " * 5)
        for name, d in shapes():
            c4 = float(np.mean(d**4) / np.mean(d**2) ** 2)
            cells = []
            for v in (0.05, 0.15, 0.30, 0.50, 1.00):
                mx = P103.Mix(G, normal, anom, np.sqrt(v) * d)
                a_c, p_c = curve(v, atype, mag)
                da, dp = mx.auroc() - a_c, mx.ap(pi) - p_c
                cells.append(f"{da:+.4f}  {dp:+.4f}   ")
                key = (round(c4, 1), v)
                worst[key] = max(worst.get(key, (0.0, 0.0)), (abs(da), abs(dp)), key=lambda z: z[0])
                w = worst.setdefault(("ap",) + key, 0.0)
                worst[("ap",) + key] = max(w, abs(dp))
            out(f"    {name:24s}  {c4:5.1f}   " + "".join(cells))
    out("  largest |AUROC difference| over the five populations, by c4 (rows) and V_e (columns)")
    out("    c4      " + "".join(f"{v:<9.2f}" for v in (0.05, 0.15, 0.30, 0.50, 1.00)))
    for c4 in sorted({k[0] for k in worst if k[0] != "ap"}):
        out(f"    {c4:5.1f}   " + "".join(f"{worst[(c4, v)][0]:.4f}   " for v in (0.05, 0.15, 0.30, 0.50, 1.00)))
    out("  largest |AUC-PR difference| over the five populations")
    for c4 in sorted({k[0] for k in worst if k[0] != "ap"}):
        out(f"    {c4:5.1f}   " + "".join(f"{worst[('ap', c4, v)]:.4f}   " for v in (0.05, 0.15, 0.30, 0.50, 1.00)))


# ---------------------------------------------------------------- (B)
def ap_auroc(y, s):
    """연속 점수(동점 없음)의 평균 정밀도와 AUROC."""
    order = np.argsort(-s, kind="stable")
    yy = y[order]
    n1 = int(yy.sum())
    n0 = yy.size - n1
    tp = np.cumsum(yy)
    ap = float(np.sum(tp[yy] / (np.flatnonzero(yy) + 1.0)) / n1)
    fp_before = np.flatnonzero(yy) + 1 - tp[yy]                 # 각 양성보다 점수가 큰 음성의 수
    return ap, float(1.0 - fp_before.sum() / (n1 * n0))


def one_block(args):
    atype, mag, v, seed, reps = args
    rng = np.random.default_rng(seed)
    res = np.empty((reps, 3))
    sd = np.sqrt(1.0 + v)
    for r in range(reps):
        add = np.zeros((NWIN, S, T))
        lab = np.zeros((NWIN, S, T), bool)
        for i in range(NWIN):
            if rng.random() >= P_EVENT:
                continue
            s = int(rng.integers(S))
            typ = atype if atype != "mix" else ("spike", "shift", "drift")[int(rng.integers(3))]
            if typ == "spike":
                ln = int(rng.integers(1, 3))
                t0 = int(rng.integers(0, T - ln + 1))
                a = np.zeros(T)
                a[t0:t0 + ln] = mag
            elif typ == "shift":
                a = np.full(T, mag)
            else:
                a = np.linspace(0.0, mag, T)
            add[i, s] = a
            lab[i, s] = a >= mag / 2
        y = lab.ravel()
        if not 0 < y.sum() < y.size:
            res[r] = np.nan
            continue
        sc = np.abs(add.ravel() + sd * rng.standard_normal(y.size))
        ap, au = ap_auroc(y, sc)
        res[r] = ap, au, y.mean()
    return atype, mag, v, res


def part_b(reps, workers):
    out()
    out(f"(B) finite-sample expectation under the population score model, one replicate = {NWIN} windows x {S * T} cells, "
        f"{reps} model replicates per entry")
    out("    (events drawn by the rule of Section 4.8; scores |N(shift, 1 + V)|; no reference is fitted, the registered generator is not called)")
    combos = [("mix", 2.0), ("mix", 1.0), ("mix", 3.0), ("spike", 2.0), ("shift", 2.0), ("drift", 2.0)]
    vs = (0.0, 0.1, 0.3, 0.5)
    nblock = max(1, workers)
    tasks = [(a, mg, v, 20261223 + 1000 * ci + 10 * vi + 100000 * b, reps // nblock)
             for ci, (a, mg) in enumerate(combos) for vi, v in enumerate(vs) for b in range(nblock)]
    acc = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a, mg, v, res in ex.map(one_block, tasks):
            acc.setdefault((a, mg, v), []).append(res)
    out("    type   size  V     AP0 (population)  E[AP] (model)   bias      SE       bias - bias(V=0)   AUROC population  E[AUROC]   diff      SE")
    for a, mg in combos:
        b0 = None
        for v in vs:
            R = np.concatenate(acc[(a, mg, v)])
            R = R[np.isfinite(R[:, 0])]
            au0, ap0 = curve(v, a, mg)
            m, se = R.mean(axis=0), R.std(axis=0, ddof=1) / np.sqrt(len(R))
            bias = m[0] - ap0
            b0 = bias if b0 is None else b0
            out(f"    {a:5s}  {mg:3.1f}   {v:3.1f}   {ap0:.4f}            {m[0]:.4f}          {bias:+.4f}   {se[0]:.4f}   {bias - b0:+.4f}             "
                f"{au0:.4f}            {m[1]:.4f}     {m[1] - au0:+.4f}   {se[1]:.4f}")
        sd_ap = np.concatenate(acc[(a, mg, 0.0)])
        sd_ap = sd_ap[np.isfinite(sd_ap[:, 0])]
        out(f"           replicate SD at V = 0: AUC-PR {sd_ap[:, 0].std(ddof=1):.4f}, AUROC {sd_ap[:, 1].std(ddof=1):.4f} "
            f"(standard error of a mean of 1000 replicates: {sd_ap[:, 0].std(ddof=1) / np.sqrt(1000):.4f}, {sd_ap[:, 1].std(ddof=1) / np.sqrt(1000):.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    out("Tolerance checks for the registered simulations R4-1 and R4-2 (formula and model samples only; before registration)")
    part_a()
    part_b(args.reps, args.workers)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
