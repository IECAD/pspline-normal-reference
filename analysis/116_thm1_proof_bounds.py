"""정리 1 의 증명 (iv) 에 쓴 한계와 pairwise representation 의 수치 점검 (재투고본 1차 심사 심1-M2, 심3-3 ①; 2026-12-25).

원고 draft_v12 의 3.6절: Theorem 1 의 Proof (iv) 와 그 뒤의 "Pairwise representation" 문단.
그 문단이 가리키는 보충 자료 표(원고에는 아직 "Table Sxx")에 실을 값이다. 시뮬레이션 출력과 실험 자료를 쓰지 않는다.

점검하는 것 (기호는 원고와 같다: h_k = F_k - F_k^(0), d_t = e_t - ebar, V_e = T^-1 sum d_t^2):
  (B1) sup_s |h_0(s)|            <= sup|f'| V_e
  (B2) int_0^inf |h_1'(s)| ds    <= (1/2) ||f''||_1 V_e
  (B3) |int h_0 dh_1|            <= (1/2) sup|f'| ||f''||_1 V_e^2
  (R)  |Phi(e) - Phi(0) - kappa V_e|
           <= (2/3) sup|f''| T^-1 sum|d_t|^3 + (1/2) sup|f'| ||f''||_1 V_e^2      (원고 display 의 첫 줄)
           <= (2/3) sup|f''| max|d_t| V_e   + (1/2) sup|f'| ||f''||_1 V_e^2      (원고 display 의 둘째 줄)
  (K)  kappa = (1/2)(psi_aa + psi_bb)(0, 0),  psi(a, b) = int G_0(s; a) dG_1(s; b)
       -- Theorem 1 의 식으로 계산한 kappa 와, psi 를 직접 적분해 얻은 2차 차분(Richardson)을 견준다.

잡음 법칙은 4.8절 simulation 의 셋이다 (experiments/expR1_5_sim.py 의 noise() 와 같은 정의):
  Gaussian N(0, 1);  t_3 x (0.6745 / 0.7649);  contaminated normal 0.95 N(0, 1) + 0.05 N(0, 10^2).
anomaly 크기 Delta 는 1, 2, 3 (noise SD 단위), T = 12.
reference error 의 패턴 d 는 셋이다: 행 전체에 퍼진 것(사인 한 주기), 한 step 에 몰린 것, 무작위.
크기는 V_e = a^2, a = 0.05, 0.1, 0.2, 0.4, 1.
적분은 s 가 0 부터 5e4 까지의 사다리꼴이다 (0-30 은 간격 1e-4, 그 뒤는 등비 격자).

사용법: python analysis/116_thm1_proof_bounds.py
출력: analysis/out/116_thm1_proof_bounds.txt          (기록)
      analysis/out/116_thm1_proof_bounds.csv          (법칙, Delta, 패턴별)
      analysis/out/116_thm1_proof_bounds_summary.csv  (법칙, Delta 별; 보충 자료 표의 바탕)
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "analysis" / "out"
OUT_TXT = OUT_DIR / "116_thm1_proof_bounds.txt"
OUT_CSV = OUT_DIR / "116_thm1_proof_bounds.csv"
OUT_SUM = OUT_DIR / "116_thm1_proof_bounds_summary.csv"
T = 12
DELTAS = (1.0, 2.0, 3.0)
SCALES = (0.05, 0.1, 0.2, 0.4, 1.0)
H_PSI = 0.2                                   # psi 의 2차 차분 폭 (h 와 h/2 로 Richardson)

LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


class Gauss:
    key = "G"
    name = "Gaussian N(0,1)"

    def F(self, x): return stats.norm.cdf(x)
    def f(self, x): return stats.norm.pdf(x)
    def f1(self, x): return -x * stats.norm.pdf(x)
    def f2(self, x): return (x * x - 1.0) * stats.norm.pdf(x)


class T3:
    """t_3 에 a = 0.6745 / 0.7649 를 곱한 것 (simulation 의 척도)."""
    key = "T3"
    name = "t3 x (0.6745/0.7649)"
    a = 0.6745 / 0.7649
    C = 2.0 / (np.pi * np.sqrt(3.0))

    def F(self, x): return stats.t.cdf(x / self.a, 3)

    def f(self, x):
        u = x / self.a
        return self.C * (1 + u * u / 3) ** -2 / self.a

    def f1(self, x):
        u = x / self.a
        return -(4 * self.C * u / 3) * (1 + u * u / 3) ** -3 / self.a ** 2

    def f2(self, x):
        u = x / self.a
        return (-(4 * self.C / 3) * (1 + u * u / 3) ** -3 + (8 * self.C * u * u / 3) * (1 + u * u / 3) ** -4) / self.a ** 3


class CN:
    """0.95 N(0, 1) + 0.05 N(0, 10^2)."""
    key = "CN"
    name = "contaminated normal 0.95 N(0,1) + 0.05 N(0,100)"

    def F(self, x): return 0.95 * stats.norm.cdf(x) + 0.05 * stats.norm.cdf(x / 10)
    def f(self, x): return 0.95 * stats.norm.pdf(x) + 0.05 * stats.norm.pdf(x / 10) / 10
    def f1(self, x): return 0.95 * (-x) * stats.norm.pdf(x) + 0.05 * (-(x / 10)) * stats.norm.pdf(x / 10) / 100
    def f2(self, x): return 0.95 * (x * x - 1) * stats.norm.pdf(x) + 0.05 * ((x / 10) ** 2 - 1) * stats.norm.pdf(x / 10) / 1000


def grid(smax):
    a = np.linspace(0.0, 30.0, 300001)
    b = np.geomspace(30.0, smax, 200001)[1:]
    return np.concatenate([a, b])


def trap(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


def patterns():
    """(이름, 척도 a, d) 의 목록. 모두 sum d = 0, V_e = a^2."""
    res = []
    rng = np.random.default_rng(1)
    for a in SCALES:
        spread = a * np.sqrt(2.0) * np.sin(2 * np.pi * np.arange(T) / T)
        one = np.zeros(T)
        one[3] = 1.0
        one = one - one.mean()
        one = one * a / np.sqrt(np.mean(one ** 2))
        rnd = rng.standard_normal(T)
        rnd = rnd - rnd.mean()
        rnd = rnd * a / np.sqrt(np.mean(rnd ** 2))
        res += [("spread", a, spread), ("one-step", a, one), ("random", a, rnd)]
    return res


def run(law, Delta, pats, rows, summ):
    s = grid(5.0e4)
    xs = np.linspace(-60, 60, 2400001)
    sup_f1 = float(np.max(np.abs(law.f1(xs))))
    sup_f2 = float(np.max(np.abs(law.f2(xs))))
    big = np.concatenate([-grid(5.0e4)[::-1], grid(5.0e4)[1:]])
    l1_f2 = trap(np.abs(law.f2(big)), big)
    xx = np.linspace(-5, 5, 2001)
    hs = 1e-5
    fd1 = float(np.max(np.abs((law.f(xx + hs) - law.f(xx - hs)) / (2 * hs) - law.f1(xx))))
    fd2 = float(np.max(np.abs((law.f1(xx + hs) - law.f1(xx - hs)) / (2 * hs) - law.f2(xx))))

    def G0(d): return law.F(s + d) - law.F(d - s)
    def G1(d): return law.F(s - Delta + d) - law.F(-s - Delta + d)
    def g1(d): return law.f(s - Delta + d) + law.f(-s - Delta + d)

    F00, g10 = G0(0.0), g1(0.0)
    d2G0 = law.f1(s) - law.f1(-s)
    dd2G1 = law.f2(s - Delta) + law.f2(-s - Delta)            # d/ds of the second d-derivative of G_1 at d = 0
    kappa = 0.5 * (trap(d2G0 * g10, s) + trap(F00 * dd2G1, s))
    phi0 = trap(F00 * g10, s)

    def psi(a, b): return trap(G0(a) * g1(b), s)

    def second(h):
        return ((psi(h, 0.0) - 2 * phi0 + psi(-h, 0.0)) / h ** 2, (psi(0.0, h) - 2 * phi0 + psi(0.0, -h)) / h ** 2)

    aa1, bb1 = second(H_PSI)
    aa2, bb2 = second(H_PSI / 2)
    psi_aa, psi_bb = (4 * aa2 - aa1) / 3, (4 * bb2 - bb1) / 3
    kappa_psi = 0.5 * (psi_aa + psi_bb)

    out()
    out(f"=== {law.name}, Delta = {Delta:g}")
    out(f"    sup|f'| = {sup_f1:.6f}   sup|f''| = {sup_f2:.6f}   ||f''||_1 = {l1_f2:.6f}"
        f"   (finite-difference check of f', f'': {fd1:.1e}, {fd2:.1e})")
    out(f"    Phi(0) = {phi0:.6f}   kappa (Theorem 1) = {kappa:+.6f}   (1/2)(psi_aa + psi_bb)(0,0) = {kappa_psi:+.6f}"
        f"   difference = {kappa_psi - kappa:+.1e}   [psi_aa = {psi_aa:+.6f}, psi_bb = {psi_bb:+.6f}]")
    out("    pattern    V_e      max|d|   mean|d|^3   B1 ratio  B2 ratio  B3 ratio   remainder     bound (R1)   rem/R1    bound (R2)   rem/R2")
    worst = dict(b1=0.0, b2=0.0, b3=0.0, r1=0.0, r2=0.0)
    ok = True
    for pname, a, d in pats:
        d = d - d.mean()
        ve = float(np.mean(d ** 2))
        md = float(np.max(np.abs(d)))
        m3 = float(np.mean(np.abs(d) ** 3))
        F0 = np.mean([G0(x) for x in d], axis=0)
        f1d = np.mean([g1(x) for x in d], axis=0)
        h0 = F0 - F00
        h1p = f1d - g10
        b1 = sup_f1 * ve
        b2 = 0.5 * l1_f2 * ve
        b3 = 0.5 * sup_f1 * l1_f2 * ve ** 2
        r_b1 = float(np.max(np.abs(h0))) / b1
        r_b2 = trap(np.abs(h1p), s) / b2
        cross = trap(h0 * h1p, s)
        r_b3 = abs(cross) / b3
        phi = trap(F0 * f1d, s)
        rem = phi - phi0 - kappa * ve
        bound1 = (2.0 / 3.0) * sup_f2 * m3 + b3
        bound2 = (2.0 / 3.0) * sup_f2 * md * ve + b3
        r_r1, r_r2 = abs(rem) / bound1, abs(rem) / bound2
        ok = ok and r_b1 <= 1 and r_b2 <= 1 and r_b3 <= 1 and r_r1 <= 1 and r_r2 <= 1
        for k, v in (("b1", r_b1), ("b2", r_b2), ("b3", r_b3), ("r1", r_r1), ("r2", r_r2)):
            worst[k] = max(worst[k], v)
        out(f"    {pname:9s} {ve:.6f} {md:.4f}   {m3:.3e}   {r_b1:.4f}    {r_b2:.4f}    {r_b3:.4f}    {rem:+.3e}   {bound1:.3e}   {r_r1:.4f}    {bound2:.3e}   {r_r2:.4f}")
        rows.append(dict(law=law.key, Delta=Delta, pattern=pname, scale=a, V_e=ve, max_abs_d=md, mean_abs_d3=m3,
                         Phi0=phi0, Phi_e=phi, kappa=kappa, kappa_V_e=kappa * ve, remainder=rem,
                         sup_h0=float(np.max(np.abs(h0))), bound_B1=b1, tv_h1=trap(np.abs(h1p), s), bound_B2=b2,
                         cross=cross, bound_B3=b3, bound_R1=bound1, bound_R2=bound2,
                         ratio_B1=r_b1, ratio_B2=r_b2, ratio_B3=r_b3, ratio_R1=r_r1, ratio_R2=r_r2))
    summ.append(dict(law=law.key, law_name=law.name, Delta=Delta, Phi0=phi0, kappa=kappa, kappa_from_psi=kappa_psi,
                     psi_aa=psi_aa, psi_bb=psi_bb, sup_f1=sup_f1, sup_f2=sup_f2, l1_f2=l1_f2,
                     max_ratio_B1=worst["b1"], max_ratio_B2=worst["b2"], max_ratio_B3=worst["b3"],
                     max_ratio_R1=worst["r1"], max_ratio_R2=worst["r2"]))
    return ok, max(worst.values()), abs(kappa_psi - kappa)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    t0 = time.time()
    out("Theorem 1, Proof (iv): bounds against direct numerical integration (T = 12)")
    out("ratio = value / bound; a ratio at most 1 means that the bound holds")
    out("R1 = (2/3) sup|f''| mean|d|^3 + (1/2) sup|f'| ||f''||_1 V_e^2,  R2 = (2/3) sup|f''| max|d| V_e + (1/2) sup|f'| ||f''||_1 V_e^2")
    rows, summ = [], []
    all_ok, worst, worst_k = True, 0.0, 0.0
    pats = patterns()
    for law in (Gauss(), T3(), CN()):
        for Delta in DELTAS:
            ok, w, dk = run(law, Delta, pats, rows, summ)
            all_ok = all_ok and ok
            worst = max(worst, w)
            worst_k = max(worst_k, dk)
    out()
    out("Summary by noise law and Delta (largest ratio over the 15 patterns)")
    out("  law  Delta  Phi(0)    kappa      kappa(psi)  sup|f'|  sup|f''|  ||f''||_1   B1      B2      B3      R1      R2")
    for r in summ:
        out(f"  {r['law']:3s}  {r['Delta']:3.0f}   {r['Phi0']:.4f}   {r['kappa']:+.5f}   {r['kappa_from_psi']:+.5f}   {r['sup_f1']:.4f}   {r['sup_f2']:.4f}    {r['l1_f2']:.4f}    "
            f"{r['max_ratio_B1']:.3f}   {r['max_ratio_B2']:.3f}   {r['max_ratio_B3']:.3f}   {r['max_ratio_R1']:.3f}   {r['max_ratio_R2']:.3f}")
    out()
    out(f"ALL BOUNDS HOLD: {all_ok}   largest ratio (value / bound): {worst:.4f}")
    out(f"largest |kappa from psi - kappa of Theorem 1|: {worst_k:.1e}")
    out(f"cases: {len(summ)} (law x Delta) x {len(pats)} patterns = {len(rows)} rows;  time {time.time() - t0:.0f} s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_CSV, rows)
    write_csv(OUT_SUM, summ)
    with open(OUT_TXT, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
