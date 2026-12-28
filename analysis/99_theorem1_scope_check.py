"""정리 1 의 κ(세 잡음)와 적용 범위(다른 지표, 다른 점수, 행을 합친 지표)를 수치 적분으로 확인
(2026-12-23, 재투고본 1차 심사 — 심3-3, 심2-1, 심1-M4; 새 계산 E5 와 범위 점검).

기호는 원고 3.6절과 같다. 점수 S_t = |ε_t + Δ_t − d_t|, Σ_t d_t = 0, V_e = T⁻¹ Σ_t d_t².
  G_0(s; d) = P(|ε − d| ≤ s),  G_1(s; d) = P(|Δ + ε − d| ≤ s),  F_k = T⁻¹ Σ_t G_k(·; d_t).
확인하는 것
  (1) 세 잡음(가우스, t₃, 오염 정규; 4.8절 시뮬레이션과 같은 척도)에서 κ 의 값과 부호. κ = κ_0 + κ_1 로 나눠 적는다
      (κ_0: 정상 칸 쪽, κ_1: 이상 칸 쪽). 원고의 식과 쌍 표현의 2차 미분 ½(ψ_aa + ψ_bb) 이 같은지도 본다.
  (2) 가우스의 닫힌 꼴 κ = −(Δ/√2σ³)·erf(Δ/2σ)·φ(Δ/√2σ) 와 식의 일치.
  (3) 다른 지표: 합친 분포의 AUROC, AUC-PR(양성률 π), 오경보율 α 에서의 탐지율. (지표(d) − 지표(0))/V_e 가
      오차의 모양(고르게 퍼짐 / 한 시점에 몰림)과 무관하게 같은 상수로 가는가.
  (4) 다른 점수: 부호 있는 잔차 점수(칸 단위), 행 최댓값·행 제곱합(행 단위).
  (5) 행마다 보정 척도 σ_R 이 다를 때 행을 합친 AUROC 가 같은 κ 와 평균 V_e 로 전개되는가.
시뮬레이션·실데이터를 읽지 않는다(수치 적분만). 등록 대상이 아니다.
사용법: python analysis/99_theorem1_scope_check.py
출력: analysis/out/99_theorem1_scope_check.txt
"""
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special
from scipy.stats import chi2, ncx2, norm
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out/99_theorem1_scope_check.txt"
LINES = []
SEG = (0.0, 2.0, 6.0, 20.0, 80.0, 400.0, np.inf)


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def integ(fun, segs=SEG):
    tot = 0.0
    for a, b in zip(segs[:-1], segs[1:]):
        v, _ = integrate.quad(fun, a, b, epsabs=1e-13, epsrel=1e-12, limit=400)
        tot += v
    return tot


# ---------------------------------------------------------------- 잡음 (4.8절 시뮬레이션과 같은 척도)
class Noise:
    def __init__(self, name, cdf, sf, pdf, dpdf, var):
        self.name, self.cdf, self.sf, self.pdf, self.dpdf, self.var = name, cdf, sf, pdf, dpdf, var


C3 = 0.6745 / 0.7649                                           # expR1_5_sim.noise: t₃ 의 MAD 를 가우스에 맞춤


def _t3_pdf(x):
    return student_t.pdf(x / C3, 3) / C3


GAUSS = Noise("G", norm.cdf, norm.sf, norm.pdf, lambda x: -x * norm.pdf(x), 1.0)
T3 = Noise("T3", lambda x: student_t.cdf(x / C3, 3), lambda x: student_t.sf(x / C3, 3), _t3_pdf,
           lambda x: _t3_pdf(x) * (-4.0 * (x / C3) / (3.0 + (x / C3) ** 2)) / C3, 3.0 * C3**2)
CN = Noise("CN", lambda x: 0.95 * norm.cdf(x) + 0.05 * norm.cdf(x / 10.0),
           lambda x: 0.95 * norm.sf(x) + 0.05 * norm.sf(x / 10.0),
           lambda x: 0.95 * norm.pdf(x) + 0.005 * norm.pdf(x / 10.0),
           lambda x: -0.95 * x * norm.pdf(x) - 0.005 * (x / 100.0) * norm.pdf(x / 10.0), 0.95 + 0.05 * 100.0)
NOISES = (GAUSS, T3, CN)


# ---------------------------------------------------------------- 쌍 표현과 κ
def psi(nz, a, b, Da, Db):
    """P(|ε + Da − a| ≤ |ε′ + Db − b|). 원고의 경우는 Da = 0, Db = Δ."""
    G0 = lambda s: nz.cdf(s - Da + a) - nz.cdf(-s - Da + a)          # noqa: E731
    g1 = lambda s: nz.pdf(s - Db + b) + nz.pdf(-s - Db + b)          # noqa: E731
    return integ(lambda s: G0(s) * g1(s))


def kappa_parts(nz, Db, Da=0.0):
    """원고 식을 두 항으로: κ_0 = ½∫∂_d²G_0 dF_1⁽⁰⁾ (정상 쪽), κ_1 = ½∫F_0⁽⁰⁾ d∂_d²G_1 = −½∫∂_d²G_1 dF_0⁽⁰⁾ (이상 쪽)."""
    d2G0 = lambda s: nz.dpdf(s - Da) - nz.dpdf(-s - Da)              # noqa: E731
    d2G1 = lambda s: nz.dpdf(s - Db) - nz.dpdf(-s - Db)              # noqa: E731
    g0 = lambda s: nz.pdf(s - Da) + nz.pdf(-s - Da)                  # noqa: E731
    g1 = lambda s: nz.pdf(s - Db) + nz.pdf(-s - Db)                  # noqa: E731
    k0 = 0.5 * integ(lambda s: d2G0(s) * g1(s))
    k1 = -0.5 * integ(lambda s: d2G1(s) * g0(s))
    return k0, k1


def kappa_fd(nz, Db, Da=0.0, h=0.02):
    """쌍 표현의 2차 미분 ½(ψ_aa + ψ_bb)(0,0) 을 중심 차분으로."""
    p0 = psi(nz, 0.0, 0.0, Da, Db)
    paa = (psi(nz, h, 0.0, Da, Db) - 2 * p0 + psi(nz, -h, 0.0, Da, Db)) / h**2
    pbb = (psi(nz, 0.0, h, Da, Db) - 2 * p0 + psi(nz, 0.0, -h, Da, Db)) / h**2
    return 0.5 * paa, 0.5 * pbb


def first_order_b(nz, Db, h=0.02):
    """∂ψ/∂b(0,0): 한쪽 부호 이상에서 중심화가 없을 때 남는 1차 계수(Remark 5(b))."""
    return (psi(nz, 0.0, h, 0.0, Db) - psi(nz, 0.0, -h, 0.0, Db)) / (2 * h)


def kappa_gauss_closed(Delta, sig=1.0):
    z = Delta / (np.sqrt(2.0) * sig)
    return -(Delta / (np.sqrt(2.0) * sig**3)) * special.erf(Delta / (2.0 * sig)) * norm.pdf(z)


# ---------------------------------------------------------------- 합친 분포의 지표 (칸 단위)
class Pooled:
    """한 행의 T 시점을 합친 정상·이상 점수 분포. d 는 중심화한 기준 오차."""

    def __init__(self, nz, d, Delta):
        self.nz, self.d, self.Delta = nz, np.asarray(d, float), Delta

    def S0(self, s):                                            # 1 − F_0
        return float(np.mean(self.nz.sf(s + self.d) + self.nz.cdf(-s + self.d)))

    def S1(self, s):                                            # 1 − F_1
        return float(np.mean(self.nz.sf(s - self.Delta + self.d) + self.nz.cdf(-s - self.Delta + self.d)))

    def F0(self, s):
        return float(np.mean(self.nz.cdf(s + self.d) - self.nz.cdf(-s + self.d)))

    def f1(self, s):
        return float(np.mean(self.nz.pdf(s - self.Delta + self.d) + self.nz.pdf(-s - self.Delta + self.d)))

    def auroc(self):
        return integ(lambda s: self.F0(s) * self.f1(s))

    def aucpr(self, pi):
        def integrand(s):
            a, b = pi * self.S1(s), (1.0 - pi) * self.S0(s)
            return (a / (a + b) if a + b > 0 else 1.0) * self.f1(s)
        segs = (0.0, 2.0, 6.0, 20.0, 35.0) if self.nz.name == "G" else SEG
        return integ(integrand, segs)

    def tpr_at_fpr(self, alpha):
        tau = optimize.brentq(lambda s: self.S0(s) - alpha, 0.0, 2000.0, xtol=1e-14, rtol=1e-14)
        return self.S1(tau)


def auroc_signed(nz, d, Delta):
    """부호 있는 잔차 점수 ε + Δ − d (양의 이상을 찾는 한쪽 점수). 합친 AUROC = ∫F_0 dF_1 (실수 전체)."""
    d = np.asarray(d, float)
    F0 = lambda s: float(np.mean(nz.cdf(s + d)))                 # noqa: E731
    f1 = lambda s: float(np.mean(nz.pdf(s - Delta + d)))         # noqa: E731
    segs = (-np.inf, -400.0, -80.0, -20.0, -6.0, -2.0, 0.0, 2.0, 6.0, 20.0, 80.0, 400.0, np.inf)
    return integ(lambda s: F0(s) * f1(s), segs)


# ---------------------------------------------------------------- 행 단위 점수 (가우스, 행 안 독립)
def auroc_rowmax(d, Delta):
    """행 최댓값 점수. 정상 행: max_t|ε_t − d_t|. 이상 행: 균일하게 고른 한 시점 u 에 +Δ."""
    d = np.asarray(d, float)
    T = len(d)
    idx = np.arange(T)

    def integrand(s):
        G0 = norm.cdf(s + d) - norm.cdf(-s + d)
        g0 = norm.pdf(s + d) + norm.pdf(-s + d)
        G1 = norm.cdf(s - Delta + d) - norm.cdf(-s - Delta + d)
        g1 = norm.pdf(s - Delta + d) + norm.pdf(-s - Delta + d)
        F0row = float(np.prod(G0))
        f1row = 0.0
        for u in range(T):
            rest = idx != u
            f1row += g1[u] * np.prod(G0[rest])
            for v in idx[rest]:
                f1row += G1[u] * g0[v] * np.prod(G0[rest & (idx != v)])
        return F0row * f1row / T

    return integ(integrand, (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0))


def auroc_rowss(d, Delta):
    """행 제곱합 점수 Σ_t(ε_t − d_t)². 가우스면 비중심 카이제곱: 정상 λ_0 = Σd², 이상(시점 u) λ_u = Σd² + Δ² − 2Δd_u."""
    d = np.asarray(d, float)
    T = len(d)
    lam0 = float(np.sum(d**2))
    cdf0 = (lambda x: chi2.cdf(x, T)) if lam0 == 0 else (lambda x: ncx2.cdf(x, T, lam0))
    tot = 0.0
    for u in range(T):
        lam = lam0 + Delta**2 - 2 * Delta * d[u]
        tot += integ(lambda x: cdf0(x) * ncx2.pdf(x, T, lam), (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 200.0))
    return tot / T


# ---------------------------------------------------------------- 행을 합친 AUROC (행마다 다른 σ_R)
def auroc_pooled_rows(ds, Delta):
    """행 r 의 점수는 |ε + Δ_t − d_t^(r)|/σ_R^(r), σ_R^(r)² = 1 + V_e^(r) (가우스 σ = 1). 모든 행의 칸을 합쳐 AUROC."""
    sig = [np.sqrt(1.0 + np.mean(np.asarray(d) ** 2)) for d in ds]
    tot = 0.0
    for d0, s0 in zip(ds, sig):
        for d1, s1 in zip(ds, sig):
            d0a, d1a = np.asarray(d0, float), np.asarray(d1, float)
            c = s0 / s1                                         # |ε − a|/s0 ≤ |ε′ + Δ − b|/s1  ⇔  |ε − a| ≤ c·|ε′ + Δ − b|
            F0 = lambda s: float(np.mean(norm.cdf(c * s + d0a) - norm.cdf(-c * s + d0a)))       # noqa: E731
            f1 = lambda s: float(np.mean(norm.pdf(s - Delta + d1a) + norm.pdf(-s - Delta + d1a)))  # noqa: E731
            tot += integ(lambda s: F0(s) * f1(s), (0.0, 2.0, 6.0, 20.0, 40.0))
    return tot / len(ds) ** 2


# ---------------------------------------------------------------- 실행
def patterns(T=12, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=T)
    base -= base.mean()
    base /= np.sqrt(np.mean(base**2))
    conc = np.zeros(T)
    conc[3] = 1.0
    conc -= conc.mean()
    conc /= np.sqrt(np.mean(conc**2))
    return (("spread", base), ("1-step", conc))


def main():
    out("Theorem 1: kappa for three noise laws and the scope of the expansion (numerical integration only)")
    out("noise scales as in the Section 4.8 simulation: G = N(0,1); T3 = t3 * 0.6745/0.7649; CN = 0.95 N(0,1) + 0.05 N(0,10^2)")
    out(f"noise variances: G {GAUSS.var:.3f}, T3 {T3.var:.3f}, CN {CN.var:.3f}")
    out()
    out("(1) kappa by noise law and anomaly size Delta (same units as the noise; V_e in the same units squared)")
    out("    kappa = kappa_0 (normal cells) + kappa_1 (anomalous cells); 'fd' = second derivatives of the pairwise form")
    out("noise Delta   Phi(0)     kappa_0    kappa_1    kappa      fd:half psi_aa  half psi_bb  sum       dpsi/db(0,0)")
    for nz in NOISES:
        for Delta in (0.5, 1.0, 2.0, 3.0, 4.0):
            k0, k1 = kappa_parts(nz, Delta)
            faa, fbb = kappa_fd(nz, Delta)
            out(f"{nz.name:4s}  {Delta:4.1f}  {psi(nz, 0, 0, 0, Delta):.6f}  {k0:+.6f}  {k1:+.6f}  {k0 + k1:+.6f}  "
                f"{faa:+.6f}        {fbb:+.6f}    {faa + fbb:+.6f}  {first_order_b(nz, Delta):+.6f}")
    out()
    out("(2) Gaussian closed form: kappa = -(Delta/(sqrt2 sigma^3)) erf(Delta/(2 sigma)) phi(Delta/(sqrt2 sigma)), sigma = 1")
    out("Delta  formula     closed form  difference")
    grid = np.concatenate([np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0])])
    worst = 0.0
    for Delta in grid:
        k0, k1 = kappa_parts(GAUSS, Delta)
        kc = kappa_gauss_closed(Delta)
        worst = max(worst, abs(k0 + k1 - kc))
        out(f"{Delta:5.2f}  {k0 + k1:+.7f}  {kc:+.7f}   {k0 + k1 - kc:+.1e}")
    fine = np.linspace(0.01, 8.0, 800)
    kc = kappa_gauss_closed(fine)
    out(f"max |formula - closed form| on the grid above: {worst:.1e}")
    out(f"closed form on Delta in (0, 8]: max = {kc.max():+.2e} (negative everywhere: {bool((kc < 0).all())}); "
        f"most negative {kc.min():+.4f} at Delta = {fine[kc.argmin()]:.2f}")

    pats = patterns()
    scales = (0.4, 0.2, 0.1, 0.05)
    Delta, pi, alpha = 2.0, 0.07, 0.025
    out()
    out(f"(3) other metrics on the pooled cell-level distributions (Delta = {Delta}, T = 12, pi = {pi}, alpha = {alpha})")
    out("    entries are (metric(d) - metric(0)) / V_e; the two error shapes must approach the same constant")
    out("noise metric      pattern   V_e=0.16    0.04        0.01        0.0025     | metric(0)")
    for nz in NOISES:
        base = Pooled(nz, np.zeros(12), Delta)
        m0 = dict(AUROC=base.auroc(), AUCPR=base.aucpr(pi), TPR=base.tpr_at_fpr(alpha))
        for name in ("AUROC", "AUCPR", "TPR"):
            for pname, pat in pats:
                vals = []
                for sc in scales:
                    P = Pooled(nz, sc * pat, Delta)
                    v = dict(AUROC=P.auroc, AUCPR=lambda: P.aucpr(pi), TPR=lambda: P.tpr_at_fpr(alpha))[name]()
                    vals.append((v - m0[name]) / np.mean((sc * pat) ** 2))
                out(f"{nz.name:4s}  {name:6s}     {pname:7s}  " + "  ".join(f"{v:+.6f}" for v in vals) + f"  | {m0[name]:.6f}")
        k0, k1 = kappa_parts(nz, Delta)
        out(f"{nz.name:4s}  kappa (AUROC, formula) = {k0 + k1:+.6f}")

    out()
    out(f"(4) other scores (Delta = {Delta}, T = 12): (AUROC(d) - AUROC(0)) / V_e")
    out("score                 noise pattern   V_e=0.16    0.04        0.01        0.0025     | AUROC(0)")
    for nz in NOISES:
        a0 = auroc_signed(nz, np.zeros(12), Delta)
        for pname, pat in pats:
            vals = [(auroc_signed(nz, sc * pat, Delta) - a0) / np.mean((sc * pat) ** 2) for sc in scales]
            out(f"signed residual (cell)  {nz.name:4s}  {pname:7s}  " + "  ".join(f"{v:+.6f}" for v in vals) + f"  | {a0:.6f}")
    out(f"   Gaussian check: kappa_signed = K''(Delta) = {-(Delta / 2.0) * norm.pdf(Delta / np.sqrt(2.0)) / np.sqrt(2.0):+.6f}"
        " (K = cdf of eps - eps')")
    for label, fun in (("row maximum (row)     ", auroc_rowmax), ("row sum of squares (row)", auroc_rowss)):
        a0 = fun(np.zeros(12), Delta)
        for pname, pat in pats:
            vals = [(fun(sc * pat, Delta) - a0) / np.mean((sc * pat) ** 2) for sc in scales]
            out(f"{label}  G     {pname:7s}  " + "  ".join(f"{v:+.6f}" for v in vals) + f"  | {a0:.6f}")

    out()
    out("(5) AUROC pooled over rows with different calibrated scales (Gaussian, Delta = 2, 4 rows x T = 12)")
    out("    row r has error sc_r * shape_r, score divided by sigma_R = sqrt(1 + V_e^(r)); compare with kappa * mean V_e")
    rng = np.random.default_rng(1)
    shapes = []
    for _ in range(4):
        b = rng.normal(size=12)
        b -= b.mean()
        b /= np.sqrt(np.mean(b**2))
        shapes.append(b)
    k0, k1 = kappa_parts(GAUSS, 2.0)
    kap = k0 + k1
    phi0 = psi(GAUSS, 0, 0, 0, 2.0)
    out("row scales (x base)        base   mean V_e   Phi-Phi0      kappa*mean V_e  remainder    rem/mean V_e")
    for mult in ((1.0, 1.0, 1.0, 1.0), (0.5, 1.0, 1.5, 2.0), (0.0, 0.0, 0.0, 2.0)):
        for basesc in (0.4, 0.2, 0.1, 0.05):
            ds = [basesc * mlt * sh for mlt, sh in zip(mult, shapes)]
            Vbar = float(np.mean([np.mean(d**2) for d in ds]))
            diff = auroc_pooled_rows(ds, 2.0) - phi0
            out(f"{str(mult):26s} {basesc:5.2f}  {Vbar:.6f}  {diff:+.4e}  {kap * Vbar:+.4e}     {diff - kap * Vbar:+.3e}  "
                f"{(diff - kap * Vbar) / Vbar:+.5f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
