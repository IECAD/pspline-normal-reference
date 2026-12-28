"""정리 1 의 상수 kappa 의 "잡음 팽창" 꼴 점검 (재투고본 1차 심사 심2-1, 심1-M4; 2026-12-23).

진술 (유도는 doc/정리1_유도.md 10절):
    kappa = d/dv Phi0(f * phi_v) |_{v = 0}
여기서 Phi0(g) 는 잡음 밀도가 g 이고 기준이 완벽할 때의 AUROC, f * phi_v 는 eps + sqrt(v) Z 의 밀도다.
가우스 잡음에서는 f * phi_v = N(0, sigma^2 + v) 이므로 kappa = dPhi0/dsigma^2 이다.
가우스가 아니면 "분산을 키운다"를 척도 변환으로 읽으면 안 되고 합성곱으로 읽어야 한다 (출력의 마지막 열).

계산 (시뮬레이션 없음, 실험 자료 없음):
    psi(a, b) = P(|eps - a| <= |eps' + Delta - b|) = int [F(|w| + a) - F(-|w| + a)] f(w - Delta + b) dw     (수치 적분)
    Phi0(f * phi_v) = E psi(A, B),  A, B iid N(0, v)                                                      (Gauss-Hermite)
    kappa = 2 int_0^Delta f'(s) f(Delta - s) ds                                                           (대칭 잡음; 유도 노트 9절의 한쪽 꼴)
출력: analysis/out/108_kappa_noise_inflation_check.txt
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out" / "108_kappa_noise_inflation_check.txt"
NGH = 12
GX, GW = np.polynomial.hermite_e.hermegauss(NGH)      # 무게 exp(-x^2/2)
GW = GW / GW.sum()
SQ2, SQ2PI = math.sqrt(2.0), math.sqrt(2.0 * math.pi)


def npdf(x, m=0.0, sd=1.0):
    z = (x - m) / sd
    return math.exp(-0.5 * z * z) / (sd * SQ2PI)


def ncdf(x, m=0.0, sd=1.0):
    return 0.5 * (1.0 + math.erf((x - m) / (sd * SQ2)))


def gauss(sd=1.0):
    return dict(name=f"Gaussian (SD {sd:g})", f=lambda s: npdf(s, 0.0, sd), F=lambda s: ncdf(s, 0.0, sd),
                df=lambda s: -s / sd**2 * npdf(s, 0.0, sd), var=sd**2)


def t3():
    c = 2.0 / (math.pi * math.sqrt(3.0))

    def f(s):
        return c / (1.0 + s * s / 3.0) ** 2

    def F(s):
        u = s / math.sqrt(3.0)
        return 0.5 + (u / (1.0 + u * u) + math.atan(u)) / math.pi

    return dict(name="t3 (variance 3)", f=f, F=F, df=lambda s: -4.0 * s / (3.0 + s * s) * f(s), var=3.0)


def laplace():
    b = 1.0 / math.sqrt(2.0)

    def f(s):
        return math.exp(-abs(s) / b) / (2.0 * b)

    def F(s):
        return 0.5 * math.exp(s / b) if s < 0 else 1.0 - 0.5 * math.exp(-s / b)

    return dict(name="Laplace (variance 1)", f=f, F=F, df=lambda s: -math.copysign(1.0, s) * f(s) / b, var=1.0)


def logistic():
    c = math.sqrt(3.0) / math.pi

    def f(s):
        return 0.25 / (c * math.cosh(s / (2.0 * c)) ** 2) if abs(s) < 600.0 * c else 0.0

    def F(s):
        return 0.5 * (1.0 + math.tanh(s / (2.0 * c)))

    return dict(name="logistic (variance 1)", f=f, F=F, df=lambda s: -math.tanh(s / (2.0 * c)) / c * f(s), var=1.0)


def mixture(parts, name):
    """parts = [(weight, mean, sd), ...] 의 정규 혼합."""
    def f(s):
        return sum(w * npdf(s, m, sd) for w, m, sd in parts)

    def F(s):
        return sum(w * ncdf(s, m, sd) for w, m, sd in parts)

    def df(s):
        return sum(w * (-(s - m) / sd**2) * npdf(s, m, sd) for w, m, sd in parts)

    var = sum(w * (sd**2 + m**2) for w, m, sd in parts) - sum(w * m for w, m, sd in parts) ** 2
    return dict(name=name, f=f, F=F, df=df, var=var)


def psi(D, delta, a=0.0, b=0.0):
    """P(|eps - a| <= |eps' + delta - b|)."""
    f, F = D["f"], D["F"]
    c = delta - b                                         # W = eps' + c 의 중심

    def g(w):
        return (F(abs(w) + a) - F(-abs(w) + a)) * f(w - c)

    pts = sorted({0.0, c, c - 4.0, c + 4.0, -4.0, 4.0, c - 12.0, c + 12.0})
    edges = [-np.inf] + pts + [np.inf]
    val = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        val += integrate.quad(g, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return val


def phi_conv(D, delta, v):
    """E psi(A, B), A, B iid N(0, v): 잡음이 f * phi_v 일 때의 AUROC."""
    s = math.sqrt(v)
    tot = 0.0
    for xa, wa in zip(GX, GW):
        for xb, wb in zip(GX, GW):
            tot += wa * wb * psi(D, delta, s * xa, s * xb)
    return tot


def kappa_one_sided(D, delta):
    return 2.0 * integrate.quad(lambda s: D["df"](s) * D["f"](delta - s), 0.0, delta, epsabs=1e-14, epsrel=1e-13, limit=200)[0]


def kappa_scale(D, delta, h=1e-3):
    """척도 변환으로 분산을 v 만큼 키울 때의 미분: Phi0(Delta / c), c = sqrt(1 + v / var)."""
    dpsi = (psi(D, delta + h) - psi(D, delta - h)) / (2 * h)
    return -dpsi * delta / (2.0 * D["var"])


def main():
    L = []

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    out("Noise-inflation form of the constant in Theorem 1 (no simulation, no experiment data)")
    out("  claim: kappa = d/dv Phi0(f * phi_v) at v = 0, with Phi0(g) the AUROC under a perfect reference and noise density g")
    out(f"  Phi0(f * phi_v) = E psi(A, B), A, B iid N(0, v), by {NGH}-point Gauss-Hermite in each variable; D(v) = [Phi0(f * phi_v) - Phi0(f)] / v")
    out("  kappa: one-sided closed form 2 int_0^Delta f'(s) f(Delta - s) ds (symmetric densities; derivation note, section 9)")
    out("  'scaling' = derivative when the variance is raised by rescaling the noise instead of convolving (equal to kappa only for Gaussian noise)")
    out()
    dists = [gauss(1.0), gauss(0.7), t3(), laplace(), logistic(),
             mixture([(0.9, 0.0, 1.0), (0.1, 0.0, 3.0)], "contaminated normal 0.9 N(0,1) + 0.1 N(0,9)"),
             mixture([(0.5, 2.0, 1.0), (0.5, -2.0, 1.0)], "bimodal 0.5 N(2,1) + 0.5 N(-2,1)")]
    out(f"  {'noise':44s} {'Delta':>5s}  {'Phi0':>8s}  {'kappa':>10s}  {'D(0.02)':>10s}  {'D(0.01)':>10s}  {'Richardson':>10s}  {'R - kappa':>10s}  {'scaling':>10s}")
    worst = 0.0
    worst_smooth = 0.0
    for D in dists:
        deltas = (1.0, 2.0, 3.0) if "bimodal" not in D["name"] else (1.0, 2.65, 4.0)
        for delta in deltas:
            p0 = psi(D, delta)
            k = kappa_one_sided(D, delta)
            d2 = (phi_conv(D, delta, 0.02) - p0) / 0.02
            d1 = (phi_conv(D, delta, 0.01) - p0) / 0.01
            r = 2.0 * d1 - d2
            ks = kappa_scale(D, delta)
            worst = max(worst, abs(r - k))
            if "Laplace" not in D["name"]:
                worst_smooth = max(worst_smooth, abs(r - k))
            out(f"  {D['name']:44s} {delta:5.2f}  {p0:8.5f}  {k:+10.6f}  {d2:+10.6f}  {d1:+10.6f}  {r:+10.6f}  {r - k:+10.2e}  {ks:+10.6f}")
    out()
    out(f"  largest |Richardson - kappa| = {worst:.2e} (all rows), {worst_smooth:.2e} (rows other than Laplace, whose density has a kink at 0)")
    out()
    out("Gaussian noise: closed forms")
    out("  Phi0 = 1/2 + 1/2 erf(Delta / (2 sigma))^2,  dPhi0/dsigma^2 = -Delta / (2 sqrt(pi) sigma^3) * exp(-Delta^2 / (4 sigma^2)) * erf(Delta / (2 sigma))")
    wg = 0.0
    for sd in (0.7, 1.0, 1.5):
        D = gauss(sd)
        for delta in (0.5, 1.0, 2.0, 3.0):
            x = delta / (2 * sd)
            p_closed = 0.5 + 0.5 * math.erf(x) ** 2
            dk = -delta / (2 * math.sqrt(math.pi) * sd**3) * math.exp(-x * x) * math.erf(x)
            k = kappa_one_sided(D, delta)
            p0 = psi(D, delta)
            wg = max(wg, abs(dk - k), abs(p_closed - p0))
            out(f"  sigma {sd:3.1f}  Delta {delta:3.1f}   Phi0 {p0:.6f} (closed {p_closed:.6f})   kappa {k:+.6f}   dPhi0/dsigma^2 {dk:+.6f}")
    out(f"  largest difference between the closed forms and the integrals = {wg:.1e}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
