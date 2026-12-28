"""정리 1 의 κ 의 부호 조건 (2026-12-23, 재투고본 1차 심사 — 심3-3 "κ 가 음수가 되는 조건").

대칭 잡음 밀도 f 에서 원고의 κ 는
    κ_0 = ∫ sgn(s) f′(s) f(Δ − s) ds,   κ_1 = 2 f(0) f(Δ) + κ_0,   κ = 2 f(0) f(Δ) + 2 ∫ sgn(s) f′(s) f(Δ − s) ds
로 줄어든다. f 가 대칭 단봉이면 sgn(s) f′(s) = −|f′(s)| 이므로 κ = 2[f(0) f(Δ) − ∫ |f′(s)| f(Δ − s) ds].
대칭 단봉 분포는 균등 분포 U[−w, w] 의 척도 혼합(Khinchin)이고, 혼합 성분 쌍 (w, w′) 의 기여는
    I(w, w′)/(4 w w′),  I = 1[Δ ≤ w′] − 1[Δ + w ≤ w′] − 1[|Δ − w| ≤ w′],
이며 J = I(w, w′) + I(w′, w) ≤ 0 이다. 따라서 대칭 단봉 잡음에서는 모든 Δ 에서 κ ≤ 0.
이 스크립트가 확인하는 것 (수치 적분만, 실데이터·시뮬레이션을 읽지 않음, 등록 대상 아님)
  (a) 줄인 식과 원고 식(analysis/99 의 kappa_parts)의 일치.
  (b) 여러 대칭 단봉 잡음에서 κ(Δ) 의 부호 — Δ 격자 전체의 최댓값이 0 이하인가.
  (c) 쌍봉 잡음에서 κ > 0 이 되는 예가 있는가 (조건이 필요한지 보려는 것. 있든 없든 그대로 적는다).
  (d) 핵 J(w, w′) ≤ 0 의 격자 확인.
  (e) 한쪽 꼴 κ = 2 ∫_0^Δ f′(s) f(Δ − s) ds (대칭 f 면 단봉이 아니어도 성립). 줄인 식에서
      ∫_Δ^∞ f′(s) f(s − Δ) ds + ∫_0^∞ f′(s) f(Δ + s) ds = [f(u) f(u + Δ)]_0^∞ = −f(0) f(Δ) 로 나온다.
      이 꼴에서는 f′ ≤ 0 (단봉) 이면 κ ≤ 0 이 바로 보이고, 크기는 |κ| ≤ 2 f(0) [f(0) − f(Δ)] 로 묶인다.
사용법: python analysis/100_kappa_sign_check.py
출력: analysis/out/100_kappa_sign_check.txt
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import logistic, norm
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out/100_kappa_sign_check.txt"
LINES = []

_spec = importlib.util.spec_from_file_location("scope99", ROOT / "analysis/99_theorem1_scope_check.py")
S99 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S99)


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def integ_line(fun, breaks):
    """실수 전체 적분. breaks 는 꺾이는 점(0, ±Δ 등)을 포함한 유한 구간 경계."""
    pts = sorted(set(breaks))
    tot = 0.0
    edges = [-np.inf] + pts + [np.inf]
    for a, b in zip(edges[:-1], edges[1:]):
        v, _ = integrate.quad(fun, a, b, epsabs=1e-13, epsrel=1e-12, limit=400)
        tot += v
    return tot


def kappa_reduced(pdf, dpdf, Delta, scale=1.0):
    """κ_0 = ∫ sgn(s) f′(s) f(Δ − s) ds, κ = 2 f(0) f(Δ) + 2 κ_0 (대칭 f)."""
    grid = [0.0, Delta]
    for m in (1.0, 3.0, 10.0, 40.0, 200.0):
        grid += [-m * scale, m * scale, Delta - m * scale, Delta + m * scale]
    k0 = integ_line(lambda s: np.sign(s) * dpdf(s) * pdf(Delta - s), grid)
    return k0, 2.0 * pdf(0.0) * pdf(Delta) + 2.0 * k0


def family(name):
    """(pdf, dpdf, 척도). 모두 0 에 대해 대칭."""
    if name == "Gaussian":
        return norm.pdf, (lambda x: -x * norm.pdf(x)), 1.0
    if name == "Laplace":
        return (lambda x: 0.5 * np.exp(-abs(x))), (lambda x: -np.sign(x) * 0.5 * np.exp(-abs(x))), 1.0
    if name == "logistic":
        return logistic.pdf, (lambda x: logistic.pdf(x) * (1.0 - 2.0 * logistic.cdf(x))), 1.0
    if name.startswith("t"):
        nu = float(name[1:])
        return (lambda x: student_t.pdf(x, nu)), (lambda x: -student_t.pdf(x, nu) * (nu + 1.0) * x / (nu + x * x)), 1.0
    if name.startswith("CN"):                                    # CN(eps, k): (1 − eps) N(0,1) + eps N(0,k²)
        eps, k = (float(v) for v in name[3:-1].split(","))
        return ((lambda x: (1 - eps) * norm.pdf(x) + eps * norm.pdf(x / k) / k),
                (lambda x: -(1 - eps) * x * norm.pdf(x) - eps * (x / k**2) * norm.pdf(x / k) / k), 1.0)
    if name.startswith("BM"):                                    # BM(m, s): ½N(m, s²) + ½N(−m, s²) — 쌍봉(m > s)
        m, s = (float(v) for v in name[3:-1].split(","))
        pdf = lambda x: 0.5 * (norm.pdf((x - m) / s) + norm.pdf((x + m) / s)) / s                       # noqa: E731
        dpdf = lambda x: -0.5 * ((x - m) * norm.pdf((x - m) / s) + (x + m) * norm.pdf((x + m) / s)) / s**3  # noqa: E731
        return pdf, dpdf, max(m, s)
    raise ValueError(name)


def main():
    out("Sign of kappa in Theorem 1 (numerical integration only)")
    out("reduced form for symmetric noise: kappa = 2 f(0) f(Delta) + 2 int sgn(s) f'(s) f(Delta - s) ds")
    out()
    out("(a) reduced form vs the manuscript formula (kappa_parts of analysis/99), three simulation noise laws")
    out("noise Delta  manuscript   reduced      difference")
    worst = 0.0
    for nz in S99.NOISES:
        for Delta in (0.5, 1.0, 2.0, 3.0, 4.0):
            k0, k1 = S99.kappa_parts(nz, Delta)
            _, kr = kappa_reduced(nz.pdf, nz.dpdf, Delta, scale=10.0 if nz.name == "CN" else 1.0)
            worst = max(worst, abs(k0 + k1 - kr))
            out(f"{nz.name:4s}  {Delta:4.1f}  {k0 + k1:+.8f}  {kr:+.8f}  {k0 + k1 - kr:+.1e}")
    out(f"max |difference| = {worst:.1e}")

    deltas = np.concatenate([np.linspace(0.05, 1.0, 20), np.linspace(1.1, 6.0, 50), np.linspace(6.5, 30.0, 48)])
    out()
    out("(b) symmetric unimodal noise laws: kappa(Delta) on a grid of 118 values in [0.05, 30]")
    out("noise            max kappa      at Delta   min kappa     at Delta   all <= 0")
    uni = ["Gaussian", "Laplace", "logistic", "t1", "t2", "t3", "t5", "t10",
           "CN(0.05,10)", "CN(0.2,10)", "CN(0.05,3)", "CN(0.5,3)", "CN(0.5,30)"]
    for name in uni:
        pdf, dpdf, sc = family(name)
        scale = 30.0 if name == "CN(0.5,30)" else (10.0 if name.startswith("CN") else sc)
        ks = np.array([kappa_reduced(pdf, dpdf, D, scale)[1] for D in deltas])
        out(f"{name:15s}  {ks.max():+.3e}  {deltas[ks.argmax()]:7.2f}   {ks.min():+.6f}  {deltas[ks.argmin()]:7.2f}   "
            f"{bool((ks <= 1e-10).all())}")

    out()
    out("(c) symmetric bimodal noise BM(m, s) = 0.5 N(m, s^2) + 0.5 N(-m, s^2) (bimodal when m > s)")
    out("noise          max kappa     at Delta   min kappa     at Delta   share of grid with kappa > 0")
    dl = np.linspace(0.05, 12.0, 240)
    best = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for m, s in ((0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (2.0, 0.5), (3.0, 0.5), (3.0, 0.3)):
            pdf, dpdf, sc = family(f"BM({m},{s})")
            ks = np.array([kappa_reduced(pdf, dpdf, D, sc)[1] for D in dl])
            best[(m, s)] = (float(dl[ks.argmax()]), float(ks.max()))
            out(f"BM({m:.1f},{s:.1f})    {ks.max():+.6f}  {dl[ks.argmax()]:7.2f}   {ks.min():+.6f}  {dl[ks.argmin()]:7.2f}   "
                f"{float((ks > 1e-10).mean()):.3f}")
    out(f"integration warnings raised in this scan: {len(caught)}")
    out("    cross-check of a positive value by the AUROC itself (no formula): (AUROC(d) - AUROC(0)) / V_e,")
    out("    centred error of the 'spread' shape of analysis/99, T = 12")
    pat = S99.patterns()[0][1]
    for m, s in ((2.0, 1.0), (2.0, 0.5)):
        D, kmax = best[(m, s)]
        pdf, dpdf, _ = family(f"BM({m},{s})")
        nz = S99.Noise(f"BM({m},{s})",
                       lambda x, m=m, s=s: 0.5 * (norm.cdf((x - m) / s) + norm.cdf((x + m) / s)),
                       lambda x, m=m, s=s: 0.5 * (norm.sf((x - m) / s) + norm.sf((x + m) / s)),
                       pdf, dpdf, m * m + s * s)
        a0 = S99.Pooled(nz, np.zeros(12), D).auroc()
        vals = [(S99.Pooled(nz, sc * pat, D).auroc() - a0) / sc**2 for sc in (0.2, 0.1, 0.05)]
        out(f"BM({m:.1f},{s:.1f}) Delta = {D:.2f}: kappa = {kmax:+.6f}; AUROC(0) = {a0:.6f}; "
            "ratio at V_e = 0.04, 0.01, 0.0025: " + ", ".join(f"{v:+.6f}" for v in vals))

    out()
    out("(d) kernel of the uniform-mixture representation: J(w, w') = I(w, w') + I(w', w), "
        "I = 1[D <= w'] - 1[D + w <= w'] - 1[|D - w| <= w']")
    rng = np.random.default_rng(0)
    w = rng.uniform(0.01, 5.0, 2_000_000)
    wp = rng.uniform(0.01, 5.0, 2_000_000)
    D = rng.uniform(0.01, 5.0, 2_000_000)
    ind = lambda a, b, d: (d <= b).astype(int) - (d + a <= b).astype(int) - (np.abs(d - a) <= b).astype(int)  # noqa: E731
    J = ind(w, wp, D) + ind(wp, w, D)
    vals, cnts = np.unique(J, return_counts=True)
    out(f"2,000,000 random (w, w', Delta) in (0, 5]^3: values of J and counts: "
        + ", ".join(f"{int(v)}: {int(c)}" for v, c in zip(vals, cnts)) + f"; max J = {int(J.max())}")

    out()
    out("(e) one-sided form for symmetric noise: kappa = 2 int_0^Delta f'(s) f(Delta - s) ds")
    out("    compared with the reduced form of (a)-(c); bound |kappa| <= 2 f(0) [f(0) - f(Delta)] for unimodal f")
    out("noise            Delta   reduced form   one-sided form   difference   bound holds")
    worst = 0.0
    for name in ["Gaussian", "Laplace", "logistic", "t1", "t3", "t10", "CN(0.05,10)", "CN(0.5,3)",
                 "BM(1.0,1.0)", "BM(2.0,1.0)", "BM(2.0,0.5)", "BM(3.0,0.3)"]:
        pdf, dpdf, sc = family(name)
        scale = 10.0 if name.startswith("CN") else sc
        for D in (0.3, 1.0, 2.0, 2.65, 3.3, 5.0, 8.0):
            kr = kappa_reduced(pdf, dpdf, D, scale)[1]
            brk = sorted({0.0, D} | {x for x in np.linspace(0.0, D, 9)})
            ko = 2.0 * sum(integrate.quad(lambda u: dpdf(u) * pdf(D - u), a, b, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
                           for a, b in zip(brk[:-1], brk[1:]))
            worst = max(worst, abs(kr - ko))
            bound = "-" if name.startswith("BM") else str(bool(abs(ko) <= 2.0 * pdf(0.0) * (pdf(0.0) - pdf(D)) + 1e-12))
            out(f"{name:15s}  {D:5.2f}   {kr:+.8f}    {ko:+.8f}      {kr - ko:+.1e}     {bound}")
    out(f"max |difference| over {12 * 7} entries = {worst:.1e}")
    k_three = []
    for nz in S99.NOISES:
        for Delta in (0.5, 1.0, 2.0, 3.0, 4.0):
            k0, k1 = S99.kappa_parts(nz, Delta)
            brk = list(np.linspace(0.0, Delta, 9))
            ko = 2.0 * sum(integrate.quad(lambda u: nz.dpdf(u) * nz.pdf(Delta - u), a, b, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
                           for a, b in zip(brk[:-1], brk[1:]))
            k_three.append(abs(k0 + k1 - ko))
    out(f"three simulation noise laws x five sizes: max |manuscript formula - one-sided form| = {max(k_three):.1e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
