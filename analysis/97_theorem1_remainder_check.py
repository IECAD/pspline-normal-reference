"""정리 1(AUROC, 가우스 잡음)의 나머지 항 차수와 κ 의 부호를 수치로 확인 (2026-12-23, 재투고본 1차 심사 — 심사자 1 주요 2·3, 심사자 3 의 3번).

쌍별 표현: Φ(d) = T⁻² Σ_{t,u} ψ(d_t, d_u),  ψ(a, b) = P(|ε − a| ≤ |ε′ + Δ − b|).
확인하는 것
  (1) 원고의 κ 식(3.6절 정리 1)과 척도 논법 κ = dΦ/dσ² = −(Δ/2σ³)·A′(Δ/σ) 가 같은 값인가 (가우스에서는 열 방정식 ∂_d²G = 2 ∂G/∂σ²).
  (2) 나머지 Φ(d) − Φ(0) − κ V_e 가 o(V_e) 인가 (고르게 퍼진 오차 / 한 시점에 몰린 오차).
  (3) 교차항 ∫h₀dh₁ 의 차수와, 전변동 한계 sup|h₀|·TV(h₁) 에 쓰는 TV(h₁) ≤ mean|d|·‖f′‖₁.
시뮬레이션·실데이터를 읽지 않는다 (수치 적분만). 사용법: python analysis/97_theorem1_remainder_check.py
출력: analysis/out/97_theorem1_remainder_check.txt
"""
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out/97_theorem1_remainder_check.txt"
SIG = 1.0
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def G0(s, d):
    return norm.cdf(s + d, scale=SIG) - norm.cdf(-s + d, scale=SIG)


def g1(s, d, Delta):                                       # |Δ + ε − d| 의 밀도 (s 에 대해)
    return norm.pdf(s - Delta + d, scale=SIG) + norm.pdf(-s - Delta + d, scale=SIG)


def psi(a, b, Delta):
    val, _ = integrate.quad(lambda s: G0(s, a) * g1(s, b, Delta), 0, 40, epsabs=1e-13, epsrel=1e-13, limit=400)
    return val


def Phi(d, Delta):
    return sum(psi(a, b, Delta) for a in d for b in d) / len(d) ** 2


def fprime(x):
    return -x / SIG**2 * norm.pdf(x, scale=SIG)


def kappa_formula(Delta):
    """원고 식: ½[∫∂_d²G₀ dF₁⁽⁰⁾ + ∫F₀⁽⁰⁾ d∂_d²G₁]; 둘째 항은 부분적분으로 −∫∂_d²G₁ dF₀⁽⁰⁾."""
    d2G0 = lambda s: fprime(s) - fprime(-s)                # noqa: E731
    d2G1 = lambda s: fprime(s - Delta) - fprime(-s - Delta)  # noqa: E731
    f0 = lambda s: 2 * norm.pdf(s, scale=SIG)              # noqa: E731  |ε| 의 밀도
    t1, _ = integrate.quad(lambda s: d2G0(s) * g1(s, 0.0, Delta), 0, 40, epsabs=1e-13, limit=400)
    t2, _ = integrate.quad(lambda s: -d2G1(s) * f0(s), 0, 40, epsabs=1e-13, limit=400)
    return 0.5 * (t1 + t2)


def kappa_scale(Delta, h=1e-4):
    """가우스: Φ 는 Δ/σ 만의 함수 A(Δ/σ) 이므로 κ = dΦ/dσ² (Δ 고정) = −(Δ/2σ³)·A′(Δ/σ). σ = 1."""
    A = lambda delta: psi(0.0, 0.0, delta)                 # noqa: E731
    return -Delta / 2.0 * (A(Delta + h) - A(Delta - h)) / (2 * h)


def main():
    rng = np.random.default_rng(0)
    T = 12
    out("(1) kappa: manuscript formula vs scale argument (Gaussian noise, sigma = 1)")
    out("Delta  kappa(formula)  kappa(scale)")
    for Delta in (0.5, 1.0, 2.0, 3.0):
        out(f"{Delta:4.1f}  {kappa_formula(Delta):+.6f}      {kappa_scale(Delta):+.6f}")

    Delta = 2.0
    kap = kappa_formula(Delta)
    phi0 = psi(0.0, 0.0, Delta)
    base = rng.normal(size=T)
    base -= base.mean()
    base /= np.sqrt(np.mean(base**2))                      # 척도 1 에서 V_e = 1
    conc = np.zeros(T)
    conc[3] = 1.0                                          # 한 시점에 몰린 오차 (중심화)
    conc -= conc.mean()
    conc /= np.sqrt(np.mean(conc**2))
    pats = (("spread", base), ("1-step", conc))

    out()
    out("(2) remainder = Phi(d) - Phi(0) - kappa*V_e   (Delta = 2, T = 12)")
    out("pattern   scale   V_e        Phi-Phi0      kappa*V_e     remainder    rem/V_e^1.5  rem/V_e^2")
    for name, pat in pats:
        for sc in (0.4, 0.2, 0.1, 0.05):
            d = sc * pat
            Ve = np.mean(d**2)
            diff = Phi(d, Delta) - phi0
            rem = diff - kap * Ve
            out(f"{name:7s}  {sc:5.2f}  {Ve:.6f}  {diff:+.3e}  {kap*Ve:+.3e}  {rem:+.3e}  {rem/Ve**1.5:+.4f}  {rem/Ve**2:+.4f}")

    out()
    out("(3) bilinear term int h0 dh1 = T^-2 sum [psi(a,b) - psi(a,0) - psi(0,b) + psi(0,0)], and TV(h1)")
    out("pattern   scale   V_e        bilinear     /V_e^2    TV(h1)      TV/V_e    mean|d|*||f'||_1")
    normf1 = 2 * norm.pdf(0.0, scale=SIG)                  # 단봉 밀도의 ‖f′‖₁ = 2 sup f
    for name, pat in pats:
        for sc in (0.4, 0.2, 0.1, 0.05):
            d = sc * pat
            Ve = np.mean(d**2)
            bil = sum(psi(a, b, Delta) - psi(a, 0, Delta) - psi(0, b, Delta) + phi0 for a in d for b in d) / T**2
            h1p = lambda s: np.mean([g1(s, b, Delta) for b in d]) - g1(s, 0.0, Delta)   # noqa: E731
            tv, _ = integrate.quad(lambda s: abs(h1p(s)), 0, 40, limit=800)
            out(f"{name:7s}  {sc:5.2f}  {Ve:.6f}  {bil:+.3e}  {bil/Ve**2:+.4f}  {tv:.3e}  {tv/Ve:.4f}    {np.mean(np.abs(d))*normf1:.3e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
