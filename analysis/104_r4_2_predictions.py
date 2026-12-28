"""등록 실험 R4-2 (가정을 푼 시뮬레이션) 의 예측에 쓰는 식 — 식과 수치 적분만 (2026-12-23). 시뮬레이션을 돌리지 않는다.

원리: 기준 오차는 칸마다 잡음에 더해진다. 오차가 칸들에 걸쳐 가우스에 가깝게 퍼져 있으면 합친 점수 분포는
정상 칸 |N(0, σ_g² + V_N)|, 이상 칸 |N(Δ, σ_g² + V_A)| 의 혼합이고(V_N, V_A = 그 칸들에서의 중심화한 오차의 평균제곱),
AUROC = Σ 비중 · P(|X| ≤ |Y|) 를 수치 적분으로 구한다. V_N = V_A = V_e 이고 σ_g 가 하나면 정리 1 의 상황이고, 그 1차 전개가 Φ0 + κ V_e 다.

(D) AR(1): 합친 AUROC 는 점수의 주변 분포만의 범함수이므로 Φ0, κ 는 독립일 때와 같다. 바뀌는 것은 기준 오차다.
    칸 평균(결측 없음): E V_e = (σ²/N)·[1 − Σ_{t,u} ρ^|t−u| / (M T²)]  (센서 행의 중심화는 노드 M 개 × 시점 T 개를 합친 평균을 뺀다).
    P-spline: e = (L − I) m + L ε̄,  L = B (N BᵀB + λP)⁻¹ Bᵀ N,  Cov(ε̄) = Σ_ρ / N.
    λ 는 REML 고정점을 기댓값으로 근사: λ = σ̂²(λ) ED(λ) / E[θ̂ᵀPθ̂]  (독립일 때 알려진 REML 중앙값 1.02 / 1.08 / 1.17 / 1.28 (N = 3/5/10/20) 로 근사를 점검).
(E) 비균일 배치: Ψ(V_N, V_A; Δ) = P(|N(0, 1 + V_N)| ≤ |N(Δ, 1 + V_A)|).
(F) 이분산(시점 0–2 의 SD 2): 묶음 H (비중 1/4), L (3/4) 의 혼합.
(G) 잡음 척도 (R4-1 의 S2, R3-1 묶음 C 의 설명): 잡음 SD 를 s 로 바꾸고 프로파일은 그대로 두면 프로파일 진폭이 AMP/s 인 것과 같다.
    칸 평균의 V_e/σ² 는 s 와 무관하지만 P-spline 은 REML 의 λ 가 달라져 V_e/σ² 가 바뀐다 (위 (D) 와 같은 고정점 근사, ρ = 0).
사용법: python analysis/104_r4_2_predictions.py
출력: analysis/out/104_r4_2_predictions.txt
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.pspline import bspline_basis, diff_matrix  # noqa: E402

_spec = importlib.util.spec_from_file_location("p103", ROOT / "analysis/103_r4_predictions.py")
P103 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P103)

OUT = ROOT / "analysis/out/104_r4_2_predictions.txt"
T, M, AMP, NODE_VAR = 12, 12, 2.0, 0.3
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def p_abs_le(v0, v1, delta, s0=1.0, s1=1.0):
    """P(|X| ≤ |Y|), X ~ N(0, s0² + v0), Y ~ N(delta, s1² + v1), 독립."""
    a, b = np.sqrt(s0**2 + v0), np.sqrt(s1**2 + v1)
    f = lambda s: (2.0 * norm.cdf(s / a) - 1.0) * (norm.pdf((s - delta) / b) + norm.pdf((s + delta) / b)) / b  # noqa: E731
    tot = 0.0
    hi = abs(delta) + 12.0 * max(a, b)
    for lo_, hi_ in zip(np.linspace(0, hi, 9)[:-1], np.linspace(0, hi, 9)[1:]):
        tot += integrate.quad(f, lo_, hi_, epsabs=1e-13, epsrel=1e-12)[0]
    return tot


def auroc_groups(normal, anom):
    """normal: [(비중, 분산)], anom: [(비중, 분산, Δ)] → Σ 비중 · P(|N(0, v0)| ≤ |N(Δ, v1)|)."""
    return sum(w0 * w1 * p_abs_le(v0 - 1.0, v1 - 1.0, D) for w0, v0 in normal for w1, v1, D in anom)


def curve_mix(v, atype="mix", mag=2.0):
    """4.8절 혼합 모집단의 AUROC·AUC-PR 을 잡음 분산 1 + v 에서 (이동을 1/√(1+v) 로 줄인 것과 같다)."""
    normal, anom, pi = P103.populations(atype, mag / np.sqrt(1.0 + v))
    mx = P103.Mix(P103.NOISE["G"], normal, anom, np.zeros(T))
    return mx.auroc(), mx.ap(pi)


# ---------------------------------------------------------------- (D) AR(1)
def sigma_rho(rho):
    idx = np.arange(T)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def ps_quantities(N, lam, rho, n_shape=400, seed=0, amp=AMP, order=2):
    """결측 없음, 한 행. 반환: V_e 의 분산 몫·편향² 몫, REML 고정점의 한 번 갱신값. amp: 프로파일 진폭, order: 차분 차수."""
    B = bspline_basis(T, T)
    Pt = diff_matrix(T, order).T @ diff_matrix(T, order)
    A = N * B.T @ B
    ridge = 1e-6 * max(np.trace(A) / T, 1e-12)
    Hi = np.linalg.inv(A + lam * Pt + ridge * np.eye(T))
    L = B @ Hi @ B.T * N
    Sg = sigma_rho(rho)
    C = L @ Sg @ L.T / N                                         # Cov(L ε̄)
    one = np.ones(T)
    var_part = np.trace(C) / T - (one @ C @ one) / (M * T**2)
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    b2, quad_sig, rss_sig = [], [], []
    for _ in range(n_shape):
        mt = amp * np.sin(2 * np.pi * t / T + rng.uniform(0, 2 * np.pi)) + NODE_VAR * amp * np.sin(2 * np.pi * t / T + rng.uniform(0, 2 * np.pi))
        bias = L @ mt - mt
        b2.append(np.mean(bias**2))                              # 노드마다 모양이 달라 합친 평균 편향은 0 에 가깝다
        th = Hi @ (B.T @ mt) * N
        quad_sig.append(th @ Pt @ th)
        rss_sig.append(N * np.sum(bias**2))
    cov_th = N * Hi @ B.T @ Sg @ B @ Hi
    Q = float(np.mean(quad_sig)) + float(np.trace(Pt @ cov_th))
    IL = np.eye(T) - L
    rss = (N - 1) * T + float(np.mean(rss_sig)) + float(np.trace(IL @ Sg @ IL.T))
    ed_tot = float(np.trace(Hi @ A))
    ed = (T - order) - lam * float(np.trace(Pt @ Hi))
    lam_new = (rss / (N * T - ed_tot)) * ed / Q
    return var_part, float(np.mean(b2)), lam_new


def reml_fixed_point(N, rho, amp=AMP, order=2):
    lam = 1.0
    for _ in range(300):
        new = ps_quantities(N, lam, rho, amp=amp, order=order)[2]
        if abs(np.log(new) - np.log(lam)) < 1e-6:
            break
        lam = new
    return new


# ---------------------------------------------------------------- (G) 잡음 척도
def scale_predictions(N=5):
    """{(차분 차수, s): dict(lam, ve, auroc, ap)}. s = 1, 0.5, 2. V_e 는 σ² 단위(잡음 척도로 나눈 값), 결측 없음."""
    res = {}
    for order in (2, 1):
        for sc in (1.0, 0.5, 2.0):
            amp = AMP / sc
            lam = reml_fixed_point(N, 0.0, amp=amp, order=order)
            vp, b2, _ = ps_quantities(N, lam, 0.0, amp=amp, order=order)
            a, p = curve_mix(vp + b2)
            res[(order, sc)] = dict(lam=float(lam), ve=float(vp + b2), ve_var=float(vp), ve_bias2=float(b2), auroc=float(a), ap=float(p))
    return res


# ---------------------------------------------------------------- (E) 배치
PI_CELL = 0.5 / 48.0                                             # 길이 1 spike: 창마다 확률 0.5 로 48칸 가운데 한 칸


def placement_formula(place, vrest, vlast, va, delta):
    """묶음 식. 정상 쪽: 마지막 시점(분산 1 + V_last)과 나머지(1 + V_rest)의 혼합. 이상 쪽: U = 같은 혼합(1/12, 11/12),
    END = 마지막 시점, FRONT = 분산 1 + va (이상 칸에서 잰 오차 평균제곱)."""
    pi_last = {"U": PI_CELL / T, "END": PI_CELL, "FRONT": 0.0}[place]
    w = (1.0 / T - pi_last) / (1.0 - PI_CELL)
    normal = [(1.0 - w, 1.0 + vrest), (w, 1.0 + vlast)]
    if place == "U":
        anom = [(1.0 - 1.0 / T, 1.0 + vrest, delta), (1.0 / T, 1.0 + vlast, delta)]
    elif place == "END":
        anom = [(1.0, 1.0 + vlast, delta)]
    else:
        anom = [(1.0, 1.0 + va, delta)]
    return auroc_groups(normal, anom)


# ---------------------------------------------------------------- (F) 이분산
W_H = {"shift": 0.25, "spike": (0.5 * 1 * 3 / 12 + 0.5 * 2 * 5 / 22) / 1.5}        # 이상 칸이 잡음 큰 시점(0–2)에 놓일 비중


def het_formula(atype, vH, vL, delta=2.0):
    """시점 0–2 의 잡음 SD 2(비중 1/4), 나머지 1. 정상 쪽 (1/4: 4 + V_H, 3/4: 1 + V_L), 이상 쪽 (w: 4 + V_H, 1 − w: 1 + V_L)."""
    w = W_H[atype]
    return auroc_groups([(0.25, 4.0 + vH), (0.75, 1.0 + vL)], [(w, 4.0 + vH, delta), (1.0 - w, 1.0 + vL, delta)])


def ar_predictions(N=10):
    """(D) 결측 없는 칸의 예측. 반환 {ρ: dict(ve_ci, lam, ve_ps, auroc_gap, ap_gap)} (PS − 칸 평균; 곡선에 식의 V_e 를 넣은 값)."""
    res = {}
    for rho in (0.0, 0.3, 0.6):
        ve_cg = (1.0 / N) * (1.0 - sigma_rho(rho).sum() / (M * T**2))
        lam = reml_fixed_point(N, rho)
        vp, b2, _ = ps_quantities(N, lam, rho)
        a_cg, p_cg = curve_mix(ve_cg)
        a_ps, p_ps = curve_mix(vp + b2)
        res[rho] = dict(ve_ci=float(ve_cg), lam=float(lam), ve_ps=float(vp + b2), ve_ps_var=float(vp), ve_ps_bias2=float(b2),
                        auroc_ci=float(a_cg), auroc_ps=float(a_ps), auroc_gap=float(a_ps - a_cg), ap_gap=float(p_ps - p_cg))
    return res


def end1_moments(N=5, lam=1.08, n_shape=2000, seed=0):
    """END-1 마스크(마지막 시점이 모든 학습 창에서 빔)에서 시점별 기준 오차의 평균제곱(분산 + 편향²). 독립 가우스 잡음, 매끈한 모양."""
    B = bspline_basis(T, T)
    Pt = diff_matrix(T, 2).T @ diff_matrix(T, 2)
    W = np.diag(np.r_[np.full(T - 1, float(N)), 0.0])
    A = B.T @ W @ B
    ridge = 1e-6 * max(np.trace(A) / T, 1e-12)
    L = B @ np.linalg.inv(A + lam * Pt + ridge * np.eye(T)) @ B.T @ W          # 관측 시점의 창 평균 → 곡면
    C = np.zeros((T, T))                                         # 칸 평균 + 마지막 값을 빈 끝 시점에 그대로
    C[np.arange(T - 1), np.arange(T - 1)] = 1.0
    C[T - 1, T - 2] = 1.0
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    res = {}
    for name, Lm in (("P-spline", L), ("interpolation", C)):
        var = np.diag(Lm @ Lm.T) / N
        b2 = np.zeros(T)
        for _ in range(n_shape):
            mt = AMP * np.sin(2 * np.pi * t / T + rng.uniform(0, 2 * np.pi)) + NODE_VAR * AMP * np.sin(2 * np.pi * t / T + rng.uniform(0, 2 * np.pi))
            b2 += (Lm @ mt - mt) ** 2
        res[name] = var + b2 / n_shape
    return res


def main():
    out("Formulas for the registered simulation R4-2 (no simulation is run)")
    out()
    out("(D) AR(1) noise within a row, marginal variance 1")
    out("  expected-REML fixed point for independent noise against the known REML medians (check of the approximation):")
    out("    N     fixed point   known median")
    for N, known in ((3, 1.02), (5, 1.08), (10, 1.17), (20, 1.28)):
        out(f"    {N:2d}    {reml_fixed_point(N, 0.0):.3f}         {known:.2f}")
    phi0, ap0 = curve_mix(0.0)
    out(f"  perfect reference, mixed anomalies of size 2: AUROC {phi0:.4f}, AUC-PR {ap0:.4f} (same for every rho)")
    out("  N = 10, no missing cells; V_e pooled over 12 nodes x 12 steps per sensor row; AUROC and AUC-PR from the noise-inflation curve")
    out("    rho   cell mean V_e   lambda*   P-spline V_e (variance + bias^2)   AUROC cell mean   AUROC P-spline   gap      AUC-PR gap")
    for rho, q in ar_predictions(10).items():
        out(f"    {rho:3.1f}   {q['ve_ci']:.4f}          {q['lam']:6.3f}    {q['ve_ps']:.4f} ({q['ve_ps_var']:.4f} + {q['ve_ps_bias2']:.4f})          "
            f"{q['auroc_ci']:.4f}            {q['auroc_ps']:.4f}           {q['auroc_gap']:+.4f}   {q['ap_gap']:+.4f}")
    out("  sensitivity of the P-spline V_e to lambda at rho = 0.6 (if REML selects another value):")
    for lam in (0.1, 0.3, 1.0, 3.0):
        vp, b2, _ = ps_quantities(10, lam, 0.6)
        out(f"    lambda {lam:4.1f}: V_e = {vp + b2:.4f} ({vp:.4f} + {b2:.4f})")

    out()
    out("(E) non-uniform placement: Psi(V_N, V_A; Delta) = P(|N(0, 1 + V_N)| <= |N(Delta, 1 + V_A)|)")
    out("  V_A = mean squared centred error at the anomalous cells, V_N at the normal cells. Illustration with round values")
    out("  (END-1 mask, N = 5: the last step carries most of the error; the registered rule uses the values measured in the run)")
    out("    Delta   V_N    V_A    Psi(V_N, V_A)   Psi(V_e, V_e) with V_e = V_N   difference   second-order kappa_1 (V_A - V_N)")
    k1 = {1.0: +0.03936, 3.0: -0.04132}
    for D in (1.0, 3.0):
        for vn, va in ((0.12, 0.12), (0.12, 0.40), (0.12, 0.70), (0.12, 0.06), (0.22, 0.70)):
            x, y = p_abs_le(vn, va, D), p_abs_le(vn, vn, D)
            out(f"    {D:3.1f}     {vn:.2f}   {va:.2f}   {x:.4f}          {y:.4f}                         {x - y:+.4f}      {k1[D] * (va - vn):+.4f}")

    out()
    out("(E2) END-1 mask, N = 5, smooth profile: per-step second moment of the reference error from the formula (illustration;")
    out("     P-spline with lambda fixed at 1.08, interpolation = cell mean with the last observed value carried to the empty last step)")
    for name, v in end1_moments().items():
        vrest, vlast, vfront, ve = float(v[:-1].mean()), float(v[-1]), float(v[:6].mean()), float(v.mean())
        out(f"  {name}: V_rest = {vrest:.3f}, V_last = {vlast:.3f}, V_front(steps 0-5) = {vfront:.3f}, V_e = {ve:.3f}")
        out("    Delta   placement   group formula   minus perfect reference   single-variance curve minus perfect   difference from U (group formula)")
        for D in (1.0, 3.0):
            phi0 = p_abs_le(0.0, 0.0, D)
            base = None
            for place in ("U", "END", "FRONT"):
                g = placement_formula(place, vrest, vlast, vfront if place == "FRONT" else None, D)
                base = g if base is None else base
                out(f"    {D:3.1f}     {place:5s}       {g:.4f}          {g - phi0:+.4f}                    {p_abs_le(ve, ve, D) - phi0:+.4f}"
                    f"                                {g - base:+.4f}")

    out()
    out("(F) heteroscedastic steps: SD 2 at steps 0-2 (weight 1/4), SD 1 elsewhere; anomaly size 2")
    for atype in ("spike", "shift"):
        w = W_H[atype]

        def het(vH, vL, atype=atype):
            return het_formula(atype, vH, vL)

        naive = p_abs_le(0.0, 0.0, 2.0 / np.sqrt(1.75))          # 등분산이라 보고 합친 분산 1.75 를 쓴 값
        out(f"  {atype}: share of anomalous cells in the noisy steps = {w:.4f}")
        out(f"    perfect reference: AUROC = {het(0, 0):.4f}; homoscedastic formula with the pooled variance 1.75 gives {naive:.4f}; "
            f"with variance 1 gives {p_abs_le(0, 0, 2.0):.4f}")
        out("    with reference error (cell-mean pattern V_H = 4 V_L):  V_L    V_H    AUROC     change per unit mean V_e")
        for vL in (0.02, 0.05, 0.10):
            vH = 4.0 * vL
            ve = 0.25 * vH + 0.75 * vL
            out(f"                                                           {vL:.2f}   {vH:.2f}   {het(vH, vL):.4f}    {(het(vH, vL) - het(0, 0)) / ve:+.4f}")
        out("    with a smooth pattern V_H = V_L:")
        for v in (0.02, 0.05, 0.10):
            out(f"                                                           {v:.2f}   {v:.2f}   {het(v, v):.4f}    {(het(v, v) - het(0, 0)) / v:+.4f}")

    out()
    out("(G) noise scale s with the profile unchanged (R3-1 group C; R4-1 cells 111-114 against cells 2 and 7): complete data, mixed anomalies of size 2 s")
    out("  the cell mean has V_e / sigma^2 = (1/N)(1 - 1/(M T)) for every s; the P-spline does not, because REML selects another lambda")
    for N in (5, 10):
        ve_ci = (1.0 / N) * (1.0 - 1.0 / (M * T))
        a_ci, p_ci = curve_mix(ve_ci)
        out(f"  N = {N}: cell mean V_e/sigma^2 = {ve_ci:.4f}, AUROC {a_ci:.4f}, AUC-PR {p_ci:.4f} (same for every s)")
        out("    penalty order   s     lambda*   V_e/sigma^2 (variance + bias^2)   AUROC     AUC-PR    AUC-PR minus s = 1   AUROC minus s = 1")
        q = scale_predictions(N)
        for order in (2, 1):
            for sc in (1.0, 0.5, 2.0):
                x, b = q[(order, sc)], q[(order, 1.0)]
                out(f"    {order}               {sc:3.1f}   {x['lam']:7.3f}   {x['ve']:.4f} ({x['ve_var']:.4f} + {x['ve_bias2']:.4f})         {x['auroc']:.4f}    {x['ap']:.4f}    "
                    f"{x['ap'] - b['ap']:+.4f}               {x['auroc'] - b['auroc']:+.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
