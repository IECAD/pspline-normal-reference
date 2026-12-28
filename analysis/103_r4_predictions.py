"""등록 실험 R4-1 (두 시뮬레이션 1000 반복, AUROC·AUC-PR) 의 예측에 쓰는 상수 — 식과 수치 적분만 (2026-12-23).
시뮬레이션을 돌리지 않고, 저장된 결과도 읽지 않는다(맨 끝의 회고 대조 한 줄만 원고에 이미 적힌 합동 적합 값 0.4102, −0.2784 를 상수로 적어 비교).

4.8절 시뮬레이션(experiments/expR1_5_sim.py 의 inject)의 칸 단위 모집단을 그대로 옮긴다. 창마다 확률 0.5 로 행 하나에 이상, 부호 ±.
  spike  길이 1–2 칸에 Δ.           라벨 = 그 칸.
  shift  행 전체(12칸)에 Δ.          라벨 = 12칸.
  drift  k·Δ/11 (k = 0..11).          라벨 = k ≥ 6 (더한 크기 ≥ Δ/2). k = 1..5 는 라벨 없이 정상 쪽에 섞인다.
  mix    세 종류를 같은 확률로.
칸 48개(4행 × 12시점) 기준으로 정상 쪽·이상 쪽의 혼합 비중과 양성률 π 를 센다.

계산하는 것 (잡음 G, T3, CN × 이상 종류 × 크기)
  Φ0   = Σ_a Σ_b q_a p_b ψ(0, 0; Δ_a, Δ_b)                       기준 오차가 없을 때의 AUROC
  κ    = Σ_a Σ_b q_a p_b ½(ψ_aa + ψ_bb)(0, 0; Δ_a, Δ_b)          정리 1 의 κ 를 혼합 모집단에 적용 (AUROC 는 두 분포에 쌍선형)
  AP0, κ_PR                                                        모집단 AUC-PR 과 그 V_e 계수(양성률 π 필요, 차분으로 계산)
κ 의 단위는 잡음 단위(G: σ = 1)의 V_e 당 변화. 척도 s 인 가우스 잡음(R3-1 묶음 C)은 V_e/s² 를 넣으면 같은 상수다.
사용법: python analysis/103_r4_predictions.py
출력: analysis/out/103_r4_predictions.txt, analysis/out/103_r4_predictions.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out"
_spec = importlib.util.spec_from_file_location("scope99", ROOT / "analysis/99_theorem1_scope_check.py")
S99 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S99)
NOISE = {nz.name: nz for nz in S99.NOISES}
CELLS_PER_WINDOW, P_EVENT, T = 48.0, 0.5, 12


def populations(atype, mag):
    """정상 쪽 [(비중, 이동)], 이상 쪽 [(비중, 이동)], 양성률 π."""
    drift_lab = [(1.0, k * mag / 11.0) for k in range(6, 12)]
    drift_unl = [(1.0, k * mag / 11.0) for k in range(0, 6)]
    if atype in ("spike", "shift"):
        npos = P_EVENT * (1.5 if atype == "spike" else 12.0)
        return [(1.0, 0.0)], [(1.0, mag)], npos / CELLS_PER_WINDOW
    if atype == "drift":
        npos, nunl = P_EVENT * 6.0, P_EVENT * 6.0
        anom = [(w / 6.0, D) for w, D in drift_lab]
        scale = 1.0
    else:                                                        # mix
        npos, nunl = P_EVENT * (1.5 + 12.0 + 6.0) / 3.0, P_EVENT * 6.0 / 3.0
        anom = [(13.5 / 19.5, mag)] + [(w / 19.5, D) for w, D in drift_lab]
        scale = 1.0 / 3.0
    nneg = CELLS_PER_WINDOW - npos
    normal = [((nneg - nunl) / nneg, 0.0)] + [(P_EVENT * scale * w / nneg, D) for w, D in drift_unl]
    assert abs(sum(w for w, _ in normal) - 1) < 1e-12 and abs(sum(w for w, _ in anom) - 1) < 1e-12
    return normal, anom, npos / CELLS_PER_WINDOW


def auroc_constants(nz, normal, anom):
    phi0 = kap0 = kap1 = 0.0
    for qa, Da in normal:
        for pb, Db in anom:
            phi0 += qa * pb * S99.psi(nz, 0.0, 0.0, Da, Db)
            k0, k1 = S99.kappa_parts(nz, Db, Da)
            kap0 += qa * pb * k0
            kap1 += qa * pb * k1
    return phi0, kap0, kap1


class Mix:
    """혼합 모집단의 합친 점수 분포. d: 한 행의 중심화한 기준 오차(시점별), 모든 성분에 고르게 적용(오차 분산이 시점에 무관하다는 가정)."""

    def __init__(self, nz, normal, anom, d):
        self.nz = nz
        d = np.asarray(d, float)

        def shifts(comps):
            mu, w = [], []
            for wt, D in comps:
                for sg in (1.0, -1.0):
                    mu.append(sg * D - d)
                    w.append(np.full(d.size, wt / (2.0 * d.size)))
            return np.concatenate(mu), np.concatenate(w)

        self.mu0, self.w0 = shifts(normal)
        self.mu1, self.w1 = shifts(anom)
        self.segs = (0.0, 2.0, 6.0, 20.0, 35.0) if nz.name == "G" else S99.SEG

    def S0(self, s):
        return float(self.w0 @ (self.nz.sf(s - self.mu0) + self.nz.cdf(-s - self.mu0)))

    def S1(self, s):
        return float(self.w1 @ (self.nz.sf(s - self.mu1) + self.nz.cdf(-s - self.mu1)))

    def f1(self, s):
        return float(self.w1 @ (self.nz.pdf(s - self.mu1) + self.nz.pdf(-s - self.mu1)))

    def auroc(self):
        return S99.integ(lambda s: (1.0 - self.S0(s)) * self.f1(s), self.segs)

    def ap(self, pi):
        def integrand(s):
            a, b = pi * self.S1(s), (1.0 - pi) * self.S0(s)
            return (a / (a + b) if a + b > 0 else 1.0) * self.f1(s)
        return S99.integ(integrand, self.segs)


def slope(fun0, fun, scales=(0.1, 0.05)):
    """(값(d) − 값(0))/V_e 를 두 척도에서 구해 V_e → 0 으로 한 번 외삽."""
    r = [(fun(sc) - fun0) / sc**2 for sc in scales]
    return r[1] - (r[0] - r[1]) / 3.0, r


def main():
    L, J = [], {}

    def out(s=""):
        print(s, flush=True)
        L.append(s)

    pat = S99.patterns()[0][1]                                   # 중심화, 평균제곱 1 인 모양
    out("Constants for the registered simulation R4-1 (formula and numerical integration only)")
    out("AUROC: Phi0 and kappa = kappa_0 + kappa_1 for the cell-level populations of the Section 4.8 simulation")
    out("AUC-PR: population value AP0 at positive rate pi and its coefficient on V_e (finite differences, extrapolated)")
    out("noise type   mag   pi       Phi0      kappa_0    kappa_1    kappa      kappa (fd)   AP0       kappa_PR   [ratios at V_e = 0.01, 0.0025]")
    combos = [("G", a, mg) for a in ("spike", "shift", "drift") for mg in (1.0, 2.0, 3.0)] + \
             [("G", "mix", mg) for mg in (1.0, 2.0, 3.0)] + [("T3", "mix", 2.0), ("CN", "mix", 2.0)]
    for nzn, atype, mag in combos:
        nz = NOISE[nzn]
        normal, anom, pi = populations(atype, mag)
        phi0, k0, k1 = auroc_constants(nz, normal, anom)
        base = Mix(nz, normal, anom, np.zeros(T))
        a0, p0 = base.auroc(), base.ap(pi)
        kfd, _ = slope(a0, lambda sc: Mix(nz, normal, anom, sc * pat).auroc())
        kpr, rr = slope(p0, lambda sc: Mix(nz, normal, anom, sc * pat).ap(pi))
        assert abs(a0 - phi0) < 1e-8, (a0, phi0)
        out(f"{nzn:4s}  {atype:5s}  {mag:3.1f}   {pi:.4f}   {phi0:.5f}   {k0:+.5f}   {k1:+.5f}   {k0 + k1:+.5f}   {kfd:+.5f}     "
            f"{p0:.5f}   {kpr:+.5f}   [{rr[0]:+.5f}, {rr[1]:+.5f}]")
        J[f"{nzn}|{atype}|{mag:g}"] = dict(pi=pi, phi0=phi0, kappa0=k0, kappa1=k1, kappa=k0 + k1, kappa_fd=kfd, ap0=p0, kappa_pr=kpr)
    out()
    g = J["G|mix|2"]
    out("Retrospective comparison (numbers already in the manuscript, Section 4.8: pooled fit over the Gaussian, mixed, size-2 cells):")
    out(f"  fitted AUC-PR intercept 0.4102 and slope -0.2784;  formula: AP0 = {g['ap0']:.4f}, kappa_PR = {g['kappa_pr']:+.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "103_r4_predictions.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(OUT / "103_r4_predictions.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(J, fh, indent=1)


if __name__ == "__main__":
    main()
