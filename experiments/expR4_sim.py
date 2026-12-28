"""실험 R4 시뮬레이션 (초안 — 아직 등록 전. 계획 doc/실험R4-1_계획.md, doc/실험R4-2_계획.md 를 저자가 확인한 뒤 지문을 찍고 돌린다).

R4-1  실험 R1-5 의 46칸과 R3-1 의 15칸을 반복 1000 으로. 반복 0–99 는 등록된 실행과 같은 자료다(seed = 10000 + 칸 × 1000 + 반복).
      새로 남기는 것: 칸 단위 AUROC, 참값으로 잰 기준 오차의 행 산포 V_e(센서 행마다, 노드·시점을 합쳐 중심화 — 구현의 보정과 같은 단위),
      오차의 몰림 지수 c4 = mean(d⁴)/mean(d²)², 이상 칸·정상 칸·시점 묶음별 오차 평균제곱(VA, VN, VH, VL, Vlast, Vrest),
      참 곡면을 기준으로 쓴 점수(ORACLE)의 AUROC·AUC-PR.
R4-2  가정을 푼 새 칸 12개(칸 번호 200–211), 반복 1000.
      D  행 안 자기상관 AR(1) ρ = 0.3, 0.6 (주변 분산 1) × {(N 10, r 0), (N 5, MCAR 0.5)}
      E  이상의 비균일 배치: END-1 마스크(마지막 시점이 모든 학습 창에서 빔), N 5, 길이 1 spike 를 균일 / 마지막 시점 / 앞 절반에, 크기 1·3
      F  행 안 이분산: 시점 0–2 의 잡음 SD 2, 나머지 1. spike 크기 2, shift 크기 2 (N 10, r 0)

등록된 스크립트(expR1_5_sim.py, expR3_1_sim.py)는 고치지 않고 import 한다. 덧붙이는 것은 (가) 잡음 종류 "AR@ρ", "HET@k",
(나) 이상 종류 "spike1@U|END|FRONT", (다) 기록용 갈고리(평균 정밀도 함수와 fit_ref 를 감싸 점수·라벨·적합을 받아 둔다. 계산은 그대로),
(라) 자료 생성의 재현(참 곡면과 검증·테스트 자료를 같은 seed 로 다시 뽑아 ORACLE 점수와 V_e 를 계산; 라벨이 갈고리로 받은 것과 같은지 확인).

사용법: python experiments/expR4_sim.py --group r4-1 | r4-2 [--reps 1000] [--workers 12]
        python experiments/expR4_sim.py --check        (등록 전 점검: 반복 0–1 의 AUC-PR 이 저장된 등록 값과 같은지만 본다. AUROC 는 출력하지 않는다)
        python experiments/expR4_sim.py --check --group r4-2   (등록 전 점검: R4-2 와 같은 설정을 설계 밖 칸 번호 900–911, 곧 설계 밖 seed 로
                                                        반복 2회 돌려 오류 없이 끝나는지·생성 재현·값의 유한 여부만 본다. 지표와 V_e 의 값은 출력하지 않는다)
        python experiments/expR4_sim.py --selftest     (새 생성기 점검: 설계 밖 seed 로 잡음의 자기상관·분산, 이상 위치만 본다. 탐지 지표는 계산하지 않는다)
출력: results/expR4/<group>/metrics.parquet, design.json, run_info.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expR1_5_sim as m  # noqa: E402
import expR3_1_sim as r3  # noqa: E402  (import 하면 "G@s" 잡음과 END 마스크가 m 에 덧붙는다)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/expR4"
M, S, T = m.M_NODES, m.S, m.T
HET_STEPS = 3                                                    # 이분산 묶음: 시점 0..2

# ---- (가) 잡음 종류 ----
_noise1 = m.noise


def noise(rng, kind, shape):
    """"AR@ρ": 마지막 축(시점) 방향 AR(1), 주변 분포 N(0, 1). "HET@k": 시점 0–2 의 SD 가 k, 나머지 1 (독립 가우스)."""
    if kind.startswith("AR@"):
        rho = float(kind[3:])
        z = rng.standard_normal(shape)
        e = np.empty(shape)
        e[..., 0] = z[..., 0]
        c = np.sqrt(1.0 - rho * rho)
        for t in range(1, shape[-1]):
            e[..., t] = rho * e[..., t - 1] + c * z[..., t]
        return e
    if kind.startswith("HET@"):
        z = rng.standard_normal(shape)
        z[..., :HET_STEPS] *= float(kind[4:])
        return z
    return _noise1(rng, kind, shape)


# ---- (나) 이상 배치 ----
_inject0 = m.inject


def inject(rng, Y, atype, mag, p_event):
    """"spike1@U|END|FRONT": 길이 1 spike. U = 12 시점에 균일, END = 마지막 시점, FRONT = 시점 0–5 에 균일. 나머지는 R1-5 와 같다."""
    if "@" not in atype:
        return _inject0(rng, Y, atype, mag, p_event)
    place = atype.split("@")[1]
    Y = Y.copy()
    lab = np.zeros(Y.shape, bool)
    for i in range(Y.shape[0]):
        if rng.random() >= p_event:
            continue
        s = int(rng.integers(S))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        t0 = T - 1 if place == "END" else int(rng.integers(0, T if place == "U" else T // 2))
        Y[i, s, t0] += sign * mag
        lab[i, s, t0] = True
    return Y, lab


# ---- (다) 기록용 갈고리 ----
CAP = {"ap": [], "fit": {}}
_ap0 = m.average_precision_score
_fit0 = m.fit_ref


def _ap(y, s):
    CAP["ap"].append((np.asarray(y).copy(), np.asarray(s).copy()))
    return _ap0(y, s)


def _fit(ref, Xtr, Wtr, ntr, Xva, nva):
    res = _fit0(ref, Xtr, Wtr, ntr, Xva, nva)
    CAP["fit"].setdefault(ref, res)                              # 참조마다 첫 호출 = 본 적합 (둘째 호출은 결측 없는 재적합)
    return res


m.noise, m.inject, m.average_precision_score, m.fit_ref = noise, inject, _ap, _fit

COLS = ["cell", "rep", "ref", "auc_pr", "auroc", "pos_rate", "rmse_obs", "rmse_empty", "sdR", "far_cell", "lam_med",
        "Ve", "Ve_min", "Ve_max", "c4", "VA", "VN", "VH", "VL", "Vlast", "Vrest", "replay_ok"]


def replicate_plus(task):
    """등록된 m.replicate 를 그대로 부르고, 같은 seed 로 생성을 재현해 덧붙일 값을 계산한다. 반환: COLS 순서의 튜플 목록."""
    cell, rep = task
    cfg = cell["cfg"]
    seed = 10000 + cell["id"] * 1000 + rep
    rng = np.random.default_rng(seed)                           # ---- (라) 생성 재현: m.replicate 216–231행과 같은 순서
    a = rng.normal(0.0, m.NODE_SD, (M, S))
    f = m.shapes(rng, cfg["L"], S)
    b = m.shapes(rng, cfg["L"], M * S).reshape(M, S, T)
    truth = a[..., None] + m.AMP * f[None] + m.NODE_VAR * m.AMP * b

    def draw(nw):
        return truth[:, None] + m.noise(rng, cfg["noise"], (M, nw, S, T))

    Ytr, Yva, Yte = draw(cfg["N"]), draw(m.NVAL), draw(m.NTEST)
    Lte = np.zeros(Yte.shape, bool)
    for j in range(M):
        if cfg["p"] > 0:
            Ytr[j], _ = m.inject(rng, Ytr[j], cfg["atype"], cfg["mag"], cfg["p"])
        Yte[j], Lte[j] = m.inject(rng, Yte[j], cfg["atype"], cfg["mag"], m.P_EVENT)

    CAP["ap"].clear()
    CAP["fit"].clear()
    rows = m.replicate(task)                                     # 등록된 계산
    lab = Lte.reshape(-1, S, T)
    ok_pos = 0 < lab.sum() < lab.size
    aligned = len(CAP["ap"]) == len(rows)
    out = []
    for i, r in enumerate(rows):
        ref = r["ref"]
        auroc, replay_ok = np.nan, False
        if aligned:
            y, s = CAP["ap"][i]
            replay_ok = bool(np.array_equal(y.astype(bool), lab.ravel()))
            auroc = float(roc_auc_score(y, s))
        bank, c, d, _ = CAP["fit"][ref]
        Morig = np.stack([bank.M[j] * d[:, None] + c[:, None] for j in range(M)])
        err = Morig - truth                                      # (M, S, T)
        dev = err - err.mean(axis=(0, 2), keepdims=True)         # 센서 행마다 노드·시점을 합쳐 중심화
        ve = (dev ** 2).mean(axis=(0, 2))                        # (S,)
        c4 = float(np.mean((dev ** 4).mean(axis=(0, 2)) / np.maximum(ve, 1e-300) ** 2))
        d2 = np.broadcast_to((dev ** 2)[:, None], Lte.shape)     # (M, NTEST, S, T)
        va = float(d2[Lte].mean()) if Lte.any() else np.nan
        vn = float(d2[~Lte].mean())
        out.append((cell["id"], rep, ref, r["auc_pr"], auroc, r["pos_rate"], r["rmse_obs"], r["rmse_empty"], r["sdR"], r["far_cell"],
                    r["lam_med"], float(ve.mean()), float(ve.min()), float(ve.max()), c4, va, vn,
                    float((dev[:, :, :HET_STEPS] ** 2).mean()), float((dev[:, :, HET_STEPS:] ** 2).mean()),
                    float((dev[:, :, T - 1] ** 2).mean()), float((dev[:, :, :T - 1] ** 2).mean()), replay_ok))
    # ORACLE: 참 곡면을 기준으로, 깨끗한 검증 잔차로 행마다 중심·척도 보정 (구현의 calibrate 와 같은 단위)
    Rva = Yva - truth[:, None]
    mu = Rva.mean(axis=(0, 1, 3))
    sd = Rva.std(axis=(0, 1, 3))
    A = np.abs(Yte - truth[:, None] - mu[None, None, :, None]) / sd[None, None, :, None]
    if ok_pos:
        ap, au = float(average_precision_score(Lte.ravel(), A.ravel())), float(roc_auc_score(Lte.ravel(), A.ravel()))
    else:
        ap = au = np.nan
    out.append((cell["id"], rep, "ORACLE", ap, au, float(Lte.mean()), 0.0, np.nan, float(sd.mean()), np.nan, np.nan,
                0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True))
    return out


# ---- 설계 ----
def design(group):
    if group == "r4-1":
        return [dict(id=c["id"], cfg=c["cfg"], tags=c["tags"]) for c in m.design()] + \
               [dict(id=c["id"], cfg=c["cfg"], tags=c["tags"]) for c in r3.design()]
    cells = []

    def add(tag, **kw):
        c = dict(m.BASE)
        c.update(kw)
        cells.append(dict(id=200 + len(cells), cfg=c, tags=[tag]))

    for N, r in ((10, 0.0), (5, 0.5)):
        for rho in (0.3, 0.6):
            add("D", N=N, r=r, noise=f"AR@{rho}")
    for mag in (1.0, 3.0):
        for place in ("U", "END", "FRONT"):
            add("E", N=5, miss="END", r=1.0, atype=f"spike1@{place}", mag=mag)
    for atype in ("spike", "shift"):
        add("F", noise="HET@2", atype=atype, mag=2.0)
    return cells


def run(group, reps, workers):
    out_dir = OUT / group
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = design(group)
    (out_dir / "design.json").write_text(json.dumps(cells, ensure_ascii=False, indent=1), encoding="utf-8")
    tasks = [(c, r) for c in cells for r in range(reps)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(replicate_plus, tasks, chunksize=8)):
            rows.extend(res)
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(tasks)} 반복, {time.time() - t0:.0f} s", flush=True)
    D = pd.DataFrame(rows, columns=COLS)
    D.to_parquet(out_dir / "metrics.parquet", index=False)
    (out_dir / "run_info.json").write_text(json.dumps(dict(group=group, cells=len(cells), reps=reps, workers=workers,
                                                           seconds=time.time() - t0, replay_ok=float(D.replay_ok.mean())),
                                                      indent=1), encoding="utf-8")
    print(f"{group}: 반복 {len(tasks)}개, {time.time() - t0:.0f} s, 생성 재현 일치 비율 {D.replay_ok.mean():.4f}")


def check(workers):
    """등록 전 점검. 반복 0–1 의 AUC-PR 을 저장된 등록 값과 비교하고 생성 재현이 맞는지만 출력한다 (AUROC 는 보지 않는다)."""
    cells = design("r4-1")
    tasks = [(c, r) for c in cells for r in range(2)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [x for res in ex.map(replicate_plus, tasks, chunksize=4) for x in res]
    D = pd.DataFrame(rows, columns=COLS)
    D = D[D.ref != "ORACLE"]
    st = pd.concat([pd.read_csv(ROOT / "results/expR1/sim/metrics.csv", encoding="utf-8-sig"),
                    pd.read_csv(ROOT / "results/expR1/sim/cells43_metrics.csv", encoding="utf-8-sig"),
                    pd.read_csv(ROOT / "results/expR3/sim/metrics.csv", encoding="utf-8-sig")])
    j = D.set_index(["cell", "rep", "ref"])[["auc_pr", "replay_ok"]].join(
        st.set_index(["cell", "rep", "ref"])[["auc_pr"]], rsuffix="_stored", how="inner")
    print(f"점검: {len(j)} 행(칸 {D.cell.nunique()}개 × 반복 2 × 참조 {D.ref.nunique()}종) 대조, "
          f"max |AUC-PR − 저장값| = {float((j.auc_pr - j.auc_pr_stored).abs().max()):.1e}, "
          f"생성 재현 일치 비율 = {float(j.replay_ok.mean()):.4f}, V_e 유한 비율 = {float(np.isfinite(D.Ve).mean()):.4f}")


def check_r42(workers):
    """등록 전 점검(R4-2). 설계와 같은 설정을 설계 밖 칸 번호(900–911 → seed 910000 이상, 설계의 seed 와 겹치지 않음)로 반복 2회 돌린다.
    출력하는 것: 행 수, 생성 재현 일치 비율, 열마다 유한한 값의 비율, 반복당 양성 칸의 비율 범위(설계의 성질). 지표와 V_e 의 값은 출력하지 않는다."""
    cells = [dict(id=c["id"] + 700, cfg=c["cfg"], tags=c["tags"]) for c in design("r4-2")]
    tasks = [(c, r) for c in cells for r in range(2)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [x for res in ex.map(replicate_plus, tasks, chunksize=2) for x in res]
    D = pd.DataFrame(rows, columns=COLS)
    R = D[D.ref != "ORACLE"]
    fin = {c: float(np.isfinite(R[c]).mean()) for c in ("auc_pr", "auroc", "Ve", "c4", "VA", "VN", "VH", "VL", "Vlast", "Vrest", "sdR")}
    orc = D[D.ref == "ORACLE"]
    tag = {c["id"]: c["tags"][0] for c in cells}
    pos = D.groupby(D.cell.map(tag)).pos_rate.agg(["min", "max"])
    print(f"점검(R4-2 의 설정, 설계 밖 seed): 칸 {D.cell.nunique()}개 × 반복 2, {len(D)} 행 (참조 {R.ref.nunique()}종 + ORACLE). "
          f"생성 재현 일치 비율 = {float(R.replay_ok.mean()):.4f}.")
    print("  유한한 값의 비율: " + ", ".join(f"{k} {v:.3f}" for k, v in fin.items())
          + f"; ORACLE auroc {float(np.isfinite(orc.auroc).mean()):.3f}, auc_pr {float(np.isfinite(orc.auc_pr).mean()):.3f}")
    print("  반복당 양성 칸의 비율(묶음별 최소–최대): " + ", ".join(f"{g} {r['min']:.4f}–{r['max']:.4f}" for g, r in pos.iterrows()))


def selftest():
    """새 생성기 점검. 설계 밖 seed. 탐지 지표는 계산하지 않는다."""
    rng = np.random.default_rng(987654321)
    for rho in (0.3, 0.6):
        e = noise(rng, f"AR@{rho}", (M, 2000, S, T))
        lag1 = float(np.mean(e[..., 1:] * e[..., :-1]))
        print(f"AR@{rho}: 분산 {e.var():.4f} (목표 1), 시점별 분산 {e.var(axis=(0, 1, 2)).min():.3f}–{e.var(axis=(0, 1, 2)).max():.3f}, "
              f"lag-1 상관 {lag1:.4f} (목표 {rho})")
    e = noise(rng, "HET@2", (M, 2000, S, T))
    print("HET@2: 시점별 SD " + " ".join(f"{v:.2f}" for v in e.std(axis=(0, 1, 2))))
    for place in ("U", "END", "FRONT"):
        Y, lab = inject(rng, np.zeros((20000, S, T)), f"spike1@{place}", 3.0, 0.5)
        pos = lab.sum(axis=(0, 1))
        print(f"spike1@{place}: 이상 창 비율 {lab.any(axis=(1, 2)).mean():.3f}, 시점별 이상 수 {pos.tolist()}, "
              f"더한 값의 절댓값 {np.abs(Y[lab]).min():.1f}–{np.abs(Y[lab]).max():.1f}, 부호 + 비율 {(Y[lab] > 0).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["r4-1", "r4-2"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.check:
        (check_r42 if args.group == "r4-2" else check)(args.workers)
    elif args.group:
        run(args.group, args.reps, args.workers)
    else:
        ap.error("--group, --check, --selftest 가운데 하나")


if __name__ == "__main__":
    main()
