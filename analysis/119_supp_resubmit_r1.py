# -*- coding: utf-8 -*-
"""보충 자료 S9 초안 — 재투고본 1차 심사 뒤에 더한 분석 (2026-12).

저장된 산출물만 읽는다(실험·채점을 다시 돌리지 않는다). 쓰는 파일은 하나뿐이다:
    paper/mathematics/supplementary/S9_resubmit_r1.md      (Table S54–S61)

2026-12-27 줄임 (저자 지시: 줄일 것, 묻지 않은 질문에 미리 답하는 표·문장은 넣지 않을 것)
  - 부르지 않는 표: t56 (증명 (iv) 의 한계를 수치로 다시 확인한 표), t58 (다른 점수·지표의 수치 확인).
    함수는 남겨 둔다. 심사자가 물으면 main() 에서 다시 부르면 된다.
  - t54: V_tau 보정을 시험한 열과 문장을 뺐다. t57: 단봉·쌍봉 분포 격자의 표 (b), (c) 를 뺐다
    (본문이 쓰는 두 값, Gaussian 의 가장 작은 kappa 와 쌍봉 반례는 Outcome 에 남겼다).
  - 번호: 함수 이름·점검 이름·아래 '읽는 것'은 예전 번호(S57, S59, ...)로 적혀 있다. 파일을 쓰기 직전에
    renumber() 가 최종 번호로 바꾼다: S57→S56, S59→S57, S60→S58, S61→S59, S62→S60, S63→S61.
  - 줄이기 전의 이 스크립트와 그 출력: paper/mathematics/resubmit_r1/checks_2026-12-27/
2026-12-27 본문의 R4-2 표(예전 Table 16)를 본문에서 뺀 뒤
  - 'Table 16' 을 가리키던 문구를 Section 4.8 과 이 절의 표로 바꿨다.
  - t63 에 (e) 를 더했다: 배치 조건(칸 204–209)에서 실행 전에 적어 둔 D_A (등록 계획
    doc/registered/R4/실험R4-2_계획.md 의 표를 읽는다)와 관측값. 본문 표에만 있던 값이다.
2026-12-27 칸별 결과표를 PDF 에서 뺌 (저자 결정: 저장소의 CSV 로만 두고 판정표와 요약은 남긴다)
  - t61 (R4-1): 칸별 표 (c)–(e) 와 점 목록 (f)–(h) 를 찍지 않는다. 남는 것은 실행 전 상수 (a), 규칙 (b), Outcome.
    (f)–(h) 의 정의는 Outcome 의 해당 문장으로 옮겼다. 설계 표기의 풀이는 뺐다(Table S62 는 Table S47 을 가리킨다).
  - t63 (R4-2): 점 목록 (b)–(d) 를 찍지 않는다. 남는 것은 규칙 (a), 실행 전 값과 관측값 (예전 (e), 이제 (b)), Outcome.
  - 칸별 값이 있는 곳: analysis/out/106_r4_1_points.csv, 107_r4_2_points.csv (등록한 판정 스크립트의 출력).
    이 스크립트는 그 두 파일에 뺀 표의 값이 있는지 점검만 한다. 새 CSV 는 만들지 않는다.
  - 되살리려면: paper/mathematics/resubmit_r1/checks_2026-12-27/119_supp_resubmit_r1_before_csv_only.py
2026-12-28 Table S59·S61 의 캡션이 가리키는 파일 이름 넷에서 백틱을 뺐다 (S8 의 Table S53 과 같은 꼴).
  변환기(70_supp2tex.py)가 백틱 안의 analysis/... 경로를 "the project code"로 바꾸기 때문이다. 글은 그대로다.
형식은 analysis/95_supp_resubmit.py (S8) 를 따른다: 표 제목 한 줄, 빈 줄, 표 블록들, 'Outcome.' 문단.
변환기(analysis/70_supp2tex.py)의 제약: '### ' 제목 없음, 표 블록마다 번호가 차례로 붙음, 한글이 남으면 안 됨,
7열 이하는 쪽을 넘는 longtable, 8열 이상은 한 쪽짜리 표(12열 이상은 가로).
끝에서 표의 숫자를 저장된 산출물과 원고(draft_v12)에 인쇄된 값에 대조한다. 하나라도 어긋나면 종료 코드 1.

읽는 것
  analysis/out/101_lambda_uncertainty.txt                                   -> S54
  results/resubmit_r1/E1_huber_cap/ (csv, summary.txt, objective/)           -> S55
  analysis/out/116_thm1_proof_bounds.csv, 116_thm1_proof_bounds_summary.csv  -> S56
  analysis/out/99_theorem1_scope_check.txt, 100_kappa_sign_check.txt         -> S57, S58
  results/resubmit_r1/D1_loss_auroc/summary.csv, class_regression_common_origin.txt -> S59
  (S60 은 등록 기록의 사실을 글로 적은 표다: doc/registered/R4/, doc/R4_등록_지문.md)
  analysis/out/103_r4_predictions.json, 106_r4_1_points.csv, 106_r4_1_judge.md,
  results/expR4/r4-1/{metrics.parquet, design.json}, results/expR1/sim/contrasts.csv -> S61, S62
  analysis/out/107_r4_2_judge.md, 107_r4_2_points.csv, results/expR4/r4-2/design.json -> S63
  paper/mathematics/resubmit_r1/줄인_문안.md  (S61 의 Outcome 끝에 붙는 주석이 저자가 정한 문안과 같은지 대조만 한다)
사용법  python analysis/119_supp_resubmit_r1.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
AO = ROOT / "analysis/out"
E1 = ROOT / "results/resubmit_r1/E1_huber_cap"
D1 = ROOT / "results/resubmit_r1/D1_loss_auroc"
R4 = ROOT / "results/expR4"
OUT = ROOT / "paper/mathematics/supplementary/S9_resubmit_r1.md"
DRAFT = ROOT / "paper/mathematics/draft/draft_v12.md"

MINUS = "\u2212"
DASH = "\u2014"
REFS = ["CG", "CF", "CI", "CMI", "NM", "NMed", "PS", "PS1", "PSH", "PS1H"]
CHK = []
NOTES = []                                                          # 실패는 아니지만 보고에 적을 것


# ------------------------------------------------------------------ 도구
def read(p):
    return Path(p).read_text(encoding="utf-8")


def check(name, cond, detail=""):
    CHK.append((name, bool(cond), str(detail)))


def sg(x, d=4):
    return f"{x:+.{d}f}".replace("-", MINUS)


def un(x, d=4):
    return f"{x:.{d}f}".replace("-", MINUS)


def pc(x, d=0):
    """비율 -> 퍼센트 문자열, 반올림은 사사오입 (52.5 % -> 53; format 의 은행가 반올림을 피한다)"""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(round(100 * x, 8))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def mn(s):
    """문자열 숫자의 ASCII 빼기 부호를 U+2212 로"""
    return str(s).replace("-", MINUS)


def sci(x, d=1):
    if x == 0:
        return "0"
    mant, ex = f"{x:.{d}e}".split("e")
    return "$" + mant + r"\times10^{" + str(int(ex)) + "}$"


def tb(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        assert len(r) == len(head), (head, r)
        cells = [str(c) for c in r]
        assert not any("|" in c for c in cells), cells
        out.append("| " + " | ".join(cells) + " |")
    return out + [""]


def md_tables(path):
    """마크다운 표를 모두 읽는다: (머리 줄 번호, 머리, 행들)"""
    lines = read(path).splitlines()
    res, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|") and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            split = lambda ln: [c.strip() for c in ln.strip().strip("|").split("|")]
            head, rows, j = split(lines[i]), [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(split(lines[j]))
                j += 1
            res.append((i, head, rows))
            i = j
        else:
            i += 1
    return res


def find_table(tables, *keys, nth=0):
    hit = [t for t in tables if all(any(k == h or k in h for h in t[1]) for k in keys)]
    assert len(hit) > nth, (keys, len(hit))
    return hit[nth]


def fnum(s):
    return float(str(s).replace("%", "").replace(MINUS, "-"))


# ------------------------------------------------------------------ S54 평활모수의 불확실성
def parse_101():
    blocks, cur = {}, None
    for ln in read(AO / "101_lambda_uncertainty.txt").splitlines():
        m = re.match(r"^\(([A-D])\) ", ln)
        if m:
            cur = m.group(1)
            blocks[cur] = {}
            continue
        if cur and re.match(r"^\s*(3|5|10|20)\s+0\.[0357]\s", ln):
            t = ln.replace("[", " ").replace("]", " ").replace(",", " ").replace("/", " / ").split()
            blocks[cur][(int(t[0]), t[1])] = t[2:]
    return blocks


def t54(L):
    B = parse_101()
    keys = [(N, r) for N in (3, 5, 10, 20) for r in ("0.0", "0.3", "0.5", "0.7")]
    assert all(list(B[k].keys()) == keys for k in "ABCD"), {k: len(B[k]) for k in B}
    ra, rb, rc = [], [], []
    obs, emp, eve, c1, vt, cv, corr, c2o, medv, sd2, fixed, bound = ({} for _ in range(12))
    for k in keys:
        a, b, c, d = B["A"][k], B["B"][k], B["C"][k], B["D"][k]
        assert len(a) in (8, 10) and len(b) == 8 and len(c) == 12 and len(d) == 7, (k, len(a), len(b), len(c), len(d))
        has_e = len(a) == 10
        obs[k], fixed[k] = float(a[3]), float(a[-1])
        if has_e:
            emp[k] = float(a[6])
        eve[k], c1[k], vt[k], cv[k] = float(b[5]), float(c[0]), float(d[0]), float(d[1])
        corr[k], c2o[k], medv[k], sd2[k], bound[k] = float(c[8]), float(c[4]), float(c[10]), float(c[11]), float(b[2])
        N, r = k
        ra.append([N, r, f"{a[0]} / {a[2]}", b[0], b[1], f"{a[3]} [{a[4]}, {a[5]}]", f"{a[6]} [{a[7]}, {a[8]}]" if has_e else DASH])
        rb.append([N, r, d[0], mn(d[1]), mn(d[2]), c[0], f"{b[3]} / {b[4]} ({b[5]})"])
    L += [r"**Table S54.** Smoothing parameter uncertainty (main text Remark 3(iii)); post hoc, not registered. Design of Remark 3(i), extended: one row with $T=12$ steps, $K=T$ basis functions and the second-order penalty; the smooth profile (L1) and Gaussian noise with $\sigma=1$ of the simulation of Section 4.8; $N$ training windows; every cell removed independently with probability $r$; 40 observation patterns (masks) and 1000 noise draws per condition. For each draw $\hat\lambda$ is the REML choice and $\hat\tau=\log\hat\lambda$; $\tau_0$ is the mean of $\hat\tau$ over the draws of a mask and $\lambda_0=e^{\tau_0}$. Variances are over the draws, with the profile and the mask fixed. A step is empty when the mask leaves it without an observation in every training window; the count is over the 40 masks × 12 steps. (a) Ratio of the empirical variance of $\hat m_t(\hat\lambda)$ to the fixed-$\lambda$ variance of Proposition 4(1), evaluated at $\hat\lambda$ and averaged over the draws: median and quartiles over masks and steps; median $\hat\lambda$ and SD of $\hat\tau$ are medians over masks. (b) The terms of the expansion of Remark 3(iii), each divided by $\mathrm{Var}\,\hat m_t(\lambda_0)$ from Proposition 4(1): the variance term $\mathrm{Var}\{\xi_t(\hat\tau-\tau_0)\}$, twice the covariance, and the empirical excess $\mathrm{Var}\,\hat m_t(\hat\lambda)/\mathrm{Var}\,\hat m_t(\lambda_0)-1$ (medians over masks and steps); sixth column: variance of the first-order expansion $\hat m_t(\lambda_0)+\xi_t(\hat\tau-\tau_0)$ divided by the empirical variance (median); last column: $\mathbb{E}V_e$ with the REML choice (mean over masks) against the fixed-$\lambda$ formula evaluated at $\hat\lambda$, with their ratio.", ""]
    L += tb(["(a) $N$", "$r$", "Steps observed / empty", r"Median $\hat\lambda$", r"SD of $\hat\tau$", "Observed steps: ratio [quartiles]", "Empty steps: ratio [quartiles]"], ra)
    L += tb(["(b) $N$", "$r$", "Variance term", "Twice the covariance", "Empirical excess", "Expansion / empirical", r"$\mathbb{E}V_e$: REML / formula (ratio)"], rb)
    n_cov = sum(cv[k] > vt[k] for k in keys)
    n_v = sum(medv[k] > sd2[k] for k in keys)
    fac = max(medv[k] / sd2[k] for k in keys)
    ten = [k for k in keys if k[0] >= 10]
    exc = {k: float(B["B"][k][3]) - float(B["B"][k][4]) for k in keys}                  # E V_e (REML) - 식 (lambda-hat 에서)
    exc_small = max(exc[k] for k in keys if k[0] >= 10 and k[1] != "0.7")
    L += ["Outcome. As a check of the formula itself, with $\\lambda$ fixed at $\\lambda_0$ the ratio of the empirical variance to Proposition 4(1) is "
          + f"{min(fixed.values()):.3f}–{max(fixed.values()):.3f} (median over masks and steps) in the 16 conditions. With the REML choice the ratio of (a) is {min(obs.values()):.2f}–{max(obs.values()):.2f} at observed steps "
          + f"and {min(emp.values()):.2f}–{max(emp.values()):.2f} at empty steps. The first-order expansion reproduces the empirical variance within 1 % with five or more windows, "
          + f"except at five windows and 70 % loss ({100 * (c1[(5, '0.7')] - 1):.0f} %), and within 7 % with three windows. Twice the covariance is "
          + f"{100 * min(cv.values()):.0f}–{100 * max(cv.values()):.0f} % of $\\mathrm{{Var}}\\,\\hat m_t(\\lambda_0)$ and the variance term {100 * min(vt.values()):.1f}–{100 * max(vt.values()):.0f} %; "
          + f"the covariance is the larger of the two in {n_cov} of the 16 conditions. $\\mathbb{{E}}V_e$ exceeds the fixed-$\\lambda$ formula by a factor of {min(eve.values()):.2f}–{max(eve.values()):.2f}; with ten or more windows and at most 50 % loss the excess is at most {exc_small:.4f}, which by Theorem 1 is an AUROC change below 0.001 ($\\kappa=-0.175$ for Gaussian noise and $\\Delta=2$). "
          + f"The selected $\\hat\\lambda$ was at a bound of the search interval in at most {100 * max(bound.values()):.1f} % of the draws.", ""]
    # 원고 Remark 3(iii) 의 값
    r2 = lambda d: (round(min(d.values()), 2), round(max(d.values()), 2))
    check("S54 observed 1.03-1.18", r2(obs) == (1.03, 1.18), r2(obs))
    check("S54 empty 1.14-1.26", r2(emp) == (1.14, 1.26), r2(emp))
    raw = pd.read_csv(AO / "101_lambda_uncertainty.csv")               # 자릿수를 줄이지 않은 값 (3자리로 찍힌 1.105 는 1.10545)
    raw = raw[~raw["empty"].astype(bool)]
    med = (raw.var_emp / raw.var_plug).groupby([raw.N, raw.r.round(1)]).median()
    check("S54 the printed ratios equal the full-precision file", all(abs(med[(k[0], float(k[1]))] - obs[k]) < 6e-4 for k in keys), {k: float(med[(k[0], float(k[1]))]) for k in keys})
    check("S54 observed N=20 1.03-1.07, N=3 1.11-1.18",
          (round(float(med[20].min()), 2), round(float(med[20].max()), 2), round(float(med[3].min()), 2), round(float(med[3].max()), 2)) == (1.03, 1.07, 1.11, 1.18),
          (float(med[20].min()), float(med[20].max()), float(med[3].min()), float(med[3].max())))
    check("S54 covariance 3-14 %, variance 0.4-23 %", (round(100 * min(cv.values())), round(100 * max(cv.values())), round(100 * min(vt.values()), 1), round(100 * max(vt.values()))) == (3, 14, 0.4, 23))
    check("S54 covariance larger in 14 of 16", n_cov == 14, n_cov)
    check("S54 E V_e 1.03-1.08", r2(eve) == (1.03, 1.08), r2(eve))
    check("S54 expansion within 1 % (N >= 5 except N 5 r 0.7), 4 %, 7 %",
          all(abs(c1[k] - 1) <= 0.0105 for k in keys if k[0] >= 5 and k != (5, "0.7")) and round(100 * (c1[(5, "0.7")] - 1)) == 4 and all(abs(c1[k] - 1) <= 0.07 for k in keys if k[0] == 3),
          {k: c1[k] for k in keys})
    check("S54 AUROC change below 0.001 with ten or more windows and at most 50 % loss (kappa -0.175); not so at ten windows and 70 % loss",
          0.175 * exc_small < 0.001 and 0.175 * exc[(10, "0.7")] > 0.001, (exc_small, exc[(10, "0.7")]))
    check("S54 fixed-lambda check 0.995-1.007", (round(min(fixed.values()), 3), round(max(fixed.values()), 3)) == (0.995, 1.007), (min(fixed.values()), max(fixed.values())))


# ------------------------------------------------------------------ S55 Huber 외부 반복 상한
E1_ROW = re.compile(r"^\s+(\S.*?)\s{2,}([+-]?\d\.\d{4})\s+([+-]?\d\.\d{4})\s+([+-]?\d\.\d{4})\s+([+-]?\d\.\d{4})(?:\s+(\S.*\S))?\s*$")


def parse_e1_summary():
    sec, on, rows = None, False, {"D6": [], "HYMN": [], "Simulation": []}
    for ln in read(E1 / "summary.txt").splitlines():
        if ln.startswith("== "):
            sec = next((k for k in rows if ln.startswith("== " + k)), None)
            on = False
            continue
        if sec is None:
            continue
        if "cap 5    cap 10   cap 20   cap 50" in ln:
            on = True
            continue
        s = ln.strip()
        if on and (s.startswith("convergence:") or s.startswith("mean AUC-PR by cell")):
            on = False
            continue
        if on:
            m = E1_ROW.match(ln)
            if m:
                rows[sec].append((m.group(1), [float(m.group(i)) for i in range(2, 6)], m.group(6) or ""))
    return rows


def lab55(s, sec=""):
    if sec == "HYMN":                                                  # 본문 표 13 의 행 이름으로
        if s.startswith("70 % loss, complete, main:"):
            s = "complete, main, 70 % training-cell loss:" + s[len("70 % loss, complete, main:"):]
        elif s.startswith("excluded, "):
            s = "outlier-excluded, " + s[len("excluded, "):]
    s = s.replace("SD, ", "SD standardisation, ").replace(", x3:", ", ×3:").replace(" - ", f" {MINUS} ").replace("NMed", "node median")
    s = s.replace("(t3)", "($t_3$)").replace(", t3)", ", $t_3$)")
    return s[0].upper() + s[1:]


def n4(n):
    """개수: 네 자리까지는 쉼표 없이, 다섯 자리부터 쉼표 (본문의 3840, 21,600 과 같게)"""
    return f"{n:,}" if n >= 10000 else str(n)


def t55(L):
    f6, fh, fs, sy = (pd.read_csv(E1 / n) for n in ("d6_fits.csv", "hymn_fits.csv", "sim_fits.csv", "synthetic.csv"))
    o6, oh, osim, osy = (pd.read_csv(E1 / "objective" / f"{n}_objective.csv") for n in ("d6", "hymn", "sim", "synthetic"))
    m6, mh, ms = (pd.read_csv(E1 / n) for n in ("d6_metrics.csv", "hymn_metrics.csv", "sim_metrics.csv"))
    f6["excl"] = f6.excl.astype(bool)
    u6 = f6[~f6.excl]
    x6 = f6[f6.excl]
    q = lambda s: (float(s.median()), float(s.quantile(.95)), float(s.max()))
    check("S55 D6 fits: the two evaluations use the same fits", np.allclose(q(u6[u6.cap == 50].d5_orig), q(x6[x6.cap == 50].d5_orig)) and len(u6) == len(x6))
    caps = (5, 10, 20, 50)
    ra, share = [], {}

    def add_a(key, name, df):
        n = int((df.cap == 5).sum())
        assert all(int((df.cap == c).sum()) == n for c in caps), (key, n)
        sh = [float(df[df.cap == c].tol_stop.mean()) for c in caps]
        it = df[df.cap == 50].outer
        share[key] = dict(n=n, sh=sh, itmax=int(it.max()), stop5=int(df[df.cap == 5].tol_stop.sum()))
        ra.append([name, n4(n)] + [f"{x:.3f}" for x in sh] + [f"{it.median():g} / {int(it.max())}"])

    for do, nm in ((1, "first-order penalty (PS1H)"), (2, "second-order penalty (PSH)")):
        for small, sz in ((False, "full training"), (True, "training 1/10")):
            add_a(("d6", do, small), f"D6, {nm}, {sz}", u6[(u6.dorder == do) & ((u6.n_win <= 2) == small)])
    for do, nm in ((1, "first-order penalty (PS1H)"), (2, "second-order penalty (PSH)")):
        add_a(("hymn", do), f"HYMN, {nm}", fh[fh.dorder == do])
    for do, nm in ((1, "first-order penalty (PS1H)"), (2, "second-order penalty (PSH)")):
        add_a(("sim", do), f"Simulation, nine design cells, {nm}", fs[fs.dorder == do])
    add_a(("syn",), "Synthetic check of Remark 4, seeds 0–199", sy)
    add_a(("d6all",), "D6, all fits", u6)
    add_a(("hymnall",), "HYMN, all fits", fh)
    add_a(("simall",), "Simulation, all fits", fs)
    ra_all = ra[-3:]
    ra[:] = ra[:-3]

    rb, ob = [], {}

    def add_b(key, name, o, f, dcol, unit, far=None):
        # o: 목적함수 기록, f: 상한 50 의 적합 기록 (같은 순서; 아래 assert 로 확인)
        assert len(o) == len(f), key
        if far is not None:                                             # 적합별로 짝지어 쓰는 값은 순서가 같을 때만
            assert np.allclose(o.lam_stop.to_numpy(), f.lam.to_numpy(), rtol=1e-9) and np.array_equal(o.n_iter.to_numpy(), f.outer.to_numpy()), key
        ch = ((o.loss_stop + o.pen_stop) / (o.loss_5 + o.pen_5) - 1).abs().to_numpy()
        lam = np.log10(o.lam_stop / o.lam_5).abs().to_numpy()
        dist = f[dcol].to_numpy()
        ob[key] = dict(n=len(o), reached=float(o.tol_stop.mean()), gt1=float((ch > 0.01).mean()), mx=float(ch.max()), lam10=float((lam > 1).mean()), itmax=int(o.n_iter.max()),
                       med=float(np.median(dist)), far=None if far is None else int((dist > far).sum()),
                       near_lam=None if far is None else float((dist[lam > 1] < 0.01).mean()))
        mx = f"{100 * ch.max():.1f} %" if ch.max() < 1 else f"{100 * ch.max():.0f} %"
        a, b, c = (float(np.median(dist)), float(np.quantile(dist, .95)), float(dist.max()))
        rb.append([name, n4(len(o)), f"{o.tol_stop.mean():.3f}", f"{(ch > 0.01).mean():.3f}", mx, f"{(lam > 1).mean():.3f}", f"{a:.4f} / {b:.4f} / {c:.4f} {unit}"])

    c50 = u6[u6.cap == 50].reset_index(drop=True)
    o6 = o6.reset_index(drop=True)
    assert len(o6) == len(c50) == 3840, (len(o6), len(c50))
    add_b("d6", "D6, all fits", o6, c50, "d5_orig", "m", far=1.0)
    add_b("d6full", "D6, full training", o6[o6.n_win > 2], c50[c50.n_win > 2], "d5_orig", "m", far=1.0)
    add_b("d6tenth", "D6, training 1/10", o6[o6.n_win <= 2], c50[c50.n_win <= 2], "d5_orig", "m", far=1.0)
    add_b("hymn", "HYMN", oh, fh[fh.cap == 50], "d5_orig", "m", far=1.0)
    add_b("sim", "Simulation, nine design cells", osim, fs[fs.cap == 50], "d5_abs", "(standardised)")
    add_b("syn", "Synthetic check, seeds 0–199", osy, sy[sy.cap == 50], "d5_abs", "(data units)")

    P = parse_e1_summary()
    assert [len(P[k]) for k in ("D6", "HYMN", "Simulation")] == [18, 17, 6], {k: len(v) for k, v in P.items()}
    main6 = m6[m6.scenario.isin(["SC1", "SC2", "SC3"]) & m6.excl.astype(bool) & (m6.cond == "f0.1")]
    tenth = {mod: [float(main6[(main6.model == mod) & (main6.cap == c)].auc_pr.mean()) for c in caps] for mod in ("PSH", "PS1H")}
    stored = dict((lab, vals) for lab, vals, _ in P["D6"])["excluded, main, training 1/10: PS1H AUC-PR"]
    check("S55 training 1/10 PS1H from the metrics file equals the summary line", np.allclose(tenth["PS1H"], stored, atol=5e-5), (tenth["PS1H"], stored))
    rc = []
    for sec in ("D6", "HYMN", "Simulation"):
        for lab, vals, ver in P[sec]:
            if lab == "excluded, main, training 1/10: PS1H AUC-PR":
                rc.append([sec, "Excluded, main, training 1/10: PSH AUC-PR"] + [f"{v:.4f}" for v in tenth["PSH"]] + [DASH])
            signed = " - " in lab
            rc.append([sec, lab55(lab, sec)] + [(sg(v) if signed else f"{v:.4f}") for v in vals] + [ver if ver else DASH])
    full = m6[m6.cond == "full"].copy()
    full["size"] = np.where(full.scenario.str.endswith("x3"), "x3", "main")
    t = full.groupby(["excl", "size", "model", "cap"]).auc_pr.mean().unstack("cap")
    d6chg = float(t.sub(t[5], axis=0).abs().max().max())
    t = mh.groupby(["cond", "size", "eval", "ref", "cap"]).auc_pr.mean().unstack("cap")
    hchg = float(t.sub(t[5], axis=0).abs().max().max())
    t = ms.groupby(["cell", "ref", "cap"]).auc_pr.mean().unstack("cap")
    schg = float(t.sub(t[5], axis=0).abs().max().max())

    L += [r"**Table S55.** Sensitivity of the Huber results to the cap on the outer iterations (main text Remark 4 and Table 11); post hoc. In the registered runs the Huber fit stops after at most five outer iterations; between iterations the scale (MAD) and $\lambda$ (SAP) are re-estimated, and the stopping criterion is a largest weight change below $10^{-3}$ (Huber constant 1.345). The Huber fits behind the reported robustness improvements were repeated with caps of 10, 20 and 50: D6 (Tables 11 and 12; 3840 fits), HYMN (Table 13; 384 fits), the nine simulation cells behind the Huber contrasts of Section 4.8 (the 100 replicates of the registered run; 21,600 fits) and the synthetic check of Remark 4 (seeds 0–199; seeds 0–4 are the runs of the main text). The other Huber fits of the paper were not repeated: those on clean D1 and D2 (Section 4.6), on the Wi-Fi data (Section 4.7) and in the positioning check (Section 4.9), those of the other simulation cells, the additional replicates of R4-1, and R4-2. For D6 and HYMN the refitted references were scored again on the test split; nothing was selected or changed with these values. With the cap of five the stored values were reproduced without any difference. (a) Share of fits that met the stopping criterion, by cap, and the number of outer iterations used with the cap of 50. For D6, full training denotes the fits with more than two training windows per node and training 1/10 those with at most two. (b) The state at the stop with the cap of 50 against the state after five iterations: share of fits that met the criterion; share of fits whose objective $J_H$ (Huber loss plus penalty, with the scale and $\lambda$ of each state) differs by more than 1 %; largest relative difference of $J_H$ over the fits; share of fits whose $\lambda$ differs by more than a factor of ten; and the distance between the two fitted surfaces of a fit, taken as the largest absolute difference over all its cells (median / 95 % point / maximum over the fits; metres for D6 and HYMN; for the simulation in the standardised units of the fit, in which one noise SD is about 0.34; for the synthetic check in data units, noise SD 0.1). (c) Reported values and contrasts by cap, with the row labels of Tables 11 and 13 (test AUC-PR unless stated; SD standardisation on D6 and Complete on HYMN are the registered evaluations, Excluded on D6 and Outlier-excluded on HYMN the exploratory outlier-free evaluations; main and ×3 are the injection sizes; CMI = cellwise median with interpolation), with the verdict by the registered tolerance at each cap (D6 0.0171, HYMN 0.0178, simulation $\max(0.01,2\,\mathrm{SE})$).", ""]
    L += tb(["(a) Data and fits", "Fits", "Cap 5", "Cap 10", "Cap 20", "Cap 50", "Iterations with cap 50: median / maximum"], ra + ra_all)
    L += tb(["(b) Data", "Fits", "Criterion met", "$J_H$ differs by more than 1 %", "Largest difference of $J_H$", r"$\lambda$ differs by more than a factor of 10", "Distance between the surfaces: median / 95 % / maximum"], rb)
    L += tb(["(c) Data", "Value or contrast", "Cap 5", "Cap 10", "Cap 20", "Cap 50", "Verdict at caps 5 / 10 / 20 / 50"], rc)
    L += ["Outcome. With the cap of five the criterion was met in "
          + f"{share[('d6all',)]['stop5']} of {n4(share[('d6all',)]['n'])} fits on D6, in {pc(share[('hymnall',)]['sh'][0])} % of the fits on HYMN, in {pc(share[('simall',)]['sh'][0])} % of the simulation fits and in none of the synthetic check. "
          + f"With the cap of 50 it was met in every fit of the synthetic check and of the simulation (after at most {share[('syn',)]['itmax']} and {share[('simall',)]['itmax']} iterations), in {pc(share[('hymnall',)]['sh'][3])} % of the fits on HYMN and, on D6 with the full training data, "
          + f"in {pc(share[('d6', 1, False)]['sh'][3], 1)} % of the first-order and {pc(share[('d6', 2, False)]['sh'][3])} % of the second-order fits ({pc(share[('d6', 1, True)]['sh'][3])} % and {pc(share[('d6', 2, True)]['sh'][3])} % with the training data reduced to one tenth). "
          + f"The largest change of a mean AUC-PR over all conditions was {schg:.5f} in the simulation, {hchg:.4f} on HYMN and {d6chg:.4f} on D6 with the full training data; with the training data reduced to one tenth the two outlier-excluded values of the Huber variants rose from {tenth['PSH'][0]:.3f} and {tenth['PS1H'][0]:.3f} to {tenth['PSH'][3]:.3f} and {tenth['PS1H'][3]:.3f}. "
          + "No verdict changed at any cap. One contrast that is within the tolerance changed sign (HYMN with 70 % training-cell loss, PS1H − node median: "
          + f"{sg(dict((a, b) for a, b, _ in P['HYMN'])['70 % loss, complete, main: PS1H - NMed'][0])} with the cap of five, {sg(dict((a, b) for a, b, _ in P['HYMN'])['70 % loss, complete, main: PS1H - NMed'][3])} with the cap of 50). "
          + f"On D6 with the full training data the objective differed by more than 1 % in {pc(ob['d6full']['gt1'])} % of the fits and $\\lambda$ by more than a factor of ten in {pc(ob['d6full']['lam10'])} %, while the median distance between the two surfaces was {ob['d6full']['med']:.4f} m and the mean AUC-PR moved by at most {d6chg:.4f}; "
          + f"in {pc(ob['d6full']['near_lam'])} % of the fits whose $\\lambda$ differed by more than a factor of ten the two surfaces were within 0.01 m of each other. "
          + f"In a small share of the fits the surfaces themselves differed by more than 1 m ({ob['d6full']['far']} of {n4(ob['d6full']['n'])} on D6 with the full training data, {ob['d6tenth']['far']} of {n4(ob['d6tenth']['n'])} with the training data reduced to one tenth, {ob['hymn']['far']} of {n4(ob['hymn']['n'])} on HYMN); these fits are included in the means and verdicts of (c). "
          + "The values and verdicts in the main text are those of the cap of five.", ""]
    check("S55 surfaces more than 1 m apart: 12 of 960, 274 of 2880, 16 of 384", (ob["d6full"]["far"], ob["d6full"]["n"], ob["d6tenth"]["far"], ob["d6tenth"]["n"], ob["hymn"]["far"], ob["hymn"]["n"]) == (12, 960, 274, 2880, 16, 384),
          (ob["d6full"]["far"], ob["d6tenth"]["far"], ob["hymn"]["far"]))
    check("S55 cap 5: 1 of 3840 on D6", share[("d6all",)]["stop5"] == 1 and share[("d6all",)]["n"] == 3840, share[("d6all",)])
    check("S55 cap 5: HYMN 3 %, simulation 16 %, synthetic none", (round(100 * share[("hymnall",)]["sh"][0]), round(100 * share[("simall",)]["sh"][0]), share[("syn",)]["stop5"]) == (3, 16, 0))
    check("S55 cap 50: synthetic and simulation all, at most 9 and 21 iterations", share[("syn",)]["sh"][3] == 1.0 and share[("simall",)]["sh"][3] == 1.0 and (share[("syn",)]["itmax"], share[("simall",)]["itmax"]) == (9, 21))
    check("S55 objective: synthetic < 0.3 %, simulation < 1.7 %", ob["syn"]["mx"] < 0.003 and ob["sim"]["mx"] < 0.017, (ob["syn"]["mx"], ob["sim"]["mx"]))
    check("S55 simulation mean AUC-PR within 0.00002", schg < 0.00002, schg)
    check("S55 HYMN: 99 % met, 16 % objective, AUC-PR 0.0011", (round(100 * share[("hymnall",)]["sh"][3]), round(100 * ob["hymn"]["gt1"]), round(hchg, 4)) == (99, 16, 0.0011), (share[("hymnall",)]["sh"][3], ob["hymn"]["gt1"], hchg))
    check("S55 D6 full: 99.6 % and 89 % met, AUC-PR 0.0016, 16 % objective, 45 % lambda",
          (round(100 * share[("d6", 1, False)]["sh"][3], 1), round(100 * share[("d6", 2, False)]["sh"][3]), round(d6chg, 4), round(100 * ob["d6full"]["gt1"]), round(100 * ob["d6full"]["lam10"])) == (99.6, 89, 0.0016, 16, 45))
    check("S55 D6 training 1/10: 95 % and 53 % met (52.5 % exactly: 756 of 1440)", (pc(share[("d6", 1, True)]["sh"][3]), pc(share[("d6", 2, True)]["sh"][3])) == ("95", "53"),
          (share[("d6", 1, True)]["sh"][3], share[("d6", 2, True)]["sh"][3]))
    check("S55 Table 11 dagger: 0.266/0.387 -> 0.292/0.409", (round(tenth["PSH"][0], 3), round(tenth["PS1H"][0], 3), round(tenth["PSH"][3], 3), round(tenth["PS1H"][3], 3)) == (0.266, 0.387, 0.292, 0.409), tenth)


# ------------------------------------------------------------------ S56 증명 (iv) 의 한계
LAW = {"G": "Gaussian", "T3": "$t_3$, scaled", "CN": "Contaminated normal"}
LAW_MID = {"G": "Gaussian", "T3": "$t_3$", "CN": "contaminated normal"}            # 문장 가운데에 쓸 때


def t56(L):
    s = pd.read_csv(AO / "116_thm1_proof_bounds_summary.csv")
    b = pd.read_csv(AO / "116_thm1_proof_bounds.csv")
    assert len(s) == 9 and len(b) == 135, (len(s), len(b))
    ra = [[LAW[r.law], f"{r.Delta:g}", f"{r.Phi0:.6f}", un(r.kappa, 6), un(r.kappa_from_psi, 6), sci(r.kappa_from_psi - r.kappa)] for r in s.itertuples()]
    rb = [[LAW[r.law], f"{r.Delta:g}", f"{r.max_ratio_B1:.4f}", f"{r.max_ratio_B2:.4f}", f"{r.max_ratio_B3:.4f}", f"{r.max_ratio_R1:.4f}", f"{r.max_ratio_R2:.4f}"] for r in s.itertuples()]
    g = b[(b.law == "G") & (b.Delta == 2)].copy()
    assert len(g) == 15
    check("S56 remainder = Phi(e) - Phi(0) - kappa V_e", np.allclose(b.remainder, b.Phi_e - b.Phi0 - b.kappa_V_e, atol=2e-9, rtol=0), float((b.remainder - (b.Phi_e - b.Phi0 - b.kappa_V_e)).abs().max()))
    pat = {"spread": "spread", "one-step": "one step", "random": "random"}
    rc = [[pat[r.pattern], f"{r.V_e:g}", f"{r.max_abs_d:.4f}", un(r.Phi_e - r.Phi0, 6), un(r.kappa_V_e, 6), sci(r.remainder, 2), f"{r.ratio_R1:.4f}"] for r in g.itertuples()]
    dens = s.drop_duplicates("law")
    dtxt = "; ".join(f"{LAW_MID[r.law]} {r.sup_f1:.4f}, {r.sup_f2:.4f}, {r.l1_f2:.4f}" for r in dens.itertuples())
    worst = float(b[["ratio_B1", "ratio_B2", "ratio_B3", "ratio_R1", "ratio_R2"]].max().max())
    kd = float((s.kappa_from_psi - s.kappa).abs().max())
    L += [r"**Table S56.** Theorem 1: the constant $\kappa$, the bounds of step (iv) of the proof and the remainder against direct numerical integration (main text Section 3.6, pairwise representation); no simulation is involved. $T=12$; noise laws as scaled in the simulation of Section 4.8 (Gaussian $N(0,1)$; $t_3$ multiplied by 0.6745/0.7649; contaminated normal $0.95N(0,1)+0.05N(0,100)$); anomaly sizes $\Delta=1,2,3$. Three shapes of the centred error $d$ (one sine cycle over the row, called spread; all of the error at one step; one Gaussian draw, called random), each scaled to $V_e$ = 0.0025, 0.01, 0.04, 0.16 and 1, give 15 cases per law and size. The constants of the bounds, $\sup|f'|$, $\sup|f''|$ and $\|f''\|_1$, are: " + dtxt + r". (a) $\Phi(0)$, $\kappa$ from the formula of Theorem 1, and $\tfrac12(\psi_{aa}+\psi_{bb})(0,0)$ by central differences of the pairwise function $\psi$. (b) Largest ratio of value to bound over the 15 cases, for the three bounds of step (iv) and the two forms of the remainder bound: B1, $\sup_s|h_0(s)|$ against $\sup|f'|\,V_e$; B2, $\int|h_1'|$ against $\tfrac12\|f''\|_1V_e$; B3, $|\int h_0\,dh_1|$ against $\tfrac12\sup|f'|\,\|f''\|_1V_e^{2}$; R1, $|\Phi(e)-\Phi(0)-\kappa V_e|$ against $\tfrac23\sup|f''|\,T^{-1}\sum_t|d_t|^{3}+\tfrac12\sup|f'|\,\|f''\|_1V_e^{2}$; R2, the same against the bound with $\max_t|d_t|\,V_e$ in place of $T^{-1}\sum_t|d_t|^{3}$. A ratio of at most 1 means that the bound holds. (c) The 15 cases for Gaussian noise and $\Delta=2$.", ""]
    L += tb(["(a) Noise law", r"$\Delta$", r"$\Phi(0)$", r"$\kappa$, formula", r"$\tfrac12(\psi_{aa}+\psi_{bb})(0,0)$", "Difference"], ra)
    L += tb(["(b) Noise law", r"$\Delta$", "B1", "B2", "B3", "R1", "R2"], rb)
    L += tb(["(c) Error shape", "$V_e$", r"$\max_t\lvert d_t\rvert$", r"$\Phi(e)-\Phi(0)$", r"$\kappa V_e$", "Remainder", "Remainder / bound R1"], rc)
    top = b.loc[b[["ratio_B1", "ratio_B2", "ratio_B3", "ratio_R1", "ratio_R2"]].max(axis=1).idxmax()]
    top_is_b1 = bool(top.ratio_B1 == worst and top.V_e == b.V_e.min())
    r1max = float(b.ratio_R1.max())
    L += [f"Outcome. All 135 cases satisfy all five bounds. The largest ratio of value to bound is {worst:.4f}, for the bound on $\\sup_s|h_0(s)|$ at the smallest $V_e$, where that bound is nearly attained. The two computations of $\\kappa$ differ by at most {sci(kd)}. "
          + f"The remainder is at most {np.ceil(100 * r1max) / 100:.2f} of its bound R1 in every case, so the remainder bound is not sharp.", ""]
    check("S56 all bounds hold, largest ratio 0.9994 (B1 at the smallest V_e)", worst <= 1.0 and round(worst, 4) == 0.9994 and top_is_b1, (worst, top.law, top.Delta, top.pattern, top.V_e))
    check("S56 kappa by two computations within 5e-6", kd < 5e-6, kd)
    check("S56 summary file agrees with the case file", abs(r1max - float(s.max_ratio_R1.max())) < 1e-9, (r1max, float(s.max_ratio_R1.max())))


# ------------------------------------------------------------------ S57 세 잡음 분포의 kappa 와 부호 조건
def t57(L):
    t99 = read(AO / "99_theorem1_scope_check.txt").splitlines()
    t100 = read(AO / "100_kappa_sign_check.txt").splitlines()
    ra, kap = [], {}
    for ln in t99:
        m = re.match(r"^(G|T3|CN)\s+(\d\.\d)\s+(\d\.\d{6})\s+([+-]\d\.\d{6})\s+([+-]\d\.\d{6})\s+([+-]\d\.\d{6})\s", ln)
        if m:
            kap[(m.group(1), m.group(2))] = float(m.group(6))
            ra.append([LAW[m.group(1)], m.group(2), m.group(3), mn(m.group(4)), mn(m.group(5)), mn(m.group(6))])
    assert len(ra) == 15, len(ra)
    name = lambda s: re.sub(r"^t(\d+)$", r"$t_{\1}$", s).replace(",", ", ").replace(".0)", ")").replace(".0,", ",")
    rb, rc, cross, mins = [], [], [], {}
    for ln in t100:
        m = re.match(r"^(\S+)\s+([+-]\d\.\d{3}e[+-]\d+)\s+(\d+\.\d+)\s+([+-]\d\.\d{6})\s+(\d+\.\d+)\s+(True|False)\s*$", ln)
        if m:
            mins[m.group(1)] = (float(m.group(4)), float(m.group(5)))
            rb.append([name(m.group(1)), sci(float(m.group(2))), m.group(3), mn(m.group(4)), m.group(5), "yes" if m.group(6) == "True" else "no"])
        m = re.match(r"^(BM\(\S+\))\s+([+-]\d\.\d{6})\s+(\d+\.\d+)\s+([+-]\d\.\d{6})\s+(\d+\.\d+)\s+(\d\.\d{3})\s*$", ln)
        if m:
            rc.append([name(m.group(1)), mn(m.group(2)), m.group(3), mn(m.group(4)), m.group(5), m.group(6)])
        m = re.match(r"^(BM\(\S+\)) Delta = (\d\.\d+): kappa = ([+-]\d\.\d+); AUROC\(0\) = (\d\.\d+); ratio at V_e = 0\.04, 0\.01, 0\.0025: (\S+), (\S+), (\S+)\s*$", ln)
        if m:
            cross.append(m.groups())
    assert len(rb) == 13 and len(rc) == 7 and len(cross) == 2, (len(rb), len(rc), len(cross))
    # 2026-12-27: 단봉 분포 격자의 표 (b) 와 쌍봉 분포 격자의 표 (c) 는 싣지 않는다 (rb, rc 는 아래 점검에만 쓴다).
    L += [r"**Table S57.** The constant $\kappa$ of Theorem 1 for the noise laws of Section 4.8 (main text Section 3.6, Proposition 6); numerical integration only. $\kappa=\kappa_0+\kappa_1$ (the integrals over the normal and over the anomalous cells) and $\Phi(0)$ by noise law and anomaly size $\Delta$, in the units of the simulation of Section 4.8 (Gaussian $N(0,1)$; $t_3$ multiplied by 0.6745/0.7649, variance 2.333; contaminated normal $0.95N(0,1)+0.05N(0,100)$, variance 5.950).", ""]
    L += tb(["Noise law", r"$\Delta$", r"$\Phi(0)$", r"$\kappa_0$", r"$\kappa_1$", r"$\kappa$"], ra)
    c = cross[0]
    L += [f"Outcome. For the three noise laws of the simulation $\\kappa$ is negative at every size, between {un(min(kap.values()), 3)} and {un(max(kap.values()), 3)}; on a finer grid of $\\Delta$ the most negative value for the Gaussian law is {un(mins['Gaussian'][0], 3)}, at $\\Delta={mins['Gaussian'][1]:g}$. "
          + "For the bimodal law $\\tfrac12N(2,1)+\\tfrac12N(-2,1)$ of Section 3.6 and "
          + f"$\\Delta={float(c[1]):g}$, $\\kappa={mn(c[2])}$, and the AUROC computed directly, without the formula, gives $(\\Phi(e)-\\Phi(0))/V_e$ = {mn(c[4])}, {mn(c[5])} and {mn(c[6])} at $V_e$ = 0.04, 0.01 and 0.0025 (error spread over the row, $T=12$).", ""]
    check("S57 kappa range on the grid of (a): -0.175 to -0.020", (round(min(kap.values()), 3), round(max(kap.values()), 3)) == (-0.175, -0.020), (min(kap.values()), max(kap.values())))
    check("S57 Gaussian minimum -0.18 at 1.8 (manuscript: between -0.18 and -0.02)", round(mins["Gaussian"][0], 2) == -0.18 and round(max(kap.values()), 2) == -0.02, mins["Gaussian"])
    check("S57 BM(2,1) at 2.65: +0.046", cross[0][0] == "BM(2.0,1.0)" and float(cross[0][1]) == 2.65 and round(float(cross[0][2]), 3) == 0.046, cross[0])
    check("S57 all unimodal laws kappa <= 0", all(r[5] == "yes" for r in rb))


# ------------------------------------------------------------------ S58 다른 점수·다른 지표
def t58(L):
    t99 = read(AO / "99_theorem1_scope_check.txt").splitlines()
    num = r"([+-]\d\.\d{6})"
    r3 = re.compile(r"^(G|T3|CN)\s+(AUROC|AUCPR|TPR)\s+(spread|1-step)\s+" + r"\s+".join([num] * 4) + r"\s+\|\s+(\d\.\d{6})\s*$")
    r4 = re.compile(r"^(signed residual \(cell\)|row maximum \(row\)|row sum of squares \(row\))\s+(G|T3|CN)\s+(spread|1-step)\s+" + r"\s+".join([num] * 4) + r"\s+\|\s+(\d\.\d{6})\s*$")
    met = {"AUROC": "AUROC", "AUCPR": "AUC-PR", "TPR": "Detection rate"}
    pat = {"spread": "spread", "1-step": "one step"}
    sc = {"signed residual (cell)": "Signed residual (cell level)", "row maximum (row)": "Row maximum (row level)", "row sum of squares (row)": "Row sum of squares (row level)"}
    ra, rb, v3, v4, kform, base3 = [], [], {}, {}, {}, {}
    for ln in t99:
        m = r3.match(ln)
        if m:
            v3[(m.group(1), m.group(2), m.group(3))] = [float(m.group(i)) for i in range(4, 8)]
            small = lambda x: sg(x) if abs(x) >= 5e-5 else sci(x)                 # 네 자리에서 0 이 되는 값은 지수 표기로
            ra.append([LAW[m.group(1)].replace(", scaled", ""), f"{met[m.group(2)]} ({float(m.group(8)):.3f})", pat[m.group(3)]] + [small(float(m.group(i))) for i in range(4, 8)])
            base3[(m.group(1), m.group(2))] = float(m.group(8))
        m = r4.match(ln)
        if m:
            v4[(m.group(1), m.group(2), m.group(3))] = [float(m.group(i)) for i in range(4, 8)]
            rb.append([f"{sc[m.group(1)]} ({float(m.group(8)):.3f})", LAW[m.group(2)].replace(", scaled", ""), pat[m.group(3)]] + [sg(float(m.group(i))) for i in range(4, 8)])
        m = re.match(r"^(G|T3|CN)\s+kappa \(AUROC, formula\) = ([+-]\d\.\d{6})", ln)
        if m:
            kform[m.group(1)] = float(m.group(2))
        m = re.search(r"kappa_signed = K''\(Delta\) = ([+-]\d\.\d{6})", ln)
        if m:
            ksig = float(m.group(1))
    assert len(ra) == 18 and len(rb) == 10 and len(kform) == 3, (len(ra), len(rb), len(kform))
    L += [r"**Table S58.** Other scores and other metrics (main text Remark 5(d)); numerical integration only. $\Delta=2$ in the units of Table S57(a), $T=12$. Entries are (metric with the reference error $-$ metric without it)$/V_e$ for two shapes of the centred error, one spread over the row (a Gaussian draw) and one at a single step, at four values of $V_e$; if a second-order expansion in $V_e$ alone holds, the two shapes approach one constant as $V_e$ decreases. The value of the metric without reference error is given in brackets. (a) The absolute centred residual at the cell level, as in Theorem 1, with three metrics: the AUROC, the AUC-PR at a positive rate of 0.07 and the detection rate at a false-alarm rate of 0.025. For the AUROC the constant from the formula of Theorem 1 is " + f"{un(kform['G'], 4)} (Gaussian), {un(kform['T3'], 4)} ($t_3$) and {un(kform['CN'], 4)} (contaminated normal)" + r". (b) Other scores, with the AUROC: the signed centred residual at the cell level, and two row-level scores with one anomalous step placed uniformly, the maximum of the absolute centred residuals and the sum of their squares.", ""]
    head = ["Error shape", "$V_e=0.16$", "0.04", "0.01", "0.0025"]
    L += tb(["(a) Noise law", "Metric (value without error)"] + head, ra)
    L += tb(["(b) Score (AUROC without error)", "Noise law"] + head, rb)
    tpr_a, tpr_b = sg(v3[("T3", "TPR", "spread")][3]), sg(v3[("T3", "TPR", "1-step")][3])
    # 오염 정규: 오경보율 0.025 의 문턱과 탐지율 (절댓값 잔차, Delta = 2) — 표의 0 에 가까운 행을 설명하는 값
    tail_cn = lambda c, shift: 0.95 * (norm.sf(c - shift) + norm.cdf(-c - shift)) + 0.05 * (norm.sf((c - shift) / 10) + norm.cdf((-c - shift) / 10))
    thr_cn = float(brentq(lambda c: tail_cn(c, 0.0) - 0.025, 0.1, 100.0, xtol=1e-12))
    det_cn = float(tail_cn(thr_cn, 2.0))
    wide_cn = float(0.05 * 2 * norm.sf(thr_cn / 10) / 0.025)                          # 오경보 가운데 넓은 성분의 몫
    cn_max = max(abs(x) for k_ in (("CN", "TPR", "spread"), ("CN", "TPR", "1-step")) for x in v3[k_])
    L += ["Outcome. For the AUROC of the absolute residual both shapes approach the constant of the formula. For the signed residual under Gaussian noise the limit is "
          + f"{un(ksig, 4)} (computed as the second derivative of the distribution function of $\\varepsilon-\\varepsilon'$ at $\\Delta$), and both shapes approach it ({un(v4[('signed residual (cell)', 'G', 'spread')][3], 4)} and {un(v4[('signed residual (cell)', 'G', '1-step')][3], 4)} at $V_e=0.0025$). "
          + f"For the two row-level scores the two shapes approach a common value ({un(v4[('row maximum (row)', 'G', 'spread')][3], 4)} and {un(v4[('row maximum (row)', 'G', '1-step')][3], 4)} for the maximum; {un(v4[('row sum of squares (row)', 'G', 'spread')][3], 4)} and {un(v4[('row sum of squares (row)', 'G', '1-step')][3], 4)} for the sum of squares). "
          + "For the AUC-PR and for the detection rate the two shapes converge towards a common value, more slowly for the error at a single step; no expansion is proved for them. The sign of the constant depends on the metric and on the noise: under the $t_3$ noise the detection rate at a false-alarm rate of 0.025 rises with $V_e$ "
          + f"({tpr_a} and {tpr_b} at $V_e=0.0025$). Under the contaminated normal law the threshold at this false-alarm rate is {thr_cn:.2f}, set by the wide component; the detection rate without reference error is {det_cn:.3f}, and the entries of the table are at most {sci(cn_max)} in size.", ""]
    check("S58 contaminated normal: detection rate without error recomputed from the threshold equals the stored value", abs(det_cn - base3[("CN", "TPR")]) < 2e-6 and wide_cn > 0.999999, (thr_cn, det_cn, base3[("CN", "TPR")], wide_cn))
    check("S58 signed residual -0.104 (formula -0.103777)", round(ksig, 3) == -0.104 and abs(v4[("signed residual (cell)", "G", "spread")][3] - ksig) < 2e-4, ksig)
    check("S58 row maximum -0.186, sum of squares -0.158 to -0.159",
          (round(v4[("row maximum (row)", "G", "spread")][3], 3), round(v4[("row maximum (row)", "G", "1-step")][3], 3), round(v4[("row sum of squares (row)", "G", "spread")][3], 3), round(v4[("row sum of squares (row)", "G", "1-step")][3], 3)) == (-0.186, -0.186, -0.158, -0.159))
    check("S58 t3 detection rate rises with V_e", v3[("T3", "TPR", "spread")][3] > 0 and v3[("T3", "TPR", "1-step")][3] > 0)
    check("S58 AUROC absolute residual approaches kappa", all(abs(v3[(z, "AUROC", "spread")][3] - kform[z]) < 3e-4 for z in ("G", "T3", "CN")))


# ------------------------------------------------------------------ S59 D1: 결측 조건의 AUROC, 공통 원점 회귀
def t59(L, MS):
    s = pd.read_csv(D1 / "summary.csv", encoding="utf-8-sig")
    assert len(s) == 33, len(s)
    base = {"cell": "cell mean (unit fill)", "cellfill": "cell mean + row-mean fill", "cellinterp": "cell mean + interpolation"}

    def cond(r):
        # 본문 표 5 의 행 이름 그대로
        r = r.replace("i.i.d. r=", "i.i.d. $r=").replace("burst pi=", r"burst $\pi=").replace("anchor outage q=", "anchor outage $q=")
        return r + ("$" if r.count("$") % 2 else "")

    ci = lambda m, lo, hi: f"{sg(m)} [{sg(lo)}, {sg(hi)}]"
    ra = [[cond(r.row), base[r.baseline], r.n, f"{r.auc_pr_base:.4f} / {r.auc_pr_ps:.4f}", ci(r.auc_pr_delta, r.auc_pr_lo, r.auc_pr_hi),
           f"{r.auroc_base:.4f} / {r.auroc_ps:.4f}", ci(r.auroc_delta, r.auroc_lo, r.auroc_hi)] for r in s.itertuples()]
    room = {"classroom": "Classroom", "hallway": "Hallway", "lab": "Laboratory"}
    rx = re.compile(r"^(classroom|hallway|lab)\s+(AUC-PR|AUROC)\s+(\S+)\s+([+-]\d\.\d{4})\s+(\d\.\d{3})\s+(\d\.\d{4})\s+([+-]\d\.\d{4})\s+([+-]\d\.\d{4})\s+(\d+\.\d{2})\s+(\S+)\s+([+-]\d\.\d{4})\s*$")
    rb, reg, start = [], {}, {}
    for ln in read(D1 / "class_regression_common_origin.txt").splitlines():
        m = rx.match(ln)
        if m:
            origin = {"\uc790\uae30": "own", "\uacf5\ud1b5": "common"}[m.group(3)]          # 자기, 공통
            p = float(m.group(10))
            reg[(m.group(1), m.group(2), origin)] = dict(k=float(m.group(4)), ps=float(m.group(7)), F=float(m.group(9)), p=p, unit=float(m.group(11)))
            rb.append([f"{room[m.group(1)]}, {m.group(2)}", origin, mn(m.group(4)), m.group(5), f"{mn(m.group(7))} / {mn(m.group(8))}", f"{m.group(9)} ({'< 0.001' if p < 0.001 else f'{p:.3f}'})", mn(m.group(11))])
        m = re.match(r"^(classroom|hallway|lab): .*c_PS = (\d\.\d{4}).*x' = ([+-]\d\.\d{4})", ln)
        if m:
            start[m.group(1)] = float(m.group(3))
    assert len(rb) == 12 and len(start) == 3, (len(rb), start)
    L += [r"**Table S59.** D1 under training-cell loss (main text Section 4.3 and Table 1): the AUROC, and the regression within the class with a common baseline; post hoc. (a) The experiments of Table 5 were scored again on the test split with the registered evaluation code, unchanged, and the AUROC was recorded from the same scores and labels as the AUC-PR; no configuration, threshold or seed was selected or changed. The recomputed AUC-PR differs from the stored values by at most $10^{-5}$, and its mean differences and intervals are those of Table 5. Entries are means over the pairs (room, scenario, seed and loss seed) of the baseline and of the P-spline, and the paired difference P-spline minus baseline with the 95 % cluster bootstrap interval of the main text. (b) Regression of the metric on the inflation of the calibrated variance, for the three references of the class of Corollary 1 (cell mean with row-mean fill, with interpolation, P-spline) over the loss conditions, 66 points per room. Own baseline: $x=(\sigma_R(b,\mathrm{condition})/\sigma_R(b,\mathrm{complete}))^{2}-1$, each reference $b$ measured against its own fit to the complete records, as in Table S53. Common baseline: $x'=(\sigma_R(b,\mathrm{condition})/\sigma_R(\mathrm{cell\ mean},\mathrm{complete}))^{2}-1$, so that the difference between the references on complete records enters $x'$; the P-spline then starts at " + f"$x'$ = {un(start['classroom'], 3)} (classroom), {un(start['hallway'], 3)} (hallway) and {un(start['lab'], 3)} (laboratory)" + r". $\sigma_R$ is the SD of the residuals on clean validation windows. Columns: slope of the common line; $R^{2}$; the dummies of the P-spline and of interpolation relative to row-mean fill; the F test of the two dummies; and the mean residual from the class line of the cell mean with unit fill, which is outside the class.", ""]
    L += tb(["(a) Condition (as in Table 5)", "Baseline", "Pairs", "AUC-PR: baseline / P-spline", "AUC-PR difference [95 % CI]", "AUROC: baseline / P-spline", "AUROC difference [95 % CI]"], ra)
    t5 = ["none", "i.i.d. $r=0.3$", "i.i.d. $r=0.5$", "i.i.d. $r=0.7$", r"burst $\pi=0.3,L=4$", r"burst $\pi=0.5,L=4$", r"burst $\pi=0.5,L=8$", r"burst $\pi=0.7,L=4$",
          "real loss P1", "real loss P2", "real loss P3", "anchor outage $q=0.3$", "anchor outage $q=0.5$"]
    check("S59 condition labels are those of Table 5", list(dict.fromkeys(r[0] for r in ra)) == t5 and all(("| " + x + " |") in MS for x in t5), list(dict.fromkeys(r[0] for r in ra)))
    L += tb(["(b) Room, metric", "Baseline of $x$", "Slope", "$R^{2}$", "Dummies: P-spline / interpolation", "F (p)", "Unit fill: mean residual"], rb)
    g = lambda room_, metric: reg[(room_, metric, "common")]
    L += ["Outcome. (a) The sign of every difference is the same in the two metrics except on complete records, where the P-spline is "
          + f"{un(abs(float(s.auc_pr_delta[0])), 4)} below the cell mean in AUC-PR and {un(float(s.auroc_delta[0]), 4)} above it in AUROC. "
          + f"(b) With the common baseline the references of the class show no effect beyond $x'$ in the AUROC in the classroom (F {g('classroom', 'AUROC')['F']:.2f}) and the laboratory (F {g('lab', 'AUROC')['F']:.2f}); in the hallway the test rejects (F {g('hallway', 'AUROC')['F']:.2f}) for a dummy of {un(g('hallway', 'AUROC')['ps'], 4)} at an AUROC of 0.998. "
          + f"In the AUC-PR there is no effect in the hallway (F {g('hallway', 'AUC-PR')['F']:.2f}) and the laboratory (F {g('lab', 'AUC-PR')['F']:.2f}); in the classroom the P-spline lies {un(abs(g('classroom', 'AUC-PR')['ps']), 3)} below the other two at equal $x'$ (F {g('classroom', 'AUC-PR')['F']:.2f}). "
          + f"The cell mean with unit fill lies {un(abs(g('classroom', 'AUC-PR')['unit']), 3)} below the class line in AUC-PR and {un(g('classroom', 'AUROC')['unit'], 3)} above it in AUROC in the classroom, and below it in both metrics in the laboratory ({un(abs(g('lab', 'AUC-PR')['unit']), 3)} and {un(abs(g('lab', 'AUROC')['unit']), 3)}).", ""]
    cls = s[s.baseline.isin(["cellfill", "cellinterp"])]
    lo_c, hi_c = float(cls.auc_pr_delta.min()), float(cls.auc_pr_delta.max())
    check("S59 P-spline minus row-mean fill or interpolation on D1 (AUC-PR, 20 values): +0.001 to +0.022, all positive", (round(lo_c, 3), round(hi_c, 3), len(cls), bool((cls.auc_pr_delta > 0).all())) == (0.001, 0.022, 20, True), (lo_c, hi_c))
    n23 = MS.count("+0.001 to +0.023")
    if n23:
        NOTES.append(f"manuscript prints '+0.001 to +0.023' {n23} time(s); the largest stored difference is {hi_c:.6f}, which is +0.022 to three decimals (Table 5 prints +0.022)")
    signs = [(r.row, r.baseline) for r in s.itertuples() if (r.auc_pr_delta > 0) != (r.auroc_delta > 0)]
    check("S59 signs differ between the metrics on complete records only", signs == [("none", "cell")], signs)
    check("S59 complete records: -0.0013 / +0.0015", (round(float(s.auc_pr_delta[0]), 4), round(float(s.auroc_delta[0]), 4)) == (-0.0013, 0.0015))
    check("S59 Table 1 row 5, AUROC: F 0.70 (p 0.50), 0.02 (0.98), 8.32 (p < 0.001), dummy 0.0002",
          (g("classroom", "AUROC")["F"], round(g("classroom", "AUROC")["p"], 2), g("lab", "AUROC")["F"], round(g("lab", "AUROC")["p"], 2), g("hallway", "AUROC")["F"], g("hallway", "AUROC")["p"] < 0.001, abs(g("hallway", "AUROC")["ps"])) == (0.70, 0.50, 0.02, 0.98, 8.32, True, 0.0002))
    check("S59 Table 1 row 5, AUC-PR: F 0.02 (0.98), 1.06 (0.35), 5.16 (0.008), P-spline 0.018 below",
          (g("hallway", "AUC-PR")["F"], round(g("hallway", "AUC-PR")["p"], 2), g("lab", "AUC-PR")["F"], round(g("lab", "AUC-PR")["p"], 2), g("classroom", "AUC-PR")["F"], round(g("classroom", "AUC-PR")["p"], 3), round(g("classroom", "AUC-PR")["ps"], 3)) == (0.02, 0.98, 1.06, 0.35, 5.16, 0.008, -0.018))
    check("S59 Table 1 row 7: unit fill 0.057 below / 0.016 above; laboratory 0.021, 0.003",
          (round(g("classroom", "AUC-PR")["unit"], 3), round(g("classroom", "AUROC")["unit"], 3), round(g("lab", "AUC-PR")["unit"], 3), round(g("lab", "AUROC")["unit"], 3)) == (-0.057, 0.016, -0.021, -0.003))


# ------------------------------------------------------------------ S60 등록 기록
def t60(L):
    rows = [
        ["R4-1: rerun of the 61 design cells of Section 4.8 with 1000 replicates, the AUROC, the true $V_e$ and a known reference (Section 4.8; Tables 14 and 15, last columns; Tables S61 and S62)",
         "Known before registration: every result of the two earlier simulations with 100 replicates (AUC-PR, $\\sigma_R$ and $\\hat\\lambda$; Tables 14, 15, S47, S52 and S53), including the near-linear relation between the AUC-PR and the estimated $V_e$ (intercept 0.410, slope −0.278). Rules P3, P5 and P6 are therefore replications with more replicates, not new predictions; the new elements are the known reference (P0) and the calculation with no fitted constant (P1, P2, P4). Replicates 0–99 are the registered runs of the earlier simulations (10 % of the total). Also known: the calculations from the formulas alone (Table S61(a), the range of validity, the expected direction of the deviations outside it). Not seen for any design cell: the AUROC, the true $V_e$, the kurtosis of the reference error, any result of the known reference",
         "Registered before the run, on 24 December 2026 at 00:43:49 (+09:00; self-recorded, no third-party time stamp). The plan, the prediction files, the judgement scripts and their fingerprints were written by the AI assistant on 23 December 2026; the first author read a summary of the two plans and approved them before registration. The run started at 00:43:56 and took 1724 s",
         "All seven registered rules were met (Table S61(b)); reported in Section 4.8 and Table 1. The registered values and verdicts of the runs with 100 replicates are kept, and the values with 1000 replicates are printed next to them"],
        ["R4-1 and R4-2: checks before registration",
         "(i) Code check on replicates 0–1 of the 61 cells: only the agreement of the AUC-PR with the stored values (largest difference $9.7\\times10^{-17}$) and the reproduction of the generated data were printed; the AUROC was computed in memory but neither printed nor saved. (ii) Blind check that the judgement scripts run on the output format of the generator: the settings of R4-1 and R4-2 were run with cell numbers outside the design (and therefore other seeds) and eight replicates into a temporary folder; only row counts, the reproduction rate and file sizes were printed, and the folder was deleted without the judgement output being read. (iii) Self-tests of the judgement scripts on fabricated tables",
         "Before registration",
         "None"],
        ["R4-1, rule P4 (order of the references by $V_e$)",
         "The first draft of the rule had no restriction to the range of validity. While the judgement script was being written it was restricted to pairs with both points inside the range, because a reference with concentrated error loses less AUROC than its $V_e$ suggests (Table S61), so that the order can be reversed in pairs outside the range, about which Theorem 1 makes no prediction; the count over all pairs was to be reported next to it",
         "Before registration and before any run",
         "Both counts are reported (555 of 555 inside the range; 1600 of 1607 overall), with the seven exceptions (Section 4.8)"],
        ["R4-2: twelve further design cells with one assumption of Theorem 1 relaxed at a time (Section 4.8; Table S63)",
         "No cell of R4-2 had been run before registration, apart from the blind check above. The expected values were computed from the formulas beforehand; for the placement rows they were computed with $\\lambda$ fixed at 1.08, and the registered check of those rows uses the error mean squares measured in the run (Table S63(b))",
         "Registered together with R4-1, before either was run; the run took 265 s (01:14:22 to 01:18:48)",
         "All fourteen registered rules were met (Table S63(a)); reported in Section 4.8"],
        ["R4-1 and R4-2: analyses outside the rules",
         "Computed from the saved output of the two runs after the results were known: the AUROC of the 43 registered contrasts and of the rules of R3-1 (Table S62), the straight-line fits in $V_e$ (Section 4.8, Table 1) and the summaries by number of windows and missing rate (Section 5)",
         "After the results",
         "Reported as post hoc; no registered verdict depends on them"],
    ]
    L += [r"**Table S60.** Registration record of the simulations R4-1 and R4-2 (main text Section 4.8), in the format of the table of Section S5.3: what was known or changed before each rule was fixed. The decision rules themselves, with their outcomes, are in Table S61(b) and Table S63(a). The registered files (the two plans, the simulation code, the prediction and judgement scripts with their outputs before the run) are kept unchanged with their SHA-256 fingerprints; the records made after the runs were appended.", ""]
    L += tb(["Where", "What was seen / changed", "When relative to the rule", "Consequence in the manuscript"], rows)


# ------------------------------------------------------------------ S61, S62 R4-1
VERD = {"\uc774\uae40": "win", "\ub300\ub4f1": "tie", "\uc9d0": "loss"}     # 이김, 대등, 짐


def design_label(cfg):
    noise, s = cfg["noise"], 1.0
    if noise.startswith("G@"):
        s = float(noise[2:])
        noise = f"G s {s:g}"
    miss = f"END g {cfg['r']:g}" if cfg["miss"] == "END" else f"{cfg['miss']} r {cfg['r']:g}"
    return f"N {cfg['N']}, {cfg['L']}, {noise}, {miss}, p {cfg['p']:g}, {cfg['atype']}, ×{cfg['mag'] / s:g}"


def verdict(m, se):
    thr = max(0.01, 2 * se)
    return "win" if m > thr else ("loss" if m < -thr else "tie")


def load_r41():
    D = pd.read_parquet(R4 / "r4-1" / "metrics.parquet")
    P = pd.read_csv(AO / "106_r4_1_points.csv")
    des = {c["id"]: c["cfg"] for c in json.loads(read(R4 / "r4-1" / "design.json"))}
    J = json.loads(read(AO / "103_r4_predictions.json"))
    assert len(D) == 671000 and len(P) == 610 and len(des) == 61, (len(D), len(P), len(des))
    return D, P, des, J


def t61(L, D, P, des, J, MS):
    cells = sorted(des)
    G = D.groupby(["cell", "ref"])[["auroc", "auc_pr"]].agg(["mean", "std", "count"])
    # (a) 실행 전에 계산한 상수
    ra = []
    for key, v in J.items():
        nz, at, mag = key.split("|")
        ra.append([f"{LAW[nz].replace(', scaled', '')}, {at}", mag, f"{v['pi']:.4f}", f"{v['phi0']:.4f}", un(v["kappa"], 4), f"{v['ap0']:.4f}", un(v["kappa_pr"], 3)])
    assert len(ra) == 14
    # P0
    gauss = P.groupby("cell").gauss.first()
    info = P.groupby("cell")[["atype", "rel"]].first()
    p0 = []
    for c in cells:
        if not gauss[c]:
            continue
        phi0 = J[f"G|{info.atype[c]}|{info.rel[c]:g}"]["phi0"]
        m, sd, n = G.loc[(c, "ORACLE"), ("auroc", "mean")], G.loc[(c, "ORACLE"), ("auroc", "std")], G.loc[(c, "ORACLE"), ("auroc", "count")]
        se = sd / np.sqrt(n)
        p0.append((c, m - phi0, max(0.003, 3 * se)))
    n0 = sum(abs(d) <= tol for _, d, tol in p0)
    d0 = (min(d for _, d, _ in p0), max(d for _, d, _ in p0))
    # P1–P4, S1
    g = P[P.gauss & P.uniq]
    ra_in = g[g.inRA]
    n1, ok1, mx1 = len(ra_in), int((ra_in.errA.abs() <= ra_in.tolA).sum()), float(ra_in.errA.abs().max())
    lin = ra_in[ra_in.V <= 0.15]
    n2, ok2, mx2 = len(lin), int((lin.errL.abs() <= lin.tolL).sum()), float(lin.errL.abs().max())
    rp_in = g[g.inRP]
    n3, ok3, mx3 = len(rp_in), int((rp_in.errP.abs() <= rp_in.tolP).sum()), float(rp_in.errP.abs().max())
    n_in = ok_in = n_all = ok_all = 0
    for _, sub in g.groupby("cell"):
        r = sub.reset_index(drop=True)
        for i in range(len(r)):
            for j in range(len(r)):
                a, b = r.loc[i], r.loc[j]
                if i != j and a.V <= 0.9 * b.V and b.V - a.V >= 0.01:
                    ok = bool(a.auroc > b.auroc)
                    n_all += 1
                    ok_all += ok
                    if a.inRA and b.inRA:
                        n_in += 1
                        ok_in += ok
    s1a = g[(g.q4 >= 0.3) & (g.V <= 1.0) & (g.rel <= 2)]
    s1p = g[(g.q4 >= 0.3) & (g.V <= 0.5)]
    okA = int((np.sign(s1a.DA - s1a.hatA) == np.sign(s1a.c4 - 3)).sum())
    okP = int((np.sign(s1p.DP - s1p.hatP) == -np.sign(s1p.c4 - 3)).sum())
    hi, lo = int((s1a.c4 > 3).sum()), int((s1a.c4 < 3).sum())
    outside = g[~g.inRA].groupby("ref").size().to_dict()
    nG, nH = len(g), int((P[~P.gauss].uniq).sum())
    R = r"$\max(%s,3\,\mathrm{SE})$"
    rb = [
        ["P0", r"Known reference: the mean AUROC equals $\Phi(0)$ within " + R % "0.003" + " in all 53 design cells with Gaussian noise", f"{n0} of {len(p0)}; differences {sg(d0[0])} to {sg(d0[1])}", "met"],
        ["P1", r"Inside $R_A$: $D_A$ equals $\hat D_A$ within " + R % "0.005" + " at 90 % or more of the points, and the largest difference is at most 0.015", f"{ok1} of {n1}; largest difference {mx1:.4f}", "met"],
        ["P2", r"Inside $R_A$ and $V_e\le0.15s^{2}$: $D_A$ equals $\kappa V_e/s^{2}$ within " + R % "0.005" + " at 90 % or more of the points", f"{ok2} of {n2}; largest difference {mx2:.4f}", "met"],
        ["P3", r"Inside $R_P$: $D_P$ equals $\hat D_P$ within " + R % "0.01" + " at 90 % or more of the points", f"{ok3} of {n3}; largest difference {mx3:.4f}", "met"],
        ["P4", r"Two references $a$, $b$ of one design cell, both inside $R_A$, with $V_e(a)\le0.9\,V_e(b)$ and $V_e(b)-V_e(a)\ge0.01s^{2}$: the AUROC of $a$ is the higher in 95 % or more of the pairs", f"{ok_in} of {n_in}; without the restriction to $R_A$ (reported, not judged): {ok_all} of {n_all}", "met"],
        ["P5", "The rules of R3-1 (Table 15), applied unchanged to the 1000 replicates, give the verdicts expected in the plan: A1, A3, A4, B1–B3 and C2 met again, A2 failed again, C1 met", "as expected (Table S62(b))", "met"],
        ["P6", r"Of the 43 registered contrasts of Section 4.8 (AUC-PR, rule $\max(0.01,2\,\mathrm{SE})$), the 39 whose mean over 100 replicates is more than 0.003 away from ±0.01 keep their verdicts; the other four are reported without a prediction", "39 of 39; of the other four, one changed (Table S62(a))", "met"],
    ]
    # 칸별 값 (예전 (c)–(e)) 은 찍지 않는다. 저장소의 점 파일이 같은 값을 갖는지만 본다 (2026-12-27).
    V = P.set_index(["cell", "ref"]).V
    Gm = D[D.ref != "ORACLE"].groupby(["cell", "ref"])[["auroc", "auc_pr"]].mean()
    Pm = P.set_index(["cell", "ref"])[["auroc", "auc_pr"]]
    kn = D[D.ref == "ORACLE"].groupby("cell")[["auroc", "auc_pr"]].mean()
    dmax = float((Pm - Gm.reindex(Pm.index)).abs().to_numpy().max())
    kmax = max(float((P.auroc - P.DA - P.cell.map(kn.auroc)).abs().max()), float((P.auc_pr - P.DP - P.cell.map(kn.auc_pr)).abs().max()))
    need = {"cell", "ref", "V", "c4", "q4", "auroc", "auc_pr", "DA", "DA_se", "DP", "DP_se", "hatA", "hatP", "lin", "inRA", "inRP"}
    check("S61 the points file has the values by design cell and reference that are not printed (610 rows; means of the run; known reference = value minus D)",
          need <= set(P.columns) and len(P) == 610 and len(Gm) == 610 and dmax < 1e-9 and kmax < 1e-9, (sorted(need - set(P.columns)), len(P), len(Gm), dmax, kmax))
    # 잡음 척도, 두꺼운 꼬리 (예전 (g), (h)) — 판정 기록의 표에서. 표는 찍지 않고 Outcome 의 수만 쓴다.
    T = md_tables(AO / "106_r4_1_judge.md")
    _, h2, s2 = find_table(T, "V\u0304_e/s\u00b2")
    assert len(s2) == 12 and len(h2) == 14, (len(s2), h2)
    Wd = {}

    def dref(cell, ref, col):
        """참조 - 알려진 참조 (반복별로 짝지음) 의 평균과 SE"""
        if (cell, col) not in Wd:
            Wd[(cell, col)] = D[D.cell == cell].pivot(index="rep", columns="ref", values=col).sort_index()
        d = (Wd[(cell, col)][ref] - Wd[(cell, col)]["ORACLE"]).to_numpy()
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

    dd = {}
    for r in s2:
        c_, b_, ref = int(r[0]), int(r[2]), r[3]
        for col in ("auc_pr", "auroc"):
            (m1, s1_), (m0, s0_) = dref(c_, ref, col), dref(b_, ref, col)
            dd[(c_, ref, col)] = (m1 - m0, float(np.hypot(s1_, s0_)))
    zci = max(abs(dd[(c_, "CI", "auc_pr")][0]) / dd[(c_, "CI", "auc_pr")][1] for c_ in (111, 112, 113, 114))
    vch = [100 * (V[(c_, "PS")] / V[(2, "PS")] - 1) for c_ in (111, 112)]
    ci_ok = sum(abs(fnum(r[8])) <= 3 * fnum(r[9]) for r in s2 if r[3] == "CI") + sum(abs(fnum(r[11])) <= 3 * fnum(r[12]) for r in s2 if r[3] == "CI")
    sign_ok = sum((fnum(r[c]) > 0) == (fnum(r[1]) > 1) for r in s2 if r[3] in ("PS", "PS1") for c in (8, 11))
    _, h3, s3 = find_table(T, "\u03ba V\u0304")
    assert len(s3) == 33 and len(h3) == 8, (len(s3), h3)
    aux = [abs(fnum(r[7])) for r in s3]

    L += [r"**Table S61.** Registered simulation R4-1 (main text Section 4.8): constants computed before the run, rules and outcomes. The 61 design cells of the two earlier simulations (Section 4.8, cells 0–45, Table S47; R3-1, cells 100–114, Table S52) were rerun with 1000 replicates; generator, references, scoring and seeds are unchanged, so that replicates 0–99 are the earlier registered runs. References: cell mean with unit fill (CG), with row-mean fill (CF), with linear interpolation (CI); cellwise median with interpolation (CMI); node mean (NM); node median (NMed); P-spline (PS), first-order P-spline (PS1) and their Huber versions (PSH, PS1H); the known reference is the true normal profile scored in the same way. $V_e$ is the true dispersion of the reference error, from the known profile. It is computed in the unit in which the score is calibrated: the error of a sensor row is centred over the twelve nodes and the twelve steps of the unit, and its mean square is averaged over the four sensor rows and over the replicates (for the fully observed cell mean with $N$ windows this gives $s^{2}(1-1/144)/N$, where centring within one row would give $s^{2}(1-1/12)/N$). It is given in units of $s^{2}$ ($s=1$ except in cells 111–114). $D_A$ and $D_P$ are the AUROC and the AUC-PR of a reference minus those of the known reference, paired by replicate; $\hat D_A$ and $\hat D_P$ are the values computed before the run by treating the reference error as additional Gaussian noise of variance $V_e$, with no constant fitted to the simulation. A point is one reference in one design cell; references that coincide in a design cell (CF and CI with CG, where the training data have no empty cell) are counted once, which leaves " + f"{nG} points in the 53 cells with Gaussian noise and {nH} in the eight cells with $t_3$ or contaminated-normal noise" + r". The ranges fixed before the run, from the reference error alone, are $R_A$: $V_e\le0.5s^{2}$ and $q_4\le0.15$, and $R_P$: $V_e\le0.5s^{2}$ and $q_4\le0.03$, where $q_4=|\mathrm{kurt}(d)-3|\,(V_e/s^{2})^{2}$ and $\mathrm{kurt}(d)$ is the kurtosis of the centred reference error over the same cells; " + f"{n1} points are inside $R_A$ and {n3} inside $R_P$" + r". SE is the standard error of the paired difference over the replicates. (a) Constants computed from the formulas before the run: positive rate $\pi$, $\Phi(0)$, $\kappa$, and for the AUC-PR its value at $V_e=0$ and its derivative there in the additional-noise calculation. In that calculation a spike covers one or two cells, a level shift the whole row, and a drift is a linear ramp whose last six steps are labelled anomalous: the labelled sizes of the ramp enter as the anomaly sizes and its unlabelled part is counted among the normal cells; mix is the three types with equal probability. (b) The seven registered rules. The values by design cell and reference (mean AUROC and AUC-PR, $V_e/s^{2}$, kurtosis, $q_4$, $D_A$, $D_P$, $\hat D_A$, $\hat D_P$, $\kappa V_e/s^{2}$ and the two ranges) are in analysis/out/106_r4_1_points.csv in the repository, one row per design cell and reference; the record of the judgement is analysis/out/106_r4_1_judge.md.", ""]
    L += tb(["(a) Noise, anomaly", "Size", r"$\pi$", r"$\Phi(0)$", r"$\kappa$", "AUC-PR at $V_e=0$", "Derivative of the AUC-PR"], ra)
    L += tb(["(b) Rule", "Criterion fixed before the run", "Result", "Outcome"], rb)
    oth = ", ".join(f"{k} {v}" for k, v in sorted(outside.items()))
    n_nonflat = sum(1 for c in cells if gauss[c] and des[c]["L"] != "L0")
    # 주석(사후, 2026-12-26 저자 결정: 본문이 아니라 여기에만 둔다): anomaly 유형과 Assumption A4.
    # 끝 step 의 상대 빈도는 산수(지속 1 또는 2 step, 시작 위치 균등)이고, 평균제곱의 비는 저장된 실행에서 읽는다.
    t_steps = 12
    cov = np.zeros(t_steps)
    for dur in (1, 2):
        for s0 in range(t_steps - dur + 1):
            cov[s0:s0 + dur] += 1.0 / (t_steps - dur + 1) / 2
    end_rel = float(cov[0] / cov[1])
    vv = D[D.ref != "ORACLE"].groupby(["cell", "ref"])[["Ve", "VA"]].mean()
    rat = [float(vv.loc[(int(c_), r_), "VA"] / vv.loc[(int(c_), r_), "Ve"]) for c_, r_ in zip(ra_in.cell, ra_in.ref)]
    note = (f"Two of the three anomaly types do not satisfy Assumption A4 literally: a spike lasts one or two steps, so that a step at the end of the row carries one {end_rel:.2f} times as often as an interior step, "
            f"and of a drift only the last six steps are labelled anomalous. In R4-1 the mean square of the centred reference error over the anomalous cells was {min(rat):.2f}–{max(rat):.2f} times $V_e$ at the {n1} points inside the range (post hoc).")
    check("S61 note on the anomaly types: end step 0.66 times an interior step; mean square over the anomalous cells 0.93-1.11 times V_e at the 298 points",
          (round(end_rel, 2), round(min(rat), 2), round(max(rat), 2), len(rat)) == (0.66, 0.93, 1.11, 298), (end_rel, min(rat), max(rat), len(rat)))
    check("S61 note is the wording the author decided on (paper/mathematics/resubmit_r1, reduced drafts, section C)",
          note in read(ROOT / "paper/mathematics/resubmit_r1" / "\uc904\uc778_\ubb38\uc548.md"))
    L += [f"Outcome. All seven rules were met. Points outside $R_A$ by reference: {oth}; the node mean and the node median are outside in all {n_nonflat} cells whose profile is not flat, because they ignore the profile. "
          + r"Outside the ranges, at the points with $q_4\ge0.3$, the direction of the deviation was stated before the run and is not a pass-or-fail rule: for the AUROC ($V_e\le s^{2}$, anomaly size at most 2) the sign of $D_A-\hat D_A$ was to equal the sign of $\mathrm{kurt}(d)-3$, and for the AUC-PR ($V_e\le0.5s^{2}$) the sign of $D_P-\hat D_P$ was to be the opposite. "
          + f"The deviation had the stated sign at {okA} of {len(s1a)} points for the AUROC and at {okP} of {len(s1p)} for the AUC-PR. At the {hi} points with kurtosis above 3 the AUROC loss was smaller than the additional-noise calculation gives, and at the {lo} with kurtosis below 3 it was larger. "
          + f"Noise scale (direction only; cells 111–114 against the cells with $s=1$ and the same design, in the unpaired differences of the mean AUC-PR and AUROC): the difference of the cell mean with interpolation from its base cell was within 3 SE in {ci_ok} of 8 comparisons, and the differences of the two P-splines had the sign stated before the run (lower at $s=0.5$, higher at $s=2$) in {sign_ok} of 16: exact invariance to the noise scale holds for the cell mean only, because the profile is not rescaled and the selected $\\lambda$ changes with $s$. With the known reference of each cell subtracted first (post hoc), the AUC-PR of the cell mean changed by at most {zci:.1f} SE in the four cells, and that of the P-spline with five windows and nothing missing by {sg(dd[(111, 'PS', 'auc_pr')][0], 3)} and {sg(dd[(112, 'PS', 'auc_pr')][0], 3)} at $s=0.5$ and $s=2$, where its $V_e/s^{{2}}$ changed by {sg(vch[0], 0)} % and {sg(vch[1], 0)} %. "
          + f"Heavy-tailed noise (the eight design cells with $t_3$ or contaminated-normal noise, which were not part of the rules): for noise that is not Gaussian the additional-noise calculation is not exact and only the first-order form $\\kappa V_e/s^{{2}}$ applies, with the $\\kappa$ of that noise law; at the {len(s3)} points with $V_e\\le0.15s^{{2}}$ it differed from $D_A$ by at most {max(aux):.4f} (median {float(np.median(aux)):.4f}). " + note, ""]
    check("S61 NM and NMed are outside R_A exactly in the cells with a non-flat profile", outside["NM"] == outside["NMed"] == n_nonflat == 49
          and set(g[(g.ref == "NM") & ~g.inRA].cell) == {c for c in cells if gauss[c] and des[c]["L"] != "L0"}, (outside["NM"], outside["NMed"], n_nonflat))
    check("S61 (g): cell mean within 1.1 SE; P-spline -0.006 / +0.004; V_e/s2 +18 % / -13 % (manuscript, Section 4.8 and Table 1)",
          (round(zci, 1), round(dd[(111, "PS", "auc_pr")][0], 3), round(dd[(112, "PS", "auc_pr")][0], 3), round(vch[0]), round(vch[1])) == (1.1, -0.006, 0.004, 18, -13), (zci, dd[(111, "PS", "auc_pr")], dd[(112, "PS", "auc_pr")], vch))
    check("S61 coinciding references: CF and CI in the 29 cells without missingness and in cells 30 and 31", sorted(set(P[~P.uniq].cell)) == sorted([c for c in cells if des[c]["miss"] == "MCAR" and des[c]["r"] == 0] + [30, 31])
          and set(P[~P.uniq].ref) == {"CF", "CI"}, sorted(set(P[~P.uniq].cell)))
    for nm, val, exp in (("P0 53/53", (n0, len(p0)), (53, 53)), ("P1 298/298", (ok1, n1), (298, 298)), ("P2 187/187", (ok2, n2), (187, 187)), ("P3 245/245", (ok3, n3), (245, 245)),
                         ("P4 555/555, 1600/1607", (ok_in, n_in, ok_all, n_all), (555, 555, 1600, 1607)), ("S1 37/37, 6/6", (okA, len(s1a), okP, len(s1p)), (37, 37, 6, 6)),
                         ("S1 kurtosis 33/4", (hi, lo), (33, 4)), ("points 484 + 64", (nG, nH), (484, 64)), ("S2 8/8, 16/16", (ci_ok, sign_ok), (8, 16))):
        check("S61 " + nm, val == exp, val)
    check("S61 P0 differences -0.0018 to +0.0022 (manuscript: -0.002 to +0.002)", (round(d0[0], 4), round(d0[1], 4)) == (-0.0018, 0.0022), d0)
    check("S61 largest differences 0.0023 / 0.0023 / 0.0043", (round(mx1, 4), round(mx2, 4), round(mx3, 4)) == (0.0023, 0.0023, 0.0043), (mx1, mx2, mx3))
    check("S61 constants for mixed anomalies of size 2: 0.825, -0.171", (round(J["G|mix|2"]["phi0"], 3), round(J["G|mix|2"]["kappa"], 3)) == (0.825, -0.171))
    check("S61 V in the points file equals the mean V_e of the run (cell 0 PS, cell 111 PS)",
          abs(V[(0, "PS")] - D[(D.cell == 0) & (D.ref == "PS")].Ve.mean()) < 1e-6 and abs(V[(111, "PS")] - D[(D.cell == 111) & (D.ref == "PS")].Ve.mean() / 0.25) < 1e-6,
          (V[(0, "PS")], D[(D.cell == 0) & (D.ref == "PS")].Ve.mean(), V[(111, "PS")], D[(D.cell == 111) & (D.ref == "PS")].Ve.mean()))
    v_cm = [(n_, float(D[(D.cell == c_) & (D.ref == "CG")].Ve.mean())) for c_, n_ in ((1, 3), (2, 5), (0, 10), (3, 20))]
    check("S61 unit of V_e: the fully observed cell mean follows (1 - 1/144)/N, not (1 - 1/12)/N (N = 3, 5, 10, 20)",
          all(abs(v - (1 - 1 / 144) / n_) < 0.01 * v and abs(v - (1 - 1 / 12) / n_) > 0.05 * v for n_, v in v_cm), v_cm)
    for txt in ("at all 298 points", "at all 187 points", "at all 245 points", "in all 555 pairs", "1600 of 1607", "at all 37 points", "at all 6 for the AUC-PR", "All seven registered rules were met"):
        check("manuscript has: " + txt, txt in MS)


def r3_rules(D, col, nrep):
    sub = D[D.rep < nrep]
    M = sub.groupby(["cell", "ref"])[col].mean()
    VE = (sub.sdR ** 2 - 1.0).groupby([sub.cell, sub.ref]).mean()
    size = {100: 1, 101: 3, 102: 1, 103: 3, 104: 1, 105: 3}
    a1, a2, a3, sp = {}, {}, {}, []
    for c in size:
        ps, ci, cf, cg, ps1 = (M[(c, r)] for r in ("PS", "CI", "CF", "CG", "PS1"))
        a1[c], a2[c], a3[c] = (ps - cf) / (ps - ci), (ps - cg) / (ps - ci), (ps1 - ps) / (ps - ci)
        refs = ["PS", "PS1", "CI", "CF", "CG", "NM"]
        sp.append(float(spearmanr([M[(c, r)] for r in refs], [-VE[(c, r)] for r in refs]).statistic))
    held = lambda d, target: sum(abs(v - target) <= (0.5 if size[k] == 1 else 0.25) for k, v in d.items())
    gap = {g_: M[(c, "PS")] - M[(c, "CI")] for g_, c in enumerate(range(106, 111))}
    mono = all(M[(k + 1, r)] < M[(k, r)] for k in range(106, 110) for r in ("PS", "CI"))
    diffs = [M[(c, r)] - M[(b, r)] for c, b in ((111, 2), (112, 2), (113, 7), (114, 7)) for r in ("CF", "CG", "CI", "PS", "PS1")]
    c2 = {c: M[(c, "PS")] - M[(c, "CI")] for c in (2, 7, 111, 112, 113, 114)}
    rng = lambda d, f="{:.2f}": f.format(min(d.values())) + "–" + f.format(max(d.values()))
    by = lambda d, s_: {k: v for k, v in d.items() if size[k] == s_}
    return dict(a1=a1, a2=a2, a3=a3, sp=sp, gap=gap, mono=mono, diffs=diffs, c2=c2,
                A1=f"{rng(a1)} ({held(a1, 1.23)}/6)",
                A2=f"size 1: {rng(by(a2, 1))}; size 3: {rng(by(a2, 3))} ({held(a2, 1.56)}/6)",
                A3=f"{sg(min(a3.values()), 2)} to {sg(max(a3.values()), 2)} ({held(a3, 0.04)}/6)",
                A4=(f"{sg(max(sp), 2)} in all six" if round(min(sp), 2) == round(max(sp), 2) else f"{sg(min(sp), 2)} to {sg(max(sp), 2)}") + f" ({sum(s_ >= 0.9 for s_ in sp)}/6)",
                B1="$g^{*}=" + str(min(k for k in gap if gap[k] < 0)) + "$ (" + sg(gap[2], 3) + " at $g=2$)",
                B2=("monotone" if mono else "not monotone") + f"; {sg(gap[1], 3)}, {sg(gap[3], 3)}, {sg(gap[4], 3)}",
                B3=sg(gap[0], 3),
                C1=f"{sum(abs(x) <= 0.01 for x in diffs)} of 20; largest difference {max(abs(x) for x in diffs):.3f}",
                C2=f"{sg(c2[111], 3)} / {sg(c2[112], 3)} (base {sg(c2[2], 3)}); {sg(c2[113], 3)} / {sg(c2[114], 3)} (base {sg(c2[7], 3)})")


def t62(L, D, des, MS):
    C = pd.read_csv(ROOT / "results/expR1/sim/contrasts.csv", encoding="utf-8-sig")
    assert len(C) == 43, len(C)
    W = {}

    def paired(cell, a, b, col, nrep=1000):
        key = (cell, col)
        if key not in W:
            sub = D[D.cell == cell]
            W[key] = sub.pivot(index="rep", columns="ref", values=col).sort_index()
        d = (W[key][a] - W[key][b]).to_numpy()[:nrep]
        assert len(d) == nrep, (cell, a, b, len(d))
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

    rows, res, rep100, nb, keep, changed = [], {}, 0.0, 0, 0, []
    for r in C.itertuples():
        m100, _ = paired(r.cell, r.a, r.b, "auc_pr", 100)
        rep100 = max(rep100, abs(m100 - r.mean))
        mp, sp_ = paired(r.cell, r.a, r.b, "auc_pr")
        mr, sr = paired(r.cell, r.a, r.b, "auroc")
        v100, v1000 = VERD[r.verdict], verdict(mp, sp_)
        border = abs(abs(r.mean) - 0.01) <= 0.003
        nb += border
        if not border:
            keep += v100 == v1000
        if v100 != v1000:
            changed.append((r.cell, r.a, r.b, v100, v1000, border))
        res[(r.cell, r.a, r.b)] = (mp, sp_, mr, sr)
        se4 = lambda x: f"{x:.4f}" if x >= 0.00005 else f"{x:.5f}"                  # 네 자리에서 0 이 되는 SE 는 다섯 자리로
        rows.append([r.cell, design_label(des[r.cell]), f"{r.a} {MINUS} {r.b}" + (" †" if border else ""), f"{sg(r.mean)} ({v100})",
                     f"{sg(mp)} ({se4(sp_)}) [{sg(mp - 1.96 * sp_)}, {sg(mp + 1.96 * sp_)}]", v1000, f"{sg(mr)} ({se4(sr)}) [{sg(mr - 1.96 * sr)}, {sg(mr + 1.96 * sr)}]"])
    T14 = [(0, "PS", "CI", "+0.0173", "+0.0084"), (0, "PS", "NM", "+0.1999", "+0.1973"), (5, "PS", "NM", "+0.2102", "+0.1740"), (25, "PS", "CG", "+0.1416", "+0.0681"),
           (25, "PS", "CI", "+0.0570", "+0.0405"), (26, "PS", "CG", "+0.0833", "+0.0805"), (26, "PS", "CI", "-0.0084", "+0.0221"), (29, "PS", "CG", "+0.1394", "+0.0717"),
           (29, "PS", "CI", "+0.0451", "+0.0360"), (10, "PS", "CI", "+0.0325", "+0.0147"), (4, "NM", "PS", "+0.0034", "+0.0016"), (4, "PS1", "NM", "-0.0005", "-0.0002"),
           (23, "CMI", "CI", "+0.0313", "+0.0379"), (23, "PSH", "PS", "+0.0163", "+0.0215"), (23, "PSH", "CMI", "+0.0097", "+0.0134"), (22, "CMI", "CI", "+0.0056", "+0.0096"),
           (22, "PSH", "PS", "+0.0028", "+0.0053")]
    bad = [(k[:3], f"{res[k[:3]][0]:+.4f}", f"{res[k[:3]][2]:+.4f}") for k in T14 if (f"{res[k[:3]][0]:+.4f}", f"{res[k[:3]][2]:+.4f}") != (k[3], k[4])]
    check("S62 the 17 contrasts of Table 14: values with 1000 replicates as printed in the manuscript", not bad, bad)
    check("S62 Table 14 values are in the manuscript text", all(k[3].replace("-", MINUS) in MS and k[4].replace("-", MINUS) in MS for k in T14))
    se_p = [res[k[:3]][1] for k in T14]
    se_r = [res[k[:3]][3] for k in T14]
    check("S62 SE of the Table 14 contrasts: 0.0001-0.0012 (AUC-PR), below 0.001 (AUROC)", (round(min(se_p), 4), round(max(se_p), 4)) == (0.0001, 0.0012) and max(se_r) < 0.001, (min(se_p), max(se_p), max(se_r)))
    check("S62 first 100 replicates reproduce the registered contrasts", rep100 < 5e-5, rep100)
    check("S62 P6: 4 near the threshold, 39 of 39 kept, one changed (cell 26 PS - CI, loss to tie)", (nb, keep, changed) == (4, 39, [(26, "PS", "CI", "loss", "tie", True)]), (nb, keep, changed))
    opp = [k for k, v in res.items() if (v[0] > 0) != (v[2] > 0)]

    # (b) R3-1 의 규칙
    e100, e1000, a1000 = r3_rules(D, "auc_pr", 100), r3_rules(D, "auc_pr", 1000), r3_rules(D, "auroc", 1000)
    rb = [
        ["A1 (PS − CF)/(PS − CI)", "1.23; within ±0.25 (±0.5 at anomaly size 1), six cells"],
        ["A2 (PS − CG)/(PS − CI)", "1.56; same tolerance"],
        ["A3 (PS1 − PS)/(PS − CI)", "+0.04; same tolerance"],
        ["A4 Spearman of the metric and $-V_e$ over six references", "at least 0.9 in every cell"],
        ["B1 gap at which PS − CI changes sign (value at $g=2$)", "$g^{*}=3$ ± 1"],
        ["B2 PS and CI fall with $g$; PS − CI at $g=1$, 3, 4", "monotone; signs +, −, −"],
        ["B3 PS − CI at $g=0$", "+0.033 ± 0.01"],
        ["C1 values within ±0.01 of the cell with $s=1$", "at least 18 of 20"],
        ["C2 PS − CI at $s=0.5$ / $s=2$ (base cell)", "within ±0.01 of the base cell"],
    ]
    for row, key in zip(rb, ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "C1", "C2")):
        row.extend([e100[key], e1000[key], a1000[key]])
    # (c) 끝 간격: V_e 의 식 (R3-1 실행 전 계산) 과 관측
    EG = {int(e["g"]): e for e in json.loads(read(AO / "93_r3_predictions.json"))["end_gap"]}
    assert sorted(EG) == [0, 1, 2, 3, 4], sorted(EG)
    est100 = (D[D.rep < 100].sdR ** 2 - 1.0).groupby([D[D.rep < 100].cell, D[D.rep < 100].ref]).mean()
    est = (D.sdR ** 2 - 1.0).groupby([D.cell, D.ref]).mean()
    tru = D.Ve.groupby([D.cell, D.ref]).mean()
    rcg, ex100, ex_est, ex_tru = [], {}, {}, {}
    for g_ in range(5):
        c = 106 + g_
        assert des[c]["miss"] == ("END" if g_ else "MCAR") and des[c]["r"] == g_ and des[c]["N"] == 5, (c, des[c])
        fp, fc = EG[g_]["Ve_PS"], EG[g_]["Ve_CI"]
        ex100[g_], ex_est[g_], ex_tru[g_] = est100[(c, "PS")] - fp, est[(c, "PS")] - fp, tru[(c, "PS")] - fp
        rcg.append([f"{g_} ({c})", f"{fp:.3f}", f"{est100[(c, 'PS')]:.3f}", f"{est[(c, 'PS')]:.3f}", f"{tru[(c, 'PS')]:.3f}", f"{fc:.3f}", f"{est100[(c, 'CI')]:.3f}", f"{est[(c, 'CI')]:.3f}", f"{tru[(c, 'CI')]:.3f}"])
    lam_eg = {round(e["lam"], 2) for e in EG.values()}
    pct = lambda ex: [100 * ex[g_] / EG[g_]["Ve_PS"] for g_ in range(5)]
    L += [r"**Table S62.** Registered simulation R4-1: the registered contrasts and the rules of R3-1 with 1000 replicates (main text Section 4.8, Tables 14 and 15). (a) The 43 contrasts registered for the simulation of Section 4.8, all of Table 14 among them: mean paired difference of the test AUC-PR over the 100 replicates of the registered run with its verdict (win or loss beyond $\max(0.01,2\,\mathrm{SE})$, otherwise tie); the same with 1000 replicates, with the standard error, the 95 % interval (mean ± 1.96 SE) and the verdict by the same rule; and, post hoc, the AUROC of the same contrast with 1000 replicates. A dagger marks the four contrasts whose mean over 100 replicates lies within 0.003 of ±0.01, for which rule P6 made no prediction. Design labels as in Table S47; references as in Table S61. (b) The rules of R3-1 (Table 15) recomputed from the output of R4-1: with replicates 0–99, which are the registered run of R3-1; with all 1000 replicates in the AUC-PR, as registered in rule P5; and, post hoc, with all 1000 replicates in the AUROC, with the same tolerances. As in the registered run, $V_e$ in rule A4 is estimated as $\mathrm{sd}_R^{2}-\sigma^{2}$. Counts in brackets are the cells within the tolerance. (c) End gap (group B: five windows, the last $g$ steps of every training window removed; cells 106–110): $V_e$ of the P-spline and of interpolation from the formulas of Section 3.6, computed before R3-1 was run with $\lambda$ fixed at " + f"{min(lam_eg):.2f}" + r"; estimated as $\mathrm{sd}_R^{2}-\sigma^{2}$, as in the registered run, from replicates 0–99 and from all 1000; and the true $V_e$, from the known profile, with 1000 replicates.", ""]
    L += tb(["(a) Cell", "Design", "Contrast", "100 replicates: mean (verdict)", "1000 replicates, AUC-PR: mean (SE) [95 % interval]", "Verdict", "1000 replicates, AUROC (post hoc): mean (SE) [95 % interval]"], rows)
    L += tb(["(b) Rule of R3-1", "Registered value and tolerance", "AUC-PR, replicates 0–99", "AUC-PR, 1000 replicates", "AUROC, 1000 replicates (post hoc)"], rb)
    L += tb(["(c) Gap $g$ (cell)", "P-spline: formula", "estimated, replicates 0–99", "estimated, 1000 replicates", "true, 1000 replicates",
             "Interpolation: formula", "estimated, replicates 0–99", "estimated, 1000 replicates", "true, 1000 replicates"], rcg)
    r2_ = lambda lo, hi: f"{lo:.2f}–{hi:.2f}"
    pe, pt = pct(ex_est), pct(ex_tru)
    g2a, g3a, g4a = paired(108, "PS", "CI", "auroc"), paired(109, "PS", "CI", "auroc"), paired(110, "PS", "CI", "auroc")
    check("S62 end gap in the AUROC: PS - CI +0.0101 at g = 2 (beyond 2 SE), -0.0007 (SE 0.0009) at g = 3 (within 1 SE), -0.0201 at g = 4",
          (round(g2a[0], 4), round(g3a[0], 4), round(g3a[1], 4), round(g4a[0], 4)) == (0.0101, -0.0007, 0.0009, -0.0201) and g2a[0] > 2 * g2a[1] and abs(g3a[0]) < g3a[1] and g4a[0] < -2 * g4a[1],
          (g2a, g3a, g4a))
    opp_big = [k for k in opp if abs(res[k][0]) > 2 * res[k][1] and abs(res[k][2]) > 2 * res[k][3]]
    opp_small = [k for k in opp if k not in opp_big]
    L += [f"Outcome. (a) The first 100 replicates reproduce the registered means (largest difference {sci(rep100)}). The 39 contrasts away from the threshold kept their verdicts; of the four near it, one changed: three windows at 70 % loss, PS − CI, from a loss ({sg(float(C[(C.cell == 26) & (C.b == 'CI')]['mean'].iloc[0]))}) to a tie ({sg(res[(26, 'PS', 'CI')][0])}, SE {res[(26, 'PS', 'CI')][1]:.4f}). "
          + "The AUROC contrast has the sign of the AUC-PR contrast except in "
          + "; ".join(f"cell {k[0]}, {k[1]} − {k[2]} (AUC-PR {sg(res[k][0])}, AUROC {sg(res[k][2])})" for k in opp_big)
          + (", and in " + "; ".join(f"cell {k[0]}, {k[1]} − {k[2]}" for k in opp_small) + ", where both differences are at most 0.0002 in size. " if opp_small else ". ")
          + "(b) With 1000 replicates the rules gave the verdicts expected before the run: A2 failed again, as expected for the concentrated error of the cell mean with unit fill (Remark 5(c)), and C1, which had failed with 100 replicates, was met. In the AUROC the ratio A2 is "
          + f"{min(a1000['a2'].values()):.2f}–{max(a1000['a2'].values()):.2f}, below the registered 1.56 in every cell, whereas in the AUC-PR it is above it in every cell: the concentrated error of unit fill costs less AUROC, and more AUC-PR, than its $V_e$ gives (the direction stated before the run, Table S61). "
          + f"For the end gap (B1, B2) the sign of PS − CI changes at two steps in the AUC-PR and later in the AUROC, in which the P-spline is ahead up to two steps ({sg(g2a[0])}, SE {g2a[1]:.4f}, at $g=2$) and the difference at three steps ({sg(g3a[0])}, SE {g3a[1]:.4f}) is within one standard error of zero. "
          + f"(c) With 1000 replicates the estimated $V_e$ of the P-spline exceeds the formula by {r2_(min(ex_est[g_] for g_ in (0, 1, 2)), max(ex_est[g_] for g_ in (0, 1, 2)))} for $g\\le2$, by {ex_est[3]:.2f} at $g=3$ and by {ex_est[4]:.2f} at $g=4$ ({min(pe):.0f}–{max(pe):.0f} % of the formula value), "
          + f"and the true $V_e$ by {r2_(min(ex_tru[g_] for g_ in (0, 1, 2)), max(ex_tru[g_] for g_ in (0, 1, 2)))}, {ex_tru[3]:.2f} and {ex_tru[4]:.2f} ({min(pt):.0f}–{max(pt):.0f} %); with replicates 0–99 the estimated excess is at most {max(ex100[g_] for g_ in (0, 1, 2, 3)):.2f} for $g\\le3$ and {ex100[4]:.2f} at $g=4$.", ""]
    check("S62 sign differences between the metrics: cell 26 PS - CI beyond 2 SE in both; cell 22 NMed - NM within noise", opp_big == [(26, "PS", "CI")] and opp_small == [(22, "NMed", "NM")]
          and all(abs(res[k][0]) <= 0.0002 and abs(res[k][2]) <= 0.0002 for k in opp_small), (opp_big, opp_small))
    check("S62 ratio A2 with 1000 replicates: above 1.56 in every cell in AUC-PR, below it in every cell in AUROC", min(e1000["a2"].values()) > 1.56 and max(a1000["a2"].values()) < 1.56,
          (min(e1000["a2"].values()), max(a1000["a2"].values())))
    check("S62 (c) end gap, 1000 replicates, estimated: 0.02-0.04, 0.09, 0.17 (9-23 %) (manuscript Section 4.8 and Table 1)",
          (round(min(ex_est[g_] for g_ in (0, 1, 2)), 2), round(max(ex_est[g_] for g_ in (0, 1, 2)), 2), round(ex_est[3], 2), round(ex_est[4], 2), round(min(pe)), round(max(pe))) == (0.02, 0.04, 0.09, 0.17, 9, 23), (ex_est, pe))
    check("S62 (c) end gap, 1000 replicates, true: 0.02-0.05, 0.11, 0.25 (12-25 %)",
          (round(min(ex_tru[g_] for g_ in (0, 1, 2)), 2), round(max(ex_tru[g_] for g_ in (0, 1, 2)), 2), round(ex_tru[3], 2), round(ex_tru[4], 2), round(min(pt)), round(max(pt))) == (0.02, 0.05, 0.11, 0.25, 12, 25), (ex_tru, pt))
    check("S62 (c) end gap, replicates 0-99: at most 0.04 for g <= 3, 0.20 at g = 4", (round(max(ex100[g_] for g_ in (0, 1, 2, 3)), 2), round(ex100[4], 2)) == (0.04, 0.20), ex100)
    for txt in ("0.02–0.04 for $g\\le2$, 0.09 at $g=3$ and 0.17 at $g=4$", "0.02–0.05, 0.11 and 0.25 (12–25 %)", "by at most 0.04 for $g\\le3$ and by 0.20 at $g=4$"):
        check("manuscript has: " + txt, txt in MS)
    # 원고 표 15 의 값
    exp100 = dict(A1="1.19–1.28 (6/6)", A2="size 1: 1.52–1.97; size 3: 1.85–2.07 (3/6)", B1="$g^{*}=2$ (" + MINUS + "0.023 at $g=2$)", B3="+0.034")
    for k, v in exp100.items():
        check(f"S62 Table 15, 100 replicates, {k}: {v}", e100[k] == v, e100[k])
    check("S62 Table 15, 100 replicates: A3 -0.09 to +0.08, A4 +0.94 to +1.00", e100["A3"].startswith(f"{MINUS}0.09 to +0.08 (6/6)") and e100["A4"].startswith("+0.94 to +1.00"), (e100["A3"], e100["A4"]))
    check("S62 Table 15, 100 replicates: B2 +0.023, -0.049, -0.070; C1 16 of 20, misses <= 0.013; C2",
          e100["B2"] == f"monotone; +0.023, {MINUS}0.049, {MINUS}0.070" and e100["C1"] == "16 of 20; largest difference 0.013" and e100["C2"] == "+0.029 / +0.036 (base +0.033); +0.037 / +0.045 (base +0.043)",
          (e100["B2"], e100["C1"], e100["C2"]))
    exp1000 = dict(A1="1.21–1.28 (6/6)", A2="size 1: 1.57–1.89; size 3: 1.84–2.09 (3/6)", B1="$g^{*}=2$ (" + MINUS + "0.020 at $g=2$)", B3="+0.033", B2=f"monotone; +0.021, {MINUS}0.057, {MINUS}0.073",
                   C2="+0.028 / +0.037 (base +0.033); +0.036 / +0.045 (base +0.042)")
    for k, v in exp1000.items():
        check(f"S62 Table 15, 1000 replicates, {k}: {v}", e1000[k] == v, e1000[k])
    check("S62 Table 15, 1000 replicates: A3 -0.04 to -0.00, A4 +1.00 in all six, C1 20 of 20",
          e1000["A3"].startswith(f"{MINUS}0.04 to {MINUS}0.00 (6/6)") and e1000["A4"] == "+1.00 in all six (6/6)" and e1000["C1"].startswith("20 of 20"), (e1000["A3"], e1000["A4"], e1000["C1"]))
    check("S62 AUROC ratios: A1 1.14-1.22, A2 1.14-1.37 (Table 1)",
          (round(min(a1000["a1"].values()), 2), round(max(a1000["a1"].values()), 2), round(min(a1000["a2"].values()), 2), round(max(a1000["a2"].values()), 2)) == (1.14, 1.22, 1.14, 1.37))


# ------------------------------------------------------------------ S63 R4-2
def t63(L, MS):
    T = md_tables(AO / "107_r4_2_judge.md")
    des = {c["id"]: c["cfg"] for c in json.loads(read(R4 / "r4-2" / "design.json"))}
    assert sorted(des) == list(range(200, 212))
    _, _, d0 = find_table(T, "\u03c1", "ORACLE \ud3c9\uade0")                        # ρ, ORACLE 평균
    _, _, d1 = find_table(T, "D\u0302_A", "c\u03044")                                # D̂_A, c̄4
    _, _, d23 = find_table(T, "CI V\u0304_e")
    _, _, d4 = find_table(T, "AUROC \ucc28")                                          # AUROC 차
    _, _, d5 = find_table(T, "\uc9c0\ud45c")                                          # 지표
    _, _, e1 = find_table(T, "D_A(END) \u2212 D_A(U)")
    _, _, e3 = find_table(T, "D_A(FRONT) \u2212 D_A(U)")
    _, _, e4 = find_table(T, "\uaddc\uce59")                                          # 규칙
    _, he, ea = find_table(T, "V_rest", "V_last")
    _, _, f1 = find_table(T, "\uc774\uc0c1", "ORACLE \ud3c9\uade0")                  # 이상, ORACLE 평균
    _, hf, fa = find_table(T, "V_H", "V_L")
    assert (len(d0), len(d1), len(d23), len(d4), len(d5), len(e1), len(e3), len(e4), len(ea), len(f1), len(fa)) == (4, 36, 2, 3, 2, 6, 6, 6, 60, 2, 20)
    inr = [r for r in d1 if r[8] != "\ubc94\uc704 \ubc16"]                             # 범위 밖
    d1max = max(abs(fnum(r[6])) for r in inr)
    judged = [r for r in ea if r[13]]
    e2max = max(abs(fnum(r[11])) for r in judged)
    e2out = max(abs(fnum(r[11])) for r in ea if not r[13] and r[3] not in ("NM", "NMed"))
    e3max = max(abs(fnum(r[2])) for r in e3)
    fj = [r for r in fa if r[10]]
    f2max = max(abs(fnum(r[9])) for r in fj)
    f3 = [fnum(r[11]) for r in fj]
    e4a, e4b = [fnum(r[4]) for r in e4 if r[0] == "1"], [fnum(r[4]) for r in e4 if r[0] == "3"]
    j = lambda xs: ", ".join(mn(x) for x in xs)
    R = r"$\max(%s,3\,\mathrm{SE})$"
    ra = [
        ["D0", r"AR(1) noise within the row: the mean AUROC of the known reference equals $\Phi(0)$ = " + d0[0][2] + ", the value under independence, within " + R % "0.003" + " in the four cells", j(r[3] for r in d0), "met"],
        ["D1", r"Inside $R_A$: $D_A$ equals the additional-noise value $\hat D_A$ within " + R % "0.005" + " at 90 % or more of the points", f"{len(inr)} of {len(inr)}; largest difference {d1max:.4f}", "met"],
        ["D2", r"Cell mean, nothing missing: $V_e$ equals the formula within 0.003 ($\rho=0.3$, 0.6)", f"{d23[0][2]}, {d23[1][2]} against {d23[0][3]}, {d23[1][3]}", "met"],
        ["D3", "P-spline, nothing missing: $V_e$ within 20 % of the formula", f"{d23[0][5]}, {d23[1][5]} against {d23[0][6]}, {d23[1][6]} ({mn(d23[0][7]).replace('%', ' %')}, {mn(d23[1][7]).replace('%', ' %')}); median $\\hat\\lambda$ {d23[0][9]}, {d23[1][9]} against {d23[0][10]}, {d23[1][10]}", "met"],
        ["D4", r"PS − CI, paired, equals the formula within " + R % "0.003" + " (AUROC) and " + R % "0.005" + r" (AUC-PR), and falls with $\rho$",
         f"AUROC {mn(d4[1][1])}, {mn(d4[2][1])} against {mn(d4[1][3])}, {mn(d4[2][3])}; AUC-PR {mn(d4[1][6])}, {mn(d4[2][6])} against {mn(d4[1][8])}, {mn(d4[2][8])}; at $\\rho=0$ (R4-1, cell 0) {mn(d4[0][1])} and {mn(d4[0][6])}", "met"],
        ["D5", r"Five windows, 50 % loss: PS − CI is positive and falls from $\rho=0$ (R4-1, cell 28) to 0.3 and to 0.6, in both metrics", f"AUROC {j(d5[0][1:4])}; AUC-PR {j(d5[1][1:4])}", "met"],
        ["E1", r"Placement: $D_A$ at the last step minus $D_A$ under uniform placement is positive at size 1 and negative at size 3, beyond 3 SE (PS, PS1, CI)", f"size 1: {j(r[2] for r in e1[:3])}; size 3: {j(r[2] for r in e1[3:])}", "met"],
        ["E2", r"$D_A$ equals the calculation with the measured mean squares of the error (other steps, last step, anomalous cells) within " + R % "0.01" + " at 16 or more of the 18 points (PS, PS1, CI in six cells)", f"{len(judged)} of {len(judged)}; largest difference {e2max:.4f}", "met"],
        ["E3", r"Anomalies confined to the first six steps are not distinguishable from uniform placement: the difference of $D_A$ is at most " + R % "0.01" + " in absolute value", f"largest difference {e3max:.4f}", "met"],
        ["E4", "At the last step the calculation with $V_e$ alone is off by more than 0.01: too low at size 1, too high at size 3 ($D_A$ minus the calculation)", f"size 1: {sg(min(e4a))} to {sg(max(e4a))}; size 3: {sg(max(e4b))} to {sg(min(e4b))}", "met"],
        ["E5", "Size 1, last step, P-spline: $D_A$ is positive beyond 3 SE (a reference with error has a higher AUROC than the known reference)", f"{mn(e4[0][2])} (SE {[r for r in ea if r[0] == '205' and r[3] == 'PS'][0][9]})", "met"],
        ["F1", r"Unequal variances (noise SD doubled at three steps): the mean AUROC of the known reference equals the value of the two-variance formula within " + R % "0.003", f"{f1[0][3]}, {f1[1][3]} against {f1[0][2]}, {f1[1][2]}", "met"],
        ["F2", r"$D_A$ equals the two-variance calculation within " + R % "0.005" + " (PS, PS1, CI)", f"{len(fj)} of {len(fj)}; largest difference {f2max:.4f}", "met"],
        ["F3", r"$D_A/V_e$ lies in $[-0.14,-0.08]$ and differs from the equal-variance $\kappa=-0.1749$ by more than 3 SE", f"{un(min(f3), 3)} to {un(max(f3), 3)}", "met"],
    ]
    # 점 목록 (예전 (b)–(d)) 은 찍지 않는다. 저장소의 점 파일에 판정 기록의 표와 같은 값이 있는지만 본다 (2026-12-27).
    P2 = pd.read_csv(AO / "107_r4_2_points.csv").set_index(["cell", "ref"])
    need = {"V", "c4", "q4", "Vrest", "Vlast", "VA", "VH", "VL", "auroc", "auc_pr", "DA", "DA_se", "DP", "DP_se"}
    near = lambda txt, x, d: abs(fnum(txt) - x) <= 0.5 * 10 ** -d + 1e-9
    k1 = lambda r: (int(r[0]), r[1])                                   # AR(1) 의 표: 칸, 참조
    k3 = lambda r: (int(r[0]), r[3])                                   # 배치의 표: 칸, 크기, 배치, 참조
    k2 = lambda r: (int(r[0]), r[2])                                   # 분산이 다른 칸의 표: 칸, 이상, 참조
    same = (all(near(r[2], P2.V[k1(r)], 4) and near(r[3], P2.c4[k1(r)], 2) and near(r[4], P2.DA[k1(r)], 4) for r in d1)
            and all(near(r[4], P2.Vrest[k3(r)], 3) and near(r[5], P2.Vlast[k3(r)], 3) and near(r[6], P2.VA[k3(r)], 3) and near(r[7], P2.V[k3(r)], 3)
                    and near(r[8], P2.DA[k3(r)], 4) and near(r[9], P2.DA_se[k3(r)], 4) for r in ea)
            and all(near(r[3], P2.VH[k2(r)], 3) and near(r[4], P2.VL[k2(r)], 3) and near(r[5], P2.V[k2(r)], 3) and near(r[6], P2.DA[k2(r)], 4) and near(r[7], P2.DA_se[k2(r)], 4) for r in fa))
    check("S63 the points file has the values by design cell and reference that are not printed (120 rows; agrees with the tables of the judgement record)",
          need <= set(P2.columns) and len(P2) == 120 and same, (sorted(need - set(P2.columns)), len(P2), same))
    # (b), 예전 (e): 본문의 옛 Table 16 에만 있던 값. 실행 전에 적어 둔 값은 등록한 계획서의 표에서 읽는다 (2026-12-27).
    plan = [t for t in md_tables(ROOT / "doc" / "registered" / "R4" / "\uc2e4\ud5d8R4-2_\uacc4\ud68d.md") if "FRONT" in t[1] and "U" in t[1] and "END" in t[1]]
    assert len(plan) == 1 and len(plan[0][2]) == 4, [t[1] for t in plan]
    pre = {k: " / ".join(mn(c.replace("*", "")) for c in r[2:5]) for k, r in zip((("PS", "1"), ("PS", "3"), ("CI", "1"), ("CI", "3")), plan[0][2])}
    assert [r[1] for r in plan[0][2]] == ["1", "3", "1", "3"] and plan[0][2][0][0].startswith("P-spline") and not plan[0][2][2][0].startswith("P-spline")
    obs = {}
    for ref, size in pre:
        got = {r[2]: r[8] for r in ea if r[3] == ref and r[1] == size}
        assert sorted(got) == ["END", "FRONT", "U"], (ref, size, got)
        obs[(ref, size)] = " / ".join(mn(got[p]) for p in ("U", "END", "FRONT"))        # 판정표의 네 자리 그대로 (다시 반올림하지 않는다)
    re_ = [[f"{ref}, size {size}", pre[(ref, size)], obs[(ref, size)]] for ref, size in pre]
    L += [r"**Table S63.** Registered simulation R4-2 (main text Section 4.8): rules and outcomes. Twelve design cells with 1000 replicates each, registered together with R4-1 and before either was run; generator, references and scoring as in R4-1, with one assumption of Theorem 1 relaxed at a time. Cells 200–203: AR(1) noise within the row with correlation $\rho$ and unit variance (200, 201: ten windows, nothing missing; 202, 203: five windows, 50 % random loss; mixed anomalies of size 2). Cells 204–209: five windows with the last step empty in every training window, and one-step spikes of size 1 (204–206) or 3 (207–209) placed uniformly over the steps, always at the last step, or within the first six steps. Cells 210, 211: the noise SD doubled at three of the twelve steps, ten windows, nothing missing, spikes or level shifts of size 2, the score standardised by one scale per row. Notation and references as in Table S61; $D_A$ is the AUROC of a reference minus that of the known reference, paired by replicate, with its standard error (SE). (a) The fourteen registered rules. In rule F2 the two-variance calculation uses the mean squares of the centred reference error over the three steps with the larger variance and over the other nine. (b) Cells 204–209: $D_A$ of the P-spline and of the cell mean with interpolation as written down before the run, computed from the formulas with the smoothing parameter fixed at 1.08, next to the observed values; rule E2 is judged with the mean squares measured in the run, not with these values. The values by design cell and reference ($V_e$, kurtosis, these mean squares, the mean AUROC and AUC-PR, $D_A$ and $D_P$) are in analysis/out/107_r4_2_points.csv in the repository, one row per design cell and reference, and the calculations compared with them in analysis/out/107_r4_2_judge.md.", ""]
    L += tb(["(a) Rule", "Criterion fixed before the run", "Result", "Outcome"], ra)
    L += tb(["(b) Reference, size", r"Written down before the run ($\lambda$ fixed at 1.08): uniform / last step / first six steps", "Observed $D_A$: uniform / last step / first six steps"], re_)
    check("S63(b) values written down before the run, as in the registered plan",
          [pre[k] for k in pre] == [x.replace("-", MINUS) for x in ("-0.013 / +0.017 / -0.016", "-0.013 / -0.040 / -0.011", "-0.023 / +0.002 / -0.025", "-0.023 / -0.044 / -0.021")], pre)
    old16 = ((-0.014, 0.015, -0.018), (-0.013, -0.037, -0.011), (-0.022, -0.002, -0.027), (-0.022, -0.040, -0.021))   # 본문의 옛 Table 16 (세 자리)
    check("S63(b) observed values agree with the former Table 16 of the main text to its three decimals",
          all(abs(fnum(v) - o) <= 0.00051 for k, row in zip(obs, old16) for v, o in zip(obs[k].split(" / "), row)), obs)
    out_n = len(d1) - len(inr)
    L += [f"Outcome. All fourteen rules were met. With AR(1) noise the relation between $V_e$ and the AUROC is unchanged inside the range; of the {len(d1)} points of cells 200–203, the {out_n} outside it are the node mean and the node median, and in the cells with 50 % loss also the four references based on the cell mean or the cellwise median. What changes is $V_e$ itself: for the P-spline it rises with $\\rho$, while for the cell mean it does not (rules D2 and D3). "
          + f"With the anomalies always at the last step, which is empty in every training window, $V_e$ alone does not determine the AUROC (rule E4), whereas the calculation with separate mean squares for the anomalous and the other cells agreed with $D_A$ within {e2max:.4f} at the {len(judged)} points of the rule (Remark 5(b)); at the points outside the rule the largest difference was {e2out:.4f} for the references other than the node mean and the node median. "
          + f"With unequal variances the AUROC changes by {un(min(f3), 3)} to {un(max(f3), 3)} per unit $V_e$ at the six points of the rule, about half of the $\\kappa$ of the equal-variance case ($-0.1749$): the constant of Theorem 1 does not apply, although the two-variance calculation agreed within {f2max:.4f}.", ""]
    check("S63 D0 0.8238/0.8231/0.8246/0.8231 against 0.8250", [r[3] for r in d0] == ["0.8238", "0.8231", "0.8246", "0.8231"] and all(r[2] == "0.8250" for r in d0))
    check("S63 D1 20 of 20 within 0.001; 36 points", len(inr) == 20 and d1max < 0.001 and len(d1) == 36, (len(inr), d1max))
    check("S63 E2 18 of 18 within 0.003; E3 at most 0.006", len(judged) == 18 and e2max < 0.003 and round(e3max, 3) == 0.006, (len(judged), e2max, e3max))
    check("S63 E4 0.02-0.03 in either direction", 0.0175 <= min(e4a) and max(e4a) < 0.03 and -0.03 < min(e4b) and max(e4b) <= -0.0175, (e4a, e4b))
    check("S63 F1 0.791-0.792", {round(fnum(r[3]), 3) for r in f1} == {0.791, 0.792}, [r[3] for r in f1])
    check("S63 F2 six points within 0.0002", len(fj) == 6 and round(f2max, 4) <= 0.0002, (len(fj), f2max))
    check("S63 F3 -0.094 to -0.088", (round(min(f3), 3), round(max(f3), 3)) == (-0.094, -0.088), (min(f3), max(f3)))
    for txt in ("All fourteen registered rules were met", "at all 20 points inside the range", "matched all 18 points within 0.003", "matched all six points within 0.0002"):
        check("manuscript has: " + txt, txt in MS)


# ------------------------------------------------------------------ 번호
RENUM = {"57": "56", "59": "57", "60": "58", "61": "59", "62": "60", "63": "61"}


def renumber(text):
    """예전 표 번호를 최종 번호로 바꾼다. 부르지 않는 표(S56, S58)의 번호가 글에 남아 있으면 멈춘다."""
    left = re.findall(r".{0,40}S5[68](?!\d).{0,20}", text)
    assert not left, left[:3]
    return re.sub(r"S(5[4-9]|6[0-3])(?!\d)", lambda m: "S" + RENUM.get(m.group(1), m.group(1)), text)


# ------------------------------------------------------------------ 실행
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    MS = read(DRAFT)
    L = ["## S9. Analyses Added in the Revision of the Resubmission", "",
         "The tables below were added in the revision of December 2026, after the first review of the resubmitted manuscript. They are generated from saved outputs by `analysis/119_supp_resubmit_r1.py`. "
         "Tables S60–S63 report two simulations that were registered on 24 December 2026 before they were run (R4-1 and R4-2; Section 4.8, Tables 14 and 15). The other tables are post hoc: "
         "Tables S54 and S57 are numerical computations for statements in Section 3 and involve no data; Table S55 is a sensitivity analysis of the Huber fits; Table S59 adds the AUROC to an experiment of Section 4.3. "
         "Two of these analyses used a test split again. For Table S55 the Huber fits of D6 and HYMN were repeated with larger caps on the outer iterations and scored on the test split, and for Table S59 the D1 experiments of Section 4.3 were scored once more on the test split, with the registered code, to record the AUROC from the same scores and labels as the AUC-PR. "
         "No model, threshold or configuration was selected or changed with these runs, and the registered values and verdicts of the main text are unchanged.", ""]
    t54(L)
    t55(L)
    t57(L)                                                              # t56, t58 은 부르지 않는다 (맨 위 2026-12-27 주석)
    t59(L, MS)
    t60(L)
    D, P, des, J = load_r41()
    t61(L, D, P, des, J, MS)
    t62(L, D, des, MS)
    t63(L, MS)
    text = renumber("\n".join(L).rstrip("\n") + "\n")
    ko = sorted(set(re.findall(r"[\uac00-\ud7a3]+", text)))
    check("no Korean in the output", not ko, ko[:10])
    caps = [int(x) for x in re.findall(r"^\*\*Table S(\d+)\.\*\*", text, flags=re.M)]
    check("table captions S54 to S61 in order", caps == list(range(54, 62)), caps)
    check("no table number above S61 is left", not re.search(r"S6[2-9](?!\d)", text))
    check("no third-level headings", "\n### " not in text)
    OUT.write_text(text, encoding="utf-8")
    bad = [c for c in CHK if not c[1]]
    for name, ok, detail in CHK:
        print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  -> " + detail))
    for note in NOTES:
        print("NOTE " + note)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(text.splitlines())} lines, {len(text.encode('utf-8'))} bytes (before newline translation); checks {len(CHK) - len(bad)}/{len(CHK)}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
