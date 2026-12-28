# -*- coding: utf-8 -*-
"""v12 의 그림 둘을 다시 그린다: Figure 4 와 graphical abstract 의 축 이름에서 "cell" 을 뺀다 (2026-12-28, 저자 승인).

D1 의 AUC-PR 은 단위가 칸이 아니라 시각 단계다(원고 2절). 본문에서는 2026-12-26 에 고쳤고, 그림의 축 이름 두 곳이 남아 있었다.
  Figure 4 의 세로축            "cell AUC-PR (D1, test)"  ->  "AUC-PR (D1, test)"
  graphical abstract 의 가로축  "cell AUC-PR"             ->  "AUC-PR"
그 밖의 것(값, 선, 범례의 "cell mean", 가로축 "training-cell loss", 머리글 "70 % cell loss")은 그대로다.

기존 그림 스크립트(69_math_fig4_comparators_missing.py, 72_graphical_abstract.py)와 기존 그림 파일
(paper/mathematics/figures/, paper/mathematics/latex/figures/)은 고치지 않는다. 두 스크립트의 글을 읽어, 메모리 안에서
저장 위치 한 곳과 축 이름 한 곳만 바꿔 실행한다(그림마다 새 프로세스). 값은 그 스크립트들이 읽던 결과 파일에서 그대로 읽는다.

점검:
  1) 대조: 축 이름은 두고 저장 위치만 바꿔 그린 그림이 기존 PNG 와 화소까지 같다 (지금의 환경이 그때와 같은 그림을 낸다)
  2) 새 그림과 기존 그림의 다른 화소가 축 이름 자리에만 있다. Figure 4 의 PDF 는 낱말이 "cell" 하나만 다르다
  3) 기존 그림 폴더의 파일이 하나도 바뀌지 않았다 (실행 전후의 sha256)

사용법: python -B analysis/121_figures_v12.py            점검만 한다 (임시 폴더에 그려 비교)
        python -B analysis/121_figures_v12.py --write    점검을 통과한 그림을 paper/mathematics/resubmit_r1/figures_v12/ 에 쓴다
하나라도 어긋나면 종료 코드 1 (이때는 --write 여도 쓰지 않는다).
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "analysis"
OLD_DIR = ROOT / "paper/mathematics/figures"                              # 읽기만 한다
FROZEN = [OLD_DIR, ROOT / "paper/mathematics/latex/figures"]              # 실행 전후에 바뀌지 않았는지 본다
OUT = ROOT / "paper/mathematics/resubmit_r1/figures_v12"
MARK = "OUT_DIR_V12"
JOBS = [
    dict(name="Figure 4", script="69_math_fig4_comparators_missing.py",
         out_old="OUT = fs.out_dir(ROOT)", out_new="OUT = " + MARK,
         lab_old='ax.set_ylabel(f"cell AUC-PR (D1, {args.split})")', lab_new='ax.set_ylabel(f"AUC-PR (D1, {args.split})")',
         files=["fig4_comparators_missing.pdf", "fig4_comparators_missing.png"],
         # 세로축 이름은 왼쪽 끝의 세로 띠에 있다: 다른 화소는 그림 너비의 왼쪽 5 % 안에만 있어야 한다
         region=dict(x=(0.0, 0.05), y=(0.0, 1.0))),
    dict(name="graphical abstract", script="72_graphical_abstract.py",
         out_old='out = ROOT / "paper" / "mathematics" / "figures" / "graphical_abstract.png"',
         out_new="out = " + MARK + ' / "graphical_abstract.png"',
         lab_old='ax.set_xlabel("cell AUC-PR", fontsize=12.5)', lab_new='ax.set_xlabel("AUC-PR", fontsize=12.5)',
         files=["graphical_abstract.png"],
         # 가로축 이름은 셋째 칸(가로 0.80-0.945) 아래에 있다: 다른 화소는 그 칸의 가로 범위, 축 아래쪽에만 있어야 한다
         region=dict(x=(0.80, 0.945), y=(0.67, 1.0))),
]
WRITE = "--write" in sys.argv[1:]
FAILED = []


def check(name, cond, detail=""):
    if not cond:
        FAILED.append(name)
    print(("ok   " if cond else "FAIL ") + name + ((" : " + str(detail)) if detail != "" else ""))


def child(idx, outdir, relabel):
    """그림 하나를 그린다. 기존 스크립트의 글에서 저장 위치(와 relabel 이면 축 이름)만 바꿔 실행한다."""
    job = JOBS[idx]
    path = AN / job["script"]
    src = path.read_bytes().decode("utf-8")
    for key in ("out_old", "lab_old"):
        if src.count(job[key]) != 1:
            raise SystemExit("expected exactly one occurrence in %s: %s" % (job["script"], job[key]))
    src = src.replace(job["out_old"], job["out_new"])
    if relabel:
        src = src.replace(job["lab_old"], job["lab_new"])
    sys.argv = [str(path)]
    exec(compile(src, str(path), "exec"), {"__name__": "__main__", "__file__": str(path), MARK: Path(outdir)})


if len(sys.argv) == 5 and sys.argv[1] == "--child":
    child(int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1")
    sys.exit(0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot():
    return {p.relative_to(ROOT).as_posix(): sha(p) for d in FROZEN for p in sorted(d.iterdir()) if p.is_file()}


def draw(idx, outdir, relabel):
    env = {k: v for k, v in os.environ.items() if k not in ("FIG_MODE", "FIG_PALETTE", "MPLBACKEND")}
    r = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(idx), str(outdir), "1" if relabel else "0"],
                       cwd=str(ROOT), env=env, capture_output=True)
    if r.returncode != 0:
        print(r.stdout.decode("utf-8", "replace")[-2000:])
        print(r.stderr.decode("utf-8", "replace")[-4000:])
        raise SystemExit("drawing failed: %s" % JOBS[idx]["name"])


def pixels(p):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGBA"))


def pdf_facts(p):
    import fitz
    doc = fitz.open(p)
    page = doc[0]
    words = Counter(w[4] for w in page.get_text("words"))
    return dict(pages=len(doc), size=(round(page.rect.width, 2), round(page.rect.height, 2)), words=words, drawings=len(page.get_drawings()))


before = snapshot()
tmp = Path(tempfile.mkdtemp(prefix="fig_v12_"))
try:
    for idx, job in enumerate(JOBS):
        print("==", job["name"], "(" + job["script"] + ")")
        ctl, new = tmp / ("control_%d" % idx), tmp / ("new_%d" % idx)
        ctl.mkdir()
        new.mkdir()
        draw(idx, ctl, False)
        draw(idx, new, True)
        check("both runs wrote exactly the expected files",
              sorted(p.name for p in ctl.iterdir()) == sorted(job["files"]) == sorted(p.name for p in new.iterdir()), sorted(p.name for p in new.iterdir()))
        png = [f for f in job["files"] if f.endswith(".png")][0]
        a, c, n = pixels(OLD_DIR / png), pixels(ctl / png), pixels(new / png)
        check("control: redrawn without the change, the image equals the existing one pixel for pixel",
              a.shape == c.shape and bool((a == c).all()), "%d x %d px" % (a.shape[1], a.shape[0]))
        same_shape = a.shape == n.shape
        diff = (a != n).any(axis=2) if same_shape else None
        ys, xs = diff.nonzero() if same_shape else ([], [])
        if same_shape and len(xs):
            fx, fy = (xs.min() / a.shape[1], (xs.max() + 1) / a.shape[1]), (ys.min() / a.shape[0], (ys.max() + 1) / a.shape[0])
            reg = job["region"]
            inside = reg["x"][0] <= fx[0] and fx[1] <= reg["x"][1] and reg["y"][0] <= fy[0] and fy[1] <= reg["y"][1]
            detail = "%d pixels differ (%.3f %%), in x %.3f-%.3f, y %.3f-%.3f of the image" % (len(xs), 100.0 * len(xs) / diff.size, fx[0], fx[1], fy[0], fy[1])
        else:
            inside, detail = False, "no difference or another size"
        check("new: the image differs from the existing one only where the axis name is", same_shape and inside, detail)
        for f in job["files"]:
            if not f.endswith(".pdf"):
                continue
            pa, pc, pn = pdf_facts(OLD_DIR / f), pdf_facts(ctl / f), pdf_facts(new / f)
            check("control: the PDF has the same words, drawings and size as the existing one", pa == pc, (pa["size"], pa["drawings"], sum(pa["words"].values())))
            gone, came = pa["words"] - pn["words"], pn["words"] - pa["words"]
            check("new: the PDF differs from the existing one by the single word 'cell'",
                  dict(gone) == {"cell": 1} and not came and pa["size"] == pn["size"] and pa["drawings"] == pn["drawings"] and pn["pages"] == 1,
                  "removed %s, added %s" % (dict(gone), dict(came)))
    after = snapshot()
    check("the existing figure folders are unchanged (%d files)" % len(before), before == after)
    print("==", "FAILED: " + "; ".join(FAILED) if FAILED else "all checks passed")
    if FAILED:
        sys.exit(1)
    if not WRITE:
        print("dry run: nothing written (use --write)")
        sys.exit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    for idx, job in enumerate(JOBS):
        for f in job["files"]:
            shutil.copyfile(tmp / ("new_%d" % idx) / f, OUT / f)
            print("%-34s %8d bytes  sha256 %s" % (f, (OUT / f).stat().st_size, sha(OUT / f)[:16]))
    print("written", OUT)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
