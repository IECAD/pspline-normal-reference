# -*- coding: utf-8 -*-
"""Release package v1.0.5: first revision of the resubmission (mathematics-4765374), 2026-12-28.

Adds to the v1.0.4 package the files of this revision:
  registered simulations R4-1 and R4-2 (experiments/expR4_sim.py, results/expR4, the two plans and the
  fingerprint record in doc/, doc/registered/R4), the numerical checks and post hoc analyses
  analysis/97-118 with their outputs (analysis/out, results/resubmit_r1), the generator of Supplementary
  Tables S54-S61 (analysis/119) and the redrawn Figure 4 and graphical abstract (analysis/121).
The packaging code is analysis/78_release_package.py. It is loaded as a module and not edited; its lists
are extended here. README.md, REGISTRATIONS.md and .zenodo.json are updated by the exact replacements below.
Not added, as in the earlier versions: the manuscript sources, the supplement sources and the LaTeX tools.

usage
  python -B analysis/122_release_v105.py --stage <new folder>
        builds the package in <new folder> and compares it with release/pspline-normal-reference/;
        release/ is not touched
  python -B analysis/122_release_v105.py --write
        updates release/_meta/ and rebuilds release/pspline-normal-reference/ (its .git is kept).
        Commit, push and the GitHub release are separate steps, done only on the author's instruction.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "release" / "_meta"
CLONE = ROOT / "release" / "pspline-normal-reference"
VERSION = "1.0.5"

spec = importlib.util.spec_from_file_location("m78", ROOT / "analysis" / "78_release_package.py")
m78 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m78)

NEW_EXPERIMENTS = ["expR4_sim.py"]
NEW_ANALYSIS = [
    "97_theorem1_remainder_check.py", "98_corollary1_bias_check.py", "99_theorem1_scope_check.py",
    "100_kappa_sign_check.py", "101_lambda_uncertainty.py", "102_huber_cap_sensitivity.py",
    "103_r4_predictions.py", "104_r4_2_predictions.py", "105_r4_tolerance_check.py",
    "106_r4_1_judge.py", "107_r4_2_judge.py", "108_kappa_noise_inflation_check.py", "109_huber_d6_trace.py",
    "110_d1_loss_auroc.py", "111_d1_class_auroc.py", "112_d1_common_origin.py",
    "113_r4_1_table1_recheck.py", "114_r4_ceiling_recovery.py", "115_r4_1_rank_ratio_auroc.py",
    "116_thm1_proof_bounds.py", "117_cor1_remark6_numbers.py", "118_huber_objective_by_cap.py",
    "119_supp_resubmit_r1.py", "121_figures_v12.py", "122_release_v105.py",
]
NEW_ANALYSIS_OUT = [
    "97_theorem1_remainder_check.txt", "98_corollary1_bias_check.txt", "99_theorem1_scope_check.txt",
    "100_kappa_sign_check.txt", "101_lambda_uncertainty.csv", "101_lambda_uncertainty.txt",
    "101_lambda_uncertainty_masks.csv", "103_r4_predictions.json", "103_r4_predictions.txt",
    "104_r4_2_predictions.txt", "105_r4_tolerance_check.txt",
    "106_r4_1_judge.md", "106_r4_1_points.csv", "106_r4_1_r3rules.md", "107_r4_2_judge.md", "107_r4_2_points.csv",
    "108_kappa_noise_inflation_check.txt", "113_r4_1_table1_recheck.txt", "113_r4_1_table1_recheck_first100.txt",
    "114_r4_ceiling_recovery.txt", "115_r4_1_rank_ratio_auroc.txt",
    "116_thm1_proof_bounds.csv", "116_thm1_proof_bounds.txt", "116_thm1_proof_bounds_summary.csv",
    "117_cor1_remark6_numbers.txt",
]
NEW_RESULT_DIRS = ["expR4", "resubmit_r1"]
NEW_DOCS = ["실험R4-1_계획.md", "실험R4-2_계획.md", "R4_등록_지문.md"]

OLD_TITLE = "How Reference Error Enters Location-Specific Anomaly Detection with Incomplete Training Data"
NEW_TITLE = ("Location-Specific P-Spline References for Sensor Anomaly Detection with Incomplete Training Data: "
             "A Reference-Error Analysis")

# ---------------------------------------------------------------- README.md
README_EDITS = [
    ("> A. Lim and J. H. Cho, *" + OLD_TITLE + "*, submitted to *Mathematics* (MDPI), manuscript mathematics-4658477, resubmission.",
     "> A. Lim and J. H. Cho, *" + NEW_TITLE + "*, submitted to *Mathematics* (MDPI), manuscript mathematics-4765374 "
     "(resubmission of mathematics-4658477), first revision."),
    ("`정리1_유도.md` is the derivation note of Theorem 1 that was fixed with the R3-1 registration |",
     "`정리1_유도.md` is the derivation note of Theorem 1 that was fixed with the R3-1 registration "
     "(its Sections 9–10 were appended on 2026-12-23; the registered first 79 lines are unchanged) |"),
    ("Section and table numbers refer to the resubmitted manuscript; table numbers may shift in the typeset version.",
     "Section and table numbers refer to the revised manuscript (first revision of the resubmission); "
     "table numbers may shift in the typeset version."),
    # new rows after the R3-1 row
    ("`analysis/out/93_r3_predictions.{md,json}`, `94_r3_judge.md` |\n",
     "`analysis/out/93_r3_predictions.{md,json}`, `94_r3_judge.md` |\n"
     "| Registered simulations R4-1 (the simulations of Section 4.8 and R3-1 with 1000 replicates, AUROC next to AUC-PR) and R4-2 "
     "(one assumption of Theorem 1 relaxed at a time) (Section 4.8, Tables 1, 14 and 15; Tables S58–S61) "
     "| `expR4_sim.py` (reuses `expR1_5_sim.py` and `expR3_1_sim.py`); constants and tolerances written before the runs "
     "`analysis/103_r4_predictions.py`, `104_r4_2_predictions.py`, `105_r4_tolerance_check.py`; verdicts `analysis/106_r4_1_judge.py`, "
     "`107_r4_2_judge.py` "
     "| `results/expR4/r4-1/`, `r4-2/` (metrics per replicate; `r4-1/metrics.parquet` is 75 MB); `analysis/out/103_r4_predictions.{txt,json}`, "
     "`104_r4_2_predictions.txt`, `105_r4_tolerance_check.txt`, `106_r4_1_judge.md`, `106_r4_1_points.csv`, `106_r4_1_r3rules.md`, "
     "`107_r4_2_judge.md`, `107_r4_2_points.csv` |\n"
     "| Post hoc summaries of the R4-1 outputs (Table 1; Remark 5(c); Section 5) "
     "| `analysis/113_r4_1_table1_recheck.py`, `114_r4_ceiling_recovery.py`, `115_r4_1_rank_ratio_auroc.py` "
     "| `analysis/out/113_r4_1_table1_recheck*.txt`, `114_r4_ceiling_recovery.txt`, `115_r4_1_rank_ratio_auroc.txt` |\n"
     "| Numerical checks of Theorem 1, of its constant κ and of the bounds in its proof (Section 3.6, Proposition 6, Remark 5; Table S56); "
     "numerical integration only "
     "| `analysis/97_theorem1_remainder_check.py`, `99_theorem1_scope_check.py`, `100_kappa_sign_check.py`, "
     "`108_kappa_noise_inflation_check.py`, `116_thm1_proof_bounds.py` "
     "| `analysis/out/97_theorem1_remainder_check.txt`, `99_theorem1_scope_check.txt`, `100_kappa_sign_check.txt`, "
     "`108_kappa_noise_inflation_check.txt`, `116_thm1_proof_bounds*` |\n"
     "| Corollary 1 and Remark 6 (Section 3.6) "
     "| `analysis/98_corollary1_bias_check.py`, `117_cor1_remark6_numbers.py` "
     "| `analysis/out/98_corollary1_bias_check.txt`, `117_cor1_remark6_numbers.txt` |\n"
     "| Smoothing parameter uncertainty (Remark 3(iii); Table S54), post hoc "
     "| `analysis/101_lambda_uncertainty.py` | `analysis/out/101_lambda_uncertainty*` |\n"
     "| Sensitivity of the Huber fits to the cap on the outer iterations (Remark 4, Table 11; Table S55), post hoc "
     "| `analysis/102_huber_cap_sensitivity.py`, `109_huber_d6_trace.py`, `118_huber_objective_by_cap.py` "
     "| `results/resubmit_r1/E1_huber_cap/` |\n"
     "| AUROC on D1 under training-cell loss (Section 4.3, Table 1; Table S57), post hoc "
     "| `analysis/110_d1_loss_auroc.py`, `111_d1_class_auroc.py`, `112_d1_common_origin.py` (110 reads the D1 windows and cannot be re-run here) "
     "| `results/resubmit_r1/D1_loss_auroc/` |\n"),
    ("`analysis/60_math_figures.py`, `64_math_fig1.py`, `69_math_fig4_comparators_missing.py`, `72_graphical_abstract.py`, `67_math_tables.py` | — |",
     "`analysis/60_math_figures.py`, `64_math_fig1.py`, `69_math_fig4_comparators_missing.py`, `72_graphical_abstract.py`, `67_math_tables.py`; "
     "`121_figures_v12.py` redraws Figure 4 and the graphical abstract with the axis label \"AUC-PR\" (first revision of the resubmission) | — |"),
    ("| Supplementary Tables S52–S53 (resubmission) | `analysis/95_supp_resubmit.py` | generated from the outputs above |\n",
     "| Supplementary Tables S52–S53 (resubmission) | `analysis/95_supp_resubmit.py` | generated from the outputs above |\n"
     "| Supplementary Tables S54–S61 (first revision of the resubmission) | `analysis/119_supp_resubmit_r1.py` | generated from the outputs above |\n"),
    ("how the fingerprints recorded for the revisions and the resubmission can be checked against the files here.",
     "how the fingerprints recorded for the revisions, the resubmission and its first revision can be checked against the files here."),
]

# ---------------------------------------------------------------- REGISTRATIONS.md
R4_FILES = [
    ("experiments/expR4_sim.py", ""),
    ("analysis/103_r4_predictions.py", ""),
    ("analysis/out/103_r4_predictions.txt", ""),
    ("analysis/out/103_r4_predictions.json", ""),
    ("analysis/104_r4_2_predictions.py", ""),
    ("analysis/out/104_r4_2_predictions.txt", ""),
    ("analysis/105_r4_tolerance_check.py", ""),
    ("analysis/out/105_r4_tolerance_check.txt", ""),
    ("analysis/106_r4_1_judge.py", ""),
    ("analysis/107_r4_2_judge.py", ""),
    ("analysis/94_r3_judge.py", " (reused, unchanged)"),
    ("results/expR1/sim/contrasts.csv", " (the 43 registered contrasts of R1-5; input of one rule)"),
    ("experiments/expR1_5_sim.py", " (reused, unchanged)"),
    ("experiments/expR3_1_sim.py", " (reused, unchanged)"),
]
PLANS = [("R4-1 the simulations of Section 4.8 and R3-1 with 1000 replicates, AUROC and AUC-PR", "doc/실험R4-1_계획.md", 97,
          "full run from 00:43:56 (61 cells × 1000 replicates, 1724 s) and judgement, 2026-12-24"),
         ("R4-2 one assumption of Theorem 1 relaxed at a time", "doc/실험R4-2_계획.md", 110,
          "full run 01:14:22–01:18:48 (12 cells × 1000 replicates, 265 s) and judgement, 2026-12-24")]


def sha_file(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def sha_prefix(rel, k):
    return hashlib.sha256(b"".join((ROOT / rel).read_bytes().splitlines(True)[:k])).hexdigest()


def r4_section():
    recorded = (ROOT / "doc" / "R4_등록_지문.md").read_text(encoding="utf-8")
    out = ["## First revision of the resubmission", ""]
    out.append(
        "R4-1 (the simulations of Section 4.8 and R3-1 rerun with 1000 replicates, with the AUROC next to the AUC-PR) and R4-2 "
        "(one assumption of Theorem 1 relaxed at a time; simulation only) were registered together on 2026-12-24 at 00:43:49 "
        "(+09:00; self-recorded, as before), after the first review of the resubmitted manuscript. Before registration the "
        "100-replicate results of R1-5 and R3-1 were known. The constants and the tolerances of the rules were computed from formulas only "
        "(`analysis/103_r4_predictions.py`, `104_r4_2_predictions.py`, `105_r4_tolerance_check.py`, fixed with the plans), and four "
        "code checks that print no values had been made. The full run of R4-1 and the cells of R4-2 had not been run, and the AUROC, "
        "the reference error measured against the true surface and the oracle reference had not been seen in any simulation cell. "
        "The plans, the prediction files, the judgement scripts and the fingerprints were written by the AI assistant (Claude Code) on "
        "2026-12-23; the first author read a summary of the two plans and approved them before registration. The runs and the "
        "rule-based judgements (`analysis/106_r4_1_judge.py`, `107_r4_2_judge.py`) followed the same night, R4-1 first because two rules "
        "of R4-2 use two of its cells. The post-run record was appended to the plans. Fingerprints are in "
        "[`doc/R4_등록_지문.md`](doc/R4_등록_지문.md); read-only copies of the registered files are in `doc/registered/R4/`.")
    out += ["", "| Registration | Registered version = first *k* lines of | *k* | SHA-256 (recorded) | Recorded at | Runs |",
            "|---|---|---|---|---|---|"]
    for name, rel, k, runs in PLANS:
        h = sha_prefix(rel, k)
        if h not in recorded:
            raise SystemExit("fingerprint of the first %d lines of %s is not the recorded one" % (k, rel))
        out.append("| %s | `%s` | %d | `%s` | 2026-12-24 00:43:49 | %s |" % (name, rel, k, h, runs))
    out += ["", "| File fixed with the R4 plans | SHA-256 |", "|---|---|"]
    for rel, note in R4_FILES:
        h = sha_file(rel)
        if h not in recorded:
            raise SystemExit("fingerprint of %s is not the recorded one" % rel)
        out.append("| `%s`%s | `%s` |" % (rel, note, h))
    out += ["",
            "All seven registered rules of R4-1 and all fourteen of R4-2 were met (Section 4.8 of the paper; Supplementary Tables S59 and S61). "
            "The other analyses added in this revision (`analysis/97`–`102` and `108`–`118`) are numerical checks and post hoc analyses; "
            "they are not registered and are marked as such in the paper and the supplement.",
            ""]
    return "\n".join(out) + "\n"


def new_meta():
    """name -> bytes of the three updated files of release/_meta/ (unchanged if already at this version)."""
    out = {}
    z = (META / ".zenodo.json").read_text(encoding="utf-8")
    zj = json.loads(z)
    if zj["version"] == VERSION:
        return {n: (META / n).read_bytes() for n in ("README.md", "REGISTRATIONS.md", ".zenodo.json")}
    if zj["version"] != "1.0.4":
        raise SystemExit("release/_meta/.zenodo.json is at version " + zj["version"])
    # README
    t = (META / "README.md").read_bytes().decode("utf-8")
    for old, new in README_EDITS:
        if t.count(old) != 1:
            raise SystemExit("README.md: %d occurrences of: %s" % (t.count(old), old[:70]))
        t = t.replace(old, new)
    out["README.md"] = t.encode("utf-8")
    # REGISTRATIONS
    t = (META / "REGISTRATIONS.md").read_bytes().decode("utf-8")
    anchor = "## Checking a fingerprint\n"
    if t.count(anchor) != 1 or "## First revision of the resubmission" in t:
        raise SystemExit("REGISTRATIONS.md: unexpected content")
    t = t.replace(anchor, r4_section() + "\n" + anchor)
    out["REGISTRATIONS.md"] = t.encode("utf-8")
    # .zenodo.json: title of the manuscript, manuscript number, version
    old_d = ("for the manuscript <em>" + OLD_TITLE + "</em> (A. Lim and J. H. Cho, submitted to <em>Mathematics</em>, "
             "manuscript mathematics-4658477, resubmission).")
    new_d = ("for the manuscript <em>" + NEW_TITLE + "</em> (A. Lim and J. H. Cho, submitted to <em>Mathematics</em>, "
             "manuscript mathematics-4765374, first revision; resubmission of mathematics-4658477).")
    old_s = "(including the registered simulation R3-1 that tests Theorem 1)"
    new_s = "(including the registered simulations R3-1, R4-1 and R4-2 that test Theorem 1)"
    old_v = '"version": "1.0.4"'
    for old in (old_d, old_s, old_v):
        if z.count(old) != 1:
            raise SystemExit(".zenodo.json: %d occurrences of: %s" % (z.count(old), old[:70]))
    z = z.replace(old_d, new_d).replace(old_s, new_s).replace(old_v, '"version": "%s"' % VERSION)
    json.loads(z)
    out[".zenodo.json"] = z.encode("utf-8")
    for n, b in out.items():
        if b"\r" in b and b"\r" not in (META / n).read_bytes():
            raise SystemExit(n + ": line endings changed")
    return out


def listing(base):
    return {p.relative_to(base).as_posix(): p for p in base.rglob("*") if p.is_file() and ".git" not in p.relative_to(base).parts}


def write_sums(dst):
    files = sorted(p for p in dst.rglob("*") if p.is_file() and ".git" not in p.relative_to(dst).parts and p.name != "SHA256SUMS.txt")
    lines = ["%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(dst).as_posix()) for p in files]
    (dst / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(files), sum(p.stat().st_size for p in files)


def build(dst, meta):
    m78.DST = dst
    m78.EXPERIMENTS = m78.EXPERIMENTS + NEW_EXPERIMENTS
    m78.ANALYSIS = m78.ANALYSIS + NEW_ANALYSIS
    m78.ANALYSIS_OUT = m78.ANALYSIS_OUT + NEW_ANALYSIS_OUT
    m78.RESULT_DIRS = m78.RESULT_DIRS + NEW_RESULT_DIRS
    m78.DOCS = m78.DOCS + NEW_DOCS
    m78.main()
    for n, b in meta.items():
        (dst / n).write_bytes(b)
    n, size = write_sums(dst)
    print("package: %d files, %.1f MB (SHA256SUMS.txt rewritten after the three updated files)" % (n, size / 1e6))


def compare(stage):
    a, b = listing(CLONE), listing(stage)
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    changed = sorted(k for k in set(a) & set(b) if a[k].read_bytes() != b[k].read_bytes())
    print("compared with the clone: %d added, %d removed, %d changed, %d the same" %
          (len(added), len(removed), len(changed), len(set(a) & set(b)) - len(changed)))
    tops = {}
    for k in added:
        top = "/".join(k.split("/")[:2]) if k.count("/") else k
        tops[top] = tops.get(top, 0) + 1
    print("added, by folder:", dict(sorted(tops.items())))
    print("removed:", removed)
    print("changed:", changed)
    return added, removed, changed


def main():
    args = sys.argv[1:]
    if args[:1] == ["--stage"] and len(args) == 2:
        stage = Path(args[1]).resolve()
        if stage.exists() and any(stage.iterdir()):
            raise SystemExit("the staging folder is not empty: " + str(stage))
        if CLONE in stage.parents or stage == CLONE or (ROOT / "release") in stage.parents:
            raise SystemExit("the staging folder must be outside release/")
        build(stage, new_meta())
        compare(stage)
        print("staged in " + str(stage) + "; release/ was not touched")
    elif args == ["--write"]:
        meta = new_meta()
        for n, b in meta.items():
            (META / n).write_bytes(b)
        build(CLONE, meta)
        print("release/_meta/ updated and release/pspline-normal-reference/ rebuilt (no git command was run)")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
