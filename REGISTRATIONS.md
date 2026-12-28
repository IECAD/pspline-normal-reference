# Registration chronology

This file lists every registration behind the results in the paper, grouped by experiment and dated, what was known before each, and how the records can be checked. The registration documents themselves are in `doc/`, in their original language (Korean), unedited. All dates and times are local (KST, UTC+9).

## How the records were kept

- **Rule.** Each experiment was written down (purpose, conditions, decision rules, expected outcomes) before it was run. Results were appended to the end of the same document after the run, with a date; text above was not changed. Settings were chosen on the validation split, and the test split was scored once after the choice was fixed.
- **Original submission (2026-10-08 to 2026-10-14).** There was no version control. The dates are those written in the documents and the file dates. We cannot prove from these files which edits preceded which run, and we say so.
- **Revision (from 2026-10-28).** Each registration document was fixed before any run and its SHA-256 fingerprint was recorded with the time in [`doc/R1_등록_지문.md`](doc/R1_등록_지문.md). Amendments made before running were appended with a new fingerprint. These times are self-recorded; no third-party time stamp was obtained. Because results were only appended, the registered version of each document is the first *k* lines of the file in this repository, and its fingerprint can be recomputed (see below). The same procedure was used for the second revision ([`doc/R2_등록_지문.md`](doc/R2_등록_지문.md)) and for the resubmission ([`doc/R3_등록_지문.md`](doc/R3_등록_지문.md)).
- **Not included.** Internal Experiment 0 (inspection and labelling of the private D1 data) and Experiments 2 and 5 (generalisation, a separate manuscript) are not part of this package. Experiment 7 (positioning) is included since the second revision. Some documents refer to internal planning files (`doc/PROJECT_BRIEF.md`, `doc/문헌대조_결과.md`) and to revision notes under `paper/` that are not included either.

## Original submission

| Date | Registration (document) | Notes on timing and what was seen before | Used in the paper |
|---|---|---|---|
| 2026-10-09 | Experiment 3, sensor-axis composition (`합성방식_실험계획_최종.md`) | Final plan dated 2026-10-09, the same day as the runs; the selection rule (§6) and hypotheses (§9) are stated as fixed before results, and the checklist (§11) was ticked during the runs. Results: `results/exp3/report.md` (decision 2026-10-10) | Row composition and standardisation used throughout (Sections 3.1 and 3.7) |
| 2026-10-10 | Decisions after Experiment 3 (`결정기록_실험3이후.md`) | Decision 1 (default configuration F01). Decision 2 registered the simple-baseline ladder before its validation run; its test comparison was run once on 2026-10-10 after Experiment 4 had fixed the final model. Decision 3 (D2 real-NLOS protocol) is not used in this paper | Table 3 (simple ladder, node bank) |
| 2026-10-10 | Experiment 4, component ablation and final model (`실험4_계획.md`) | The validation values of the two limiting bases (C05 = Z1, C06 = Z2) on D1 and D2 had been seen before the selection rule was written; the rule was framed so that it does not depend on them. Results appended 2026-10-10 | Section 4.1 |
| 2026-10-10 | Experiment 6 part 1: training amount, window length, missingness (`실험6_계획.md`) | Results 2026-10-10. Same day, after seeing them: a descriptive supplement on the reference error (no selection or decision), and two additions registered before their runs — missing patterns and simple imputation baselines | Sections 3.6, 4.3; Table 5; Figure 3 |
| 2026-10-10 | Experiment 6 addition 3: real missingness on D3 | Designed after a model-free feasibility check (47 % empty cells on a 1 m grid). Run 2026-10-11. The prediction was not supported and detection was weak (AUC-PR 0.15–0.28 at a positive rate of about 0.05); after the run the data were judged unsuitable for the question (moving tag). Not in the main text; summarised in Supplementary Table S51 since the second revision. Results in the document and `results/exp6/d3_real_missing/` | Table S51 |
| 2026-10-11 | Experiment 6 addition 4: real packet-loss masks from D5 | The descriptive statistics of the loss library had been seen, no model results. Results 2026-10-11 | Table 5, Figure 3 |
| 2026-10-11 | Experiment 6 part 2: threshold percentile, noise, anchors, final T, training contamination | For the final choice of T, the part-1 AUC-PR for each T (validation and test) had already been seen, as the plan states. Results 2026-10-11 | Section 4.4, Table 8 |
| 2026-10-11 | Experiment 7, effect on positioning (`실험7_계획.md`) | Two changes before the test, recorded in the plan: a joint instead of a sequential Kalman update (found in a synthetic check before any real data were run), and numerical safeguards after the first validation run had diverged on D2 (its D1 validation values were seen); the sequential filter is reported alongside. Test 2026-10-11. The estimated-node comparison and the detectors without a location-specific reference were registered on 2026-10-12 after the known-node test results had been seen (post hoc). The D2 real-NLOS part (P4) was registered on 2026-10-12; its first run was invalid (an anchor without a LOS cell in the training half had no bias estimate), its values were seen, and the fixed version was run once | Section 4.9, Table 15, Table S50 (added in the second revision) |
| 2026-10-12 | Experiment 6 addition 5: comparators trained under the same training-cell loss | Configurations of Table 4 kept, no re-search under loss; registered before the run. Validation 2026-10-13 (D1, then D2 as a check), test once 2026-10-13 | Table 6, Figure 4 |
| 2026-10-13 | Experiment 6 addition 5b: raw (zero-filled) input for the same comparators | Registered after seeing the addition-5 validation results on D1; exploratory. Validation and test once 2026-10-13 | Section 4.3 (exploratory sentence) |
| 2026-10-11 | Experiment 1, ST-SSD comparison (`실험1_ST-SSD_계획.md`) | Results 2026-10-11. An additional comparison (variants R and D) was registered on 2026-10-12 before it was run. Before running, the same day: a definition defect of R found when re-reading the original paper was corrected; the starting state of D was changed after a smoke test in which one validation value had been seen (D1 hallway, λ̃ = 0.3, γ = 2, AUC-PR 0.39); the γ grid of D was corrected ({0, 1, 2} → {1, 2, 4}, because γ = 0 makes D identical to the static background); and the missing cell-score definition was added. A variant added after seeing validation results (D′) is marked post hoc. Original-variant test 2026-10-12 | Section 4.5, Table 9 |
| 2026-10-11 | Experiment 1, comparators batch 1 (`실험1_비교모델_계획.md`) | Results 2026-10-11 | Table 4 |
| 2026-10-11 | Comparators batch 2 | A correction was registered on 2026-10-12 after re-reading the original papers and before the batch-2 test; some validation values of the affected models had been seen (GDN and LapRPCA on D1; validation and test of the first USAD); one further variant (USADFIX2) was added after a validation result, with the rule for which variant to report fixed before running. Test 2026-10-12 | Table 4 |
| 2026-10-12 | Comparators batch 3 (TranAD, Anomaly Transformer) | Selection recorded before the test; test 2026-10-12 | Table 4 |
| 2026-10-14 | Comparators batch 3 correction (Anomaly Transformer minimax direction) | Registered after comparing the re-implementation with the original paper and before the corrected run; the values of the reversed version had been seen, those of the corrected version had not. Validation and test 2026-10-14 | Table 4 |
| 2026-10-11 | Experiment 8, computing cost (`실험8_계획.md`) | Results 2026-10-12 | Section 5 |
| 2026-10-11 | Experiment 9, SMD/ASD scope (`실험9_계획.md`) | Results 2026-10-12 | Section 4.7 |
| 2026-10-12 | Experiment 10, independent data D6 (`실험10_계획.md`) | Two pre-run amendments: the row-wise SAP path, and a ×3 injection scale added after one value had been printed by a profiling run (scan 1, PS, SC1, seed 142, cell AUC-PR 0.078); the registered main scale stayed the decision basis. Validation and test 2026-10-12 | Section 4.6, Table 10 |
| 2026-10-12 | Experiment 10-2, robust standardisation and outlier-free evaluation | Registered after seeing the Experiment 10 results; post hoc and exploratory | Section 4.6 (exploratory 1) |
| 2026-10-12 | Experiment 10-3, design candidates PS1, PSH, PS1H | Registered after seeing 10-2; post hoc and exploratory | Table 11 |

## Revision

Registration time for R1-3 to R1-6: 2026-10-28 21:32:09. Before registering R1-3 and R1-4 we had seen all results of the original submission. R1-5 uses synthetic data only. Before R1-6 and R1-7 only the structural values in `data_ext/D7_uji/STRUCTURE.md` and `data_ext/D8_hymn/STRUCTURE.md` had been seen; no model had been fitted to those data.

| Registration | Registered version = first *k* lines of | *k* | SHA-256 (recorded) | Recorded at | Runs |
|---|---|---|---|---|---|
| R1-3 inference, thresholds, training seeds, prediction variance | `doc/분석R1-3_계획.md` | 35 | `a0fe9bc321202074ce9ea6749430d155e127cc1f853f2bc200d3e59af06d64be` | 2026-10-28 21:32:09 | 2026-10-28 |
| R1-4 reference × detector factorial; robust reference baselines | `doc/실험R1-4_계획.md` | 78 | `34d9cb39ad1bebcae9c2bfde270bee7321fe3d8a71516391bc4e05103284791a` | 2026-10-28 21:32:09 | part 2: 2026-10-28; part 1: validation 2026-10-28, test 2026-10-29 |
| R1-5 simulation study | `doc/실험R1-5_계획.md` | 81 | `149922db185aeb96d22c829b68f8c6a3d8895561310106d058ec515886e78921` | 2026-10-28 21:32:09 | 2026-10-28 |
| R1-5 pre-run amendment 1 (implementation details) | same | 92 | `eabd903c103a193271256cc99eb35fcb62c43caa819117163f656605978f19ad` | 2026-10-28 21:35:45 | |
| R1-5 amendment 2 (three design cells for two registered predictions that had none; added after the main run had started, before any result was seen) | same | 97 | `7146e08fcc62f2f0f3125fdbc2c056cf166f799108ecb1d6273546426de8f73a` | 2026-10-28 21:38:06 | |
| R1-6 Wi-Fi (UJI) | `doc/실험R1-6_계획.md` | 59 | `6d02480dccbbe87ad4c1bbadbe82866f9149dca19009abdf05064a892cba291b` | 2026-10-28 21:32:09 | 2026-10-28 |
| R1-6 pre-run amendment | same | 70 | `6b01d8dbb2ef5b7701c7de2f5cb5fa4fb70df8dded5b4acf578cc4c2eb051ba4` | 2026-10-28 21:49:13 | |
| R1-6 values seen before registration | `data_ext/D7_uji/STRUCTURE.md` | 28 (whole file) | `d9af5016410208c27a98b704dc25eaccc1ddf390cc48c1a238cc488f9959dfba` | 2026-10-28 21:32:09 | |
| R1-7 HYMN confirmation | `doc/실험R1-7_계획.md` | 77 | `39da7c9f4277722401a1c52525400baed78c42a897d453699152c1aef9e667d5` | 2026-10-29 01:38:11 | validation 02:10–02:11, test 02:11–02:12 |

For R1-7 the data loader, the analysis code and the structural note were fixed together with the plan; their fingerprints, recorded at the same time, are those of the files in this release:

| File | SHA-256 |
|---|---|
| `data_ext/D8_hymn/STRUCTURE.md` | `2a7f0a79c2b967fd52ac3264ebda99e099ef81abba9f1d7fab5714d8d4bfd0a4` |
| `src/data/d8.py` | `e9aa6cb6dc1ddd498ec661c3e7eef015c1393eaf8726849c25eaf07c1841c714` |
| `experiments/expR1_7_hymn.py` | `78183d462726d85787d983f9f0de97891b570b1e9fd8e099c8ba4882709889fc` |
| `src/model/compose.py` | `e6290f26b6ebda69b7722adb69a053d0a035f99bc0d1c7813d81554996476d08` |

Read-only copies of the five R1-7 files as registered are in `doc/registered/R1-7/`. Two of the seven R1-7 predictions were not borne out; the results are reported as found (Section 4.6 of the paper).

Post hoc note on R1-6 (2026-10-29, appended to the plan after line 103; the registered verdicts are unchanged): reading the dataset description after the runs showed that one of the four registered test sets (Test-05) was recorded at the same points but facing the two other directions. `experiments/expR1_6b_uji_by_set.py` splits the registered test by set with the same injections (it reproduces the pooled values to 1e-16), and `analysis/85_uji_a5_direction.py` checks which orientation the month-25 sets of the second phone correspond to. Both are post hoc and are marked so in the paper (Section 4.7, Table S48).

## Second revision

R2-1 (positioning with training-cell loss) was registered on 2026-11-06 at 11:00:21 (self-recorded, as for the first revision). All results of Experiment 7 and the missing-data detection results of the paper were known; the R2-1 code had not been run on real data. Fingerprints are in [`doc/R2_등록_지문.md`](doc/R2_등록_지문.md); read-only copies of the plan and the script as registered are in `doc/registered/R2-1/`.

| Registration | Registered version = first *k* lines of | *k* | SHA-256 (recorded) | Recorded at | Runs |
|---|---|---|---|---|---|
| R2-1 positioning with training-cell loss | `doc/실험R2-1_계획.md` | 65 | `dd76e550e5d2103aa8b48bdb173675060a12b59a52364787e36c9911366600ea` | 2026-11-06 11:00:21 | validation 11:00:39–11:07:45 (check only, no choice), test 11:08:25–11:17:23 |

| File fixed with the R2-1 plan | SHA-256 |
|---|---|
| `experiments/expR2_1_positioning_missing.py` | `85803daffcee7722bbaed747e3a43e14a9e7107dcc31bc7e71ff786db9dcde13` |
| `experiments/exp7_positioning.py` (reused, unchanged) | `117e93252ade365e757baea2db0d90f3312c3920a102addcea760705bec76f11` |
| `experiments/exp7_extra.py` (reused, unchanged) | `1d68e16b12a802b364c8da5072eaf55d01e5d8d7f2ee78afd2fcf9e67491902d` |
| `experiments/exp6_comparators_missing.py` (reused, unchanged) | `3972162ac8ea56b21ea6f4f57ccd060ac558e0687edd1cfa592f73eb5d0e9046` |
| `src/positioning/solvers.py` (reused, unchanged) | `2d9030d30aab6c0567daaf9a7c524ed006e3941dc9f96977b8823952aed1c1a4` |

One of the three R2-1 predictions (a tie with row-mean fill and interpolation in every loss condition) was not borne out; the results are reported as found (Section 4.9 of the paper).

## Resubmission

R3-1 (registered predictions of Theorem 1; simulation only) was registered on 2026-11-13 at 00:21:09 (self-recorded, as before). Theorem 1 was formulated after all results of the simulation R1-5 and the retrospective checks on the saved outputs (`analysis/91_theorem1_sim_check.py`, `92_theorem1_d1_check.py`, `92b_theorem1_d1_class.py`) had been seen; the predictions were computed from those outputs and the formulas of the theorem (`analysis/93_r3_predictions.py`, fixed with the plan), and no R3-1 cell had been run before registration; the `--quick` code check (`results/expR3/sim/quick_*`) came after it. The plan, the prediction file and the fingerprints were written by the AI assistant (Claude Code) and registered before the authors had reviewed them; the quick check, the full run (15 cells × 100 replicates, 92 s) and the rule-based judgement (`analysis/94_r3_judge.py`) followed the same day. The authors reviewed the registration, the run and the outcome afterwards and left the registered text unchanged; the post-run record was appended to the plan. Fingerprints are in [`doc/R3_등록_지문.md`](doc/R3_등록_지문.md); read-only copies of the registered files are in `doc/registered/R3-1/`.

| Registration | Registered version = first *k* lines of | *k* | SHA-256 (recorded) | Recorded at | Runs |
|---|---|---|---|---|---|
| R3-1 registered predictions of Theorem 1 | `doc/실험R3-1_계획.md` | 74 | `7993da43ea555b7ac3db0326452fb507330df2992d8c63c92705e1c36c4fdb9f` | 2026-11-13 00:21:09 | quick check, then full run and judgement, 2026-11-13 |
| Derivation note of Theorem 1 (fixed with the plan) | `doc/정리1_유도.md` | 79 | `f1717a762101076b20b0175b0d00cf78bed00ab17adc41577d7d2b697dcf6116` | 2026-11-13 00:21:09 | |

| File fixed with the R3-1 plan | SHA-256 |
|---|---|
| `experiments/expR3_1_sim.py` | `e2274eed6fb99d402c8c3bca9de4c3fb76de1deb2803dbc9c22e492833d0c1c2` |
| `analysis/93_r3_predictions.py` | `cb29e24af87de3b7a27b7b376696f18e1ea07a474bd0d6ae3f45f7f2db2eb873` |
| `analysis/out/93_r3_predictions.md` | `d5b29bcef0ca3872360a03912673c402d80cda0cf7f22cc2053e6dd41a928852` |
| `analysis/out/93_r3_predictions.json` | `739e97e6bee5da72db9b74474b5842f0011a8b472659c11b04b63670af1c958f` |
| `experiments/expR1_5_sim.py` (reused, unchanged) | `b36d43b6b6395b5e983dc39800680f746accfdf03321323a92eed6f290c93f97` |

Seven of the nine registered predictions held. Two failed by the registered rules and are reported as failed (Section 4.8, Table 15; Supplementary Table S52): A2, the unit-fill ratio at anomaly size 3 (1.85–2.07 against the registered 1.56), and C1, scale invariance (16 of 20 values within ±0.01 against the required 18; the four misses are at most 0.013, within 1.8 Monte Carlo standard errors).

## First revision of the resubmission

R4-1 (the simulations of Section 4.8 and R3-1 rerun with 1000 replicates, with the AUROC next to the AUC-PR) and R4-2 (one assumption of Theorem 1 relaxed at a time; simulation only) were registered together on 2026-12-24 at 00:43:49 (+09:00; self-recorded, as before), after the first review of the resubmitted manuscript. Before registration the 100-replicate results of R1-5 and R3-1 were known. The constants and the tolerances of the rules were computed from formulas only (`analysis/103_r4_predictions.py`, `104_r4_2_predictions.py`, `105_r4_tolerance_check.py`, fixed with the plans), and four code checks that print no values had been made. The full run of R4-1 and the cells of R4-2 had not been run, and the AUROC, the reference error measured against the true surface and the oracle reference had not been seen in any simulation cell. The plans, the prediction files, the judgement scripts and the fingerprints were written by the AI assistant (Claude Code) on 2026-12-23; the first author read a summary of the two plans and approved them before registration. The runs and the rule-based judgements (`analysis/106_r4_1_judge.py`, `107_r4_2_judge.py`) followed the same night, R4-1 first because two rules of R4-2 use two of its cells. The post-run record was appended to the plans. Fingerprints are in [`doc/R4_등록_지문.md`](doc/R4_등록_지문.md); read-only copies of the registered files are in `doc/registered/R4/`.

| Registration | Registered version = first *k* lines of | *k* | SHA-256 (recorded) | Recorded at | Runs |
|---|---|---|---|---|---|
| R4-1 the simulations of Section 4.8 and R3-1 with 1000 replicates, AUROC and AUC-PR | `doc/실험R4-1_계획.md` | 97 | `fdc941d4fb51adf1b291ff1a5ead237ad2d19aef8380b576e0c3c41461120b45` | 2026-12-24 00:43:49 | full run from 00:43:56 (61 cells × 1000 replicates, 1724 s) and judgement, 2026-12-24 |
| R4-2 one assumption of Theorem 1 relaxed at a time | `doc/실험R4-2_계획.md` | 110 | `792207c1b97ea8c52b6902541e91ef8cf2bc9717a1c235723a60971666e53db0` | 2026-12-24 00:43:49 | full run 01:14:22–01:18:48 (12 cells × 1000 replicates, 265 s) and judgement, 2026-12-24 |

| File fixed with the R4 plans | SHA-256 |
|---|---|
| `experiments/expR4_sim.py` | `4a3cf201815a0f8e34e756fb21c206f92811da83403b066c48188fea768a6957` |
| `analysis/103_r4_predictions.py` | `aeebe32f6d7982b9da910a4ab1b526c338a68a97cb386e3298868a17fc9a38f7` |
| `analysis/out/103_r4_predictions.txt` | `55a4ac3e89c945b0902719f8b7a568a118a1ac9c039d465f2bf9e55186b41eee` |
| `analysis/out/103_r4_predictions.json` | `09725a03db5589ddced7d36ba5aca2827660692b0b305cbbd5bec648d0e39e57` |
| `analysis/104_r4_2_predictions.py` | `2e32bb1a24e7b15e4ae8e0bcd83176576acae38c5d286dfcf2438bb9ff924e34` |
| `analysis/out/104_r4_2_predictions.txt` | `d15e44538e3d4012ab67090706532018c7b693f8ac4027a74c399b833504897b` |
| `analysis/105_r4_tolerance_check.py` | `71c75fcd413e07775ce363d165d1dcabe2d5eb80c0ec85daf9bdb1f610f63aad` |
| `analysis/out/105_r4_tolerance_check.txt` | `7f55554eaa17cac5ab8d9caecb7aa81da939ad9451f466564ad9a3cfaf2fef57` |
| `analysis/106_r4_1_judge.py` | `26ec9fee4eb172ff2abbf7675aebc89cc7d616a832dfc6fcc64ad337e9ae6214` |
| `analysis/107_r4_2_judge.py` | `1f0f7a21955833b29313efe337f6fb6fd6ce70d9ceb7dd0ab5127b8606535baa` |
| `analysis/94_r3_judge.py` (reused, unchanged) | `ad5883b26f2eaf817ba9db52f83e4dbb334ed75cb950bc14719b8c8d359d2f00` |
| `results/expR1/sim/contrasts.csv` (the 43 registered contrasts of R1-5; input of one rule) | `b4fd8452fe78c585b09d5131a4eebcdae2b24f7bd1bc607da8d83405b2b6b52f` |
| `experiments/expR1_5_sim.py` (reused, unchanged) | `b36d43b6b6395b5e983dc39800680f746accfdf03321323a92eed6f290c93f97` |
| `experiments/expR3_1_sim.py` (reused, unchanged) | `e2274eed6fb99d402c8c3bca9de4c3fb76de1deb2803dbc9c22e492833d0c1c2` |

All seven registered rules of R4-1 and all fourteen of R4-2 were met (Section 4.8 of the paper; Supplementary Tables S59 and S61). The other analyses added in this revision (`analysis/97`–`102` and `108`–`118`) are numerical checks and post hoc analyses; they are not registered and are marked as such in the paper and the supplement.


## Checking a fingerprint

The files are stored byte for byte (`.gitattributes` turns off line-ending conversion). To recompute the fingerprint of the first *k* lines:

```
python -c "import hashlib,sys; f,k=sys.argv[1],int(sys.argv[2]); print(hashlib.sha256(b''.join(open(f,'rb').read().splitlines(True)[:k])).hexdigest())" doc/분석R1-3_계획.md 35
```

On Linux or macOS, `head -n 35 doc/분석R1-3_계획.md | sha256sum` gives the same value.
