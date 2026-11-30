# Final report — outline and evidence map (notes only, not prose)

Purpose: you write the text; this file lists, per section, what to establish, the numbers (with
their source file), the caveats, and which table/figure to place. All numbers: balanced accuracy
(BA, %), gaps in pp, 95% photographer-clustered bootstrap CIs (2,000 draws, independent per test set,
shared across models). Single source: `results/final/report_numbers.json` (from
`scripts/report_tables.py`); other sources named per item. Ready-made tables: `report/final/tables/`.

CONSISTENCY: CIs in `report_numbers.json` come from one fresh bootstrap and can differ by ±0.1 pp from
`REPORT_UPDATE_BRIEF.md` / the per-pair JSONs (e.g. seed-1 FP gap [−5.1, −2.7] vs [−5.2, −2.7]).
Quote only `report_numbers.json` / the generated tables in the text, so text and tables agree.

Page budget: aim for 12 pages of body text; put secondary tables in an appendix.
Keep balanced accuracy as the headline metric throughout.

---

## Abstract (≈150 words; write last)
- Question: country cues vs photographer cues, on unseen photographers.
- Protocol: photographer-disjoint test + test_shared (new trips, seen photographers); gap Δ.
- Best model: ImageNet ResNet-18 end-to-end, 31.8–32.1 % BA over 3 runs (chance 3.1 %); top-3 ≈ 54 %.
- Gap: +5.2 to +6.7 pp (3 runs); from scratch +10.0 pp.
- Fingerprint removal: gap −1.8 to −4.0 pp in all 3 ImageNet runs (CIs exclude 0), mean −2.6; scratch −4.5;
  costs ≈ 3 pp test BA.
- Gap is local and exposure-dependent (familiar photographer AND nearby roads).
- One-line takeaway for benchmarks.

## 1 Introduction
- 1.1 Research question — unchanged from proposal.
- 1.2 Motivation — keep (GeoGuessr; whose images does a model recognise).
- 1.3 Related work — keep the four subsections (geolocation; OSV-5M; shortcuts & leakage; contribution).
- 1.4 Building on proposal/progress report — UPDATE: now *all* planned items are done:
  2×2 design complete (ImageNet/scratch × standard/FP), probe refit, Grad-CAM, trip aggregation,
  plus seeds, ablation, band controls, partial-credit, distance × exposure.
  Point to sections. Mention feedback items addressed (lit review, EDA figures, tuning/feasibility,
  per-country analysis, seen vs unseen).

## 2 Data (keep; small corrections)
- Subset, splits, water-filling equation, Table 1 — keep.
- EDA figures (country imbalance, photographer concentration, camera fingerprint) — keep.
- CORRECTION (Guillermo, `report/final_results/EVIDENCE.md`): training images actually *seen* by the
  selected checkpoints: stage 2 = 258,677, stage 3 = 346,197 (not 275,962 / 363,150 = available).
- Note: evaluation sets identical across all models (verified by both scripts); training split of the
  end-to-end/scratch runs is the re-drawn split (restore_manifest.py), statistically equivalent.

## 3 Methodology
- 3.1 Evaluation — keep BA, Δ, cluster bootstrap equations. ADD: one bootstrap with shared draws across
  models and independent draws per test set (as now implemented); 2,000 draws.
  ADD metrics used later: top-2/top-3; neighbour-tolerant top-1 (wrong guess counts if it shares a
  land border; list of 28 border pairs in `scripts/report_tables.py`).
- 3.2 Models — ADD (7) from scratch: random init, 60 epochs, lr 0.2/256, wd 5e-4, 3 warm-up epochs.
  End-to-end: now 3 runs (run 0 = 6 ep with restart; seeds 1, 2 = clean 8 ep).
- 3.3 Fingerprint removal — ADD ablation arms: blanking only; JPEG + colour only (`--fp-parts`).
  ADD test-time control: top 20 % (sky) blanked, same area as bottom band (`--blank-top`).
- 3.4 Training configuration — update Table 2: column for scratch; end-to-end length "8 epochs (run 0: 6)".
  Keep LR-collapse explanation and feasibility paragraph; note run 0 schedule disruption only once.

## 4 Results
### 4.1 Pilot study — keep as is.
### 4.2 Model comparison — `\input{tables/main_results.tex}` (replaces old Table 4)
- Ladder: classical 5.6 → probe 13.5 (wider grid 14.1) → partial FT 28.7 → stage 3 30.7 → E2E 31.8–32.1.
- Gap ≈ 0 for frozen representations (classical +0.9, probe +0.2 / −0.6), +5.8 → +7.4 for partial FT
  with more data, +5.2 to +6.7 E2E, +10.0 scratch.
- E2E vs stage 3 (paired test BA): run 0 +1.2 [0.4, 2.0], seed 1 +1.1 [0.3, 1.9]; gap change run 0 −2.2
  [−3.4, −1.0], seed 1 −0.6 [−1.9, 0.5] → gap difference not robust. Caveat: differ in layers, class weights, schedule, training draw → observation only.
- Probe refit: optimum L2 0.03 inside the grid; remove "edge of grid" caveat.
- Figure: `fig_design` (new) can go here or in §6.
### 4.3 Which countries are hard?
- Per-country recall + gap: `fig_countries` (existing). Easiest ET, IN, TW, JP; hardest FR, CZ, PL, PT.
- NEW: per-country evidence location `fig_country_cam`; bottom fifth 10 % (HU) to 30 % (DK)
  (`results/final/country_features.json`). Does NOT predict per-country gap or FP effect
  (Spearman |r| ≤ 0.23, p ≥ 0.2) — report as a negative result.
- NEW: confusable pairs `fig_pairs` (AT vs CH, CA vs US): evidence for both countries on the same
  regions (buildings, hillsides, road) → genuinely similar scenes.
- Guillermo: distinguishability maps / matrix (`results/topk_border/`), stage 3 only.
### 4.4 What the errors look like (partial credit) — `\input{tables/error_geography.tex}`
- Neighbour-tolerant top-1: E2E 31.8 → 42.6; classical 5.6 → 12.2.
- Errors in same region: E2E 61.7–62.5 % (classical 44 %, probe 47–48 %); errors to a land neighbour
  E2E 15.7–16.2 % (classical 7 %).
- Median error km (to predicted country's centroid): E2E 2,393–2,457; stage 3 2,865; probe 5,545
  (wide 5,661); classical 6,253.
- Top-2 / top-3 (main table): E2E ≈ 46 / 54.
- Guillermo's border-tolerant accuracy (km to predicted country's border; stage 3):
  `results/topk_border/border_tolerance.csv`, `accuracy.json`.
- Confusion matrix `fig_confusion`: 62 % of errors within region blocks.
- Keep driving-side result (70 % left→left).

## 5 Where the photographer gap comes from
### 5.1 Exposure
- USE Guillermo's corrected exposure (`report/final_results/exposure.json`, `exposure.pdf`):
  stage 3, 52+ bin +8.89 pp [7.02, 10.74]; probe 52+ bin has one photographer → no conclusion.
  Old progress-figure exposure bins used images models never saw — do not reuse.
- E2E exposure curve, run 0 (`results/final/extra.json` → `exposure_manifest_counts`, `fig_exposure`):
  −3.7 [−6.2, −1.2] (2–5 images) → +8.9 [6.8, 10.8] (26+).
- Probe mostly flat = control for "heavy photographers take easier photos"; but its 7–21 bin is
  +3.5 [0.3, 7.4] (169 photographers) — mention, do not overclaim. Guillermo's bins (2-6, 7-21, 22-51, 52+)
  differ from ours (2-5, 6-12, 13-25, 26+): pick one binning per figure and say which.
- Caveat (Guillermo): observational, bins differ in composition; not a causal dose-response.
### 5.2 Place or camera? — distance × exposure (`results/final/distance_exposure.json`)
- Table: excess by exposure × distance (E2E run 0): <25 km rises −0.3 → +11.1 with exposure;
  26+ falls +11.1 → +6.8 → +3.7 [−1.4, 8.6] with distance (≥100 km CI includes 0).
- Place vs camera, SAME-COUNTRY trips only (report's version; 95 % of test_shared), all runs:
  `\input{tables/place_vs_camera.tex}` (standard / + FP), source `results/final/place_vs_camera_all.json`
  → `same_country_only` (script `scripts/place_vs_camera.py`, table `scripts/table_place.py`).
  <25 km / 25–100 / 100–500 / ≥500 km:
  run 0 +8.0 / +3.7 / +0.3 / −10.2; s1 +10.2 / +5.1 / −2.1 / −7.9; s2 +8.8 / +3.7 / −1.2 / −8.5;
  scratch +13.8 / +8.6 / +0.0 / −5.3. Counts per bin 7,812 / 2,924 / 1,020 / 197 images.
- Robust across runs: advantage concentrated <25 km (+8.0 to +10.2 ImageNet, +13.8 scratch), smaller at
  25–100 km, none at 100–500 km (all CIs include 0). Scratch is the most local AND largest.
- FP effect (FP minus standard, from unrounded values) <25 / 25–100 / 100–500 km:
  run 0 −2.6 / −1.6 / −2.4; s1 −5.0 / −4.2 / +0.7; s2 −2.3 / −2.3 / +0.2; scratch −4.8 / −5.7 / −2.1.
  CORRECTION to current report text "lowers the curve by 1.7 to 2.6 pp in every bin up to 500 km": holds
  for run 0 only (and is 1.6–2.6 unrounded); in seeds 1–2 FP does not lower the 100–500 km bin.
  Safe wording: lowers it in every run within 100 km (−1.6 to −5.7 pp).
- ≥500 km: negative in every run but n = 197 images / 125 photographers; CI includes 0 for scratch (−5.3
  [−11.3, 0.7]) and s2 + FP (−3.9 [−10.4, 2.4]). Run 0 CI is now [−17.0, −3.7] (report table says
  [−16.4, −3.8] — same point estimate, different bootstrap draw order; use the new file throughout).
  Explanation in current report ("model expects a photographer's region of the country") is untested —
  keep "plausibly" or drop. Cross-country version ruled out (`scripts/far_trips_check.py`: only 3–5 % of
  far errors are the photographer's usual country).
- Why the restriction: of all ≥500 km trips, 65 % are in a country where the photographer has no training
  images; all-trips version (`place_vs_camera.json`, `_new.json`, n=565) mixes distance with change of country.
- Multi-country photographers: 11 % of least-exposed bin; excluding them −3.7 → −2.1.
- Conclusion to write: memorised photographer + region, not camera alone, not place alone.
### 5.3 Retrieval — keep, but per Guillermo: 4.7 pp is a descriptive conditional contrast, not
  a causal share; `n_query` field in old knn_probe.json was wrong (fixed in script).
### 5.4 Photographer verification — keep (AUC 0.59–0.62 frozen, 0.57 fine-tuned, 0.55–0.56 FP).
### 5.5 Grad-CAM — keep overall shares; point to §4.3 for per-country.

## 6 Removing the camera fingerprint
### 6.1 At test time — `\input{tables/band_controls.tex}`
- Bottom band blanked: test −8.0 to −9.8; gap −2.4 to −4.3 (all CIs exclude 0).
- Top band (sky) blanked, same area: test −5.3 to −7.9; gap −1.1 to +0.7 (all CIs include 0).
- → gap reduction is specific to the bottom band, not a generic missing-pixels effect.
### 6.2 During training — `\input{tables/paired_training.tex}` + `fig_design`
- Replicated: gap change −2.1 (run 0), −4.0 (s1), −1.8 (s2); mean −2.6; test −2.8 to −3.6.
  Report every run; do not pick the best seed (instructions file).
- Ablation (s1): blanking only gap −2.5, test −2.4; JPEG+colour only gap −1.6, test −0.5 (CI incl. 0);
  full −4.0 → both parts contribute; JPEG+colour nearly free in accuracy.
- Scratch: gap +10.0 → +5.5, change −4.5 [−5.8, −3.1]; test −3.5. Scratch vs ImageNet gap +3.3 [1.9, 4.7].
- Training curves `fig_curves` (run 0; optional to regenerate for seeds).
### 6.3 Trips — keep (+7 pp on multi-frame trips, amplifies gap).

## 7 Discussion (keep tight; 4 short subsections)
- Countries are learned (ladder; geography of errors; partial credit).
- Photographers are learned too (gap; exposure; locality; pretraining as protection: scratch +10 vs +6).
- Removing the camera has a price (replicated −1.8…−4.0 gap, ≈ −3 test; ablation; bottom band specific).
- Implications for benchmarks (official split 98.2 % seen; both directions for larger models).
- Course concepts already woven in: generalisation gap, bias–variance, regularisation, confounding,
  effective sample size — keep.
### Limitations (update)
- One split; 3 runs for E2E pair, 1 seed for ablation and scratch; CIs ignore training randomness
  except via the run-to-run range.
- Run 0 schedule disruption (6 ep, LR step) — seeds 1–2 are clean.
- 128×170 resolution; not converged models (8 epochs).
- Baselines differ in classifier and training sample (Guillermo, EVIDENCE.md point 2).
- Exploratory analyses (per-country, exposure, distance) reuse test sets; no multiplicity correction.
- Reproduction: 38,117 of 38,118 predictions identical (one India/Russia near-tie on a Mexican image).
- Driving-side field error for GB in OSV-5M.

## 8 Ethics — keep. 9 Future work — update (2×2 done → remaining: more seeds, higher resolution,
  adversarial photographer removal, reweighting, StreetCLIP comparison, official-test evaluation).
## 10 Conclusion — update numbers to replicated results.
## AI acknowledgement — update to the final process; must match the course policy exactly.

## Appendix candidates (to save body pages)
- Full per-run table if the main table is trimmed to means; band-control table; error-geography table;
  per-country evidence figure; distinguishability matrix.

---

## Asset index
Tables (LaTeX, `\input`): `tables/main_results.tex`, `paired_training.tex`, `band_controls.tex`,
`error_geography.tex`.
Figures (`report/final/figures/`): fig_a_country_counts, fig_photographers, fig_f_same_photographer,
scaling_decomposition, fig_countries, fig_country_cam, fig_pairs, fig_confusion, fig_exposure,
gradcam_panel, fig_e2e, fig_curves, fig_design (new: 2×2 + interventions).
Guillermo's (`report/final_results/`): model_comparison, country_recall, exposure;
(`results/topk_border/`): distinguishability_matrix, distinguishability_maps_all, maps/<CC>.png.
Numbers: `results/final/report_numbers.json` (all models, pairs, seed summary);
`REPORT_UPDATE_BRIEF.md`; `report/final_results/EVIDENCE.md`.
