# Shapash mirror analysis: do the mirrors matter?

## The question

Flight 2 feeds a graph neural network point clouds sampled from the car
meshes. At 5,000 points per car, a side mirror gets about 2 sampled points
(about 23 at 20,000). Three of the 23 design parameters are the mirror's
rotation and X/Z translation, so before spending compute on
mirror-weighted sampling, this analysis asks the tabular models a simpler
question: how much does mirror position move the drag coefficient at all?

## Method

Shapley-value contributions computed with SHAP and presented with
[Shapash](https://github.com/MAIF/shapash). Global importance for a
parameter is the mean absolute contribution across the explained cars.
Both Flight 1 tabular models were explained on the authors' split:

- **LightGBM** — contributions for all 559 test cars, computed locally
  with TreeSHAP (exact Shapley values for tree models).
  Script: `run_lightgbm_shapash.py`.
- **TabPFN v2** (November 2026) — public weights, 100 test cars, SHAP
  PermutationExplainer on Kaggle. Scripts: `tabpfn_shap_kaggle.py`,
  `run_tabpfn_shapash.py`.
- **Licensed TabPFN** (December 2026) — the exact Flight 1 model, all
  559 test cars, PermutationExplainer on Kaggle. The run first re-scores
  validation and test and stops unless it reproduces the Flight 1 scores
  (val R² 0.8123, test R² 0.8186); it did, exactly. The token is read
  from a Kaggle secret named `TABPFN_TOKEN`; no credential is stored in
  the script. Scripts: `tabpfn35_shap_kaggle.py`, `compare_tabpfn35.py`.

Verification: base value plus each car's contributions reproduces the
model's prediction for that car to a max error of 1.5e-15 across all 559
cars.

## Verdict

The three mirror parameters rank 16, 17, and 19 of 23 in the licensed
TabPFN, with a combined importance share of 3.01%. LightGBM's combined
mirror share is also 3.01%. The top five parameters are the same in both
models (B_Diffusor_Angle, E_Fenders_Arch_Offset, G_Trunklid_Length,
E_A_B_C_Pillar_Thickness, D_Rear_Window_Length); the rank correlation
between the two models' importance orderings is Spearman 0.890.

The dataset varies mirror position over a wide range (rotation
±20 degrees), so the small share is not a no-variation artifact. The
claim is about mirror *position*: the dataset does not vary mirror size
or shape.

Decision for Flight 2: mirrors stay at native point-cloud sampling. No
mirror-resolution work is justified on Cd grounds.

## Files

- `common_local.py` — shared loading for the local DrivAerNet table and
  the authors' split (same split as the main repo's `src/common.py`).
- `run_lightgbm_shapash.py` — LightGBM contributions and Shapash plots.
- `tabpfn_shap_kaggle.py` — Kaggle script, TabPFN v2 explanations.
- `run_tabpfn_shapash.py` — Shapash compile and plots for the v2 run.
- `compare_importance.py` — November comparison (LightGBM vs TabPFN v2).
- `mirror_and_autopsy.py` — mirror share accounting and the worst-car
  autopsy from the November runs.
- `tabpfn35_shap_kaggle.py` — Kaggle script, licensed TabPFN over all
  559 test cars, batched and resumable.
- `compare_tabpfn35.py` — the apples-to-apples comparison: licensed
  TabPFN (559) vs LightGBM (559) vs TabPFN v2 (100).
- `make_visuals_tabpfn35.py` — Shapash global and local plots for the
  licensed model.
- `run_monitor_app.py`, `screenshot_monitor.py` — launch the Shapash
  Monitor web app for either model and capture the dashboard.
- `results/` — importance tables (CSV/TXT), per-car contributions for
  LightGBM and the licensed TabPFN, and the figures, including both
  Shapash Monitor dashboard captures
  (`shapash_monitor_lightgbm.png`, `shapash_monitor_tabpfn35.png`) and
  the mirror-highlight charts
  (`mirror_importance_highlight.png`,
  `mirror_importance_highlight_tabpfn35.png`).

Data note: the design table itself is not redistributed here; obtain it
from the original sources as described in the main README.
