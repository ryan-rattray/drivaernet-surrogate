"""Kaggle GPU notebook script: TabPFN (licensed 3.5 line) + SHAP
PermutationExplainer over ALL 559 test cars, batched and resumable.

This is the redo of the 2026-11-18 v2 run (kaggle_pkg/tabpfn_shap_kaggle.py).
Differences from v2:
  - Licensed TabPFN via a Kaggle secret named TABPFN_TOKEN (the Flight 1
    model: val R2 0.8123 / test R2 0.8186), current tabpfn package, no pin.
  - PHASE A score gate: the run explains NOTHING unless val/test R2 land
    within +/-0.01 of the Flight 1 numbers. Explaining the wrong model for
    ~15 GPU hours is the failure this gate prevents.
  - PHASE B explains every test car (559) in batches of 100, in test-set
    order, writing the cumulative contributions CSV + a progress file after
    every batch, so the run survives Kaggle's 12-hour session cap: rerun
    this same notebook with the previous output attached and it picks up
    where it stopped.

Protocol otherwise identical to Flight 1 / the v2 run: TabPFNRegressor
defaults, train split (3,051 cars) as context, no preprocessing. Explainer:
shap.PermutationExplainer over model.predict, background = the same seeded
100-row train sample as v2 (seed 42, same RNG draw sequence), seed 42.

Inputs (attached Kaggle dataset): designs.csv, split.csv.
Outputs (working directory):
  test_predictions_tabpfn35.csv  - Phase A predictions for all test cars
  contributions_tabpfn35.csv     - cumulative SHAP contributions, ID first,
                                   one column per feature, test-set order
  tabpfn35_progress.txt          - cars done, cumulative explainer seconds,
                                   base value (read back on resume)
"""

import glob
import os
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# 0. Token FIRST. TABPFN_TOKEN must be in the environment before tabpfn is
#    imported anywhere. Read from the Kaggle secret; never print the value.
# --------------------------------------------------------------------------
try:
    from kaggle_secrets import UserSecretsClient

    _token = UserSecretsClient().get_secret("TABPFN_TOKEN")
except Exception as exc:  # secret missing / not running on Kaggle
    raise RuntimeError(
        "STOP: Kaggle secret 'TABPFN_TOKEN' could not be read "
        f"({type(exc).__name__}: {exc}). Add it in this notebook under "
        "Add-ons -> Secrets with the label TABPFN_TOKEN and your Prior Labs "
        "token as the value, then rerun. Nothing was fitted or explained."
    ) from exc
if not _token:
    raise RuntimeError(
        "STOP: Kaggle secret 'TABPFN_TOKEN' is empty. Set its value to your "
        "Prior Labs token (Add-ons -> Secrets), then rerun."
    )
os.environ["TABPFN_TOKEN"] = _token
print(f"TABPFN_TOKEN loaded from Kaggle secret (length {len(_token)}).",
      flush=True)

# --------------------------------------------------------------------------
# 1. Install the current licensed tabpfn package (do NOT pin 2.1.0; that was
#    the public-weights v2 fallback). shap is preinstalled on Kaggle; install
#    only if the import fails.
# --------------------------------------------------------------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "tabpfn"],
    check=True,
)
try:
    import shap  # noqa: F401
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "shap"], check=True
    )
    import shap  # noqa: F401

import importlib.metadata

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

print("tabpfn version:", importlib.metadata.version("tabpfn"), flush=True)
print("shap version:", importlib.metadata.version("shap"), flush=True)

# --------------------------------------------------------------------------
# 2. Data: same files and conventions as src/common_local.py / kaggle_pkg.
# --------------------------------------------------------------------------
ID_COL = "design_id"
CD_COL = "Cd"
FEATURES = [
    "B_Ramp_Angle", "B_Diffusor_Angle", "B_Trunklid_Angle",
    "C_Side_Mirrors_Rotation", "D_Rear_Window_Inclination",
    "D_Winscreen_Inclination", "C_Side_Mirrors_Translate_X",
    "C_Side_Mirrors_Translate_Z", "D_Winscreen_Length",
    "D_Rear_Window_Length", "E_A_B_C_Pillar_Thickness",
    "G_Trunklid_Curvature", "G_Trunklid_Length",
    "H_Front_Bumper_Curvature", "H_Front_Bumper_Length",
    "F_Door_Handles_Thickness", "F_Door_Handles_Z_Position",
    "E_Fenders_Arch_Offset", "A_Car_Length", "F_Door_Handles_X_Position",
    "A_Car_Width", "A_Car_Roof_Height", "A_Car_Green_House_Angle",
]

EXPECTED_TRAIN, EXPECTED_VAL, EXPECTED_TEST = 3051, 555, 559
EXPECTED_VAL_R2, EXPECTED_TEST_R2, GATE_TOL = 0.8123, 0.8186, 0.01

BATCH_SIZE = 100
OUT_PREDS = "test_predictions_tabpfn35.csv"
OUT_CONTRIB = "contributions_tabpfn35.csv"
OUT_PROGRESS = "tabpfn35_progress.txt"


def find_input_csv(name):
    """Locate an attached-dataset CSV (or a working-directory copy)."""
    for pat in (f"/kaggle/input/**/{name}", name):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"STOP: {name} not found under /kaggle/input or the working "
        "directory. Attach the dataset containing designs.csv + split.csv."
    )


designs = pd.read_csv(find_input_csv("designs.csv"))
split = pd.read_csv(find_input_csv("split.csv"))
assert not split[ID_COL].duplicated().any()
assert set(split[ID_COL]) == set(designs[ID_COL])
merged = designs.merge(split, on=ID_COL, how="inner")
assert len(merged) == len(designs)
assert len(FEATURES) == 23 and all(c in designs.columns for c in FEATURES)
train_df = merged[merged["split"] == "train"].reset_index(drop=True)
val_df = merged[merged["split"] == "val"].reset_index(drop=True)
test_df = merged[merged["split"] == "test"].reset_index(drop=True)
print(f"train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}",
      flush=True)
assert (len(train_df), len(val_df), len(test_df)) == (
    EXPECTED_TRAIN, EXPECTED_VAL, EXPECTED_TEST
), "STOP: split sizes differ from Flight 1 (3051/555/559). Wrong dataset?"

X_train = train_df[FEATURES].to_numpy()
y_train = train_df[CD_COL].to_numpy()
X_test = test_df[FEATURES].to_numpy()
test_ids = test_df[ID_COL].to_numpy()

# --------------------------------------------------------------------------
# 3. PHASE A - score gate. Fit the licensed model with Flight 1 defaults,
#    verify val/test R2 against the Flight 1 numbers, and STOP if they do
#    not match. No explaining happens before this gate passes.
# --------------------------------------------------------------------------
from tabpfn import TabPFNRegressor

model = TabPFNRegressor()
model.fit(X_train, y_train)

val_r2 = r2_score(val_df[CD_COL], model.predict(val_df[FEATURES].to_numpy()))
pred_test = model.predict(X_test)
test_r2 = r2_score(test_df[CD_COL], pred_test)
print(f"val R2: {val_r2:.4f}  (Flight 1: {EXPECTED_VAL_R2})", flush=True)
print(f"test R2: {test_r2:.4f}  (Flight 1: {EXPECTED_TEST_R2})", flush=True)

pd.DataFrame({ID_COL: test_ids, "y_true": test_df[CD_COL],
              "y_pred_tabpfn": pred_test}).to_csv(OUT_PREDS, index=False)

gate_ok = (abs(val_r2 - EXPECTED_VAL_R2) <= GATE_TOL
           and abs(test_r2 - EXPECTED_TEST_R2) <= GATE_TOL)
if not gate_ok:
    print("GATE FAIL", flush=True)
    raise RuntimeError(
        f"GATE FAIL: val R2 {val_r2:.4f} / test R2 {test_r2:.4f} are not "
        f"within +/-{GATE_TOL} of the Flight 1 model "
        f"({EXPECTED_VAL_R2} / {EXPECTED_TEST_R2}). This is not the model "
        "the explanations belong to, so Phase B did NOT run. Check the "
        "token and the installed tabpfn version; do not explain."
    )
print("GATE PASS - this is the Flight 1 model; proceeding to explain.",
      flush=True)

# --------------------------------------------------------------------------
# 4. PHASE B - batched, resumable explaining of all 559 test cars.
# --------------------------------------------------------------------------
# Background: replicate the v2 script's RNG draw sequence exactly so the
# background rows are the SAME 100 train rows as the v2 run (seed 42 draw of
# 99 non-pick test indices first - discarded - then 100 train rows).
PICK_ID = "N_S_WWC_WM_189"  # LightGBM local pick, as in the v2 script
rng = np.random.RandomState(42)
pick_pos = int(np.where(test_ids == PICK_ID)[0][0])
_ = rng.choice([i for i in range(len(test_df)) if i != pick_pos],
               size=99, replace=False)
background = X_train[rng.choice(len(train_df), size=100, replace=False)]


def predict_fn(x):
    return model.predict(np.asarray(x, dtype=np.float64))


explainer = shap.PermutationExplainer(predict_fn, background, seed=42)

# --- Resume state: load any contributions written by a previous session ---
# The previous session's output reaches this session either in the working
# directory or attached as a dataset under /kaggle/input.
contrib_by_id = {}          # design_id -> np.array of 23 contributions
base_value = None
prior_explainer_seconds = 0.0


def find_prior_output(name):
    for pat in (name, f"/kaggle/input/**/{name}"):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    return None


prior_contrib_path = find_prior_output(OUT_CONTRIB)
if prior_contrib_path:
    prior = pd.read_csv(prior_contrib_path)
    for _, row in prior.iterrows():
        contrib_by_id[row[ID_COL]] = row[FEATURES].to_numpy(dtype=np.float64)
    print(f"Resume: loaded {len(contrib_by_id)} already-explained cars "
          f"from {prior_contrib_path}", flush=True)

prior_progress_path = find_prior_output(OUT_PROGRESS)
if prior_progress_path:
    for line in open(prior_progress_path):
        if line.startswith("explainer_seconds_total:"):
            prior_explainer_seconds = float(line.split(":", 1)[1])
        elif line.startswith("base_value:"):
            base_value = float(line.split(":", 1)[1])
    print(f"Resume: prior explainer time {prior_explainer_seconds:.0f}s, "
          f"base value {base_value}", flush=True)

session_explainer_seconds = 0.0


def write_outputs():
    """Write the cumulative contributions CSV (test-set order) + progress."""
    done_positions = [i for i in range(len(test_df))
                      if test_ids[i] in contrib_by_id]
    out = pd.DataFrame(
        [contrib_by_id[test_ids[i]] for i in done_positions],
        columns=FEATURES,
    )
    out.insert(0, ID_COL, [test_ids[i] for i in done_positions])
    out.to_csv(OUT_CONTRIB, index=False)
    total_seconds = prior_explainer_seconds + session_explainer_seconds
    with open(OUT_PROGRESS, "w") as f:
        f.write(f"cars_done: {len(done_positions)} / {len(test_df)}\n")
        f.write(f"explainer_seconds_total: {total_seconds:.1f}\n")
        f.write(f"base_value: {base_value}\n")
        f.write(f"val_r2: {val_r2:.4f}\ntest_r2: {test_r2:.4f}\n")
    return len(done_positions), total_seconds


n_batches = (len(test_df) + BATCH_SIZE - 1) // BATCH_SIZE
for b in range(n_batches):
    lo, hi = b * BATCH_SIZE, min((b + 1) * BATCH_SIZE, len(test_df))
    todo = [i for i in range(lo, hi) if test_ids[i] not in contrib_by_id]
    if not todo:
        print(f"Batch {b + 1}/{n_batches} (test rows {lo}-{hi - 1}): "
              "already explained, skipped.", flush=True)
        continue
    t0 = time.time()
    sv = explainer(X_test[todo])
    batch_seconds = time.time() - t0
    session_explainer_seconds += batch_seconds
    values = np.asarray(sv.values)
    batch_base = float(np.atleast_1d(sv.base_values)[0])
    if base_value is None:
        base_value = batch_base
    elif abs(batch_base - base_value) > 1e-6:
        print(f"WARNING: batch base {batch_base} differs from prior "
              f"{base_value}; keeping the first.", flush=True)
    for row, pos in zip(values, todo):
        contrib_by_id[test_ids[pos]] = np.asarray(row, dtype=np.float64)
    n_done, total_seconds = write_outputs()
    rate = batch_seconds / len(todo)
    projected = rate * len(test_df) / 3600.0
    print(f"Batch {b + 1}/{n_batches} (test rows {lo}-{hi - 1}): explained "
          f"{len(todo)} cars in {batch_seconds:.0f}s ({rate:.1f}s/car). "
          f"Cumulative: {n_done}/{len(test_df)} cars, "
          f"{total_seconds / 3600.0:.2f} explainer hrs. Projected total at "
          f"this rate: {projected:.1f} hrs.", flush=True)

# --------------------------------------------------------------------------
# 5. Completion: reconstruction check on the final batch, then DONE.
# --------------------------------------------------------------------------
if base_value is None:
    # Contributions were resumed without a progress file: the explainer's
    # base value is the mean prediction over the background rows.
    base_value = float(model.predict(background).mean())
    print(f"Base value recovered from background: {base_value}", flush=True)
n_done, total_seconds = write_outputs()
assert n_done == len(test_df), (
    f"STOP: only {n_done}/{len(test_df)} cars explained after all batches."
)
lo = (n_batches - 1) * BATCH_SIZE
final_positions = list(range(lo, len(test_df)))
final_values = np.array([contrib_by_id[test_ids[i]] for i in final_positions])
recon = base_value + final_values.sum(axis=1)
direct = pred_test[final_positions]
max_err = float(np.abs(recon - direct).max())
print(f"Reconstruction (final batch, {len(final_positions)} cars): "
      f"max |base + contributions - predict| = {max_err:.3e}", flush=True)
print(f"DONE: {n_done} test cars explained on the licensed TabPFN "
      f"(val R2 {val_r2:.4f} / test R2 {test_r2:.4f}); total explainer "
      f"time {total_seconds:.0f}s ({total_seconds / 3600.0:.2f} hrs); "
      f"base value {base_value}.", flush=True)
