"""Kaggle GPU script: TabPFN v2 (tabpfn==2.1.0) + SHAP PermutationExplainer.

Self-contained: expects designs.csv and split.csv in the working directory
(uploaded as notebook input files). Writes to the working directory:
  test_predictions_tabpfn.csv, contributions_tabpfn.csv, tabpfn_shap_meta.txt

Protocol matches Flight 1 (src/run_tabpfn.py in the public repo):
TabPFNRegressor defaults, train split as context, no preprocessing.
Explanations: SHAP PermutationExplainer over model.predict, background =
100 seeded train rows; explained rows = the LightGBM local pick design
plus a seeded sample of the remaining test rows.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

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
PICK_ID = "N_S_WWC_WM_189"  # LightGBM local pick (median |error| car)
N_EXPLAIN = 100

designs = pd.read_csv("designs.csv")
split = pd.read_csv("split.csv")
merged = designs.merge(split, on="design_id", how="inner")
assert len(merged) == len(designs)
train_df = merged[merged["split"] == "train"].reset_index(drop=True)
val_df = merged[merged["split"] == "val"].reset_index(drop=True)
test_df = merged[merged["split"] == "test"].reset_index(drop=True)
print(f"train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}",
      flush=True)

from tabpfn import TabPFNRegressor

model = TabPFNRegressor()
model.fit(train_df[FEATURES].to_numpy(), train_df[CD_COL].to_numpy())

for name, df in [("val", val_df), ("test", test_df)]:
    p = model.predict(df[FEATURES].to_numpy())
    print(f"{name} R2: {r2_score(df[CD_COL], p):.4f}", flush=True)

pred_test = model.predict(test_df[FEATURES].to_numpy())
pd.DataFrame({ID_COL: test_df[ID_COL], "y_true": test_df[CD_COL],
              "y_pred_tabpfn": pred_test}).to_csv(
    "test_predictions_tabpfn.csv", index=False)

pick_pos = int(np.where(test_df[ID_COL].to_numpy() == PICK_ID)[0][0])
rng = np.random.RandomState(42)
others = rng.choice([i for i in range(len(test_df)) if i != pick_pos],
                    size=N_EXPLAIN - 1, replace=False)
explain_pos = np.array([pick_pos] + list(others))
X_explain = test_df[FEATURES].to_numpy()[explain_pos]
print(f"Explaining {len(explain_pos)} test rows; pick {PICK_ID} included",
      flush=True)

import shap

background = train_df[FEATURES].to_numpy()[
    rng.choice(len(train_df), size=100, replace=False)]


def predict_fn(x):
    return model.predict(np.asarray(x, dtype=np.float64))


explainer = shap.PermutationExplainer(predict_fn, background, seed=42)
t0 = time.time()
sv = explainer(X_explain)
elapsed = time.time() - t0
print(f"PermutationExplainer: {elapsed:.1f}s for {len(explain_pos)} rows",
      flush=True)

values = np.asarray(sv.values)
base = float(np.atleast_1d(sv.base_values)[0])
recon = base + values.sum(axis=1)
direct = pred_test[explain_pos]
print("max |recon - predict|:", float(np.abs(recon - direct).max()))

contrib = pd.DataFrame(values, columns=FEATURES)
contrib.insert(0, ID_COL, test_df[ID_COL].to_numpy()[explain_pos])
contrib.to_csv("contributions_tabpfn.csv", index=False)
with open("tabpfn_shap_meta.txt", "w") as f:
    f.write(f"n_explained: {len(explain_pos)}\nbase_value: {base}\n"
            f"explainer_seconds: {elapsed:.1f}\n")
print("DONE")
