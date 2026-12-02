"""Shapash-native visuals for the licensed TabPFN (TabPFN 3.5) rerun.

Same route as run_tabpfn_shapash.py (November): TabPFN is not a
Shapash-supported model, so a BaseBackend subclass returns the
precomputed contributions — here the licensed-model SHAP
PermutationExplainer contributions computed on Kaggle over ALL 559
test cars (kaggle_pkg35). Everything downstream — global importance,
local explanation, Shapash's own plots and summaries — is produced by
Shapash exactly as in the November runs.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_local import CD_COL, FEATURES, ID_COL, load_frames

# --- Inputs from the Kaggle rerun (licensed TabPFN, all 559 test cars) --------
contrib_in = pd.read_csv("kaggle_pkg35/outputs/contributions_tabpfn35.csv")
preds_in = pd.read_csv("kaggle_pkg35/outputs/test_predictions_tabpfn35.csv")
progress = dict(line.split(": ") for line in
                open("kaggle_pkg35/outputs/tabpfn35_progress.txt")
                .read().splitlines())
BASE_VALUE = float(progress["base_value"])
print(f"Precomputed contributions: {contrib_in.shape}, base {BASE_VALUE}")
assert len(contrib_in) == 559, "expected all 559 test cars"

_, _, test_df = load_frames()
by_id = test_df.set_index(ID_COL)
ids = contrib_in[ID_COL].tolist()
assert set(ids) == set(test_df[ID_COL]), "contribution ids != test split ids"
X_sub = by_id.loc[ids, FEATURES].reset_index(drop=True)
pred_map = preds_in.set_index(ID_COL)["y_pred_tabpfn"]
y_pred = pd.Series([pred_map[i] for i in ids])
y_true = pd.Series([by_id.loc[i, CD_COL] for i in ids])
contrib = contrib_in[FEATURES].reset_index(drop=True)

# Sanity: base + contributions must reproduce the Kaggle predictions.
recon = BASE_VALUE + contrib.sum(axis=1).to_numpy()
recon_err = np.abs(recon - y_pred.to_numpy()).max()
print(f"Reconstruction check, max |base + sum(contrib) - pred|: {recon_err:.2e}")
assert recon_err < 1e-9, "contributions do not reproduce the predictions"

# --- Custom Shapash backend (identical to November) ----------------------------
from shapash.backend.base_backend import BaseBackend


class PrecomputedBackend(BaseBackend):
    """Returns externally computed contributions; no explainer is run."""

    column_aggregation = "sum"
    name = "precomputed"

    def __init__(self, model, contributions, base_value):
        super().__init__(model, None)
        self._contributions = contributions
        self._base_value = base_value

    def run_explainer(self, x):
        vals = self._contributions.iloc[:len(x)].to_numpy()
        return {"contributions": vals,
                "base_values": np.full(len(x), self._base_value)}


from tabpfn import TabPFNRegressor  # the real model class, unfitted stub
from shapash import SmartExplainer

model_stub = TabPFNRegressor()
backend = PrecomputedBackend(model_stub, contrib, BASE_VALUE)
xpl = SmartExplainer(model=model_stub, backend=backend)
xpl.compile(x=X_sub, y_pred=y_pred, y_target=y_true)
print("Shapash compiled on licensed TabPFN contributions:",
      xpl.explainer.contributions.shape)
xpl.explainer.contributions.to_csv(
    "results/contributions_tabpfn35_shapash.csv", index=False)

# --- Global importance (same outputs pattern as November) ----------------------
imp = xpl.explainer.contributions.abs().mean().sort_values(ascending=True)
imp.rename("mean_abs_contribution")
# Cross-check against the comparison step's already-saved importance table.
prev = pd.read_csv("results/global_importance_tabpfn35.csv",
                   index_col="parameter")["mean_abs_contribution"]
agree = np.allclose(imp.sort_index().to_numpy(),
                    prev.sort_index().to_numpy(), rtol=0, atol=1e-12)
print(f"Importance cross-check vs results/global_importance_tabpfn35.csv: "
      f"{'MATCH' if agree else 'MISMATCH'}")
assert agree

fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(imp.index, imp.values, color="#5c85c2")
ax.set_xlabel("mean |contribution| to Cd prediction")
ax.set_title("Licensed TabPFN (TabPFN 3.5) — global feature importance\n"
             "(Shapash, SHAP permutation, all 559 test cars)")
fig.tight_layout()
fig.savefig("results/global_importance_tabpfn35.png", dpi=200)
plt.close(fig)

# --- Local explanation: November's pick car, for continuity --------------------
pick_meta = dict(line.split(": ") for line in
                 open("results/local_pick.txt").read().splitlines())
pick_id = pick_meta["design_id"]
if pick_id in ids:
    pick_pos = ids.index(pick_id)
    print(f"Local pick: {pick_id} (November pick, position {pick_pos} "
          f"in the 559 explained cars)")
else:
    med = y_pred.median()
    pick_pos = int((y_pred - med).abs().idxmin())
    pick_id = ids[pick_pos]
    print(f"Local pick: {pick_id} (November pick absent; prediction "
          f"closest to the test median {med:.4f})")

row = xpl.explainer.contributions.iloc[pick_pos].sort_values(key=abs)
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#c0392b" if v > 0 else "#2471a3" for v in row.values]
ax.barh(row.index, row.values, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("contribution to predicted Cd (red pushes Cd up, blue down)")
ax.set_title(f"Licensed TabPFN (TabPFN 3.5) local explanation — {pick_id}\n"
             f"true Cd {y_true.iloc[pick_pos]:.4f}, "
             f"predicted {y_pred.iloc[pick_pos]:.4f}")
fig.tight_layout()
fig.savefig("results/local_explanation_tabpfn35.png", dpi=200)
plt.close(fig)

# The pick car's own arithmetic: base + contributions must equal its prediction.
pick_sum = float(contrib.iloc[pick_pos].sum())
pick_total = BASE_VALUE + pick_sum
print(f"Pick car check: base {BASE_VALUE:.10f} + contributions "
      f"{pick_sum:+.10f} = {pick_total:.10f} vs prediction "
      f"{y_pred.iloc[pick_pos]:.10f} (diff {pick_total - y_pred.iloc[pick_pos]:.2e})")

summary = xpl.to_pandas(max_contrib=5)
summary.iloc[[pick_pos]].to_csv("results/local_summary_tabpfn35.csv",
                                index=False)
print(summary.iloc[pick_pos])

# --- Shapash native plots as interactive HTML (its own rendering) --------------
try:
    fig_imp = xpl.plot.features_importance()
    fig_imp.write_html("results/shapash_native_importance_tabpfn35.html")
    fig_loc = xpl.plot.local_plot(pick_pos)
    fig_loc.write_html("results/shapash_native_local_tabpfn35.html")
    print("Native Shapash HTML plots written.")
except Exception as e:
    print("Native plot export failed:", repr(e))

print("DONE")
