"""Feed the Kaggle-computed TabPFN SHAP contributions into Shapash.

TabPFN is not a Shapash-supported model, so this uses Shapash's custom
backend route: a BaseBackend subclass whose run_explainer returns the
precomputed contributions (SHAP PermutationExplainer around TabPFN's
predictions, computed on Kaggle GPU). Everything downstream — global
importance, local explanation, Shapash's own plots and summaries — is
then produced by Shapash exactly as for the LightGBM model.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_local import CD_COL, FEATURES, ID_COL, load_frames

# --- Inputs from the Kaggle run ----------------------------------------------
contrib_in = pd.read_csv("results/contributions_tabpfn.csv")
preds_in = pd.read_csv("results/test_predictions_tabpfn.csv")
meta = dict(line.split(": ") for line in
            open("results/tabpfn_shap_meta.txt").read().splitlines())
BASE_VALUE = float(meta["base_value"])
print(f"Precomputed contributions: {contrib_in.shape}, base {BASE_VALUE}")

_, _, test_df = load_frames()
by_id = test_df.set_index(ID_COL)
ids = contrib_in[ID_COL].tolist()
X_sub = by_id.loc[ids, FEATURES].reset_index(drop=True)
pred_map = preds_in.set_index(ID_COL)["y_pred_tabpfn"]
y_pred = pd.Series([pred_map[i] for i in ids])
y_true = pd.Series([by_id.loc[i, CD_COL] for i in ids])
contrib = contrib_in[FEATURES].reset_index(drop=True)

# Sanity: base + contributions must reproduce the Kaggle predictions.
recon_err = np.abs(BASE_VALUE + contrib.sum(axis=1).to_numpy()
                   - y_pred.to_numpy()).max()
print(f"Reconstruction check, max |base + sum(contrib) - pred|: {recon_err:.2e}")
# The Kaggle run itself reported max |recon - predict| = 6.09e-05 (the
# PermutationExplainer's own Monte Carlo error). The check here proves the
# downloaded CSV reproduces the Kaggle predictions to that same tolerance.
assert recon_err < 1e-4, "contributions do not reproduce the predictions"

# --- Custom Shapash backend ----------------------------------------------------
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
print("Shapash compiled on TabPFN contributions:",
      xpl.explainer.contributions.shape)
xpl.explainer.contributions.to_csv("results/contributions_tabpfn_shapash.csv",
                                   index=False)

# --- Same outputs as the LightGBM run ------------------------------------------
imp = xpl.explainer.contributions.abs().mean().sort_values(ascending=True)
imp.rename("mean_abs_contribution").to_csv(
    "results/global_importance_tabpfn.csv")

fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(imp.index, imp.values, color="#5c85c2")
ax.set_xlabel("mean |contribution| to Cd prediction")
ax.set_title("TabPFN — global feature importance (Shapash, SHAP permutation,\n"
             f"{len(ids)} explained test cars)")
fig.tight_layout()
fig.savefig("results/global_importance_tabpfn.png", dpi=200)
plt.close(fig)

pick_pos = 0  # the Kaggle script put the pick car first
pick_id = ids[pick_pos]
row = xpl.explainer.contributions.iloc[pick_pos].sort_values(key=abs)
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#c0392b" if v > 0 else "#2471a3" for v in row.values]
ax.barh(row.index, row.values, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("contribution to predicted Cd (red pushes Cd up, blue down)")
ax.set_title(f"TabPFN local explanation — {pick_id}\n"
             f"true Cd {y_true.iloc[pick_pos]:.4f}, "
             f"predicted {y_pred.iloc[pick_pos]:.4f}")
fig.tight_layout()
fig.savefig("results/local_explanation_tabpfn.png", dpi=200)
plt.close(fig)

summary = xpl.to_pandas(max_contrib=5)
summary.iloc[[pick_pos]].to_csv("results/local_summary_tabpfn.csv",
                                index=False)
print(summary.iloc[pick_pos])

try:
    fig_imp = xpl.plot.features_importance()
    fig_imp.write_html("results/shapash_native_importance_tabpfn.html")
    fig_loc = xpl.plot.local_plot(pick_pos)
    fig_loc.write_html("results/shapash_native_local_tabpfn.html")
    print("Native Shapash HTML plots written.")
except Exception as e:
    print("Native plot export failed:", repr(e))

print("DONE")
