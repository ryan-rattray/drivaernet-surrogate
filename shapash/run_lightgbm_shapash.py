"""LightGBM (Flight 1 settings, verbatim) + Shapash explanations.

Trains exactly as src/train_gbdt_defaults.py in the public repo:
lr=0.05, n_estimators<=500, early stopping 50 rounds on validation, seed 42.
Then reads test once to verify against the published Test R2 0.6469,
and builds Shapash explanations on the test split.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import r2_score

from common_local import CD_COL, FEATURES, ID_COL, load_frames

train_df, val_df, test_df = load_frames()

model = LGBMRegressor(n_estimators=500, learning_rate=0.05,
                      random_state=42, verbose=-1)
model.fit(train_df[FEATURES], train_df[CD_COL],
          eval_X=val_df[FEATURES], eval_y=val_df[CD_COL],
          callbacks=[early_stopping(50)])
print(f"Trees used: {model.best_iteration_} of 500")

scores = {}
for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    scores[name] = r2_score(df[CD_COL], model.predict(df[FEATURES]))
    print(f"{name} R2: {scores[name]:.4f}")
with open("results/lightgbm_scores.txt", "w") as f:
    for k, v in scores.items():
        f.write(f"{k}_r2: {v}\n")
    f.write(f"best_iteration: {model.best_iteration_}\n")

X_test = test_df[FEATURES]
y_test = test_df[CD_COL]
pred = model.predict(X_test)
pd.DataFrame({ID_COL: test_df[ID_COL], "y_true": y_test,
              "y_pred_lgbm": pred}).to_csv(
    "results/test_predictions_lightgbm.csv", index=False)

# Pick rule for the local explanation: the test car with median |error|.
err = np.abs(y_test.to_numpy() - pred)
pick_pos = int(np.argsort(err)[len(err) // 2])
pick_id = test_df[ID_COL].iloc[pick_pos]
print(f"Local pick: {pick_id} (median |error| = {err[pick_pos]:.4f})")
with open("results/local_pick.txt", "w") as f:
    f.write(f"design_id: {pick_id}\nposition_in_test: {pick_pos}\n")

# --- Shapash -----------------------------------------------------------------
from shapash import SmartExplainer

xpl = SmartExplainer(model=model)
xpl.compile(x=X_test, y_pred=pd.Series(pred, index=X_test.index),
            y_target=y_test)
print("Shapash compiled. Contributions shape:", xpl.explainer.contributions.shape)
xpl.explainer.contributions.to_csv("results/contributions_lightgbm.csv", index=False)

# Global importance from Shapash's own contributions: mean |contribution|.
imp = xpl.explainer.contributions.abs().mean().sort_values(ascending=True)
imp.rename("mean_abs_contribution").to_csv(
    "results/global_importance_lightgbm.csv")

fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(imp.index, imp.values, color="#5c85c2")
ax.set_xlabel("mean |contribution| to Cd prediction")
ax.set_title("LightGBM — global feature importance (Shapash/SHAP, test split)")
fig.tight_layout()
fig.savefig("results/global_importance_lightgbm.png", dpi=200)
plt.close(fig)

# Local explanation for the picked car, from Shapash's contributions.
row = xpl.explainer.contributions.iloc[pick_pos].sort_values(key=abs)
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#c0392b" if v > 0 else "#2471a3" for v in row.values]
ax.barh(row.index, row.values, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("contribution to predicted Cd (red pushes Cd up, blue down)")
ax.set_title(f"LightGBM local explanation — {pick_id}\n"
             f"true Cd {y_test.iloc[pick_pos]:.4f}, "
             f"predicted {pred[pick_pos]:.4f}")
fig.tight_layout()
fig.savefig("results/local_explanation_lightgbm.png", dpi=200)
plt.close(fig)

# Shapash's summarized local explanation (its plain-language table).
summary = xpl.to_pandas(max_contrib=5)
summary.iloc[[pick_pos]].to_csv("results/local_summary_lightgbm.csv",
                                index=False)
print(summary.iloc[pick_pos])

# Shapash native plots as interactive HTML (its own rendering).
try:
    fig_imp = xpl.plot.features_importance()
    fig_imp.write_html("results/shapash_native_importance_lightgbm.html")
    fig_loc = xpl.plot.local_plot(pick_pos)
    fig_loc.write_html("results/shapash_native_local_lightgbm.html")
    print("Native Shapash HTML plots written.")
except Exception as e:
    print("Native plot export failed:", repr(e))

print("DONE")
