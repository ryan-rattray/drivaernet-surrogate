"""Apples-to-apples swap: licensed TabPFN (3.5 line) contributions over all
559 test cars vs LightGBM (559) and TabPFN v2 (100 cars, Nov 2026-11-18).

Same method as src/compare_importance.py and src/mirror_and_autopsy.py:
global importance = mean |contribution| per parameter; ranks 1-23;
error sign convention err = pred - true.
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common_local import load_frames, FEATURES, ID_COL

MIRRORS = ["C_Side_Mirrors_Rotation", "C_Side_Mirrors_Translate_X",
           "C_Side_Mirrors_Translate_Z"]
BASE = 0.2529773519272464  # from kaggle_pkg35/outputs/tabpfn35_progress.txt

_, _, test_df = load_frames("data")
test_ids = test_df[ID_COL].tolist()
test_id_set = set(test_ids)

# ---------- load + verify the licensed contributions ----------
c35 = pd.read_csv("kaggle_pkg35/outputs/contributions_tabpfn35.csv")
p35 = pd.read_csv("kaggle_pkg35/outputs/test_predictions_tabpfn35.csv")
print(f"contributions_tabpfn35: {c35.shape[0]} rows, "
      f"{c35.shape[1] - 1} parameter columns")
assert c35.shape[0] == 559, "row count != 559"
assert set(c35.columns) - {ID_COL} == set(FEATURES), "parameter columns != FEATURES"
assert not c35[ID_COL].duplicated().any(), "duplicate design_ids"
assert set(c35[ID_COL]) == test_id_set, "design_ids != test split"
assert set(p35[ID_COL]) == test_id_set and len(p35) == 559
print("shape/ID verification PASSED: 559 rows x 23 parameters, "
      "design_ids exactly match the test split")

# reconstruction: base + sum(contributions) vs Kaggle predictions
c35i = c35.set_index(ID_COL).loc[test_ids]
p35i = p35.set_index(ID_COL).loc[test_ids]
recon = BASE + c35i[FEATURES].sum(axis=1)
err_recon = (recon - p35i["y_pred_tabpfn"]).abs()
print(f"reconstruction over all 559 rows: max |base + contributions - pred| "
      f"= {err_recon.max():.3e}   mean = {err_recon.mean():.3e}")

# score check on the downloaded predictions
ss_res = float(((p35i["y_true"] - p35i["y_pred_tabpfn"]) ** 2).sum())
ss_tot = float(((p35i["y_true"] - p35i["y_true"].mean()) ** 2).sum())
print(f"test R2 recomputed from downloaded predictions: {1 - ss_res / ss_tot:.4f} "
      f"(progress file: 0.8186)")

# ---------- global importance, all three models ----------
def importance(path, has_id):
    if has_id:
        df = pd.read_csv(path).set_index(ID_COL)
    else:
        df = pd.read_csv(path)
    return df[FEATURES].abs().mean().rename("mean_abs_contribution")

imp_l = importance("results/contributions_lightgbm.csv", has_id=False)
imp_v2 = importance("results/contributions_tabpfn.csv", has_id=True)
imp_35 = c35i[FEATURES].abs().mean().rename("mean_abs_contribution")
imp_35.rename_axis("parameter").to_frame().to_csv(
    "results/global_importance_tabpfn35.csv")

cmp = pd.DataFrame({"lightgbm": imp_l, "tabpfn35": imp_35, "tabpfn_v2": imp_v2})
for col in ["lightgbm", "tabpfn35", "tabpfn_v2"]:
    cmp[col + "_rank"] = cmp[col].rank(ascending=False).astype(int)
cmp = cmp.sort_values("tabpfn35_rank")
cmp.to_csv("results/importance_comparison_tabpfn35.csv")

rho_l, _ = spearmanr(cmp["lightgbm"], cmp["tabpfn35"])
rho_v2, _ = spearmanr(cmp["tabpfn_v2"], cmp["tabpfn35"])
rho_lv2, _ = spearmanr(cmp["lightgbm"], cmp["tabpfn_v2"])
print("\n=== Rank comparison (sorted by licensed TabPFN rank) ===")
print(cmp.to_string(float_format=lambda x: f"{x:.6f}"))
print(f"\nSpearman licensed-vs-LightGBM: {rho_l:.3f}")
print(f"Spearman licensed-vs-v2:       {rho_v2:.3f}")
print(f"Spearman LightGBM-vs-v2 (Nov): {rho_lv2:.3f}  (Nov reported 0.924)")
with open("results/importance_comparison_tabpfn35.txt", "w") as f:
    f.write(cmp.to_string(float_format=lambda x: f"{x:.6f}") + "\n\n")
    f.write(f"Spearman licensed-vs-LightGBM: {rho_l:.3f}\n")
    f.write(f"Spearman licensed-vs-v2: {rho_v2:.3f}\n")
    f.write(f"Spearman LightGBM-vs-v2 (Nov): {rho_lv2:.3f}\n")

top5_l = cmp.sort_values("lightgbm_rank").index[:5].tolist()
top5_35 = cmp.sort_values("tabpfn35_rank").index[:5].tolist()
top5_v2 = cmp.sort_values("tabpfn_v2_rank").index[:5].tolist()
print(f"\ntop 5 LightGBM:  {top5_l}")
print(f"top 5 licensed:  {top5_35}")
print(f"top 5 v2:        {top5_v2}")

# ---------- mirrors ----------
print("\n=== Mirrors ===")
for name, imp in [("LightGBM (559)", imp_l), ("TabPFN 3.5 licensed (559)", imp_35),
                  ("TabPFN v2 (100)", imp_v2)]:
    total = imp.sum()
    share = 100 * imp[MIRRORS].sum() / total
    ranks = {m: int(cmp.loc[m, {"LightGBM (559)": "lightgbm_rank",
                                 "TabPFN 3.5 licensed (559)": "tabpfn35_rank",
                                 "TabPFN v2 (100)": "tabpfn_v2_rank"}[name]])
             for m in MIRRORS}
    print(f"{name:28s} combined share {share:5.2f}%   ranks {ranks}")
max_mirror_car = c35i[MIRRORS].abs().max().max()
print(f"licensed: largest single-car mirror |contribution| = {max_mirror_car:.4f} Cd")

# ---------- worst-car autopsy (licensed, full test) ----------
e = p35i["y_pred_tabpfn"] - p35i["y_true"]
wid = e.abs().idxmax()
print(f"\n=== Worst car, licensed TabPFN (full test) ===")
print(f"{wid}: true {p35i.loc[wid, 'y_true']:.4f}  "
      f"pred {p35i.loc[wid, 'y_pred_tabpfn']:.4f}  err {e[wid]:+.4f}")
print(f"F_S_WWC_WM_585 under licensed model: err {e['F_S_WWC_WM_585']:+.4f} "
      f"(true {p35i.loc['F_S_WWC_WM_585', 'y_true']:.4f}, "
      f"pred {p35i.loc['F_S_WWC_WM_585', 'y_pred_tabpfn']:.4f})")
print("Nov full-test worst (both models): F_S_WWC_WM_585 "
      "(LightGBM +0.0640, TabPFN v2 +0.0435)")

def top_contribs(row, n=6):
    s = row[FEATURES]
    return s.reindex(s.abs().sort_values(ascending=False).index)[:n]

cl = pd.read_csv("results/contributions_lightgbm.csv")
cl[ID_COL] = test_ids
cl = cl.set_index(ID_COL)
for car in dict.fromkeys([wid, "F_S_WWC_WM_585"]):
    print(f"\n--- {car}: top contributions ---")
    for name, cdf in [("licensed TabPFN", c35i), ("LightGBM", cl)]:
        print(f"{name}:")
        for f, v in top_contribs(cdf.loc[car]).items():
            print(f"   {f:32s} {v:+.4f}   (value {test_df.set_index(ID_COL).loc[car, f]})")

# ---------- chart, mirroring results/mirror_importance_highlight.png ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
for ax, name, imp in [(axes[0], "LightGBM", imp_l),
                      (axes[1], "TabPFN 3.5 (559 cars)", imp_35)]:
    s = imp.reindex(FEATURES).sort_values()
    colors = ["#c0392b" if f in MIRRORS else "#5c85c2" for f in s.index]
    ax.barh(range(len(s)), s.values, color=colors)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f.replace("_", " ") for f in s.index], fontsize=6.5)
    ax.set_title(f"{name}: mean |contribution| (mirrors in red)", fontsize=10)
    ax.set_xlabel("Cd units")
fig.tight_layout()
fig.savefig("results/mirror_importance_highlight_tabpfn35.png", dpi=150)
print("\nsaved results/mirror_importance_highlight_tabpfn35.png")
print("saved results/global_importance_tabpfn35.csv")
print("saved results/importance_comparison_tabpfn35.csv/.txt")
