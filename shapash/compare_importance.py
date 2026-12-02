"""Side-by-side comparison of LightGBM vs TabPFN global importance."""
import pandas as pd
from scipy.stats import spearmanr

lgbm = pd.read_csv("results/global_importance_lightgbm.csv", index_col=0)
tab = pd.read_csv("results/global_importance_tabpfn.csv", index_col=0)
cmp = pd.DataFrame({
    "lightgbm": lgbm["mean_abs_contribution"],
    "tabpfn": tab["mean_abs_contribution"],
})
cmp["lightgbm_rank"] = cmp["lightgbm"].rank(ascending=False).astype(int)
cmp["tabpfn_rank"] = cmp["tabpfn"].rank(ascending=False).astype(int)
cmp = cmp.sort_values("lightgbm_rank")
cmp.to_csv("results/importance_comparison.csv")
rho, _ = spearmanr(cmp["lightgbm"], cmp["tabpfn"])
print(cmp.to_string())
print(f"\nSpearman rank correlation (23 features): {rho:.3f}")
with open("results/importance_comparison.txt", "w") as f:
    f.write(cmp.to_string() + f"\n\nSpearman rho: {rho:.3f}\n")
