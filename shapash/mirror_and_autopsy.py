"""Mirror-parameter signal check + worst-car autopsy.

Question 1 (mirrors): do the three C_Side_Mirrors_* parameters carry enough
Cd signal to justify a targeted-sampling wave in Flight 2? Evidence from
(a) both models' Shapash contributions and (b) the raw data itself.
Question 2 (autopsy): on the 100 test rows where BOTH models have
contributions, where does each model fail worst, and do they fail alike?
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common_local import load_frames, FEATURES, ID_COL, CD_COL

MIRRORS = ["C_Side_Mirrors_Rotation", "C_Side_Mirrors_Translate_X",
           "C_Side_Mirrors_Translate_Z"]
REF = "E_Fenders_Arch_Offset"  # strongest feature in both models

train_df, val_df, test_df = load_frames("data")
all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

pred_l = pd.read_csv("results/test_predictions_lightgbm.csv")
pred_t = pd.read_csv("results/test_predictions_tabpfn.csv")
contrib_l = pd.read_csv("results/contributions_lightgbm.csv")
contrib_t = pd.read_csv("results/contributions_tabpfn.csv")
imp = pd.read_csv("results/importance_comparison.csv", index_col=0)

# --- verify LightGBM contributions row alignment (rows in test_df order) ---
pick_meta = dict(l.split(": ") for l in open("results/local_pick.txt").read().strip().splitlines())
pick_pos = int(pick_meta["position_in_test"])
pick = pd.read_csv("results/local_summary_lightgbm.csv")
row = contrib_l.iloc[pick_pos]
for i in range(1, 6):
    f, expect = pick[f"feature_{i}"][0], pick[f"contribution_{i}"][0]
    got = row[f]
    assert abs(got - expect) < 1e-12, f"ALIGNMENT FAIL {f}: {got} vs {expect}"
print(f"alignment check PASSED: contributions row {pick_pos} == pick car "
      f"{pick_meta['design_id']} (5/5 contributions match local summary)")

# --- model accuracy, full test + TabPFN-100 subset ---
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
test_ids = test_df[ID_COL].tolist()
pl = pred_l.set_index(ID_COL).loc[test_ids]
pt = pred_t.set_index(ID_COL).loc[test_ids]
subset_ids = contrib_t[ID_COL].tolist()
print(f"\nLightGBM full test (n={len(pl)}): RMSE {rmse(pl.y_true, pl.y_pred_lgbm):.4f}")
print(f"TabPFN   full test (n={len(pt)}): RMSE {rmse(pt.y_true, pt.y_pred_tabpfn):.4f}")
print(f"test Cd: std {pl.y_true.std():.4f}, range {pl.y_true.min():.3f}..{pl.y_true.max():.3f}")
print(f"TabPFN SHAP subset: n={len(subset_ids)}")

# ================= MIRRORS: model contributions =================
print("\n=== Mirror contributions (mean |contribution|, Cd units) ===")
for name, cdf, ids in [("LightGBM", contrib_l, test_ids),
                       ("TabPFN", contrib_t, subset_ids)]:
    total = cdf[FEATURES].abs().mean().sum()
    for m in MIRRORS + [REF]:
        s = cdf[m].abs()
        rank = int(imp.loc[m, "lightgbm_rank" if name == "LightGBM" else "tabpfn_rank"])
        print(f"{name:9s} {m:32s} mean|s| {s.mean():.5f}  max|s| {s.max():.5f}  "
              f"share {100*s.mean()/total:5.2f}%  rank {rank}/23")
    mshare = sum(cdf[m].abs().mean() for m in MIRRORS) / total
    print(f"{name:9s} mirrors combined share of total importance: {100*mshare:.2f}%")

# ================= MIRRORS: raw-data signal =================
print("\n=== Raw-data marginal signal (all 4,165 designs) ===")
for m in MIRRORS + [REF]:
    binned = all_df.groupby(pd.qcut(all_df[m], 10, duplicates="drop"))[CD_COL].mean()
    rho = all_df[m].corr(all_df[CD_COL], method="spearman")
    print(f"{m:32s} Spearman {rho:+.3f}  decile-mean Cd range {binned.max()-binned.min():.4f} "
          f"({binned.min():.4f}..{binned.max():.4f})")

fig, ax = plt.subplots(figsize=(8, 4.5))
for m, style in [(REF, "-o"), (MIRRORS[0], "-s"), (MIRRORS[1], "-^"), (MIRRORS[2], "-d")]:
    b = all_df.groupby(pd.qcut(all_df[m], 10, duplicates="drop"))[CD_COL].mean()
    ax.plot(range(len(b)), b.values, style, label=m, markersize=4)
ax.set_xlabel("parameter decile (low -> high)")
ax.set_ylabel("mean Cd in decile")
ax.set_title("Raw marginal Cd signal: mirrors vs strongest feature")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("results/mirror_raw_signal.png", dpi=150)
print("saved results/mirror_raw_signal.png")

# mean|contribution| chart, mirrors highlighted
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
for ax, name, col in [(axes[0], "LightGBM", "lightgbm"), (axes[1], "TabPFN (v2)", "tabpfn")]:
    s = imp[col].reindex(FEATURES).sort_values()
    colors = ["#c0392b" if f in MIRRORS else "#5c85c2" for f in s.index]
    ax.barh(range(len(s)), s.values, color=colors)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f.replace("_", " ") for f in s.index], fontsize=6.5)
    ax.set_title(f"{name}: mean |contribution| (mirrors in red)")
    ax.set_xlabel("Cd units")
fig.tight_layout()
fig.savefig("results/mirror_importance_highlight.png", dpi=150)
print("saved results/mirror_importance_highlight.png")

# ================= AUTOPSY =================
print("\n=== Autopsy (100-row subset where both models have contributions) ===")
sub_l = pl.loc[subset_ids].copy(); sub_l["err"] = sub_l.y_pred_lgbm - sub_l.y_true
sub_t = pt.loc[subset_ids].copy(); sub_t["err"] = sub_t.y_pred_tabpfn - sub_t.y_true
cl = contrib_l.copy(); cl[ID_COL] = test_ids; cl = cl.set_index(ID_COL).loc[subset_ids]
ct = contrib_t.set_index(ID_COL).loc[subset_ids]

worst = {}
for name, sub in [("LightGBM", sub_l), ("TabPFN", sub_t)]:
    wid = sub.err.abs().idxmax()
    worst[name] = wid
    r = sub.loc[wid]
    print(f"{name} worst in subset: {wid}  true {r.y_true:.4f}  "
          f"pred {r['y_pred_lgbm' if name=='LightGBM' else 'y_pred_tabpfn']:.4f}  err {r.err:+.4f}")
for name, sub in [("LightGBM", pl), ("TabPFN", pt)]:
    e = (sub.y_pred_lgbm if name == "LightGBM" else sub.y_pred_tabpfn) - sub.y_true
    wid = e.abs().idxmax()
    print(f"{name} worst on FULL test: {wid}  err {e[wid]:+.4f}")

def top_contribs(cdf, car, n=6):
    s = cdf.loc[car, FEATURES]
    return s.reindex(s.abs().sort_values(ascending=False).index)[:n]

cars = list(dict.fromkeys(worst.values()))
for car in cars:
    print(f"\n--- {car} ---")
    for name, cdf in [("LightGBM", cl), ("TabPFN", ct)]:
        print(f"{name} top contributions:")
        for f, v in top_contribs(cdf, car).items():
            print(f"   {f:32s} {v:+.4f}   (value {test_df.set_index(ID_COL).loc[car, f]})")

car = worst["TabPFN"]
feats = FEATURES
x = np.arange(len(feats)); w = 0.4
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(x - w/2, cl.loc[car, feats].values, w, label="LightGBM", color="#5c85c2")
ax.bar(x + w/2, ct.loc[car, feats].values, w, label="TabPFN (v2)", color="#e67e22")
ax.axhline(0, color="k", lw=0.7)
ax.set_xticks(x)
ax.set_xticklabels([f.replace("_", "\n") for f in feats], fontsize=5.5)
ax.set_ylabel("contribution to predicted Cd")
ax.set_title(f"Autopsy car {car}: contributions by feature")
ax.legend()
fig.tight_layout()
fig.savefig("results/autopsy_contributions.png", dpi=150)
print("\nsaved results/autopsy_contributions.png")
