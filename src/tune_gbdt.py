# src/tune_gbdt.py — Flight 2 tuning pass for the LightGBM GBDT baseline.
# Selection on VALIDATION R2 only. The test split is never predicted or
# scored; it stays sealed for the Flight 2 boundary comparison.
# Staged search: a seeded random coarse stage over the full grid, then a
# refine stage around the coarse winner. Every config is appended to
# results/gbdt_tuning.csv as it finishes.
# Run from the repo root: PYTHONPATH=src <venv-python> src/tune_gbdt.py

import csv
import itertools
import os
import random
import time

from common import load_frames, FEATURES, CD_COL
from sklearn.metrics import r2_score
from lightgbm import LGBMRegressor, early_stopping

SEED = 42
OUT_CSV = "results/gbdt_tuning.csv"
N_ESTIMATORS = 3000
ES_ROUNDS = 100

train_df, val_df, test_df = load_frames()
X_train, y_train = train_df[FEATURES], train_df[CD_COL]
X_val, y_val = val_df[FEATURES], val_df[CD_COL]
print(f"train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)} (sealed)")

FIELDS = [
    "stage", "learning_rate", "num_leaves", "min_child_samples",
    "subsample", "colsample_bytree", "reg_alpha", "reg_lambda",
    "n_estimators_cap", "early_stopping_rounds", "best_iteration",
    "train_r2", "val_r2", "seconds",
]
os.makedirs("results", exist_ok=True)
HP_KEYS = ["learning_rate", "num_leaves", "min_child_samples", "subsample",
           "colsample_bytree", "reg_alpha", "reg_lambda"]
done_keys = set()
if os.path.exists(OUT_CSV):
    with open(OUT_CSV) as f:
        for row in csv.DictReader(f):
            done_keys.add(tuple(row[k] for k in HP_KEYS))
else:
    with open(OUT_CSV, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()

results = []


def run_config(stage, cfg):
    key = tuple(str(cfg[k]) for k in HP_KEYS)
    if key in done_keys:
        print(f"skip (already done): {cfg}")
        return None
    params = dict(
        n_estimators=N_ESTIMATORS,
        learning_rate=cfg["learning_rate"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        subsample=cfg["subsample"],
        subsample_freq=5 if cfg["subsample"] < 1.0 else 0,
        colsample_bytree=cfg["colsample_bytree"],
        reg_alpha=cfg["reg_alpha"],
        reg_lambda=cfg["reg_lambda"],
        random_state=SEED,
        verbose=-1,
        n_jobs=2,
    )
    t0 = time.time()
    model = LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(ES_ROUNDS, verbose=False)],
    )
    secs = time.time() - t0
    train_r2 = r2_score(y_train, model.predict(X_train))
    val_r2 = r2_score(y_val, model.predict(X_val))
    row = {
        "stage": stage,
        **cfg,
        "n_estimators_cap": N_ESTIMATORS,
        "early_stopping_rounds": ES_ROUNDS,
        "best_iteration": model.best_iteration_,
        "train_r2": train_r2,
        "val_r2": val_r2,
        "seconds": round(secs, 2),
    }
    with open(OUT_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    results.append(row)
    print(f"[{stage}] val_r2={val_r2:.4f} train_r2={train_r2:.4f} "
          f"trees={model.best_iteration_} {cfg} ({secs:.1f}s)", flush=True)
    return row


BASE = dict(learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.0)

# --- Stage 0: defaults replica (sanity: must land near val R2 0.6357) --------
run_config("defaults_replica_es100", dict(BASE))

# --- Stage A: seeded random coarse sample over the full grid -----------------
grid = dict(
    learning_rate=[0.01, 0.03, 0.05, 0.1],
    num_leaves=[15, 31, 63, 127],
    min_child_samples=[10, 20, 40],
    subsample=[0.7, 0.85, 1.0],
    colsample_bytree=[0.7, 0.85, 1.0],
    reg_alpha=[0.0, 0.1, 1.0],
    reg_lambda=[0.0, 0.1, 1.0],
)
all_combos = [dict(zip(grid.keys(), vals))
              for vals in itertools.product(*grid.values())]
rng = random.Random(SEED)
coarse = rng.sample(all_combos, 36)
for cfg in coarse:
    run_config("coarse", cfg)

# --- Stage B: refine around the best config seen so far -----------------------
best = max(results, key=lambda r: r["val_r2"])
b = {k: best[k] for k in grid.keys()}
print(f"\nCoarse best: val_r2={best['val_r2']:.4f} {b}\n", flush=True)

refine = []
for k, vals in grid.items():
    for v in vals:
        if v != b[k]:
            cfg = dict(b)
            cfg[k] = type(b[k])(v)
            refine.append(cfg)
# a few two-factor combos off the winner
for k1, k2 in [("learning_rate", "num_leaves"),
               ("subsample", "colsample_bytree"),
               ("reg_alpha", "reg_lambda")]:
    for v1 in grid[k1]:
        for v2 in grid[k2]:
            if v1 != b[k1] and v2 != b[k2]:
                cfg = dict(b)
                cfg[k1] = type(b[k1])(v1)
                cfg[k2] = type(b[k2])(v2)
                refine.append(cfg)
seen = set()
for cfg in refine:
    t = tuple(cfg[k] for k in grid.keys())
    if t not in seen:
        seen.add(t)
        run_config("refine", cfg)

best = max(results, key=lambda r: r["val_r2"])
print("\n=== GBDT tuning done ===")
print(f"configs run this session: {len(results)}")
print(f"BEST val_r2={best['val_r2']:.4f} train_r2={best['train_r2']:.4f} "
      f"trees={best['best_iteration']}")
print({k: best[k] for k in grid.keys()})
