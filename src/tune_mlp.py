# src/tune_mlp.py — Flight 2 tuning pass for the hand-built PyTorch MLP.
# Selection on VALIDATION R2 only. The test split is never predicted or
# scored; it stays sealed for the Flight 2 boundary comparison.
# The defaults script does NOT standardize the target, so std_y is one of
# the compared variants here. Every config is appended to
# results/mlp_tuning.csv as it finishes.
# Run from the repo root: PYTHONPATH=src <venv-python> src/tune_mlp.py

import copy
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from common import load_frames, FEATURES, CD_COL

SEED = 42
OUT_CSV = "results/mlp_tuning.csv"
MAX_EPOCHS = 300
PATIENCE = 30
torch.set_num_threads(2)

train_df, val_df, test_df = load_frames()
print(f"train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)} (sealed)")

x_scaler = StandardScaler().fit(train_df[FEATURES])
X_train = x_scaler.transform(train_df[FEATURES]).astype("float32")
X_val = x_scaler.transform(val_df[FEATURES]).astype("float32")
y_train_raw = train_df[CD_COL].to_numpy(dtype="float32").reshape(-1, 1)
y_val_raw = val_df[CD_COL].to_numpy(dtype="float32").reshape(-1, 1)


class CdDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def build_net(n_features, hidden, dropout):
    layers = []
    d = n_features
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


FIELDS = ["stage", "hidden", "lr", "weight_decay", "dropout", "batch_size",
          "std_y", "epochs_run", "best_epoch", "train_r2", "val_r2",
          "diverged", "seconds"]
os.makedirs("results", exist_ok=True)
if not os.path.exists(OUT_CSV):
    with open(OUT_CSV, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()

results = []
done = {}
if os.path.exists(OUT_CSV):
    with open(OUT_CSV) as f:
        for row in csv.DictReader(f):
            row = {**row,
                   "lr": float(row["lr"]),
                   "weight_decay": float(row["weight_decay"]),
                   "dropout": float(row["dropout"]),
                   "batch_size": int(row["batch_size"]),
                   "std_y": row["std_y"] == "True",
                   "train_r2": float(row["train_r2"]),
                   "val_r2": float(row["val_r2"]),
                   "best_epoch": int(row["best_epoch"])}
            results.append(row)
            done[(row["hidden"], row["lr"], row["weight_decay"],
                  row["dropout"], row["batch_size"], row["std_y"])] = row


def run_config(stage, cfg):
    key = ("x".join(map(str, cfg["hidden"])), cfg["lr"], cfg["weight_decay"],
           cfg["dropout"], cfg["batch_size"], cfg["std_y"])
    if key in done:
        print(f"[{stage}] skip (already run): {key}", flush=True)
        return done[key]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    hidden, lr, wd = cfg["hidden"], cfg["lr"], cfg["weight_decay"]
    dropout, bs, std_y = cfg["dropout"], cfg["batch_size"], cfg["std_y"]

    if std_y:
        y_scaler = StandardScaler().fit(y_train_raw)
        y_train = y_scaler.transform(y_train_raw).astype("float32")
    else:
        y_scaler = None
        y_train = y_train_raw

    train_ds = CdDataset(X_train, y_train)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g)

    model = build_net(len(FEATURES), hidden, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()

    def predict(X):
        model.eval()
        with torch.no_grad():
            out = model(torch.tensor(X, dtype=torch.float32)).numpy()
        if y_scaler is not None:
            out = y_scaler.inverse_transform(out)
        return out

    best_val, best_epoch, best_state = -np.inf, -1, None
    bad_epochs = 0
    diverged = False
    t0 = time.time()
    epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        if diverged:
            break
        val_r2 = r2_score(y_val_raw, predict(X_val))
        if val_r2 > best_val:
            best_val, best_epoch = val_r2, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    secs = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
        train_r2 = r2_score(y_train_raw, predict(X_train))
        val_r2 = best_val
    else:
        train_r2, val_r2 = float("nan"), float("nan")

    row = {"stage": stage, "hidden": "x".join(map(str, hidden)), "lr": lr,
           "weight_decay": wd, "dropout": dropout, "batch_size": bs,
           "std_y": std_y, "epochs_run": epoch, "best_epoch": best_epoch,
           "train_r2": train_r2, "val_r2": val_r2, "diverged": diverged,
           "seconds": round(secs, 2)}
    with open(OUT_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    results.append(row)
    done[key] = row
    print(f"[{stage}] val_r2={val_r2:.4f} train_r2={train_r2:.4f} "
          f"best_epoch={best_epoch}/{epoch} diverged={diverged} "
          f"hidden={hidden} lr={lr} wd={wd} drop={dropout} bs={bs} "
          f"std_y={std_y} ({secs:.1f}s)", flush=True)
    return row


BASE = dict(hidden=(128, 64), lr=1e-3, weight_decay=0.0, dropout=0.0,
            batch_size=64, std_y=False)

# --- Phase 1: lr x std_y at the defaults architecture -------------------------
for std_y in (False, True):
    for lr in (3e-4, 1e-3, 3e-3):
        run_config("phase1_lr_stdy", dict(BASE, lr=lr, std_y=std_y))

# --- Phase 2: hidden sizes at the phase-1 winner's lr / std_y ------------------
p1 = max(results, key=lambda r: r["val_r2"])
for hidden in ((256, 128), (128, 128, 64), (64, 32), (256, 128, 64)):
    run_config("phase2_hidden", dict(BASE, hidden=hidden,
                                     lr=p1["lr"], std_y=bool(p1["std_y"])))

# --- Phase 3: regularization / batch around the best so far --------------------
best = max(results, key=lambda r: r["val_r2"])
b = dict(hidden=tuple(int(v) for v in best["hidden"].split("x")),
         lr=best["lr"], weight_decay=best["weight_decay"],
         dropout=best["dropout"], batch_size=int(best["batch_size"]),
         std_y=bool(best["std_y"]))
for wd in (1e-4, 1e-3, 1e-2):
    if wd != b["weight_decay"]:
        run_config("phase3_wd", dict(b, weight_decay=wd))
for drop in (0.1, 0.2):
    if drop != b["dropout"]:
        run_config("phase3_dropout", dict(b, dropout=drop))
for bs in (32, 128):
    if bs != b["batch_size"]:
        run_config("phase3_batch", dict(b, batch_size=bs))

# --- Phase 4: combos off the phase-3 winner ------------------------------------
best = max(results, key=lambda r: r["val_r2"])
b = dict(hidden=tuple(int(v) for v in best["hidden"].split("x")),
         lr=best["lr"], weight_decay=best["weight_decay"],
         dropout=best["dropout"], batch_size=int(best["batch_size"]),
         std_y=bool(best["std_y"]))
for lr in (3e-4, 1e-3, 3e-3):
    if lr != b["lr"]:
        run_config("phase4_lr", dict(b, lr=lr))
for hidden in ((128, 64), (256, 128), (128, 128, 64), (64, 32), (256, 128, 64)):
    if hidden != b["hidden"]:
        run_config("phase4_hidden", dict(b, hidden=hidden))
if b["dropout"] == 0.0 and b["weight_decay"] == 0.0:
    run_config("phase4_combo_reg", dict(b, weight_decay=1e-3, dropout=0.1))

# --- Phase 5: top-up combos in the winner's region (lr 3e-3, std_y True) -------
W = dict(hidden=(128, 64), lr=3e-3, weight_decay=0.0, dropout=0.0,
         batch_size=64, std_y=True)
for cfg in [
    dict(W, hidden=(256, 128), dropout=0.1),
    dict(W, hidden=(256, 128), batch_size=32),
    dict(W, hidden=(256, 128), weight_decay=1e-3),
    dict(W, hidden=(256, 128), lr=1e-3),
    dict(W, hidden=(128, 128, 64), weight_decay=1e-4),
    dict(W, hidden=(128, 128, 64), batch_size=128),
    dict(W, hidden=(256, 128, 64), dropout=0.1),
    dict(W, hidden=(64, 32), lr=1e-3),
    dict(W, weight_decay=1e-4, dropout=0.1),
    dict(W, batch_size=32, dropout=0.1),
]:
    run_config("phase5_topup", cfg)

best = max(results, key=lambda r: r["val_r2"])
print("\n=== MLP tuning done ===")
print(f"configs run: {len(results)}")
print(f"BEST val_r2={best['val_r2']:.4f} train_r2={best['train_r2']:.4f} "
      f"best_epoch={best['best_epoch']}")
print({k: best[k] for k in ("hidden", "lr", "weight_decay", "dropout",
                            "batch_size", "std_y")})
