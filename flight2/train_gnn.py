# train_gnn.py - Flight 2, first training run (background-built run package)
#
# Trains the from-scratch PyTorch Geometric GNN for the DrivAerNet
# surrogate: point cloud in, drag coefficient (Cd) out, on the exact
# Flight 1 split. The architecture is the Stair 3 design (EdgeConv
# stack over the baked kNN graph), so this run's number stays
# comparable to the sheet version.
#
# Dataset contract. TWO layouts exist; the trainer detects which
# one a level folder uses at startup (see run_training) and, for the
# by_index layout, verifies the file mapping before training.
#
# Builder layout (the ladder builder's own output,
# src/build_dataset.py, and its smoke levels):
#   <data-dir>/split.csv             design_id, split (train/val/test)
#   <data-dir>/designs.csv           design_id, Cd
#   <data-dir>/points/<id>.npy       (N, 6) float32: xyz + normal xyz
#   <data-dir>/edges/<id>_edges.npy  (2, 16*N) int64: kNN graph, k = 16,
#                                    baked by the builder, used as-is
#
# Uploaded ladder layout (the real level_2500 on Kaggle):
#   <data-dir>/split.csv             design_id, split (same design ids)
#   <data-dir>/designs.csv           Experiment (the design id),
#                                    "Average Cd", A_Car_Length,
#                                    A_Car_Width, A_Car_Roof_Height
#   <data-dir>/points/<row>_points.npy   per-car files named by the
#   <data-dir>/edges/<row>_edges.npy     car's row position in
#                                        split.csv, zero-padded to
#                                        5 digits (row 0 -> 00000)
# The row-position mapping is a hypothesis, not a given: in by_index
# mode the trainer checks sampled cars' point-cloud extents against
# their designs.csv dimensions before training and refuses to train
# if the check fails (see check_index_mapping).
#
# TEST DISCIPLINE (the reason this file has no test code path at all):
# only the train and validation design IDs are ever read out of
# split.csv, and only train/val point and edge files are ever opened.
# The test split stays sealed. Its single read happens later, in the
# decision comparison's own file, after the finalist refits on
# train+validation with its configuration frozen.
#
# Selection metric: validation R2. The checkpoint that survives is the
# best-validation epoch, not the last one.
#
# Every epoch logs train AND validation loss (eval-mode MSE on the
# standardised targets) and R2, printed and written to
# gnn_history.csv in the out dir, so the curves can be plotted from
# the file rather than scraped from logs.
#
# Kaggle usage:
#   python train_gnn.py --data-dir /kaggle/input/<dataset>/level_2500 \
#       --points 2500 --epochs 50 --batch-size 16 --workers 2 \
#       --out-dir /kaggle/working/flight2_2500
# Local smoke test (fabricates a tiny level in the exact format and
# trains on it; proves the code path, proves nothing about accuracy):
#   python train_gnn.py --smoke
# Same idea, but in the uploaded ladder layout (numeric file names,
# Experiment id column, Average Cd, car-dimension columns), including
# the by_index mapping check:
#   python train_gnn.py --smoke-real

import argparse
import csv
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import EdgeConv, global_max_pool, global_mean_pool

K_NEIGHBORS = 16  # fixed by the ladder build; the edges files assume it
LADDER_POINTS = (2500, 5000, 10000, 20000)


# --- the dataset -------------------------------------------------------
# One car = one graph. Files load one car at a time, when the loader
# asks, so memory stays flat at every ladder level. Only train and
# validation IDs are ever handed to this class (see run_training).

class CarDataset(torch.utils.data.Dataset):
    """Reads the level's per-car .npy files as PyG graphs.

    The two ladder layouts name the per-car files differently, so
    run_training resolves every car's file names once and hands
    them in as file_names, parallel to design_ids: file_names[i]
    is the (points, edges) file-name pair for design_ids[i]."""

    def __init__(self, data_dir: Path, design_ids: list[str],
                 file_names: list[tuple[str, str]],
                 cd_by_id: dict[str, float], expected_points: int):
        self.points_dir = data_dir / "points"
        self.edges_dir = data_dir / "edges"
        self.design_ids = design_ids
        self.file_names = file_names
        self.cd_by_id = cd_by_id
        self.expected_points = expected_points

    def __len__(self) -> int:
        return len(self.design_ids)

    def __getitem__(self, index: int) -> Data:
        design_id = self.design_ids[index]
        points_name, edges_name = self.file_names[index]

        # Points: (N, 6) float32. Columns 0-2 are xyz on the car
        # surface; columns 3-5 are the surface normal at that point.
        # All six are node features: where the point is, and which
        # way the surface faces there.
        points = np.load(self.points_dir / points_name)
        if points.shape != (self.expected_points, 6):
            raise ValueError(
                f"{design_id}: expected points shape "
                f"{(self.expected_points, 6)}, got {points.shape}. "
                f"Wrong --points for this level, or a bad build.")
        if points.dtype != np.float32:
            raise ValueError(
                f"{design_id}: points dtype {points.dtype}, "
                f"expected float32.")

        # Edges: (2, 16*N) int64, already in PyG edge_index layout
        # (row 0 source, row 1 target, one column per edge). The
        # builder baked this static kNN graph; the trainer uses it
        # exactly as built, it does not rebuild graphs at load time.
        edges = np.load(self.edges_dir / edges_name)
        if edges.shape != (2, K_NEIGHBORS * self.expected_points):
            raise ValueError(
                f"{design_id}: expected edges shape "
                f"{(2, K_NEIGHBORS * self.expected_points)}, "
                f"got {edges.shape}.")
        if edges.dtype != np.int64:
            raise ValueError(
                f"{design_id}: edges dtype {edges.dtype}, "
                f"expected int64.")

        return Data(
            x=torch.from_numpy(points),            # (N, 6) float32
            edge_index=torch.from_numpy(edges),    # (2, 16*N) int64
            y=torch.tensor([self.cd_by_id[design_id]], dtype=torch.float32),
            design_id=design_id,
        )


# --- the model ---------------------------------------------------------
# EdgeConv (the DGCNN layer; the DrivAerNet authors' own model family).
# For each edge j -> i, a small MLP reads (feature of i, feature of j
# minus feature of i): where I am, and how my neighbour differs from
# me. Each point keeps the strongest response among its neighbours.
# Stacked layers widen each point's view from its neighbourhood to
# the wider shape. One difference from DGCNN: DGCNN rebuilds its kNN
# graph inside the network each layer; ours uses the static graph the
# ladder baked. The graph is dataset, not model.

class CdGraphNet(nn.Module):
    """EdgeConv stack over the fixed kNN graph, pooled to one Cd."""

    def __init__(self, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        # Edge functions read the doubled vector EdgeConv builds per
        # edge (mine, and my neighbour relative to me), so each MLP's
        # input width is 2x the incoming feature width.
        self.conv1 = EdgeConv(nn.Sequential(
            nn.Linear(2 * 6, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden)))
        self.conv2 = EdgeConv(nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden)))
        self.conv3 = EdgeConv(nn.Sequential(
            nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
            nn.Linear(2 * hidden, 2 * hidden)))
        # BatchNorm after each convolution keeps feature scales sane
        # as the layers stack, which makes training far less touchy
        # about the learning rate.
        self.norm1 = nn.BatchNorm1d(hidden)
        self.norm2 = nn.BatchNorm1d(hidden)
        self.norm3 = nn.BatchNorm1d(2 * hidden)
        # Head input: max-pooled and mean-pooled vectors side by
        # side, 2 * (2*hidden) wide. Max keeps the sharpest shape
        # signals; mean keeps the overall character (the DGCNN habit).
        head_in = 2 * (2 * hidden)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x, edge_index, batch):
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = F.relu(self.norm2(self.conv2(x, edge_index)))
        x = F.relu(self.norm3(self.conv3(x, edge_index)))
        pooled = torch.cat([global_max_pool(x, batch),
                            global_mean_pool(x, batch)], dim=1)
        return self.head(pooled).squeeze(1)  # (cars in batch,)


# --- scoring -----------------------------------------------------------

def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R-squared, written out: 1 - (model error) / (error of just
    predicting the mean). 1.0 perfect, 0.0 no better than the mean,
    negative is worse. Same definition sklearn uses."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            cd_mean: float, cd_std: float):
    """Run one split through the model. Returns (ids, true Cd, pred
    Cd) with predictions converted back to real Cd units."""
    model.eval()
    ids, trues, preds = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        preds.append((out * cd_std + cd_mean).cpu().numpy())
        trues.append(batch.y.cpu().numpy())
        ids.extend(batch.design_id)
    return ids, np.concatenate(trues), np.concatenate(preds)


def evaluate_split(model: nn.Module, loader: DataLoader,
                   device: torch.device, cd_mean: float,
                   cd_std: float) -> tuple[float, float]:
    """One eval-mode pass over a split. Returns (MSE on the
    standardised targets, R2 in real Cd units). Built on predict(),
    so these are exactly the predictions the results and history
    files are made from. The standardised MSE is the raw-unit MSE
    divided by cd_std**2: standardising shifts both target and
    prediction by the same mean and scales both by the same std,
    so the squared errors scale by exactly 1 / cd_std**2."""
    _, trues, preds = predict(model, loader, device, cd_mean, cd_std)
    mse = float(np.mean((trues - preds) ** 2)) / cd_std ** 2
    return mse, r2_score_np(trues, preds)


# --- the by_index mapping check ----------------------------------------

def check_index_mapping(data_dir: Path, designs: pd.DataFrame,
                        id_column: str, candidates: list[str],
                        row_of_id: dict[str, int],
                        files_by_id: dict[str, tuple[str, str]]) -> None:
    """Verify the by_index hypothesis before any training happens.

    Hypothesis: in the uploaded ladder layout, the number in a
    car's file names is its row position in split.csv. That is
    load-bearing and unproven, so it is checked geometrically: for
    a sample of cars spread across the split order, the point
    cloud's per-axis extents (max - min of xyz) must match the
    car's A_Car_Length / A_Car_Width / A_Car_Roof_Height from
    designs.csv, either axis-for-axis or as a sorted triple (in
    case an axis convention differs). Surface-sampled points can
    fall slightly short of the true extremes, hence the 0.15 m
    tolerance; a wrong mapping would mismatch most cars by far
    more than that.

    Candidates are train/val cars only: test files are never
    opened, not even for this check. Their row positions still
    span the whole split order, so the hypothesis is tested at
    positions across the full file. Any failure aborts the run:
    training on a mis-mapped dataset would pair cars with the
    wrong labels and produce a confident, meaningless number.
    """
    dim_columns = ("A_Car_Length", "A_Car_Width", "A_Car_Roof_Height")
    missing = [c for c in dim_columns if c not in designs.columns]
    if missing:
        raise SystemExit(
            f"by_index mode needs {', '.join(dim_columns)} in "
            f"designs.csv to verify the file mapping; missing: "
            f"{', '.join(missing)} (columns are: "
            f"{', '.join(designs.columns)}). Training will not start.")
    dims_by_id = {
        str(row[id_column]): tuple(float(row[c]) for c in dim_columns)
        for _, row in designs.iterrows()
    }

    ordered = sorted(candidates, key=lambda d: row_of_id[d])
    n_check = min(10, len(ordered))
    pick_idx = sorted({int(i) for i in
                       np.linspace(0, len(ordered) - 1, n_check)})
    picks = [ordered[i] for i in pick_idx]

    print(f"Mapping check (by_index): {len(picks)} cars spread across "
          f"the split order; point-cloud extents vs designs.csv "
          f"dimensions, tolerance 0.15 m")
    failures = 0
    for design_id in picks:
        points_name, _ = files_by_id[design_id]
        points = np.load(data_dir / "points" / points_name)
        xyz = points[:, :3].astype(np.float64)
        extents = xyz.max(axis=0) - xyz.min(axis=0)
        dims = np.array(dims_by_id[design_id])
        per_axis_ok = bool(np.all(np.abs(extents - dims) <= 0.15))
        sorted_ok = bool(np.all(np.abs(np.sort(extents)
                                       - np.sort(dims)) <= 0.15))
        ok = per_axis_ok or sorted_ok
        failures += 0 if ok else 1
        fmt = lambda v: "[" + ", ".join(f"{x:.2f}" for x in v) + "]"
        print(f"  row {row_of_id[design_id]:5d}  {design_id}  "
              f"extents {fmt(extents)} m  dims {fmt(dims)} m  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    if failures:
        raise SystemExit(
            f"Index mapping UNVERIFIED: {failures} of {len(picks)} "
            f"sampled cars' point-cloud extents match neither their "
            f"designs.csv dimensions axis-for-axis nor sorted. The "
            f"by_index hypothesis (file number = split.csv row "
            f"position) is not safe to train on. Training will not "
            f"start.")
    print(f"Mapping check: all {len(picks)} sampled cars PASS; the "
          f"row-position mapping is verified.")


# --- training ----------------------------------------------------------

def run_training(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | data: {data_dir} | "
          f"points per car: {args.points}")

    # The split and the labels. split.csv says which designs belong
    # to which split; designs.csv (the Flight 1 table) holds the Cd.
    # Only train and validation IDs are pulled out of split.csv here.
    # Test IDs are never materialised into a dataset, and no test
    # points or edges file is opened anywhere in this script.
    split = pd.read_csv(data_dir / "split.csv")
    designs = pd.read_csv(data_dir / "designs.csv")
    if args.cd_column not in designs.columns:
        raise SystemExit(
            f"Cd column '{args.cd_column}' not found in designs.csv "
            f"(columns are: {', '.join(designs.columns)}). "
            f"Pass --cd-column with the real name.")
    # The labels table's id column: the builder layout calls it
    # design_id; the uploaded ladder layout calls it Experiment.
    # Either way its values are the design ids split.csv carries.
    if "design_id" in designs.columns:
        id_column = "design_id"
    elif "Experiment" in designs.columns:
        id_column = "Experiment"
    else:
        raise SystemExit(
            f"designs.csv has no design id column: looked for "
            f"'design_id' and 'Experiment' (columns are: "
            f"{', '.join(designs.columns)}).")
    cd_by_id = dict(zip(designs[id_column].astype(str),
                        designs[args.cd_column].astype(float)))

    ids_by_split = {
        name: split.loc[split["split"] == name, "design_id"]
                   .astype(str).tolist()
        for name in ("train", "val")
    }
    for name, ids in ids_by_split.items():
        missing = [d for d in ids if d not in cd_by_id]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} designs have no "
                             f"Cd in designs.csv (first: {missing[0]}).")
    print("Split sizes (test sealed, not loaded): " + ", ".join(
        f"{name} {len(ids)}" for name, ids in ids_by_split.items()))

    # File naming. The two layouts name the per-car files
    # differently, so resolve every train/val car's file names
    # once, here. split.csv row order is preserved exactly as read:
    # in by_index mode a car's row position IS its file number.
    split_ids_in_order = split["design_id"].astype(str).tolist()
    row_of_id = {d: i for i, d in enumerate(split_ids_in_order)}
    points_dir = data_dir / "points"
    first_id = split_ids_in_order[0]
    if (points_dir / f"{first_id}.npy").exists():
        naming_mode = "by_id"

        def file_names_for(design_id: str) -> tuple[str, str]:
            return (f"{design_id}.npy", f"{design_id}_edges.npy")
    elif (points_dir / "00000_points.npy").exists():
        naming_mode = "by_index"

        def file_names_for(design_id: str) -> tuple[str, str]:
            stem = f"{row_of_id[design_id]:05d}"
            return (f"{stem}_points.npy", f"{stem}_edges.npy")
    else:
        raise SystemExit(
            f"No per-car points files found under {points_dir}: "
            f"tried the by_id pattern '{first_id}.npy' and the "
            f"by_index pattern '00000_points.npy'. Neither exists; "
            f"this level folder's layout is not one the trainer "
            f"knows.")
    print(f"File naming: {naming_mode} "
          f"(first car {first_id} -> {file_names_for(first_id)[0]})")
    files_by_id = {d: file_names_for(d)
                   for ids in ids_by_split.values() for d in ids}

    # In by_index mode the file number = row position mapping is a
    # hypothesis; verify it geometrically before training (the
    # check aborts the run if it fails).
    if naming_mode == "by_index":
        check_index_mapping(
            data_dir, designs, id_column,
            [d for ids in ids_by_split.values() for d in ids],
            row_of_id, files_by_id)

    # Target standardisation from the TRAIN split only: the model
    # trains on (Cd - mean) / std. Validation never touches these
    # numbers, so nothing about the selection leaks into training.
    train_cd = np.array([cd_by_id[d] for d in ids_by_split["train"]])
    cd_mean, cd_std = float(train_cd.mean()), float(train_cd.std())
    print(f"Train Cd: mean {cd_mean:.4f}, std {cd_std:.4f} "
          f"(range {train_cd.min():.3f} to {train_cd.max():.3f})")

    def make_loader(split_name: str, shuffle: bool) -> DataLoader:
        ids = ids_by_split[split_name]
        dataset = CarDataset(data_dir, ids,
                             [files_by_id[d] for d in ids],
                             cd_by_id, args.points)
        return DataLoader(dataset, batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.workers)

    train_loader = make_loader("train", shuffle=True)
    val_loader = make_loader("val", shuffle=False)
    # A second, unshuffled train loader for the per-epoch eval-mode
    # read (see the epoch loop): order is irrelevant to loss and R2,
    # but a fixed order keeps the read reproducible epoch to epoch.
    train_eval_loader = make_loader("train", shuffle=False)

    model = CdGraphNet(hidden=args.hidden, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs)
    loss_fn = nn.MSELoss()

    best_val_r2 = -math.inf
    best_epoch = 0
    best_path = out_dir / "gnn_best.pt"

    # Per-epoch history, written incrementally (header now, one row
    # per epoch, flushed each time) so a run that dies mid-way still
    # leaves a plottable record: epoch, train_loss, val_loss,
    # train_r2, val_r2. Future plots read this file; nobody scrapes
    # the printed log.
    history_file = out_dir / "gnn_history.csv"
    history_fh = open(history_file, "w", newline="", encoding="utf-8")
    history_writer = csv.writer(history_fh)
    history_writer.writerow(["epoch", "train_loss", "val_loss",
                             "train_r2", "val_r2"])
    history_fh.flush()

    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            target = (batch.y - cd_mean) / cd_std
            optimiser.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = loss_fn(out, target)
            loss.backward()
            optimiser.step()
        scheduler.step()

        # Every epoch ends with eval-mode reads of BOTH splits:
        # loss (MSE on the standardised targets) and R2, train and
        # validation alike. Validation is still the selection
        # metric: the surviving checkpoint is the best validation
        # epoch, not the last epoch.
        #
        # DELIBERATE CHANGE from runs 1-2: the printed train loss is
        # now this eval-mode train MSE (dropout off, weights frozen
        # after the epoch), so it is directly comparable to the val
        # loss beside it. Runs 1-2 printed the training-mode batch
        # average instead (dropout on, weights still moving), which
        # is not comparable to anything else in their logs.
        train_loss, train_r2 = evaluate_split(
            model, train_eval_loader, device, cd_mean, cd_std)
        val_loss, val_r2 = evaluate_split(
            model, val_loader, device, cd_mean, cd_std)
        marker = ""
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_epoch = epoch
            torch.save({"state_dict": model.state_dict(),
                        "epoch": epoch, "val_r2": val_r2,
                        "cd_mean": cd_mean, "cd_std": cd_std,
                        "points": args.points, "hidden": args.hidden},
                       best_path)
            marker = "  <- best so far, checkpoint saved"
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train loss {train_loss:.4f}  "
              f"val loss {val_loss:.4f}  "
              f"train R2 {train_r2:.4f}  "
              f"val R2 {val_r2:.4f}{marker}", flush=True)
        history_writer.writerow([epoch, train_loss, val_loss,
                                 train_r2, val_r2])
        history_fh.flush()

    history_fh.close()
    print(f"Wrote {history_file}")
    elapsed = time.time() - started

    # Reload the best checkpoint and record its train/val predictions.
    # Train predictions are saved too: a model that cannot fit its
    # own training data is telling you something, and the Flight 2
    # scatter plots want both.
    checkpoint = torch.load(best_path, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])

    rows = []
    split_r2 = {}
    for split_name in ("train", "val"):
        loader = make_loader(split_name, shuffle=False)
        ids, trues, preds = predict(model, loader, device,
                                    cd_mean, cd_std)
        split_r2[split_name] = r2_score_np(trues, preds)
        rows.extend({"design_id": d, "split": split_name,
                     "cd_true": float(t), "cd_pred": float(p)}
                    for d, t, p in zip(ids, trues, preds))
        print(f"{split_name}: R2 {split_r2[split_name]:.4f} on "
              f"{len(ids)} designs (best checkpoint, epoch {best_epoch})")

    predictions_file = out_dir / "gnn_predictions.csv"
    with open(predictions_file, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["design_id", "split", "cd_true", "cd_pred"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {predictions_file}")

    results_file = out_dir / "gnn_results.txt"
    lines = [
        f"points_per_car: {args.points}",
        f"data_dir: {data_dir}",
        f"train_r2: {split_r2['train']:.4f}",
        f"val_r2: {best_val_r2:.4f}",
        f"best_epoch: {best_epoch}",
        f"hidden: {args.hidden}, lr: {args.lr}, "
        f"batch_size: {args.batch_size}, epochs_run: {args.epochs}",
        f"train_minutes: {elapsed / 60:.1f}",
        "test_r2: deferred (sealed; read once by the decision "
        "comparison after the train+val refit)",
    ]
    results_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {results_file}")

    # The block the Kaggle runner and the run sheet quote. Everything
    # the parent needs to report the run is between these two rules.
    print("\n================ RESULT ================")
    print(f"points_per_car: {args.points}")
    print(f"best_val_r2: {best_val_r2:.4f}")
    print(f"best_epoch: {best_epoch}")
    print(f"train_r2_at_best: {split_r2['train']:.4f}")
    print(f"epochs_run: {args.epochs}")
    print(f"wall_time_min: {elapsed / 60:.1f}")
    print(f"history_file: {history_file}")
    print("========================================")
    return {"val_r2": best_val_r2, "best_epoch": best_epoch,
            "train_r2": split_r2["train"], "seconds": elapsed}


# --- the smoke dataset -------------------------------------------------
# A miniature level in EXACTLY the ladder format: same folder layout,
# same file names, same shapes and dtypes, same split.csv and
# designs.csv. The cars are stretched blobs, not cars, and the Cd
# values follow a toy rule. The smoke run proves the code path end to
# end (files load, graphs batch, the model trains, the RESULT block
# prints). It proves nothing about accuracy.

def build_smoke_dataset(root: Path) -> int:
    """Write the tiny dataset; return its points-per-car count."""
    points_per_car = 240
    rng = np.random.default_rng(7)
    (root / "points").mkdir(parents=True)
    (root / "edges").mkdir(parents=True)

    designs, split_rows = [], []
    # 12 fake cars: 8 train, 4 validation. (No test rows at all: this
    # script never reads them, and the smoke set stays honest to that.)
    for i in range(12):
        design_id = f"SMOKE_{i + 1:03d}"
        split_name = "train" if i < 8 else "val"
        stretch = 1.0 + 0.3 * (i % 4)
        cloud = rng.normal(size=(points_per_car, 3)).astype(np.float64)
        cloud[:, 0] *= stretch          # longer blob, lower fake Cd
        cloud[:, 1] *= 0.4
        cloud[:, 2] *= 0.4
        # Fake normals: direction from the blob centre, normalised.
        normals = cloud / np.linalg.norm(cloud, axis=1, keepdims=True)
        points_out = np.hstack([cloud, normals]).astype(np.float32)

        # Brute-force kNN edges, same layout as the real builder:
        # each point points at its 16 nearest neighbours, no
        # self-edges, int64 (2, 16*N).
        dist2 = ((cloud[:, None, :] - cloud[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(dist2, np.inf)
        neighbours = np.argsort(dist2, axis=1)[:, :K_NEIGHBORS]
        sources = np.repeat(np.arange(points_per_car), K_NEIGHBORS)
        targets = neighbours.reshape(-1)
        edge_index = np.vstack([sources, targets]).astype(np.int64)

        np.save(root / "points" / f"{design_id}.npy", points_out)
        np.save(root / "edges" / f"{design_id}_edges.npy", edge_index)
        fake_cd = 0.30 - 0.02 * (stretch - 1.0) + rng.normal(0, 0.002)
        designs.append({"design_id": design_id,
                        "Cd": round(float(fake_cd), 4)})
        split_rows.append({"design_id": design_id, "split": split_name})

    pd.DataFrame(designs).to_csv(root / "designs.csv", index=False)
    pd.DataFrame(split_rows).to_csv(root / "split.csv", index=False)
    return points_per_car


# --- the smoke dataset, uploaded-ladder layout ---------------------------
# A miniature level in the UPLOADED layout, the one the real
# level_2500 on Kaggle uses: per-car files named by split.csv row
# position (00000_points.npy style), designs.csv keyed by an
# Experiment column with an "Average Cd" target and the three
# A_Car_* dimension columns. The cars are axis-aligned boxes whose
# point clouds have exactly the extents the dimension columns
# claim, so the by_index mapping check must PASS on every sampled
# car; if the stem resolution were wrong (sorted ids, say, instead
# of row positions), the check would fail and abort, which is the
# point of the fixture. split.csv rows are in a fixed shuffled
# order, and two rows are test rows, like the real file: their
# files exist on disk and must never be opened.

def build_smoke_dataset_real_format(root: Path) -> int:
    """Write the tiny real-format dataset; return points-per-car."""
    points_per_car = 240
    rng = np.random.default_rng(11)
    (root / "points").mkdir(parents=True)
    (root / "edges").mkdir(parents=True)

    # 14 fake cars: 8 train, 4 validation, 2 test. Dimensions vary
    # car to car on different strides, so neighbouring cars differ
    # by more than the mapping check's 0.15 m tolerance and a
    # shifted mapping cannot pass by accident.
    cars = []
    split_cycle = ["train"] * 8 + ["val"] * 4 + ["test"] * 2
    for i in range(14):
        cars.append({
            "design_id": f"N_S_WW_WM_{i + 1:03d}",
            "split": split_cycle[i],
            "length": 4.20 + 0.09 * ((i * 7) % 11),
            "width": 1.70 + 0.06 * ((i * 5) % 9),
            "height": 1.20 + 0.05 * ((i * 3) % 10),
        })
    # Fixed shuffled-looking row order for split.csv. The row
    # position in THIS order is the file number, so the car at
    # row r gets files {r:05d}_points.npy / {r:05d}_edges.npy.
    row_order = [5, 0, 11, 3, 8, 1, 13, 6, 9, 2, 12, 4, 10, 7]

    designs, split_rows = [], []
    for row, car_idx in enumerate(row_order):
        car = cars[car_idx]
        half = np.array([car["length"], car["width"],
                         car["height"]]) / 2.0
        # Points on the box surface: pick a face, sit on it, draw
        # the other two coordinates uniformly. The 8 corners are
        # written explicitly, so the cloud's extents are exactly
        # (length, width, height).
        cloud = np.empty((points_per_car, 3), dtype=np.float64)
        for j in range(points_per_car):
            axis = int(rng.integers(0, 3))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            point = rng.uniform(-half, half)
            point[axis] = sign * half[axis]
            cloud[j] = point
        corners = np.array([[sx, sy, sz]
                            for sx in (-1.0, 1.0)
                            for sy in (-1.0, 1.0)
                            for sz in (-1.0, 1.0)]) * half
        cloud[:8] = corners
        # Fake normals: direction from the centre, scaled per axis
        # so face points point along their face, normalised.
        normals = cloud / half
        normals = normals / np.linalg.norm(normals, axis=1,
                                           keepdims=True)
        points_out = np.hstack([cloud, normals]).astype(np.float32)

        # Brute-force kNN edges, same layout as the real builder.
        dist2 = ((cloud[:, None, :] - cloud[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(dist2, np.inf)
        neighbours = np.argsort(dist2, axis=1)[:, :K_NEIGHBORS]
        sources = np.repeat(np.arange(points_per_car), K_NEIGHBORS)
        targets = neighbours.reshape(-1)
        edge_index = np.vstack([sources, targets]).astype(np.int64)

        stem = f"{row:05d}"
        np.save(root / "points" / f"{stem}_points.npy", points_out)
        np.save(root / "edges" / f"{stem}_edges.npy", edge_index)
        fake_cd = 0.31 - 0.03 * (car["length"] - 4.20) / 0.90 \
            + rng.normal(0, 0.002)
        designs.append({
            "Experiment": car["design_id"],
            "Average Cd": round(float(fake_cd), 4),
            "A_Car_Length": round(car["length"], 3),
            "A_Car_Width": round(car["width"], 3),
            "A_Car_Roof_Height": round(car["height"], 3),
        })
        split_rows.append({"design_id": car["design_id"],
                           "split": car["split"]})

    pd.DataFrame(designs).to_csv(root / "designs.csv", index=False)
    pd.DataFrame(split_rows).to_csv(root / "split.csv", index=False)
    return points_per_car


# --- the command line ----------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the Flight 2 GNN (EdgeConv over the baked "
                    "kNN graph) to predict Cd from point clouds. "
                    "Validation selects; test stays sealed.")
    parser.add_argument("--data-dir", default="data",
                        help="Level folder holding split.csv, "
                             "designs.csv, points/ and edges/ "
                             "(default: data). One folder per ladder level.")
    parser.add_argument("--points", type=int, default=2500,
                        help="Points per car in this level; checked "
                             "against every file loaded. Ladder levels: "
                             "2500, 5000, 10000, 20000 (default: 2500, "
                             "the first run's rung).")
    parser.add_argument("--out-dir", default="results",
                        help="Where results, predictions, and the best "
                             "checkpoint go (default: results). Give "
                             "each ladder level its own out dir.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Cars per batch (default: 16). At 2,500 "
                             "points that is 40,000 points and 640,000 "
                             "edges per batch; the widest EdgeConv "
                             "activation is then ~0.3 GB in fp32, so a "
                             "few GB total across the graph, comfortable "
                             "on a 16 GB Kaggle GPU, while keeping 191 "
                             "train steps per epoch. Halve it for the "
                             "10k/20k rungs.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=64,
                        help="Width of the first two EdgeConv layers.")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=0,
                        help="Data loader worker processes (0 keeps "
                             "loading in the main process; 2 on Kaggle).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cd-column", default="Cd",
                        help="Name of the drag column in designs.csv "
                             "(default: Cd).")
    parser.add_argument("--smoke", action="store_true",
                        help="Build a tiny synthetic level in the exact "
                             "ladder format and run a few epochs on it.")
    parser.add_argument("--smoke-real", action="store_true",
                        help="Build a tiny synthetic level in the "
                             "UPLOADED ladder layout (numeric file "
                             "names, Experiment id column, Average Cd, "
                             "car-dimension columns) and run a few "
                             "epochs on it, including the by_index "
                             "mapping check.")
    parser.add_argument("--smoke-epochs", type=int, default=2,
                        help="Epochs for --smoke (default: 2).")
    args = parser.parse_args(argv)

    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            smoke_root = Path(tmp) / "level_smoke"
            smoke_points = build_smoke_dataset(smoke_root)
            args.data_dir = str(smoke_root)
            args.points = smoke_points
            args.out_dir = str(Path(tmp) / "smoke_results")
            args.epochs = args.smoke_epochs
            args.batch_size = 4
            args.workers = 0
            summary = run_training(args)
        # Reaching this line means files loaded, graphs batched, the
        # model trained forward and backward, predictions and results
        # were written, and the RESULT block printed. The R2 of a
        # 2-epoch run on 4 validation blobs is noise by design.
        print(f"SMOKE OK: {args.smoke_epochs} epochs end to end on the "
              f"synthetic level (val R2 {summary['val_r2']:.4f}, "
              f"meaningless at this size, as expected).")
        return 0

    if args.smoke_real:
        with tempfile.TemporaryDirectory() as tmp:
            smoke_root = Path(tmp) / "level_smoke_real"
            smoke_points = build_smoke_dataset_real_format(smoke_root)
            args.data_dir = str(smoke_root)
            args.points = smoke_points
            args.out_dir = str(Path(tmp) / "smoke_real_results")
            args.epochs = args.smoke_epochs
            args.batch_size = 4
            args.workers = 0
            # The fixture's target column, as in the real upload;
            # the mapping check runs inside run_training because
            # the fixture resolves to by_index mode.
            args.cd_column = "Average Cd"
            summary = run_training(args)
        print(f"SMOKE-REAL OK: {args.smoke_epochs} epochs end to end "
              f"on the synthetic uploaded-layout level, mapping check "
              f"included (val R2 {summary['val_r2']:.4f}, meaningless "
              f"at this size, as expected).")
        return 0

    if args.points not in LADDER_POINTS:
        print(f"Note: {args.points} points per car is not one of the "
              f"ladder levels {LADDER_POINTS}; continuing anyway, the "
              f"per-file shape checks are what actually guard the data.")
    run_training(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
