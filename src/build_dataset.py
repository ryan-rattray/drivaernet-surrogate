# Safe to stop and re-run: a car whose two output files already exist is
# skipped, so the build resumes where it left off.

import argparse
import io
import shutil
import time
import zlib
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from trimesh.sample import sample_surface

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Chunk 1 of 6 — the setup -------------------------------------------

# The external-drive folder holding the downloaded zips. The inventory
# script ran with D: and sample_one.py with E: — Windows moves drive
# letters around. Set this to the letter your drive has TODAY.
MESH_DIR = Path(r"D:\drivaernet-meshes")  # <-- your drive letter here

SPLIT_FILE = Path("data/split.csv")
DESIGNS_FILE = Path("data/designs.csv")
RESULTS_DIR = Path("results")

# --- the ladder level for this run -------------------------------------
# The point count is an argument, not a constant: the project's sweep
# (src/render_ladder.py) runs 2,500 / 5,000 / 10,000 / 20,000 points per
# car. Each level builds into its own folder, data/level_<N>/, holding
# points/ and edges/ in exactly the layout the Stair 3 trainer reads
# (its --data-dir points at the level folder). Levels never share a
# folder, so a level mix-up cannot happen silently.
_arg_parser = argparse.ArgumentParser(
    description="Build one point-cloud ladder level for the Flight 1 split.")
_arg_parser.add_argument(
    "--points", type=int, default=5000,
    help="points per car (ladder: 2500, 5000, 10000, 20000; default 5000)")
_args = _arg_parser.parse_args()
POINTS_PER_CAR = _args.points
LEVEL_DIR = Path(f"data/level_{POINTS_PER_CAR}")
POINTS_DIR = LEVEL_DIR / "points"
EDGES_DIR = LEVEL_DIR / "edges"
print(f"Level: {POINTS_PER_CAR:,} points per car -> {LEVEL_DIR}")

K_NEIGHBORS = 16
SEED = 42

SPLIT_ORDER = ["train", "val", "test"]


def normalize(design_id):
    """Canonical ID: family + integer number, no zero-padding.

    Same function as check_mesh_download.py — keep the two in agreement.
    The split pads to 3 digits (E_S_WW_WM_009); the STL files pad to 4
    (E_S_WW_WM_0009). Routing both sides through int() makes them meet.
    """
    family, _, number = design_id.rpartition("_")
    return f"{family}_{int(number)}"


# --- Chunk 2 of 6 — index the archives -----------------------------------
# Map every split design to the (zip, member name) that holds its STL.
# Reads tables of contents only; extracts nothing yet.

split = pd.read_csv(SPLIT_FILE)
split["canonical"] = [normalize(d) for d in split["design_id"]]
split_ids = set(split["canonical"])
print(f"Split designs to build: {len(split_ids)}")

zip_paths = sorted(MESH_DIR.glob("*.zip"))
assert zip_paths, f"No .zip files found in {MESH_DIR} — check MESH_DIR."

member_index = {}  # canonical design_id -> (zip_path, member_name)
for zip_path in zip_paths:
    with ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".stl"):
                canonical = normalize(Path(name).stem)
                if canonical in split_ids:
                    member_index[canonical] = (zip_path, name)
print(f"Designs located in archives: {len(member_index)} of {len(split_ids)}")


# --- Chunk 3 of 6 — the per-car build -------------------------------------

def build_one(design_id, canonical):
    """Build one car's points and edges files. Returns a status string."""
    points_file = POINTS_DIR / f"{design_id}.npy"
    edges_file = EDGES_DIR / f"{design_id}_edges.npy"
    if points_file.exists() and edges_file.exists():
        return "skipped (already built)"

    zip_path, member_name = member_index[canonical]
    with ZipFile(zip_path) as archive:
        raw_bytes = archive.read(member_name)
    mesh = trimesh.load(io.BytesIO(raw_bytes), file_type="stl")

    # One seed per car, derived from the car's own ID, so a re-run of
    # this car samples identically no matter where the build stopped
    # and restarted — and no two cars share a sampling pattern.
    # The seed goes to the sampler directly: trimesh 5 does not draw
    # from the global np.random state, so np.random.seed() alone would
    # leave every run different. (Caught in the Stair 2 smoke test.)
    car_seed = SEED + (zlib.crc32(canonical.encode()) % 1_000_000)
    points, face_idx = sample_surface(mesh, POINTS_PER_CAR, seed=car_seed)
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)

    assert points.shape == (POINTS_PER_CAR, 3), (
        f"{design_id}: expected {(POINTS_PER_CAR, 3)}, got {points.shape}"
    )
    assert normals.shape == (POINTS_PER_CAR, 3), (
        f"{design_id}: expected {(POINTS_PER_CAR, 3)} normals, "
        f"got {normals.shape}"
    )
    assert np.isfinite(points).all(), f"{design_id}: non-finite point value."

    # The static kNN graph: query each point's K_NEIGHBORS + 1 nearest
    # neighbours (the +1 is the point itself), then drop the self-edges.
    tree = cKDTree(points)
    _, neighbours = tree.query(points, k=K_NEIGHBORS + 1)
    sources = np.repeat(np.arange(POINTS_PER_CAR), K_NEIGHBORS)
    targets = neighbours[:, 1:].reshape(-1)
    edge_index = np.vstack([sources, targets]).astype(np.int64)
    assert edge_index.shape == (2, POINTS_PER_CAR * K_NEIGHBORS), (
        f"{design_id}: expected {(2, POINTS_PER_CAR * K_NEIGHBORS)} edges, "
        f"got {edge_index.shape}"
    )
    assert (edge_index[0] != edge_index[1]).all(), (
        f"{design_id}: a self-edge survived the neighbour cut."
    )

    # Points file: (POINTS_PER_CAR, 6) float32 — xyz then normal xyz.
    # float32 halves the storage against float64 and is what the GNN
    # will train on in Stair 3 anyway.
    points_out = np.hstack([points, normals]).astype(np.float32)
    np.save(points_file, points_out)
    np.save(edges_file, edge_index)
    return "built"


# --- Chunk 4 of 6 — run the split, split by split --------------------------

POINTS_DIR.mkdir(parents=True, exist_ok=True)
EDGES_DIR.mkdir(parents=True, exist_ok=True)

# Make the level folder self-contained for the trainer: it expects
# split.csv (and designs.csv, which holds the Cd labels) sitting beside
# points/ and edges/ inside the folder its --data-dir points at.
for _table in (SPLIT_FILE, DESIGNS_FILE):
    if _table.exists():
        shutil.copy2(_table, LEVEL_DIR / _table.name)

failures = []
started = time.time()
for split_name in SPLIT_ORDER:
    rows = split[split["split"] == split_name]
    print(f"\n--- {split_name}: {len(rows)} designs ---")
    for i, row in enumerate(rows.itertuples(), start=1):
        if row.canonical not in member_index:
            failures.append((row.design_id, "STL not found in any archive"))
            continue
        try:
            build_one(row.design_id, row.canonical)
        except Exception as exc:  # one bad car must not stop the build
            failures.append((row.design_id, f"{type(exc).__name__}: {exc}"))
        if i % 250 == 0 or i == len(rows):
            elapsed = time.time() - started
            print(f"  {split_name}: {i} of {len(rows)} done "
                  f"({elapsed / 60:.1f} min elapsed)")

# --- Chunk 5 of 6 — the gate ------------------------------------------------
# Count what is actually on disk per split and compare with split.csv.
# This count, not the loop above, is the done signal.

lines = []
all_missing = []
for split_name in SPLIT_ORDER:
    rows = split[split["split"] == split_name]
    built = 0
    missing = []
    for row in rows.itertuples():
        points_file = POINTS_DIR / f"{row.design_id}.npy"
        edges_file = EDGES_DIR / f"{row.design_id}_edges.npy"
        if points_file.exists() and edges_file.exists():
            built += 1
        else:
            missing.append(row.design_id)
    all_missing.extend(missing)
    line = f"{split_name}: built {built} of {len(rows)}, missing {len(missing)}"
    print(line)
    lines.append(line)

total_line = (
    f"TOTAL: missing {len(all_missing)} of {len(split)} designs; "
    f"build failures recorded: {len(failures)}"
)
print(total_line)
lines.append(total_line)
if all_missing:
    lines.append("Missing design IDs (first 20):")
    lines.extend(sorted(all_missing)[:20])
if failures:
    lines.append("Failures (first 20):")
    lines.extend(f"{d}: {why}" for d, why in failures[:20])

RESULTS_DIR.mkdir(exist_ok=True)
summary_file = RESULTS_DIR / f"dataset_summary_{POINTS_PER_CAR}.txt"
summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {summary_file}")

# --- Chunk 6 of 6 — one sample render per split ------------------------------
# The picture check: the first built car of each split, drawn the same
# way as Stair 1's first-car picture. Open each PNG and check it is a car.

for split_name in SPLIT_ORDER:
    rows = split[split["split"] == split_name]
    first_id = rows.iloc[0]["design_id"]
    points = np.load(POINTS_DIR / f"{first_id}.npy")[:, :3]
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111, projection="3d")
    preview = points[::5]
    ax.scatter(preview[:, 0], preview[:, 1], preview[:, 2], s=1)
    ax.set_title(f"{first_id} ({split_name}) — {POINTS_PER_CAR:,} sampled "
                 f"points (1 in 5 shown)")
    fig.tight_layout()
    picture = RESULTS_DIR / f"sample_{split_name}_{POINTS_PER_CAR}.png"
    fig.savefig(picture, dpi=150)
    plt.close(fig)
    print(f"Saved {picture} — open it and check it looks like a car.")

print("\nDone. The gate is the summary above: per-split counts with "
      "missing: 0, and three sample pictures that look like cars.")
