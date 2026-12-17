# verify.py - Flight 3: check the served model against the record.
#
# The checkpoint's predictions on the validation split were recorded
# on Kaggle in gnn_predictions.csv. If sample point/edge files for
# validation designs are present in samples/ (named
# <design_id>_points.npy and <design_id>_edges.npy), this script runs
# the served model on them and compares against the recorded values
# below (tolerance 1e-4, the agreement two runs of the same weights
# in eval mode should show).
#
# If no samples are present, it runs the checks that do not need
# them: the checkpoint loads weights-only, and a forward pass on a
# synthetic (20000, 6) cloud with a locally built k=16 graph returns
# a finite Cd. That proves the serving path runs; it does NOT prove
# the numbers match the record, and the output says so.
#
# Usage: python verify.py   (exit code 0 = everything that ran passed)

import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from model import K_NEIGHBORS, Surrogate  # noqa: E402

CHECKPOINT = BASE / "checkpoint" / "gnn_best.pt"
SAMPLES_DIR = BASE / "samples"
TOLERANCE = 1e-4

# Recorded in gnn_predictions.csv (validation split, 20,000-point
# k=16 run, best checkpoint epoch 30, val R2 0.8593).
RECORDED = {
    "E_S_WW_WM_107": 0.2956100106239319,
    "F_S_WWS_WM_219": 0.2654409110546112,
    "F_S_WWC_WM_402": 0.2528558373451233,
}


def synthetic_cloud(points: int, seed: int = 7):
    """A stretched-blob cloud with a brute-force k=16 graph, in the
    exact ladder format. Stands in for a real design only to prove
    the forward pass runs end to end."""
    rng = np.random.default_rng(seed)
    cloud = rng.normal(size=(points, 3)).astype(np.float64)
    cloud[:, 0] *= 2.2
    cloud[:, 1] *= 0.45
    cloud[:, 2] *= 0.45
    normals = cloud / np.linalg.norm(cloud, axis=1, keepdims=True)
    points_arr = np.hstack([cloud, normals]).astype(np.float32)

    xyz = torch.from_numpy(cloud)
    neighbours = torch.empty((points, K_NEIGHBORS), dtype=torch.long)
    chunk = 1024
    for start in range(0, points, chunk):
        stop = min(start + chunk, points)
        dist = torch.cdist(xyz[start:stop], xyz)
        rows = torch.arange(start, stop)
        dist[torch.arange(stop - start), rows] = float("inf")
        neighbours[start:stop] = dist.topk(
            K_NEIGHBORS, largest=False).indices
    sources = np.repeat(np.arange(points), K_NEIGHBORS)
    targets = neighbours.numpy().reshape(-1)
    edges = np.vstack([sources, targets]).astype(np.int64)
    return points_arr, edges


def main() -> int:
    surrogate = Surrogate(CHECKPOINT)
    meta = surrogate.metadata()
    print(f"Checkpoint loaded (weights_only=True): epoch "
          f"{meta['checkpoint_epoch']}, val R2 "
          f"{meta['checkpoint_val_r2']:.4f}, "
          f"{meta['parameters']:,} parameters, "
          f"cd_mean {meta['cd_mean']:.4f}, cd_std {meta['cd_std']:.4f}")

    present = [d for d in RECORDED
               if (SAMPLES_DIR / f"{d}_points.npy").exists()
               and (SAMPLES_DIR / f"{d}_edges.npy").exists()]

    if not present:
        points_arr, edges = synthetic_cloud(surrogate.points)
        cd = surrogate.predict(points_arr, edges)
        finite = bool(np.isfinite(cd))
        print(f"Synthetic forward pass: Cd {cd:.4f} "
              f"({'finite' if finite else 'NOT FINITE'})")
        print("No sample designs in samples/ yet: the numeric check "
              "against gnn_predictions.csv is PENDING the samples. "
              "What ran proves the checkpoint loads and the serving "
              "path runs; it does not prove the numbers match.")
        return 0 if finite else 1

    failures = 0
    for design_id in present:
        points_arr = np.load(SAMPLES_DIR / f"{design_id}_points.npy")
        edges = np.load(SAMPLES_DIR / f"{design_id}_edges.npy")
        served = surrogate.predict(points_arr, edges)
        recorded = RECORDED[design_id]
        diff = abs(served - recorded)
        ok = diff <= TOLERANCE
        failures += 0 if ok else 1
        print(f"{design_id}: served {served:.10f}  recorded "
              f"{recorded:.10f}  |diff| {diff:.2e}  "
              f"{'PASS' if ok else 'FAIL'}")
    missing = [d for d in RECORDED if d not in present]
    if missing:
        print(f"Not yet in samples/: {', '.join(missing)} "
              f"(checked the ones present)")
    print("VERIFIED" if not failures else "MISMATCH")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
