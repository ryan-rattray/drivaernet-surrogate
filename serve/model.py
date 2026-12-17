# model.py - Flight 3: load the Flight 2 GNN checkpoint and serve it.
#
# The architecture is NOT redefined here. CdGraphNet is imported from
# flight2/train_gnn.py so the served network is the trained network by
# construction; if the trainer's architecture ever changes, this file
# changes with it.
#
# Serving contract (mirrors CarDataset and predict() in the trainer):
#   points: (20000, 6) float32 .npy - xyz + surface normal per point
#   edges:  (2, 320000) int64 .npy - the baked k=16 kNN graph in PyG
#           edge_index layout, used exactly as built. The graph is
#           dataset, not model: this server never rebuilds it.
#   output: Cd in real units. The checkpoint carries the train-split
#           standardisation (cd_mean, cd_std); predictions are
#           de-standardised exactly as the trainer does:
#           cd = out * cd_std + cd_mean.

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flight2.train_gnn import CdGraphNet, K_NEIGHBORS  # noqa: E402


class Surrogate:
    """The best-validation Flight 2 checkpoint, ready to predict."""

    def __init__(self, checkpoint_path: Path):
        # weights_only=True: the checkpoint is a plain dict of tensors
        # and scalars, and that is all that gets unpickled.
        # map_location="cpu": the checkpoint was saved on a Kaggle GPU;
        # this service is CPU-only by design.
        checkpoint = torch.load(checkpoint_path, map_location="cpu",
                                weights_only=True)
        self.epoch = int(checkpoint["epoch"])
        self.val_r2 = float(checkpoint["val_r2"])
        self.points = int(checkpoint["points"])
        self.hidden = int(checkpoint["hidden"])
        self.cd_mean = float(checkpoint["cd_mean"])
        self.cd_std = float(checkpoint["cd_std"])
        self.model = CdGraphNet(hidden=self.hidden, dropout=0.3)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def metadata(self) -> dict:
        return {
            "points_per_car": self.points,
            "k_neighbors": K_NEIGHBORS,
            "hidden": self.hidden,
            "parameters": self.n_params,
            "checkpoint_epoch": self.epoch,
            "checkpoint_val_r2": self.val_r2,
            "cd_mean": self.cd_mean,
            "cd_std": self.cd_std,
        }

    def validate(self, points: np.ndarray, edges: np.ndarray) -> None:
        """The same shape/dtype guards CarDataset applies at load."""
        if points.shape != (self.points, 6):
            raise ValueError(
                f"points: expected shape {(self.points, 6)}, "
                f"got {points.shape}")
        if points.dtype != np.float32:
            raise ValueError(
                f"points: dtype {points.dtype}, expected float32")
        if edges.shape != (2, K_NEIGHBORS * self.points):
            raise ValueError(
                f"edges: expected shape {(2, K_NEIGHBORS * self.points)}, "
                f"got {edges.shape}")
        if edges.dtype != np.int64:
            raise ValueError(
                f"edges: dtype {edges.dtype}, expected int64")

    @torch.no_grad()
    def predict(self, points: np.ndarray, edges: np.ndarray) -> float:
        """One car in (points + baked edges), one Cd out."""
        self.validate(points, edges)
        x = torch.from_numpy(points)
        edge_index = torch.from_numpy(edges)
        batch = torch.zeros(x.shape[0], dtype=torch.long)
        out = self.model(x, edge_index, batch)
        return float(out.item() * self.cd_std + self.cd_mean)
