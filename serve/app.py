# app.py - Flight 3: the DrivAerNet Cd surrogate behind a small API.
#
# Run it (from this folder, venv active):
#   uvicorn app:app --host 0.0.0.0 --port 7860
# Interactive docs then live at http://localhost:7860/docs
#
# Endpoints:
#   GET  /health                    liveness + checkpoint metadata
#   POST /predict                   upload points .npy + edges .npy,
#                                   get a predicted Cd
#   GET  /samples                   design ids bundled under samples/
#   POST /predict_sample/{id}       predict a bundled sample design
#
# The model is loaded once at startup. The test split is not involved
# in any way: this serves the best-validation checkpoint, and samples/
# holds validation designs only.

import io
import os
import re
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from model import Surrogate

BASE = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get(
    "CHECKPOINT_PATH", BASE / "checkpoint" / "gnn_best.pt"))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", BASE / "samples"))

surrogate = Surrogate(CHECKPOINT)

app = FastAPI(
    title="DrivAerNet Cd Surrogate",
    description=(
        "Flight 3 serving for the DrivAerNet surrogate: a from-scratch "
        "EdgeConv GNN (20,000 points per car, baked k=16 kNN graph) "
        "predicting drag coefficient (Cd) from a surface point cloud. "
        "POST a points file (20000, 6) float32 .npy (xyz + surface "
        "normal) and its edges file (2, 320000) int64 .npy to /predict."
    ),
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": surrogate.metadata()}


def _read_npy(upload: UploadFile, label: str) -> np.ndarray:
    try:
        return np.load(io.BytesIO(upload.file.read()))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{label}: not a readable .npy file ({exc})")


@app.post("/predict")
def predict(points: UploadFile = File(...),
            edges: UploadFile = File(...)) -> dict:
    points_arr = _read_npy(points, "points")
    edges_arr = _read_npy(edges, "edges")
    try:
        cd = surrogate.predict(points_arr, edges_arr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"cd": cd, "model": surrogate.metadata()}


_SAFE_ID = re.compile(r"^[A-Za-z0-9_]+$")


def _sample_paths(design_id: str) -> tuple[Path, Path]:
    if not _SAFE_ID.match(design_id):
        raise HTTPException(status_code=400,
                            detail="design_id: letters, digits and "
                                   "underscores only")
    points = SAMPLES_DIR / f"{design_id}_points.npy"
    edges = SAMPLES_DIR / f"{design_id}_edges.npy"
    if not points.exists() or not edges.exists():
        raise HTTPException(status_code=404,
                            detail=f"no bundled sample for {design_id}")
    return points, edges


@app.get("/samples")
def samples() -> dict:
    ids = sorted({p.name[: -len("_points.npy")]
                  for p in SAMPLES_DIR.glob("*_points.npy")})
    return {"samples": ids}


@app.post("/predict_sample/{design_id}")
def predict_sample(design_id: str) -> dict:
    points_path, edges_path = _sample_paths(design_id)
    points = np.load(points_path)
    edges = np.load(edges_path)
    try:
        cd = surrogate.predict(points, edges)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"design_id": design_id, "cd": cd}
