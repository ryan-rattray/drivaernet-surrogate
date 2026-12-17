---
title: DrivAerNet Cd Surrogate
sdk: docker
app_port: 7860
---

# Flight 3: Serve It — the DrivAerNet Cd surrogate API

Flight 2 trained a from-scratch graph neural network to predict a
car's drag coefficient (Cd) from a surface point cloud. Flight 3 puts
that trained model behind a small API, containerized, so the repo can
be cloned and run with one command.

The model: an EdgeConv stack (`CdGraphNet`, 67,457 parameters,
defined in `flight2/train_gnn.py` and imported from there, not
copied) over the baked k=16 nearest-neighbor graph of a 20,000-point
surface cloud. The checkpoint served here is the best-validation
epoch of the 20,000-point k=16 run: epoch 30, validation R² 0.8593.
The test split stays sealed; it plays no part in this service.

## Run it

With Docker, from the repo root:

```bash
docker build -t drivaernet-surrogate -f serve/Dockerfile .
docker run -p 7860:7860 drivaernet-surrogate
```

Without Docker, from this folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 7860
```

Either way, the interactive API docs are at
`http://localhost:7860/docs`.

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Liveness, plus the checkpoint metadata (epoch, val R², Cd mean/std). |
| POST | `/predict` | Multipart upload of a `points` .npy and an `edges` .npy; returns `{"cd": ...}`. |
| GET | `/samples` | Design ids bundled under `samples/`. |
| POST | `/predict_sample/{design_id}` | Predict a bundled sample design. |

Example:

```bash
curl -X POST localhost:7860/predict \
  -F points=@E_S_WW_WM_107_points.npy \
  -F edges=@E_S_WW_WM_107_edges.npy
# {"cd": 0.2956..., "model": {...}}
```

## Input format

Exactly the ladder's per-design files, the pair the trainer loads:

- **points**: `.npy`, shape `(20000, 6)`, float32. Columns 0–2 are
  xyz on the car surface; columns 3–5 are the surface normal there.
- **edges**: `.npy`, shape `(2, 320000)`, int64. The k=16 kNN graph
  in PyTorch Geometric `edge_index` layout, baked when the dataset
  was built.

The graph is dataset, not model: the server uses the uploaded edges
exactly as given and never rebuilds them. Wrong shapes or dtypes get
a 400 with the reason, mirroring the trainer's own load-time checks.

## Verify it

```bash
.venv/bin/python verify.py
```

Runs the served model on the sample designs in `samples/` and
compares against the predictions recorded on Kaggle in
`gnn_predictions.csv` (tolerance 1e-4). With no samples present it
runs the checks that do not need them (checkpoint loads
weights-only; a synthetic-cloud forward pass returns a finite Cd)
and reports the numeric check as pending, in those words. As of
2026-12-17 the three sample designs are bundled and the check
passes: served predictions match the recorded values to about
1e-8, well inside the 1e-4 tolerance.

## Deploy it: parked (2026-12-17)

Deployment is parked, under this project's no-pay rule. The plan
was a Hugging Face Docker Space, but Hugging Face now gates Docker
Spaces behind paid plans: on a free account the New Space page
disables Docker and the basic CPU tier, and the only free hardware,
ZeroGPU, does not fit this app. A Hugging Face account exists
(ryan-rattray); no Space was created. Render's free tier is the
leading candidate if deployment resumes; no host is chosen.

Two honest caveats until then. The `Dockerfile` has never been
built anywhere: Docker is not installed on the build machine, so
the image build itself is unverified (the app is verified running
under uvicorn in a venv, which is the run the Dockerfile mirrors).
And the metadata header at the top of this README (`sdk: docker`,
`app_port: 7860`) is kept only as the config a future Docker Space
or compatible host would use; it does not describe a live Space.
Nothing in the image needs a GPU, a secret, or a writable disk.

## Notes

- The checkpoint (`checkpoint/gnn_best.pt`) carries its own
  standardisation: predictions are de-standardised with the
  train-split `cd_mean`/`cd_std` stored inside it, exactly as the
  trainer does.
- Sample designs under `samples/` are validation designs, named
  `<design_id>_points.npy` / `<design_id>_edges.npy`.
- The underlying dataset is DrivAerNet++ (Elrefaie et al., NeurIPS
  2024), CC BY-NC 4.0.
