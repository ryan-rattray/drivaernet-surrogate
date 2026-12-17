# Flight 2 — First GNN Training Run Sheet

Built 2026-12-09 (background build, at Ryan's word). Status at build:
**package complete and smoke-tested; the Kaggle run itself is NOT
launched.**

## Status addendum (2026-12-17) — everything below this is the original Dec 9 sheet

The run this sheet staged, and everything after it, has happened:

- The 2,500-point run and the rest of the k=16 ladder are complete:
  validation R² 0.8097 (2,500), 0.8182 (5,000), 0.8405 (10,000),
  0.8593 (20,000). The ladder rule gave no 30,000-point run (+0.0188
  against a +0.03 threshold).
- A second ladder at k=32 followed: 10,000 complete at 0.8482;
  5,000 complete at 0.8373 (epoch 36); 20,000 stopped by Kaggle's
  12-hour session cap during epoch 34 on 2026-12-17, best completed
  epoch 33 at 0.8491 (−0.0102 vs k=16, cap-truncated); the 2,500 rung and
  a k=8 rung at 10,000 are queued behind the 2026-12-18 quota
  reset.
- The tabular boundary work is done: GBDT and MLP tuned, refit on
  train+val, one test read each (0.6865 and 0.6432). The GNN's test
  read is still to come, after its own train+val refit.
- Flight 3 is built: the 20,000-point k=16 checkpoint is served
  behind a FastAPI app in `serve/`, verified locally; public
  deployment is parked (see the main README).
- Current results live in the main README; the run-by-run history is
  in the sprint's RUN-LOG. This sheet remains the record of how the
  first run was packaged.

Package: `hidden_files/flight2-training/`

Deliverable copies for Ryan (same files, verified identical Dec 9):
`files/train_gnn.py` and `files/kaggle_run.ipynb`. The 09:17 chat
message said the script was attached; it was not attached, so these
copies are the fix for that delivery.

- `train_gnn.py` — the trainer (from-scratch PyTorch Geometric GNN).
- `kaggle_run.ipynb` — the Kaggle notebook (5 cells: find the data,
  check the environment, train, show the result).
- `make_notebook.py` — the generator that produced the notebook.

## The data format this targets (verified, not assumed)

Read from the ladder builder (`src/build_dataset.py` in the repo) and
confirmed against real built files from the builder's own smoke level.
One level folder is self-contained:

```
level_2500/
  split.csv            design_id, split  (train 3,051 / val 555 / test 559)
  designs.csv          the Flight 1 table; the Cd column is named "Cd"
  points/<design_id>.npy        (2500, 6) float32 — xyz, then surface-normal xyz
  edges/<design_id>_edges.npy   (2, 40000) int64 — the k = 16 kNN graph
```

Two things worth naming, because they differ from the obvious guess:

- **Points and normals are one combined file** (6 columns), not two
  files. The "2 files per car" in the ladder ledger are the points
  file and the edges file.
- **The kNN graph is baked, not built at load time.** The builder
  already computed each car's static k = 16 graph (directed, no
  self-edges; verified on a real file: indices 0–2499, zero
  self-edges, unit normals). The trainer loads `edge_index` as-is.
  Same spec as planned — the graph construction just lives in Stair 2,
  where it was settled, instead of being redone every epoch.

Real-file check (2026-12-09): the trainer's dataset class loaded all
4 cars of the builder's smoke level at the full 2,500 points — batch
tensor (10000, 6) float32, edges (2, 160000) int64 — and the model ran
a forward pass on them. The loader also asserts shape and dtype on
every file, so a wrong level or a bad build fails loudly.

## The model, in one paragraph

EdgeConv stack (the DGCNN layer family the DrivAerNet authors use),
written from scratch in PyTorch Geometric, identical in design to the
Stair 3 sheet trainer so the numbers stay comparable: three EdgeConv
layers (widths 64, 64, 128) with BatchNorm and ReLU over the fixed
k = 16 graph, node features = xyz + surface normal (6 channels),
global max-pool and mean-pool concatenated, then a small MLP head to
one number, Cd. ~67k parameters. Training: AdamW (lr 1e-3, weight
decay 1e-4), cosine schedule, MSE on train-standardised Cd (mean/std
from the train split only), fixed seed 42, 50 epochs, best-validation
checkpoint kept. One honest difference from DGCNN: the graph is
static (baked by the builder), not rebuilt inside the network.

**Batch size 16, and why:** at 2,500 points a batch is 40,000 points
and 640,000 edges; the widest EdgeConv activation is then ~0.3 GB in
fp32, so the whole step lives in a few GB — comfortable on a 16 GB
Kaggle GPU — while keeping 191 train steps per epoch. (Halve it for
the 10k/20k rungs later.)

**Test discipline, in the code:** `train_gnn.py` has no test code
path at all. Only train and validation IDs are read out of split.csv;
no test points or edges file is ever opened. The single test read
stays where the plan puts it: the decision comparison, after the
finalist refits on train+val with its configuration frozen.

## Smoke test (local, this VM, 2026-12-09)

`train_gnn.py --smoke` fabricates a tiny level in the exact format
above (12 blob cars, 240 points each, same file names, shapes, and
dtypes, split.csv + designs.csv included) and trains on CPU:

- 2 epochs end to end, exit clean. Loader, graph batching,
  forward/backward, best-val checkpointing, predictions CSV, results
  file, and the RESULT block all exercised.
- RESULT block printed: `best_val_r2: -0.0067, best_epoch: 2,
  epochs_run: 2` — noise, as expected: 2 epochs on 4 validation blobs
  proves the plumbing, not accuracy.
- Environment used: the sprint's existing `smoke-venv`
  (torch 2.15.0+cpu, torch_geometric 2.8.1). Local is smoke-only;
  real training is Kaggle, per the placement rule.

## Kaggle steps (after Ryan's upload, below)

1. Create a notebook, upload `kaggle_run.ipynb` (or paste its cells).
2. Attach the private dataset from Ryan's step; set Settings →
   Accelerator → GPU.
3. Run All. Cell 2 locates `train_gnn.py` and the level folder under
   `/kaggle/input` wherever they mounted; cell 4 trains with
   `--points 2500 --epochs 50 --batch-size 16 --workers 2` and
   streams the per-epoch val R² into the cell; cell 5 prints the
   results file.
4. Outputs land in `/kaggle/working/flight2_2500/`: `gnn_best.pt`
   (best-val checkpoint), `gnn_predictions.csv` (train + val),
   `gnn_results.txt`.

**Estimated GPU time (estimate, not a measurement):** 191 train steps
+ 35 validation steps per epoch; at roughly 0.15–0.35 s per step on a
T4-class GPU that is ~0.5–1.5 minutes per epoch, so **~0.5–1 GPU hour
for the full 50-epoch run**. The RESULT block's `wall_time_min`
replaces this estimate with the measured number. Against the ~30 GPU
hrs/week Kaggle ledger, this run is a small line.

## The one step that needs Ryan

The data is on REDFIVE (`D:\drivaernet-surrogate\data\level_2500`,
2.72 GB, self-contained). It has to become a private Kaggle dataset:

1. Copy `train_gnn.py` (from this package) next to the `level_2500`
   folder — one folder holding both, e.g. `flight2-gnn-2500/`
   containing `train_gnn.py` and `level_2500/`.
2. On kaggle.com: Datasets → New Dataset → upload that folder →
   name it `flight2-gnn-2500`, visibility **Private** → Create.

That's the whole step. Everything after it (notebook, GPU run,
reading the result) runs from this side.

## What comes back

The RESULT block from the run: **best validation R²** (the first
geometric-lane number, selected the same way as every other lane),
its epoch, train R² at that checkpoint, and measured wall time —
plus the checkpoint and per-car train/val predictions for the Flight
2 scatter plots. Context for reading the number when it lands:
Flight 1 validation scores were TabPFN 0.8123, GBDT 0.6357, MLP
0.3193. Whatever the GNN gets is a finding either way; the ladder
rungs above 2,500 and the tuning pass are later stairs, not this run.
