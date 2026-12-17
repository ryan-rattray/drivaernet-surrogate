# Flight 2: from-scratch GNN over point clouds

First training package for the point-cloud GNN surrogate (DrivAerNet Cd prediction).

- `train_gnn.py` — from-scratch PyTorch Geometric trainer (EdgeConv, k=16 graph as baked by the ladder builder, xyz + surface normals, target Cd). Trains on the train split, selects on validation R2. There is no test code path: the test split stays sealed until a finalist refits on train+val with a frozen config.
- `kaggle_run.ipynb` — Kaggle notebook that finds the script and a ladder level folder under /kaggle/input, trains, and prints the result block.
- `make_notebook.py` — generates `kaggle_run.ipynb`.
- `RUN-SHEET.md` — data format, architecture, Kaggle steps, and the smoke-test record.

Data: a ladder level folder is self-contained (split.csv, designs.csv, points/, edges/). Level sizes: 2,500 / 5,000 / 10,000 / 20,000 points per car. The level data is not in this repo; it is uploaded to Kaggle as a private dataset per run.

## Status (2026-12-17)

- The k=16 ladder is complete: validation R² 0.8097 (2,500 points), 0.8182 (5,000), 0.8405 (10,000), 0.8593 (20,000). The ladder rule gave no 30,000-point run: 20,000 beat 10,000 by +0.0188, under the +0.03 threshold.
- The k=32 ladder (same recipes, k the only variable) is in process: 10,000 complete at 0.8482; 5,000 complete at 0.8373 (epoch 36); 20,000 stopped by Kaggle's 12-hour session cap during epoch 34, best completed epoch 33 at 0.8491 (−0.0102 vs k=16, cap-truncated); the 2,500 rung and a k=8 rung at 10,000 are queued behind the 2026-12-18 quota reset.
- The GNN stays untuned by design, and its test set stays sealed. Its single test read comes after a train+val refit at 20,000 points, k=16, once the quota resets.
- Full results tables are in the main README; the run-by-run history is in the sprint's RUN-LOG.
