# Flight 2: from-scratch GNN over point clouds

First training package for the point-cloud GNN surrogate (DrivAerNet Cd prediction).

- `train_gnn.py` — from-scratch PyTorch Geometric trainer (EdgeConv, k=16 graph as baked by the ladder builder, xyz + surface normals, target Cd). Trains on the train split, selects on validation R2. There is no test code path: the test split stays sealed until a finalist refits on train+val with a frozen config.
- `kaggle_run.ipynb` — Kaggle notebook that finds the script and a ladder level folder under /kaggle/input, trains, and prints the result block.
- `make_notebook.py` — generates `kaggle_run.ipynb`.
- `RUN-SHEET.md` — data format, architecture, Kaggle steps, and the smoke-test record.

Data: a ladder level folder is self-contained (split.csv, designs.csv, points/, edges/). Level sizes: 2,500 / 5,000 / 10,000 / 20,000 points per car. The level data is not in this repo; it is uploaded to Kaggle as a private dataset per run.
