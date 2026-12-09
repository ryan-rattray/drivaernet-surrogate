import json
from pathlib import Path


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": src}


cells = [
    md('''# Flight 2 \u2014 first GNN training run (2,500-point level)

Trains the from-scratch EdgeConv GNN on the DrivAerNet point clouds:
geometry in, Cd out, Flight 1 split, **validation R2 is the selection
metric, test stays sealed** (the training script has no test code path).

Before running: attach the private dataset that holds `train_gnn.py`
and the `level_2500` folder, and set the accelerator to **GPU**
(Settings \u2192 Accelerator \u2192 GPU; the run uses one GPU).
Then Run All.'''),
    code('''import sys
from pathlib import Path

# Find the training script and the level folder wherever the attached
# dataset mounted them under /kaggle/input.
INPUT = Path("/kaggle/input")
scripts = list(INPUT.rglob("train_gnn.py"))
levels = [p.parent for p in INPUT.rglob("split.csv")
          if (p.parent / "points").is_dir() and (p.parent / "edges").is_dir()
          and (p.parent / "designs.csv").exists()]
assert scripts, "train_gnn.py not found under /kaggle/input - is the dataset attached?"
assert levels, "No level folder (points/ + edges/ + split.csv + designs.csv) under /kaggle/input."
SCRIPT = scripts[0]
DATA_DIR = levels[0]
print("script:  ", SCRIPT)
print("data dir:", DATA_DIR)
print("points files:", len(list((DATA_DIR / "points").glob("*.npy"))))'''),
    code('''import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
try:
    import torch_geometric
    print("torch_geometric:", torch_geometric.__version__)
except ImportError:
    raise SystemExit("torch_geometric missing - enable Internet in Settings "
                     "and run: pip install torch_geometric")'''),
    code('''import subprocess, sys

OUT_DIR = "/kaggle/working/flight2_2500"
cmd = [sys.executable, str(SCRIPT),
       "--data-dir", str(DATA_DIR),
       "--points", "2500",
       "--epochs", "50",
       "--batch-size", "16",
       "--workers", "2",
       "--out-dir", OUT_DIR]
print("Running:", " ".join(cmd))
proc = subprocess.run(cmd)  # output streams into this cell
assert proc.returncode == 0, "training exited with code " + str(proc.returncode)'''),
    code('''from pathlib import Path
out = Path("/kaggle/working/flight2_2500")
print((out / "gnn_results.txt").read_text())
print("Output files (downloadable from the notebook Output tab):")
for f in sorted(out.iterdir()):
    print(" -", f.name, f"({f.stat().st_size / 1e6:.2f} MB)")'''),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
Path("kaggle_run.ipynb").write_text(json.dumps(nb, indent=1),
                                    encoding="utf-8")
print("notebook written:", Path("kaggle_run.ipynb").stat().st_size, "bytes")
