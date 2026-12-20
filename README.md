# DrivAerNet Surrogate
An experiment in surrogate CAE modeling: predicting a car's drag coefficient (Cd) from its shape.

The main event is a graph neural network built from scratch that reads a point cloud sampled from the car's surface and predicts Cd from geometry alone. A tabular lane (gradient boosting, a hand-built MLP, and the TabPFN foundation model) runs alongside it as the baseline to beat, on the same split.

Dataset:  DrivAerNet++ (Elrefaie et al., NeurIPS 2024), CC BY-NC 4.0
Split: 3,051 train / 555 validation / 559 test. Validation was the GNN's selection metric throughout the ladders; its test set stayed sealed until the single frozen test read at the end (test R² 0.8593, see the Flight 2 results).

## Stages and Status

My work is organized in Flights: themed stages of the experiment,
each with its own done criteria. This allows me to do cool things like play with surrogate modeling while not interfering with my family life.  

- **Flight 1:  The tabular surrogate (complete 2026-11-08).** Predict Cd from the design parameters with traditional ML and a tabular foundation model.  R² of predicted values vs ground truth is the chosen metric. The tabular lane was finished off at the Flight 2 boundary (2026-12-17): the two trained models got a tuning pass, then each champion was refit on train plus validation with its configuration frozen and read once on the test set (see the Flight 1 results below).

- **Flight 2: The geometric surrogate (complete 2026-12-19).**
-   A graph neural network built from scratch on the car geometry, predicting Cd from a surface point cloud on the same split.
-   Stair 1 (the data) is complete: the mesh archives holding the split designs are downloaded, and an inventory script verifies all 4,165 split designs are present in them.
-   Stair 2 (the point clouds) is complete: the STL meshes are converted into point clouds at four resolutions (2,500 / 5,000 / 10,000 / 20,000 points per car), each with a k=16 nearest-neighbor graph baked in. The mirror-resolution question raised at this stair was checked separately (see the Shapash Mirror Analysis section): mirror position accounts for about 3% of Cd importance in both tabular models, so the ladder keeps native sampling and no mirror-weighted variant is planned.
-   Stair 3 (the GNN): the k=16 ladder is complete at all four point levels (see the Flight 2 results below). The k=32 receptive-field ladder is also complete: 5,000 points 0.8373, 10,000 points 0.8482, the 20,000 point rung stopped by Kaggle's 12-hour session cap at epoch 33 (0.8491), and 2,500 points 0.8031 on the learning-rate retry described below. A k=8 rung at 10,000 points (0.8334) completes the three-point k curve at that resolution. The GNN's own test read is done: the sanity gate passed (validation 0.8584, inside the 0.8573–0.8613 band around the 0.8593 run of record), the model was refit on train plus validation (3,606 designs, 30 frozen epochs), and the single test read scored **R² 0.8593 on the 559 test designs**.

- **Flight 3: Serve it (built; deployment parked).** One of the surrogates behind a small API, containerized, so the repo can be cloned and run with one command. The FastAPI app in `serve/`, around the 20,000-point k=16 checkpoint, is built and verified locally: its predictions on three real validation designs match the Kaggle-recorded values to about 1e-8. The Dockerfile is written but has never been built; Docker is not installed on the build machine. Deployment is parked: Hugging Face now charges for Docker Spaces, and this project does not pay for hosting. Render's free tier is the leading candidate if deployment resumes; no host is chosen.

## Running Results
**Flight 1:  Tabular Models**

Gradient boosting and MLP were first run with default settings, in Flight 1. The tuning pass came later, at the Flight 2 boundary on 2026-12-17: each trained model was tuned on validation only, then the champion was refit on train plus validation with its configuration frozen and read exactly once on the test set.

TabPFN has test results already, as there is no training.   
| Contender | What it is | Train R² | Val R² | Test R² |
|---|---|---|---|---|
| Gradient boosting | the conventional tool, trained, at defaults | 0.9123343713333352 | 0.6356559013459231 | deferred |
| Gradient boosting, tuned | LightGBM, best of 70 configs (`src/tune_gbdt.py`) | 0.9451333713991966 | 0.6516332401663212 | 0.6865058809615159 |
| PyTorch MLP | hand-built network, trained, at defaults | 0.811007961730985 | 0.3193305738393898 | deferred |
| PyTorch MLP, tuned | hand-built network, best of 28 configs (`src/tune_mlp.py`) | 0.8726091384887695 | 0.6265963912010193 | 0.6431595683097839 |
| TabPFN | foundation model, context only, no training | NA (no training) | 0.8123367964963065 | 0.8185785487036595 |

- TabPFN beat both of the default-value trained traditional models on validation results, and neither tuned model catches it either: it still leads the tabular lane on test, 0.8186 against 0.6865 and 0.6432.
- Both of the trained traditional models overfit significantly at defaults.
- The hand-built PyTorch MLP with typical default settings was not at all competitive on this data. Tuning fixed most of that: 0.3193 to 0.6266 on validation. The two levers that did the work were standardizing the target (the defaults script does not) and early stopping with best-checkpoint restore.
- Tuning bought the gradient boosting model much less: 0.6357 to 0.6516 on validation, from light regularization and feature subsampling on near-default settings.
- Both tuned champions landed above their validation marks on the single boundary test read. The defaults models' own test reads stay deferred; the 0.6469 in `results/gbdt_results.txt` is an early headline read of the defaults GBDT and never fed a decision.

**Flight 2:  The GNN**

The network (CdGraphNet, in `flight2/train_gnn.py`) is an EdgeConv network built in PyTorch Geometric, with 67,457 parameters. Each car enters as a point cloud with its k=16 nearest-neighbor graph baked into the dataset files. Three EdgeConv layers take each point from 6 input numbers (position plus surface normal) through widths of 64 and 64 to 128. Global max and mean pooling then combine all the points into one 256-number description of the whole car, and a small head (256 to 64 to 1) turns that into the Cd prediction. Training runs on Kaggle; throughout the ladders the GNN's test set was never touched: it was scored exactly once, in the frozen test read at the end.

| Point cloud | Learning rate | Validation R² |
|---|---|---|
| 2,500 points | 1e-3 | 0.8097 |
| 5,000 points | 3e-4 | 0.8182 |
| 10,000 points | 3e-4 | 0.8405 |
| 20,000 points | 3e-4 | 0.8593 |

**The single test read (2026-12-19).** With the ladders complete, the 20,000-point k=16 configuration was frozen and taken through the same boundary protocol as the tabular champions. First a sanity gate: an unmodified trainer run at 20,000 points, k=16, learning rate 3e-4 had to reproduce the run of record's validation R² of 0.8593 within 0.002. It scored 0.8584 at epoch 28, inside the band; gate passed. Only then was the model refit on train plus validation (3,606 designs) for 30 frozen epochs and read exactly once on the test set: **test R² 0.8593 on 559 designs**.

**Final test reads, all lanes (each scored exactly once, configurations frozen):**

| Contender | Test R² |
|---|---|
| GNN (20,000 points, k=16, refit on train + validation) | 0.8593 |
| TabPFN (foundation model, no training) | 0.8186 |
| Gradient boosting, tuned (LightGBM) | 0.6865 |
| PyTorch MLP, tuned | 0.6432 |

The GNN is the only model above TabPFN, on test as on validation: reading the car's geometry directly beat every model that only saw the design parameters.

![Validation R2 curves for the four k=16 runs](results/val-r2-curves.png)
*Validation R² over the 50 epochs, all four k=16 runs. The small clouds peak early; the 20,000 point run peaks latest and highest.*

The 5,000 point model sits ahead of the TabPFN validation mark (0.8123) in the Flight 1 table. The lesson that run taught: at a learning rate of 1e-3, the 5,000 point run flatlined completely, and dropping the rate to 3e-4 fixed it. Learning rate is a per-point-count setting in this project, not a constant.

The 10,000 point run finished all 50 epochs on 2026-12-14 in about 3 hours 15 minutes, and peaked late: its best validation R² of 0.8405 arrived at epoch 42, where the smaller runs had peaked near epoch 21.

The 20,000 point run completed the ladder, with its best validation R² of 0.8593 at epoch 30. The ladder rule then decided: 20,000 beat 10,000 by +0.0188, under the +0.03 threshold, so there is no 30,000 point run. The GNN itself stays untuned, by design: the ladder is a controlled experiment with one variable at a time, and the tuning effort went to the tabular baselines instead.

![Predicted against actual Cd, 20,000 point model, validation split](results/pred-vs-actual-20000.png)
*Predicted against actual Cd on the validation split, 20,000 point model (validation R² 0.859).*

**The k=32 ladder.** The follow-up question was about receptive field: k is not just a neighbor count, it is how much of the car's surface each point sees, so at fixed k a denser cloud makes each point's patch smaller. The second ladder holds everything else constant and changes only k, 16 to 32.

![Surface coverage of one point's receptive field by resolution and layer](results/receptive-field-coverage.png)
*How much of the car one point on the hood can see after each EdgeConv layer, by resolution (k=16). More points at the same k means each point's patch of the surface gets smaller.*

| Point cloud | k=32 validation R² | vs k=16 |
|---|---|---|
| 2,500 points | 0.8031 at epoch 21 (complete, learning rate 3e-4) | −0.0066 |
| 5,000 points | 0.8373 at epoch 36 (complete) | +0.0191 |
| 10,000 points | 0.8482 at epoch 34 (complete) | +0.0077 |
| 20,000 points | 0.8491 at epoch 33 (stopped by session cap) | −0.0102 |

The 5,000 point run completed on 2026-12-17, best 0.8373 at epoch 36. The 20,000 point run ended the same day when Kaggle's 12-hour session cap stopped it during epoch 34; its best completed epoch was 33 at 0.8491, and the trainer's best-validation checkpoint is the result. That is a cap-truncated run, not a completed 50-epoch one, so its comparison against k=16 carries that caveat. The 2,500 point rung taught the learning-rate lesson again: at k=32 with the rung's original learning rate of 1e-3 it did not learn at all (best validation R² −0.0048), the same flatline signature as the earlier 5,000-point failure. Retried at 3e-4 under the December protocol: a 6-epoch test arm first (validation R² 0.7492, learned), then the full 50 epochs. It completed at 0.8031 at epoch 21, a near-tie with k=16's 0.8097, with the caveat that the k comparison at this rung carries the learning-rate difference (k=16 at 1e-3, k=32 at 3e-4). A k=8 rung at 10,000 points completed at 0.8334 at epoch 22, so the k curve at 10,000 points reads k=8 0.8334, k=16 0.8405, k=32 0.8482: monotone in k, with small deltas. No k=8 run at 20,000 points was run.

**Close-out (2026-12-19).** The full finish is complete. The k=16 and k=32 ladders are done, every finalist has taken its frozen test read (the tabular champions on 2026-12-17, the GNN on 2026-12-19, test R² 0.8593, the headline number above), this README is current, and Flight 3 serving is built and verified locally. Deployment stays parked at the author's word: no host is chosen and nothing here pays for hosting.

## The Film

"GNN Forward Pass in Intuitive 3D" is a 5:36 explainer film that animates one forward pass of the trained network end to end. A car becomes a point cloud, the cloud becomes a kNN graph, the EdgeConv layers build each point's description out of its neighbors, pooling squeezes the whole car into 256 numbers, and the head turns those into a prediction. On the hero car the film follows, the model says 0.294 against a true Cd of 0.297. The final 1080p film is attached to the [film-v1 release](https://github.com/ryan-rattray/drivaernet-surrogate/releases/tag/film-v1).

## Shapash Mirror Analysis

A side analysis asked whether mirror position matters enough to justify
mirror-weighted point-cloud sampling in Flight 2. Shapley-value
contributions (SHAP, presented with Shapash) were computed for LightGBM
and for the licensed TabPFN, both over all 559 test cars. The three
mirror parameters rank 16, 17, and 19 of 23, with a combined importance
share of 3.01% in each model. Verdict: mirror positioning is a
negligible contributor to Cd in this dataset, so Flight 2 keeps native
sampling. Full method, scripts, and figures: [shapash/](shapash/).

![LightGBM vs licensed TabPFN importance, mirrors highlighted](shapash/results/mirror_importance_highlight_tabpfn35.png)

## The Motivation
As a CAE engineer, I have developed a fascination for incorporating machine learning surrogate models for FEA simulations.  This project is largely to develop the skills required to do so.  I have also recently begun to use tabular foundation models in my predictive work, so it seemed like a natural progression to merge them into surrogate modeling.

## Considered Model Families
Surrogate modeling for CAE can take on two forms:  traditional predictions from tabularized design parameters, or specialized deep learning surrogates trained on the CAD geometry itself.  This project aims to compare the traditional with the deep.  The model families considered:

1.  Gradient Boosted Decision Trees
    - LightGBM
2.  Feed-Forward Neural Network
    - Hand-built Multilayer Perceptron (PyTorch)
3.  Tabular Foundation Models
    - TabPFN
4.  Graph Neural Network
    - CdGraphNet, an EdgeConv network over the point cloud's kNN graph, designed in Flight 2

## The Data

DrivAerNet++ (Elrefaie et al., NeurIPS 2024), released under CC BY-NC 4.0.
The tabular lane uses 4,165 parametric designs: 23 design parameters per
design, with the categorical choices carried in the design ID string rather
than in extra columns. Drag coefficient (Cd) ranges from 0.200 to 0.320.
This repository distributes no dataset files, apart from the six sample cars bundled under `serve/samples/` so the Flight 3 demo can run; the data must be obtained
from the original sources.

The 3D meshes come from the companion Harvard Dataverse dataset,
"DrivAerNet++: 3D Meshes," delivered through Globus. The authors'
split contains only smooth-underbody designs, so only seven of the
fifteen archives hold split designs (about 360 GB). The meshes live
on a local drive and are not distributed here; sampled point clouds
under data/points/ are gitignored.

![One car as the full mesh and at the four point counts](results/render_grid.png)
*One car at every point count: the full mesh, then the 20,000, 10,000, 5,000, and 2,500 point clouds the ladder trains on.*

Original project and dataset: [DrivAerNet++ official repository](https://github.com/Mohamedelrefaie/DrivAerNet)


### Getting the data

1. Download the drag-values file, `DrivAerNetPlusPlus_Cd_8k_Updated.csv`
   (linked as "Drag Values" in the Performance Data section of the
   DrivAerNet++ README), and save it into `data/raw/` under that name.
   Its columns are `ID` and `Drag_Value`.
2. Download the design-parameters file, `DrivAerNet_ParametricData.csv`,
   from the Hugging Face dataset MoElrefaie/DrivAerNet (you will need to
   accept the dataset conditions there), and save it into `data/raw/`
   under that name. The same file is also available individually from the
   dataset's Harvard Dataverse page. Its design-ID column is `Experiment`.
3. Run `src/check_data.py` from the repo root. It joins the two files on
   the design ID (`Experiment` in the parameters file, `ID` in the drag
   file), verifies the merge design-for-design, and writes
   `data/designs.csv` plus `results/data_check.txt`. Then run
   `src/make_split.py` to build `data/split.csv`.

`data/raw/` and `data/designs.csv` are gitignored: the authors' data
stays local, and the committed `data/split.csv` is the split contract.

## Setup

Python from python.org, with a per-project `.venv` and pip (no conda).
Create and activate the venv, then install the pinned environment:

```
pip install -r requirements.txt
```

The direct installs are LightGBM, PyTorch, scikit-learn, pandas, and
NumPy, plus pytest for the test suite. The remaining lines in
`requirements.txt` are their dependencies, pinned so the environment
reproduces exactly.

TabPFN is deliberately not in `requirements.txt`: `src/run_tabpfn.py`
runs on Kaggle, so a Pylance warning that the `tabpfn` import cannot be
resolved locally is expected; see How to Run.


## The train/val/test Split

The authors' published split is used for each model:
- 3,051 train
- 555 validation
- 559 test designs
- 4,165 total

The split is saved as design IDs in `data/split.csv`. The same split is inherited unchanged by the later flights.

## Repo Layout

```
drivaernet-surrogate/
├── README.md
├── .gitignore
├── requirements.txt       (the pinned environment; see Setup)
├── data/
│   ├── designs.csv          (not distributed; see The Data)
│   ├── split.csv            (the authors' published train/val/test split)
│   ├── points/              (sampled point clouds; gitignored, built by sample_one.py)
│   └── level_*/             (the point-cloud ladder, graphs baked in; gitignored)
├── flight2/
│   ├── train_gnn.py         (CdGraphNet, the EdgeConv GNN trainer; runs on Kaggle)
│   ├── kaggle_run.ipynb     (the Kaggle notebook that runs the trainer)
│   ├── make_notebook.py     (generates kaggle_run.ipynb)
│   ├── RUN-SHEET.md         (run settings, including the per-level learning rates)
│   └── README.md
├── results/
│   ├── comparison.md        (the comparison table, built by compare_results.py)
│   ├── data_check.txt
│   ├── dataset_summary_*.txt (per-level build verification: all 4,165 designs built, none missing)
│   ├── first_car_points.png (the first split car as a 5,000-point cloud)
│   ├── gbdt_results.txt
│   ├── mesh_inventory.txt   (which split designs the mesh archives hold)
│   ├── mlp_results.txt
│   ├── render_full_surface.png
│   ├── render_grid.png      (one car at every point count, plus the full mesh)
│   ├── render_mirror_zoom.png
│   ├── render_points_2.5k.png
│   ├── render_points_5k.png
│   ├── render_points_10k.png
│   ├── render_points_20k.png
│   ├── pred-vs-actual-20000.png (predicted against actual Cd, 20,000 point model)
│   ├── receptive-field-coverage.png (one point's surface coverage by resolution and layer)
│   ├── val-r2-curves.png      (validation R² curves, the four k=16 runs)
│   ├── sample_*.png          (one sampled car per level and split, 12 renders)
│   ├── gbdt_tuning.csv, mlp_tuning.csv  (the tuning sweeps, per config)
│   ├── gbdt_tuned_results.txt, mlp_tuned_results.txt  (the tuned champions)
│   ├── gbdt_final_test.txt, mlp_final_test.txt  (the boundary test reads, 2026-12-17)
│   └── tabpfn_results.txt
├── serve/                   (Flight 3: the 20,000-point k=16 GNN behind an API)
│   ├── README.md            (the API, its inputs, and how it was verified)
│   ├── app.py               (FastAPI: /health, /predict, /samples, /predict_sample)
│   ├── model.py             (loads the checkpoint; CdGraphNet imported from flight2/train_gnn.py)
│   ├── verify.py            (checks served predictions against the recorded validation values)
│   ├── checkpoint/          (gnn_best.pt, the best-validation checkpoint)
│   ├── samples/             (validation designs served by /predict_sample)
│   ├── requirements.txt
│   └── Dockerfile
├── shapash/                 (mirror-importance analysis; see shapash/README.md)
│   ├── README.md            (the question, the method, the verdict)
│   ├── common_local.py      (shared loading for the local table + authors' split)
│   ├── run_lightgbm_shapash.py, run_tabpfn_shapash.py
│   ├── tabpfn_shap_kaggle.py, tabpfn35_shap_kaggle.py  (Kaggle explanation runs)
│   ├── compare_importance.py, compare_tabpfn35.py, mirror_and_autopsy.py
│   ├── make_visuals_tabpfn35.py, run_monitor_app.py, screenshot_monitor.py
│   └── results/             (importance tables, contributions, figures, Monitor captures)
├── src/
│   ├── common.py                  (shared loading: the 23 features, the split, the leak guard)
│   ├── check_data.py              (verifies the joined table; writes results/data_check.txt)
│   ├── make_split.py              (builds data/split.csv)
│   ├── train_gbdt_defaults.py     (LightGBM at default settings; validation only)
│   ├── train_mlp_defaults.py      (hand-built PyTorch MLP at defaults; validation only)
│   ├── tune_gbdt.py               (the GBDT tuning sweep; validation only)
│   ├── tune_mlp.py                (the MLP tuning sweep; validation only)
│   ├── run_tabpfn.py              (TabPFN: runs on Kaggle, not in the local venv)
│   ├── compare_results.py         (builds results/comparison.md from the results files)
│   ├── check_mesh_download.py     (inventories the mesh archives against the split)
│   ├── build_dataset.py           (builds the point-cloud ladder from the STL meshes; resumable)
│   ├── sample_one.py              (samples one split car's STL into a 5,000-point cloud, plus a picture)
│   ├── sample_rehearsal.py        (throwaway rehearsal of the sampling mechanism on a non-split car)
│   └── render_ladder.py           (renders one car at several point counts, side by side)
└── tests/
    └── test_split_integrity.py    (split counts, disjointness, and the results-file rules)
```


## How to Run

From the repo root, with the `.venv` active, one script per step, in
stair order:

- `python src/check_data.py`: verify the joined table; writes `results/data_check.txt`
- `python src/make_split.py`: build `data/split.csv` from the authors' published split
- `python src/train_gbdt_defaults.py`: LightGBM at default settings; validation only
- `python src/train_mlp_defaults.py`: hand-built PyTorch MLP at defaults; validation only
- `python src/tune_gbdt.py`: the GBDT tuning sweep; writes `results/gbdt_tuning.csv` and `results/gbdt_tuned_results.txt`
- `python src/tune_mlp.py`: the MLP tuning sweep; writes `results/mlp_tuning.csv` and `results/mlp_tuned_results.txt`
- `src/run_tabpfn.py`: TabPFN; runs on Kaggle, not in the local venv (the Pylance "tabpfn could not be resolved" warning locally is expected)
- `python src/compare_results.py`: build `results/comparison.md` from the results files
- `python -m pytest`: split integrity and results-file rules (3 tests)
- `python src/check_mesh_download.py`: inventory the mesh archives against the split; writes results/mesh_inventory.txt
- `python src/sample_one.py`: sample one split car into data/points/ and render results/first_car_points.png
- `flight2/train_gnn.py`: the GNN trainer; runs on Kaggle against the ladder datasets, not in the local venv (see flight2/RUN-SHEET.md)


## Ground Rules
- Validation is the selection metric. Test never feeds a decision for a trained model; the trained contenders' test reads are deferred to the later decision comparison.
- TabPFN is exempt from deferral: it does not train or tune, so its test read has no feedback loop.
- When tuning happens later, the champion refits on train plus validation with its configuration frozen before any test read.
- Status against these rules: the tabular champions took their boundary test reads on 2026-12-17, exactly by the third rule. The GNN took its single read on 2026-12-19, exactly by the same rule: sanity gate passed, refit on train plus validation with the configuration frozen, one read: test R² 0.8593. No test score has ever fed a decision in this project.

## Tuning

No tuning in Flight 1, by design. Flight 1 compares the three tabular models at their default settings. The tuning pass ran at the Flight 2 boundary, on 2026-12-17: the trained tabular contenders got tuned versions in separate files (`src/tune_gbdt.py`, `src/tune_mlp.py`), selection on validation only, and their champions took the boundary test reads in the Flight 1 table above. The GNN was not tuned: its ladders change one variable at a time, and that discipline is worth more than a tuned headline number.

## Credit

The dataset is **DrivAerNet++** (Elrefaie et al., NeurIPS 2024), a large-scale
dataset of parametric car designs with CFD-computed drag coefficients,
released under the CC BY-NC 4.0 license. This repository distributes no
dataset files, apart from the six sample cars under `serve/samples/`; the data must be obtained from the original source.

- Paper: Elrefaie, M., et al. "DrivAerNet++: A Large-Scale Multimodal Car
  Dataset with Computational Fluid Dynamics Simulations and Deep Learning
  Benchmarks." NeurIPS 2024, Datasets and Benchmarks Track.
  arXiv:2406.09624, https://arxiv.org/abs/2406.09624
- Official repository: https://github.com/Mohamedelrefaie/DrivAerNet

TabPFN is the tabular foundation model developed by Prior Labs; in this
project it was run on Kaggle. The trained models were built with LightGBM
and PyTorch, with scikit-learn for scoring.


