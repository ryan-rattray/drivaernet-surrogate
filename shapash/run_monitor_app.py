"""Launch the real Shapash SmartApp (Monitor) for one model, for screenshots.

Usage: venv/bin/python src/run_monitor_app.py [lightgbm|tabpfn35] [port]

Compiles the SmartExplainer exactly as the November runs did
(run_lightgbm_shapash.py / make_visuals_tabpfn35.py), starts
xpl.run_app(...) and stays alive until killed.
"""
import sys
import time

import numpy as np
import pandas as pd

WHICH = sys.argv[1] if len(sys.argv) > 1 else "lightgbm"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8051

from common_local import CD_COL, FEATURES, ID_COL, load_frames

if WHICH == "lightgbm":
    from lightgbm import LGBMRegressor, early_stopping
    from sklearn.metrics import r2_score

    train_df, val_df, test_df = load_frames()
    model = LGBMRegressor(n_estimators=500, learning_rate=0.05,
                          random_state=42, verbose=-1)
    model.fit(train_df[FEATURES], train_df[CD_COL],
              eval_X=val_df[FEATURES], eval_y=val_df[CD_COL],
              callbacks=[early_stopping(50)])
    print(f"Trees used: {model.best_iteration_} of 500", flush=True)
    print(f"test R2: "
          f"{r2_score(test_df[CD_COL], model.predict(test_df[FEATURES])):.4f}",
          flush=True)

    from shapash import SmartExplainer

    X_test = test_df[FEATURES]
    pred = model.predict(X_test)
    xpl = SmartExplainer(model=model)
    xpl.compile(x=X_test, y_pred=pd.Series(pred, index=X_test.index),
                y_target=test_df[CD_COL])
    TITLE = "DrivAerNet Cd - LightGBM (Flight 1)"

elif WHICH == "tabpfn35":
    # Same compile as make_visuals_tabpfn35.py: precomputed Kaggle
    # contributions for the licensed TabPFN over all 559 test cars.
    contrib_in = pd.read_csv("kaggle_pkg35/outputs/contributions_tabpfn35.csv")
    preds_in = pd.read_csv("kaggle_pkg35/outputs/test_predictions_tabpfn35.csv")
    progress = dict(line.split(": ") for line in
                    open("kaggle_pkg35/outputs/tabpfn35_progress.txt")
                    .read().splitlines())
    BASE_VALUE = float(progress["base_value"])
    print(f"Precomputed contributions: {contrib_in.shape}, base {BASE_VALUE}",
          flush=True)
    assert len(contrib_in) == 559, "expected all 559 test cars"

    _, _, test_df = load_frames()
    by_id = test_df.set_index(ID_COL)
    ids = contrib_in[ID_COL].tolist()
    assert set(ids) == set(test_df[ID_COL]), "contribution ids != test ids"
    X_sub = by_id.loc[ids, FEATURES].reset_index(drop=True)
    pred_map = preds_in.set_index(ID_COL)["y_pred_tabpfn"]
    y_pred = pd.Series([pred_map[i] for i in ids])
    y_true = pd.Series([by_id.loc[i, CD_COL] for i in ids])
    contrib = contrib_in[FEATURES].reset_index(drop=True)

    recon = BASE_VALUE + contrib.sum(axis=1).to_numpy()
    recon_err = np.abs(recon - y_pred.to_numpy()).max()
    print(f"Reconstruction check, max err: {recon_err:.2e}", flush=True)
    assert recon_err < 1e-9, "contributions do not reproduce the predictions"

    from shapash.backend.base_backend import BaseBackend

    class PrecomputedBackend(BaseBackend):
        """Returns externally computed contributions; no explainer is run."""

        column_aggregation = "sum"
        name = "precomputed"

        def __init__(self, model, contributions, base_value):
            super().__init__(model, None)
            self._contributions = contributions
            self._base_value = base_value

        def run_explainer(self, x):
            vals = self._contributions.iloc[:len(x)].to_numpy()
            return {"contributions": vals,
                    "base_values": np.full(len(x), self._base_value)}

    from tabpfn import TabPFNRegressor  # the real model class, unfitted stub
    from shapash import SmartExplainer

    model_stub = TabPFNRegressor()
    backend = PrecomputedBackend(model_stub, contrib, BASE_VALUE)
    xpl = SmartExplainer(model=model_stub, backend=backend)
    xpl.compile(x=X_sub, y_pred=y_pred, y_target=y_true)
    TITLE = "DrivAerNet Cd - Licensed TabPFN 3.5"

else:
    raise SystemExit(f"unknown model: {WHICH}")

print("Shapash compiled:", xpl.explainer.contributions.shape, flush=True)
app = xpl.run_app(port=PORT, host="127.0.0.1", title_story=TITLE)
print(f"APP RUNNING on port {PORT}", flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    app.kill()
