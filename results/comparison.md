# Flight 1 — comparison (one shared split; val = selection basis)

Defaults, as run in Flight 1:

| Contender | What it is | Train R² | Val R² | Test R² |
|---|---|---|---|---|
| Gradient boosting | the conventional tool, trained | 0.9123343713333352 | 0.6356559013459231 | 0.6469 (single early headline read; never fed a decision) |
| PyTorch MLP | hand-built network, trained | 0.811007961730985 | 0.3193305738393898 | deferred |
| TabPFN | foundation model, context only, no training | — (no training) | 0.8123367964963065 | 0.8185785487036595 |

Tuned champions and the boundary test reads (2026-12-17; tuned on validation
only, refit on train+val with the configuration frozen, test read exactly once):

| Contender | What it is | Train R² | Val R² | Test R² |
|---|---|---|---|---|
| Gradient boosting, tuned | LightGBM, best of 70 configs | 0.9451333713991966 | 0.6516332401663212 | 0.6865058809615159 |
| PyTorch MLP, tuned | hand-built network, best of 28 configs | 0.8726091384887695 | 0.6265963912010193 | 0.6431595683097839 |

TabPFN still leads the tabular lane on test (0.8186). The GNN's test read is
still to come, after its train+val refit at 20,000 points, k=16.
