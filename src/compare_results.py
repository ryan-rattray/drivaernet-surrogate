# src/compare_results.py — build results/comparison.md from the results files

import re
import sys
import textwrap

# Defaults rows: (results file, display name, what it is, note appended to a
# test score). The defaults GBDT is the one trained contender whose defaults
# file carries a test score — the single early headline read, which never fed
# a decision — so its row carries that label next to the number.
DEFAULTS = [
    ("results/gbdt_results.txt", "Gradient boosting", "the conventional tool, trained",
     "(single early headline read; never fed a decision)"),
    ("results/mlp_results.txt", "PyTorch MLP", "hand-built network, trained", None),
    ("results/tabpfn_results.txt", "TabPFN", "foundation model, context only, no training", None),
]

# Tuned rows: (tuned results file, boundary final-test file, display name,
# what it is before the config count). Train and val come from the tuned
# file; the test score comes from the final-test file, whose sanity gate
# re-derived the tuned val score before the test split was touched. The
# config count ("best of N configs") is parsed from the tuned file's config
# line, and the boundary date from the final-test files.
TUNED = [
    ("results/gbdt_tuned_results.txt", "results/gbdt_final_test.txt",
     "Gradient boosting, tuned", "LightGBM"),
    ("results/mlp_tuned_results.txt", "results/mlp_final_test.txt",
     "PyTorch MLP, tuned", "hand-built network"),
]

TABPFN_RESULTS = "results/tabpfn_results.txt"

HEADER = "| Contender | What it is | Train R² | Val R² | Test R² |"
DIVIDER = "|---|---|---|---|---|"


def read_text(path):
    try:
        return open(path).read()
    except FileNotFoundError:
        sys.exit(f"Missing results file: {path} — run that contender's stair first.")


def read_score(path, key, required=True):
    """
    Return the raw text after '<key>:' in a results file (None if absent
    and not required).
    """
    for line in read_text(path).splitlines():
        if line.startswith(key):
            return line.split(":", 1)[1].strip()
    if required:
        sys.exit(f"No {key} line in {path} — the file is malformed.")
    return None


def read_pattern(path, pattern, what):
    """Return the first regex match in a results file, or fail loudly."""
    match = re.search(pattern, read_text(path))
    if match is None:
        sys.exit(f"No {what} in {path} — the file is malformed.")
    return match.group(1)


def defaults_row(path, name, what, test_note):
    train_raw = read_score(path, "train_r2:", required=False)
    val_raw = read_score(path, "val_r2:")
    test_raw = read_score(path, "test_r2:", required=False)
    if train_raw is None:
        train_cell = "— (no training)"  # TabPFN never trains, so it has no train score
    else:
        float(train_raw)
        train_cell = train_raw
    float(val_raw)  # the val value must parse; the table carries the file's own digits
    if test_raw is None:
        test_cell = "deferred"  # trained contender: test read waits for the decision comparison
    else:
        float(test_raw)
        test_cell = test_raw if test_note is None else f"{test_raw} {test_note}"
    row = f"| {name} | {what} | {train_cell} | {val_raw} | {test_cell} |"
    return row, test_raw


def tuned_row(tuned_path, final_path, name, what_base):
    train_raw = read_score(tuned_path, "train_r2:")
    val_raw = read_score(tuned_path, "val_r2:")
    float(train_raw)
    float(val_raw)
    # The final-test file's sanity gate must have reproduced this exact val
    # score before its test read; a mismatch means the files disagree and
    # the table would be wrong.
    gate_val = read_pattern(final_path, r"val_r2 reproduced: (\S+)", "sanity-gate val_r2")
    if gate_val != val_raw:
        sys.exit(
            f"Val mismatch: {final_path} gate reproduced {gate_val}, "
            f"but {tuned_path} records {val_raw}."
        )
    test_raw = read_score(final_path, "test_r2:")
    float(test_raw)
    count = read_pattern(tuned_path, r"best of (\d+)", "config count")
    what = f"{what_base}, best of {count} configs"
    row = f"| {name} | {what} | {train_raw} | {val_raw} | {test_raw} |"
    return row, test_raw


default_rows = []
test_scores = {}  # display name -> raw test score, for the leader check below
for path, name, what, test_note in DEFAULTS:
    row, test_raw = defaults_row(path, name, what, test_note)
    default_rows.append(row)
    if test_raw is not None:
        test_scores[name] = test_raw

tuned_rows = []
dates = []
for tuned_path, final_path, name, what_base in TUNED:
    row, test_raw = tuned_row(tuned_path, final_path, name, what_base)
    tuned_rows.append(row)
    test_scores[name] = test_raw
    dates.append(read_score(final_path, "date:"))
if len(set(dates)) != 1:
    sys.exit(f"Boundary test files disagree on the date: {dates} — refusing to date the table.")
boundary_date = dates[0]

intro = (
    f"Tuned champions and the boundary test reads ({boundary_date}; tuned on validation "
    "only, refit on train+val with the configuration frozen, test read exactly once):"
)

# The closing line names TabPFN as the tabular lane's test leader; refuse to
# print it if the files ever stop backing it up.
tabpfn_test = read_score(TABPFN_RESULTS, "test_r2:")
if test_scores.get("TabPFN") != tabpfn_test:
    sys.exit("TabPFN test score changed between reads — refusing to build the table.")
best_test = max(float(score) for score in test_scores.values())
if float(tabpfn_test) != best_test:
    sys.exit(
        f"TabPFN test R² {tabpfn_test} is no longer the tabular best "
        f"({best_test}) — the closing line would be wrong."
    )
closing = (
    f"TabPFN still leads the tabular lane on test ({float(tabpfn_test):.4f}). "
    "The GNN's test read is still to come, after its train+val refit at "
    "20,000 points, k=16."
)

lines = [
    "# Flight 1 — comparison (one shared split; val = selection basis)",
    "",
    "Defaults, as run in Flight 1:",
    "",
    HEADER,
    DIVIDER,
    *default_rows,
    "",
    *textwrap.wrap(intro, width=80),
    "",
    HEADER,
    DIVIDER,
    *tuned_rows,
    "",
    *textwrap.wrap(closing, width=80),
]
document = "\n".join(lines) + "\n"

with open("results/comparison.md", "w", encoding="utf-8") as f:
    f.write(document)

print(document, end="")
print("Now the human checkpoint: open each results file and confirm each")
print("table entry against its source, digit for digit.")
