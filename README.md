# DICE

DICE is an implementation of dynamic window-based conformance checking for
event logs and Petri net process models. The repository is prepared for review:
the runnable code is in the repository root, generated artifacts are ignored,
and large datasets are excluded from git.

## Repository Layout

```text
.
|-- dice_cli.py                 # Command-line runner
|-- dice.ipynb                  # Small demonstration notebook
|-- conformance_checking.py     # Core conformance checking routines
|-- conformance_experiments.py  # Experiment orchestration helpers
|-- core_algorithm.py           # Window-summary utilities and core workflow
|-- data_processing.py          # Event-log loading, filtering, and splitting
|-- model_utils.py              # Petri net construction and conversion helpers
|-- petri_net_classes.py        # Petri net data structures
|-- sample_data/                # Tiny runnable sample log
`-- Datasets/README.md          # Instructions for external datasets
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On systems where `python` points to Python 3, `python` can be used instead of
`python3`.

## Quick Smoke Test

The default CLI command uses `sample_data/sample_log.csv` and a small parameter
set designed to run quickly:

```bash
python3 dice_cli.py --output-dir runs/demo
```

The command prints the resolved dataset path, train/test statistics, and a
short completion summary. Output artifacts are written under `runs/`, which is
ignored by git.

## Running With External Logs

Place large logs under `Datasets/` as described in
`Datasets/README.md`. Then pass the dataset path explicitly:

```bash
python3 dice_cli.py \
  --data-path Datasets \
  --subfolder bpi \
  --df-name bpi_2012.csv \
  --n-train-traces 10 \
  --n-test-traces 100 \
  --window-lengths 15 \
  --use-heuristics \
  --output-dir runs/bpi2012
```

Input CSVs must contain `case:concept:name` and `concept:name` columns. Extra
columns are ignored by the preprocessing step.

## Notebook

`dice.ipynb` mirrors the smoke-test workflow in a notebook format. It uses the
bundled sample log, has no local absolute paths, and contains no saved outputs.

## Variation Files

`dice_cli.py` accepts a JSON list of per-run parameter overrides:

```json
[
  {"window_lengths_lst": [4], "use_memo": false},
  {"window_lengths_lst": [6], "use_memo": true, "nonsync_density_tolerance": 0.05}
]
```

Run with:

```bash
python3 dice_cli.py --variations-file variations.json --output-dir runs/variations
```

Each object is merged with the shared CLI arguments before execution.
