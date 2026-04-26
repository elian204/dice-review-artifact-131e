# External Datasets

Large event logs are intentionally not tracked in this repository. To reproduce
paper-scale experiments, place CSV files under this directory using the same
layout expected by `dice_cli.py`, for example:

```text
Datasets/
  bpi/
    bpi_2012.csv
  pr/
    pr-3-11-1151-A48_m37_l3_noise.csv
```

CSV files must include at least these columns:

```text
case:concept:name,concept:name
```

The bundled `sample_data/sample_log.csv` is a tiny smoke-test dataset for the
CLI and demonstration notebook; it is not intended for evaluation.
