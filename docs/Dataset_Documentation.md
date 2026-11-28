# Dataset Documentation

## Synthetic data policy

This project uses reproducible synthetic datasets to demonstrate the assigned methods. No external data source is required. The data generator uses a fixed NumPy random seed and writes reusable CSV files to `data/raw/`.

Run:

```powershell
python python_codes/data_setup.py
```

The variable definitions are recorded in [DATA_DICTIONARY.md](../DATA_DICTIONARY.md). Synthetic rows are not claims about real people or real organizations.

## Reproducibility

All scripts derive the project root from `project_utils.py`, so they work when launched from the project root or directly from VS Code. The scripts create output directories automatically.
