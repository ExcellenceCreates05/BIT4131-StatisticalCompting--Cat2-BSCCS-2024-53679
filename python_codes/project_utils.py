"""Shared paths and output helpers for the BIT 4131 project."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FIGURES_DIR = DATA_DIR / "figures"
TABLES_DIR = DATA_DIR / "tables"


def prepare_directories() -> None:
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def save_figure(filename: str, figure=None) -> Path:
    prepare_directories()
    path = FIGURES_DIR / filename
    target = figure if figure is not None else plt.gcf()
    target.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(target)
    return path


def save_table(table: pd.DataFrame, filename: str) -> Path:
    prepare_directories()
    path = TABLES_DIR / filename
    table.to_csv(path, index=True)
    return path


def save_dataset(df: pd.DataFrame, filename: str, processed: bool = False) -> Path:
    prepare_directories()
    directory = PROCESSED_DATA_DIR if processed else RAW_DATA_DIR
    path = directory / filename
    df.to_csv(path, index=False)
    return path
