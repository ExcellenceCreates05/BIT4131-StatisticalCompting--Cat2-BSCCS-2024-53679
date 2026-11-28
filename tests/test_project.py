import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer


ROOT = Path(__file__).resolve().parents[1]
PYTHON_CODES = ROOT / "python_codes"
sys.path.insert(0, str(PYTHON_CODES))

from data_setup import create_datasets


def test_all_topic_scripts_have_valid_syntax():
    scripts = sorted(PYTHON_CODES.glob("[0-9][0-9]_*.py"))
    assert len(scripts) == 23
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"))


def test_synthetic_datasets_are_reproducible_and_saved():
    first = create_datasets()
    second = create_datasets()
    assert set(first) == set(second)
    for filename in first:
        saved = pd.read_csv(
            ROOT / "data" / "raw" / filename,
            parse_dates=["date"] if filename == "time_series.csv" else None,
        )
        pd.testing.assert_frame_equal(saved, second[filename])


def test_t_confidence_interval_contains_sample_mean():
    rng = np.random.default_rng(2024)
    sample = rng.normal(50, 8, 40)
    mean = sample.mean()
    ci = stats.t.interval(
        0.95,
        len(sample) - 1,
        loc=mean,
        scale=stats.sem(sample),
    )
    assert ci[0] < mean < ci[1]


def test_monte_carlo_estimate_is_reasonable():
    rng = np.random.default_rng(2024)
    x = rng.uniform(-1, 1, 50_000)
    y = rng.uniform(-1, 1, 50_000)
    estimate = 4 * ((x**2 + y**2) <= 1).mean()
    assert abs(estimate - np.pi) < 0.02


def test_missing_data_mean_imputation_completes_dataframe():
    frame = pd.DataFrame({
        "A": [1.0, np.nan, 3.0],
        "B": [4.0, 5.0, np.nan],
    })
    imputed = SimpleImputer(strategy="mean").fit_transform(frame)
    assert not np.isnan(imputed).any()
    assert imputed[1, 0] == 2.0


def test_matrix_solution_satisfies_equation():
    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
    right_hand_side = np.array([5.0, 7.0])
    solution = np.linalg.solve(matrix, right_hand_side)
    np.testing.assert_allclose(matrix @ solution, right_hand_side)


def test_topic_1_generates_figure_and_table():
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    subprocess.run(
        [sys.executable, "-B",
         str(PYTHON_CODES / "01_central_tendency_dispersion.py")],
        cwd=ROOT,
        check=True,
        env=environment,
    )
    assert (
        ROOT / "data" / "figures" / "01_central_tendency_dispersion.png"
    ).is_file()
    assert (
        ROOT / "data" / "tables" / "01_descriptive_statistics.csv"
    ).is_file()
