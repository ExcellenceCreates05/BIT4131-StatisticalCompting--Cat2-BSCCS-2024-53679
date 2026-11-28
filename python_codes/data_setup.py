"""Create and document the synthetic datasets used across the project."""

import numpy as np
import pandas as pd

from project_utils import save_dataset


SEED = 2024


def create_datasets() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED)

    exam_scores = pd.DataFrame({
        "student_id": np.arange(1, 201),
        "exam_score": np.clip(rng.normal(68, 12, 200), 0, 100),
    })

    regression = pd.DataFrame({
        "study_hours": rng.uniform(0, 10, 80),
    })
    regression["exam_score"] = (
        3 + 1.5 * regression["study_hours"] + rng.normal(0, 2, 80)
    )

    anova_rows = []
    for group, mean in [("A", 20), ("B", 22), ("C", 25)]:
        anova_rows.extend(
            {"group": group, "score": value}
            for value in rng.normal(mean, 3, 30)
        )
    anova = pd.DataFrame(anova_rows)

    dates = pd.date_range("2020-01-01", periods=120, freq="ME")
    trend = np.linspace(10, 30, 120)
    season = 5 * np.sin(np.arange(120) * 2 * np.pi / 12)
    noise = rng.normal(0, 1.5, 120)
    time_series = pd.DataFrame({
        "date": dates,
        "sales": trend + season + noise,
    })

    multivariate = pd.DataFrame({
        "annual_income": rng.normal(55000, 12000, 300),
        "purchase_frequency": rng.poisson(8, 300),
        "satisfaction": rng.normal(7, 1.5, 300).clip(1, 10),
    })

    missing = pd.DataFrame({
        "A": rng.normal(10, 2, 100),
        "B": rng.normal(20, 5, 100),
        "C": rng.normal(5, 1, 100),
    })
    missing_mask = rng.random(missing.shape) < 0.15
    missing = missing.mask(missing_mask)

    datasets = {
        "exam_scores.csv": exam_scores,
        "linear_regression.csv": regression,
        "anova_groups.csv": anova,
        "time_series.csv": time_series,
        "multivariate.csv": multivariate,
        "missing_data.csv": missing,
    }
    for filename, frame in datasets.items():
        save_dataset(frame, filename)
    return datasets


if __name__ == "__main__":
    create_datasets()
    print("Created 6 reusable synthetic datasets in data/raw.")
