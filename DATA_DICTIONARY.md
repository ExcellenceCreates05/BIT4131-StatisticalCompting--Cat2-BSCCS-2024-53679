# Data Dictionary

All datasets under `data/raw/` are synthetic and generated reproducibly with seed 2024 by `python_codes/data_setup.py`.

| Dataset | Variables | Purpose |
|---|---|---|
| `exam_scores.csv` | `student_id`, `exam_score` | Central tendency, dispersion, and confidence intervals |
| `linear_regression.csv` | `study_hours`, `exam_score` | Simple linear regression |
| `anova_groups.csv` | `group`, `score` | One-way ANOVA and Tukey HSD |
| `time_series.csv` | `date`, `sales` | Seasonal decomposition and forecasting |
| `multivariate.csv` | `annual_income`, `purchase_frequency`, `satisfaction` | Multivariate clustering |
| `missing_data.csv` | `A`, `B`, `C` | Missingness analysis and mean imputation |

Generated, processed outputs belong in `data/processed/`; figures belong in `data/figures/`; and CSV tables belong in `data/tables/`.
