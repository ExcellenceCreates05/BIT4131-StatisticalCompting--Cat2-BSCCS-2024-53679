# BIT 4131 Statistical Computing and Reporting - CAT 2

A reproducible Python implementation of all 23 topics in the BIT 4131 Statistical Computing and Reporting group assignment.

## Assignment coverage

1. Central tendency and dispersion
2. Probability and conditional probability
3. Probability distributions
4. Sampling distributions and the Central Limit Theorem
5. Confidence intervals
6. Hypothesis testing
7. Correlation and covariance
8. Linear regression and least squares
9. Matrix algebra
10. Eigenvalues, eigenvectors and PCA
11. Numerical optimization
12. Random numbers and Monte Carlo methods
13. Time-series analysis
14. Statistical data visualization
15. Data transformation and normalization
16. ANOVA and experimental design
17. Chi-square categorical analysis
18. Logistic regression
19. Non-parametric methods
20. Bootstrap resampling
21. Multivariate analysis and clustering
22. Missing-data analysis and imputation
23. Reproducible statistical reporting

## Technologies

NumPy, pandas, Matplotlib, seaborn, SciPy, statsmodels, scikit-learn, pytest, Jupyter/nbconvert.

## Windows installation

From PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternative Conda setup:

```powershell
conda env create -f environment.yml
conda activate bit4131
```

## Generate reusable datasets

```powershell
python python_codes/data_setup.py
```

The fixed seed is 2024. Synthetic datasets are documented in `DATA_DICTIONARY.md` and `docs/Dataset_Documentation.md`.

## Run individual topics

```powershell
python python_codes/01_central_tendency_dispersion.py
python python_codes/18_logistic_regression.py
python python_codes/23_reproducible_report.py
```

Scripts derive paths from their own location and can be run from the project root or VS Code.

## Run all implementations

```powershell
Get-ChildItem python_codes/*.py |
  Where-Object Name -NotMatch '^(project_utils|data_setup)' |
  Sort-Object Name |
  ForEach-Object { python -B $_.FullName }
```

Set `MPLBACKEND=Agg` in headless/automated environments.

## Tests

```powershell
pytest -q
```

## Integrated report

Open `report/BIT4131_Statistical_Computing.ipynb` in Jupyter:

```powershell
jupyter notebook report/BIT4131_Statistical_Computing.ipynb
```

The notebook executes each topic script through Python's `runpy` module, so it uses project-generated numerical results and figures rather than placeholder values.

## Repository structure

```text
python_codes/       23 topic implementations and shared utilities
data/raw/           reusable synthetic CSV datasets
data/processed/     processed datasets
data/tables/        generated statistical tables
data/figures/       generated plots
docs/               theory, methodology and dataset documentation
report/             integrated Jupyter report
tests/              automated validation
```

See `docs/Theory_and_Formulation.md` for formulas and `docs/Methodology.md` for the analytical workflow.
