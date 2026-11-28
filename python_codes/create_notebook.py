"""Generate the integrated reproducible Jupyter report."""

from pathlib import Path

import nbformat as nbf


root = Path(__file__).resolve().parents[1]
report_dir = root / "report"
report_dir.mkdir(parents=True, exist_ok=True)

topics = [
    "Measures of Central Tendency and Dispersion",
    "Probability and Conditional Probability",
    "Probability Distributions",
    "Sampling Distributions and Central Limit Theorem",
    "Confidence Intervals",
    "Hypothesis Testing",
    "Correlation and Covariance",
    "Linear Regression and Least Squares",
    "Matrix Algebra",
    "Eigenvalues, Eigenvectors and PCA",
    "Numerical Optimization",
    "Random Numbers and Monte Carlo Methods",
    "Time-Series Analysis",
    "Statistical Data Visualization",
    "Data Transformation and Normalization",
    "ANOVA and Experimental Design",
    "Chi-Square and Categorical Data",
    "Logistic Regression",
    "Non-Parametric Methods",
    "Bootstrap and Resampling",
    "Multivariate Statistical Analysis",
    "Missing-Data Analysis and Imputation",
    "Statistical Reporting and Reproducible Analysis",
]

notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
}
notebook.cells = [
    nbf.v4.new_markdown_cell(
        "# BIT 4131 Statistical Computing and Reporting\n\n"
        "Integrated reproducible report. Each topic executes a project "
        "implementation and uses project-generated numerical, table, and "
        "figure outputs."
    ),
    nbf.v4.new_code_cell(
        "import os, runpy, sys\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "from pathlib import Path\n"
        "project_root = Path.cwd().resolve()\n"
        "if project_root.name == 'report':\n"
        "    project_root = project_root.parent\n"
        "sys.path.insert(0, str(project_root / 'python_codes'))\n"
        "print('Project root:', project_root)"
    ),
]

scripts = sorted((root / "python_codes").glob("[0-9][0-9]_*.py"))
for number, (topic, script) in enumerate(zip(topics, scripts), start=1):
    notebook.cells.append(
        nbf.v4.new_markdown_cell(
            f"## Topic {number}: {topic}\n\n"
            "**Introduction:** Demonstrates the assigned statistical topic.\n\n"
            "**Theory and formula:** See `docs/Theory_and_Formulation.md`.\n\n"
            "**Dataset/method:** Uses a fixed-seed synthetic dataset or "
            "documented built-in dataset.\n\n"
            "**Python implementation:**"
        )
    )
    notebook.cells.append(
        nbf.v4.new_code_cell(
            f"script = project_root / 'python_codes' / '{script.name}'\n"
            "runpy.run_path(str(script), run_name='__main__')"
        )
    )

notebook.cells.append(
    nbf.v4.new_markdown_cell(
        "## Conclusion\n\n"
        "All 23 topic implementations execute within this report and save "
        "numerical and graphical artifacts under `data/tables/` and "
        "`data/figures/`."
    )
)

path = report_dir / "BIT4131_Statistical_Computing.ipynb"
nbf.write(notebook, path)
print(path)
