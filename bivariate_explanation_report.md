# Bivariate Correlation Analysis — Report

This short report summarizes the `bivariate.py` program in five main points and provides quick usage and verification notes. The goal of the program is to calculate and visualize pairwise relationships between numerical features (correlations) and present the results as an easy-to-read heatmap.

## 1) Purpose and high-level behavior
- The program computes a correlation matrix for numeric features in a dataset and visualizes it as a heatmap. It supports computing Pearson, Spearman, or Kendall correlations. The visualization masks the redundant upper-triangle for clarity and optionally saves the plot as an image file.

## 2) Inputs, outputs, and execution modes
- Inputs:
  - A CSV file provided via `--csv <path>` containing tabular data (mixed types allowed, only numeric columns are used).
  - If no CSV is provided, synthetic customer-like numeric data is generated (configurable with `--samples`).
  - CLI options: `--method` (pearson|spearman|kendall), `--save` (path to save PNG), `--no-show` (do not display plot).
- Outputs:
  - Printed correlation matrix (rounded to 2 decimals) on the console.
  - A heatmap image file when `--save` is provided.
  - Interactive display of the plot unless suppressed by `--no-show`.

## 3) Key implementation details
- `generate_synthetic_data(n_samples, random_state)`: builds a DataFrame with numeric columns such as `Tenure_Months`, `MonthlyCharges`, `Customer_Age`, `NumServices`, `RandomNoise`, and a computed `LifetimeValue` correlated to tenure and charges.
- `analyze_and_plot_correlation(df, method, save_path, ...)`: selects numeric columns, computes the correlation matrix via `pandas.DataFrame.corr(method=...)`, prints the matrix, and draws a Seaborn heatmap with a mask to show only the lower triangle.
- The script contains a robust CLI implemented with `argparse` to choose CSV input, correlation method, sample size, and output file.

## 4) Edge cases and error handling
- If fewer than two numeric columns are present, the program prints an error and exits gracefully (returns an empty DataFrame).
- When a `--csv` path is provided but not found, the script raises `FileNotFoundError` with a helpful message.
- When saving the heatmap, the program ensures the destination directory exists (`os.makedirs(..., exist_ok=True)`).

## 5) How to run, verify, and next improvements
- Run (synthetic data, save image, headless):

```powershell
python "Bivariate\bivariate.py" --samples 200 --save "Bivariate\heatmap.png" --no-show
```

- Run (use your CSV):

```powershell
python "Bivariate\bivariate.py" --csv "path\to\your.csv" --method spearman --save "Bivariate\heatmap_data.png"
```

Verification performed in this workspace:
- The script was executed with 200 synthetic samples and produced `Bivariate\heatmap_run.png` successfully.

Suggested next steps (optional):
- Add automated unit tests to check the correlation calculation and that the heatmap file is created.
- Compute p-values for correlations and/or annotate significance on the heatmap.
- Add hierarchical clustering (dendrogram) to reorder features by similarity.
- Expose a function to return the numeric DataFrame used for correlation for easier programmatic use.

---

Saved report: `Bivariate/bivariate_explanation_report.md` — edit or rename as needed.
