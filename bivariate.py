import argparse
import os
from typing import Optional

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def generate_synthetic_data(n_samples: int = 500, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic customer-like numerical data.

    Args:
        n_samples: number of rows to create.
        random_state: RNG seed for reproducibility.

    Returns:
        DataFrame with synthetic numerical columns.
    """
    np.random.seed(random_state)

    data = {
        'Tenure_Months': np.random.randint(1, 72, n_samples),
        # Monthly charges has some spread and mild dependence on a random integer
        'MonthlyCharges': np.random.normal(loc=50, scale=20, size=n_samples)
                          + (np.random.rand(n_samples) * 0.5 * np.random.randint(1, 30, n_samples)),
        # Age is weakly correlated
        'Customer_Age': np.random.randint(18, 75, n_samples),
        # Number of add-on services, slightly correlated with MonthlyCharges
        'NumServices': np.random.randint(0, 6, n_samples),
        # Random noise to act as an uncorrelated feature
        'RandomNoise': np.random.rand(n_samples)
    }

    df = pd.DataFrame(data)
    # Ensure MonthlyCharges are positive and reasonable
    df['MonthlyCharges'] = np.maximum(10, df['MonthlyCharges'])
    # LifetimeValue is correlated with tenure and charges
    df['LifetimeValue'] = df['Tenure_Months'] * df['MonthlyCharges'] / 10 + np.random.normal(0, 100, n_samples)

    return df

def analyze_and_plot_correlation(
    df: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    method: str = 'pearson',
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
    annot: bool = True,
) -> pd.DataFrame:
    """Calculate correlation matrix for numeric columns and plot a heatmap.

    Args:
        df: input DataFrame.
        title: plot title.
        method: correlation method - 'pearson', 'spearman', or 'kendall'.
        save_path: if provided, save the heatmap image to this path.
        figsize: size of the figure.
        annot: whether to annotate correlation values on the heatmap.

    Returns:
        The correlation DataFrame (rounded to 2 decimals).
    """
    print("--- Correlation Analysis ---")

    numerical_df = df.select_dtypes(include=[np.number])
    if numerical_df.shape[1] < 2:
        print("Error: Need at least two numerical columns to compute correlation.")
        return pd.DataFrame()

    # Calculate correlation matrix
    corr = numerical_df.corr(method=method).round(2)
    print(f"Calculated correlation matrix ({method}) for {len(numerical_df.columns)} numerical features:")
    print(corr)

    # Plot heatmap with mask for upper triangle to make it easier to read
    mask = np.triu(np.ones_like(corr, dtype=bool))

    plt.figure(figsize=figsize)
    sns.set(style='white')
    cmap = sns.diverging_palette(220, 10, as_cmap=True)

    ax = sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=1.0,
        vmin=-1.0,
        center=0,
        annot=annot,
        fmt='.2f',
        square=False,
        linewidths=.5,
        cbar_kws={'label': f'{method} correlation'}
    )

    ax.set_title(title, fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved heatmap to: {save_path}")

    plt.show()

    print("\n--- Interpretation Guide ---")
    print("Values close to +1.0 indicate a strong positive linear relationship.")
    print("Values close to -1.0 indicate a strong negative linear relationship.")
    print("Values close to 0.0 indicate a weak or no linear relationship.")

    return corr


def _parse_args():
    p = argparse.ArgumentParser(description='Bivariate correlation analysis and heatmap')
    p.add_argument('--csv', type=str, default=None, help='Path to CSV file to analyze')
    p.add_argument('--samples', type=int, default=500, help='Number of synthetic samples to generate if no CSV is provided')
    p.add_argument('--method', type=str, default='pearson', choices=['pearson', 'spearman', 'kendall'], help='Correlation method')
    p.add_argument('--save', type=str, default=None, help='Path to save heatmap image (e.g., output/heatmap.png)')
    p.add_argument('--no-show', action='store_true', help='Do not show the plot interactively (useful in headless environments)')
    p.add_argument('--auto-encode', action='store_true', help='Automatically one-hot encode non-numeric (categorical) columns before correlation')
    p.add_argument('--drop', type=str, default=None, help='Comma-separated list of columns to drop before analysis')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()

    # Load data from CSV if provided, else generate synthetic data
    # If user did not provide a CSV explicitly, try to auto-detect a common file in workspace
    if not args.csv:
        # Check same directory as this script and parent directory for telecom_customer_churn.csv
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, 'telecom_customer_churn.csv'),
            os.path.join(os.path.dirname(script_dir), 'telecom_customer_churn.csv'),
        ]
        for c in candidates:
            if os.path.exists(c):
                args.csv = c
                print(f"Auto-detected CSV: {args.csv}")
                break

    if args.csv:
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"CSV file not found: {args.csv}")
        df_data = pd.read_csv(args.csv)
        print(f"Loaded data from {args.csv} with shape {df_data.shape}")
    else:
        df_data = generate_synthetic_data(n_samples=args.samples)
        print(f"Generated synthetic data with shape {df_data.shape}")

    # Optional: drop user-specified columns
    if args.drop:
        drop_cols = [c.strip() for c in args.drop.split(',') if c.strip()]
        present = [c for c in drop_cols if c in df_data.columns]
        if present:
            df_data = df_data.drop(columns=present)
            print(f"Dropped columns: {present}")

    # Optional: automatically encode categorical (non-numeric) columns
    if args.auto_encode:
        non_numeric = df_data.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            df_data = pd.get_dummies(df_data, columns=non_numeric, drop_first=True)
            print(f"Auto-encoded columns: {non_numeric} -> added {len(df_data.columns)} total columns")

    # Perform analysis
    corr_df = analyze_and_plot_correlation(
        df_data,
        title="Correlation Matrix for Customer Data Features",
        method=args.method,
        save_path=args.save
    )

    # If running in headless environment and user doesn't want interactive show, close the plot
    if args.no_show:
        plt.close('all')
