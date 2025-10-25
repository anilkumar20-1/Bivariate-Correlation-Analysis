import argparse
import os
from typing import Optional, Tuple

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path} with shape {df.shape}")
    return df


def preprocess(df: pd.DataFrame, auto_encode: bool = True, drop_cols: Optional[list] = None) -> pd.DataFrame:
    df = df.copy()
    if drop_cols:
        present = [c for c in drop_cols if c in df.columns]
        if present:
            df = df.drop(columns=present)
            print(f"Dropped columns: {present}")
    if auto_encode:
        non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            df = pd.get_dummies(df, columns=non_numeric, drop_first=True)
            print(f"One-hot encoded columns: {non_numeric} -> new shape {df.shape}")
    return df


def compute_correlation(df: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
    numerical = df.select_dtypes(include=[np.number])
    if numerical.shape[1] < 2:
        raise ValueError("Need at least two numeric columns to compute correlation")
    corr = numerical.corr(method=method)
    return corr.round(3)


def compute_pvalues(df: pd.DataFrame) -> pd.DataFrame:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required to compute p-values. Install scipy or run without --pvalues")
    numeric = df.select_dtypes(include=[np.number])
    cols = numeric.columns
    pval_mat = pd.DataFrame(np.ones((len(cols), len(cols))), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i >= j:
                # compute only for lower triangle and diag
                r = 1.0
                p = 0.0
                if i == j:
                    pval_mat.at[a, b] = 0.0
                else:
                    try:
                        r, p = stats.pearsonr(numeric[a].dropna(), numeric[b].dropna())
                    except Exception:
                        p = np.nan
                    pval_mat.at[a, b] = p
                    pval_mat.at[b, a] = p
    return pval_mat


def plot_heatmap(corr: pd.DataFrame, title: str, save_path: Optional[str] = None, annot: bool = True, show: bool = True, vmax: float = 1.0):
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(12, 10))
    sns.set(style='white')
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    ax = sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=vmax,
        vmin=-vmax,
        center=0,
        annot=annot,
        fmt='.3f',
        linewidths=.5,
        cbar_kws={'label': 'Correlation'}
    )
    ax.set_title(title)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved heatmap to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close('all')


def _parse_args():
    p = argparse.ArgumentParser(description='Bivariate correlation analysis (telecom churn)')
    p.add_argument('--csv', type=str, default=None, help='Path to telecom_customer_churn.csv (defaults to workspace root)')
    p.add_argument('--method', type=str, default='pearson', choices=['pearson', 'spearman', 'kendall'])
    p.add_argument('--auto-encode', action='store_true', help='One-hot encode non-numeric columns before correlation')
    p.add_argument('--drop', type=str, default=None, help='Comma-separated columns to drop before analysis')
    p.add_argument('--save', type=str, default='Bivariate/heatmap_churn.png', help='Path to save heatmap image')
    p.add_argument('--out-corr', type=str, default='Bivariate/correlation_churn.csv', help='Path to save correlation CSV')
    p.add_argument('--no-show', action='store_true', help='Do not show plot interactively')
    p.add_argument('--pvalues', action='store_true', help='Also compute pairwise p-values (requires scipy)')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()

    # Resolve CSV default: check workspace root and Bivariate folder
    csv_candidates = []
    if args.csv:
        csv_candidates.append(args.csv)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_candidates.append(os.path.join(script_dir, '..', 'telecom_customer_churn.csv'))
    csv_candidates.append(os.path.join(script_dir, 'telecom_customer_churn.csv'))
    csv_candidates.append(os.path.join(os.getcwd(), 'telecom_customer_churn.csv'))
    csv_path = None
    for c in csv_candidates:
        if c and os.path.exists(c):
            csv_path = os.path.abspath(c)
            break
    if not csv_path:
        raise FileNotFoundError('Could not find telecom_customer_churn.csv in expected locations. Provide --csv path.')

    df = load_data(csv_path)
    drop_cols = [c.strip() for c in args.drop.split(',')] if args.drop else None
    df_prep = preprocess(df, auto_encode=args.auto_encode, drop_cols=drop_cols)

    corr = compute_correlation(df_prep, method=args.method)
    # Save correlation CSV
    out_corr = args.out_corr
    os.makedirs(os.path.dirname(out_corr) or '.', exist_ok=True)
    corr.to_csv(out_corr)
    print(f"Saved correlation matrix to: {out_corr}")

    # Compute p-values if requested
    if args.pvalues:
        if not SCIPY_AVAILABLE:
            print('scipy not available: skipping p-values. Install scipy to enable this feature.')
        else:
            pvals = compute_pvalues(df_prep)
            p_out = out_corr.replace('.csv', '_pvalues.csv')
            pvals.to_csv(p_out)
            print(f"Saved p-values matrix to: {p_out}")

    plot_heatmap(corr, title=f"{args.method.title()} correlation (telecom churn)", save_path=args.save, annot=True, show=not args.no_show)
