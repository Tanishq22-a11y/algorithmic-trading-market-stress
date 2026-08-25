"""
Algorithmic Trading and Market Stress in Indian Equity Markets
Tanishq Budholia -- NMIMS University Mumbai

Module 4: Diagnostics & Visualization

Produces publication-quality figures for the paper:
    1. Parallel trends event-study plots (one per hypothesis)
    2. B1 coefficient plot across events (forest plot style)
    3. VaR/CVaR comparison charts (high vs low algo, pre vs post)
    4. Intraday volatility time-series by algo intensity
    5. Summary dashboard

All figures are saved as both PNG (for paper) and PDF (for LaTeX).
"""

import pandas as pd
import numpy as np
import os
import warnings
import matplotlib

matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import seaborn as sns

warnings.filterwarnings('ignore')


# -- PATHS ----------------------------------------------------------------------

FEATURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'Module 2', 'data')
RESULTS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'Module 3', 'results')
FIGURES_DIR  = os.path.join(os.path.dirname(__file__), 'figures')


# -- STYLE CONFIG ---------------------------------------------------------------
#
# AER/JFE-style plots: clean, minimal, greyscale-safe.

COLORS = {
    'high_algo':  '#D62728',   # red -- treatment
    'low_algo':   '#2CA02C',   # green -- control
    'neutral':    '#1F77B4',   # blue
    'ci':         '#B0B0B0',   # grey -- confidence bands
    'reference':  '#666666',   # dark grey -- zero line
    'significant':'#E74C3C',   # highlight significant
    'background': '#FAFAFA',
}

HYPOTHESIS_LABELS = {
    'H1_volatility': 'Intraday Volatility\n(Parkinson)',
    'H2_spread':     'Bid-Ask Spread\n(Corwin-Schultz)',
    'H3_liquidity':  'Order Book Depth\n(OTR Proxy)',
    'H4_momentum':   'Return Autocorrelation',
    'H5_tailrisk':   'Value at Risk (95%)',
}


def setup_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        'font.family':       'serif',
        'font.size':         11,
        'axes.titlesize':    13,
        'axes.labelsize':    11,
        'xtick.labelsize':   9,
        'ytick.labelsize':   9,
        'legend.fontsize':   9,
        'figure.dpi':        150,
        'savefig.dpi':       300,
        'savefig.bbox':      'tight',
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'axes.grid':         True,
        'grid.alpha':        0.3,
        'grid.linestyle':    '--',
    })


# -- 1. PARALLEL TRENDS EVENT-STUDY PLOTS --------------------------------------

def plot_parallel_trends(results_dir, figures_dir):
    """
    Plots the event-study specification coefficients for each hypothesis.
    Pre-event B_k should be near zero for parallel trends to hold.
    """
    setup_style()

    hyp_keys = list(HYPOTHESIS_LABELS.keys())
    available = []

    for hyp in hyp_keys:
        path = os.path.join(results_dir, f'parallel_trends_{hyp}.csv')
        if os.path.exists(path):
            available.append(hyp)

    if not available:
        print("  No parallel trends data found. Skipping.")
        return

    n = len(available)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows),
                              squeeze=False)
    axes_flat = axes.flatten()

    for i, hyp in enumerate(available):
        ax = axes_flat[i]
        path = os.path.join(results_dir, f'parallel_trends_{hyp}.csv')
        df = pd.read_csv(path)

        # Colors: pre-event blue, post-event red
        colors = ['#2CA02C' if t < 0 else '#D62728' for t in df['t']]
        ref_mask = df['reference'] == True

        # Confidence intervals
        df['ci_lower'] = df['beta'] - 1.96 * df['se']
        df['ci_upper'] = df['beta'] + 1.96 * df['se']

        # Plot
        ax.fill_between(df['t'], df['ci_lower'], df['ci_upper'],
                        alpha=0.15, color=COLORS['ci'])
        ax.plot(df['t'], df['beta'], 'o-', color=COLORS['neutral'],
                markersize=4, linewidth=1.2, zorder=3)

        # Highlight reference period
        if ref_mask.any():
            ref_t = df.loc[ref_mask, 't'].values[0]
            ax.axvline(x=ref_t, color=COLORS['reference'], linestyle=':',
                      alpha=0.5, label='Reference (t=-1)')

        # Zero line and event line
        ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.4)
        ax.axvline(x=0, color='red', linewidth=1.0, alpha=0.6,
                  linestyle='--', label='Event (t=0)')

        # Shade pre-event region
        t_min = df['t'].min()
        ax.axvspan(t_min, 0, alpha=0.04, color='green')
        ax.axvspan(0, df['t'].max(), alpha=0.04, color='red')

        ax.set_title(HYPOTHESIS_LABELS.get(hyp, hyp), fontweight='bold')
        ax.set_xlabel('Event Time (t)')
        ax.set_ylabel('B_k (DiD coefficient)')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=7, loc='upper left')

    # Hide unused axes
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle('Parallel Trends Test -- Event-Study Coefficients',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'parallel_trends.{ext}'))
    plt.close(fig)
    print("  [OK] Parallel trends plot saved")


# -- 2. B1 COEFFICIENT PLOT ACROSS EVENTS -------------------------------------

def plot_beta_coefficients(results_dir, figures_dir):
    """
    Forest-plot style: B1 with 95% CIs for each event, per hypothesis.
    """
    setup_style()

    hyp_keys = list(HYPOTHESIS_LABELS.keys())
    available = []

    for hyp in hyp_keys:
        path = os.path.join(results_dir, f'per_event_{hyp}.csv')
        if os.path.exists(path):
            available.append(hyp)

    if not available:
        print("  No per-event results found. Skipping.")
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 6), squeeze=False)
    axes_flat = axes.flatten()

    for i, hyp in enumerate(available):
        ax = axes_flat[i]
        path = os.path.join(results_dir, f'per_event_{hyp}.csv')
        df = pd.read_csv(path).sort_values('event_name')

        y_pos = range(len(df))
        colors = [COLORS['significant'] if sig else COLORS['neutral']
                  for sig in df['significant']]

        # Horizontal error bars
        ax.barh(y_pos, df['beta_1'], xerr=1.96 * df['se'],
                color=colors, alpha=0.7, height=0.6,
                error_kw={'capsize': 3, 'linewidth': 1})

        # Zero line
        ax.axvline(x=0, color='black', linewidth=0.8, linestyle='-')

        # Labels
        short_names = [n.split('(')[0].strip() for n in df['event_name']]
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(short_names, fontsize=8)
        ax.set_xlabel('B1 (DiD Estimate)')
        ax.set_title(HYPOTHESIS_LABELS.get(hyp, hyp), fontweight='bold',
                     fontsize=10)

        # Add significance markers
        for j, (_, row) in enumerate(df.iterrows()):
            p = row['p_value']
            stars = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''
            if stars:
                x_pos = row['beta_1'] + 1.96 * row['se'] * (1 if row['beta_1'] >= 0 else -1)
                ax.text(x_pos, j, f' {stars}', va='center', fontsize=8,
                       fontweight='bold', color=COLORS['significant'])

    fig.suptitle('DiD Coefficient (B1) by Event -- Per Hypothesis',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'beta_coefficients.{ext}'))
    plt.close(fig)
    print("  [OK] B1 coefficient plot saved")


# -- 3. VaR / CVaR COMPARISON CHARTS ------------------------------------------

def plot_var_cvar(features_dir, figures_dir):
    """
    Compares VaR and CVaR between high and low algo-intensity stocks,
    split by pre and post-event.
    """
    setup_style()

    combined_path = os.path.join(features_dir, 'all_features_combined.parquet')
    if not os.path.exists(combined_path):
        print("  No features data found. Skipping VaR/CVaR plot.")
        return

    df = pd.read_parquet(combined_path, engine='pyarrow')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (metric, label) in enumerate([('var_95', 'Value at Risk (95%)'),
                                            ('cvar_95', 'Conditional VaR')]):
        ax = axes[idx]

        # Aggregate by group
        summary = df.groupby(['high_algo', 'post_event'])[metric].mean().reset_index()
        summary['group'] = summary.apply(
            lambda r: f"{'High' if r['high_algo'] else 'Low'} Algo\n"
                      f"{'Post' if r['post_event'] else 'Pre'}-Event", axis=1)

        # Create grouped bar chart
        groups = ['Low Algo', 'High Algo']
        periods = ['Pre-Event', 'Post-Event']
        x = np.arange(len(groups))
        width = 0.35

        pre_vals  = [summary[(summary['high_algo'] == h) &
                             (summary['post_event'] == 0)][metric].values[0]
                     for h in [0, 1]]
        post_vals = [summary[(summary['high_algo'] == h) &
                             (summary['post_event'] == 1)][metric].values[0]
                     for h in [0, 1]]

        bars1 = ax.bar(x - width/2, pre_vals, width, label='Pre-Event',
                       color=COLORS['low_algo'], alpha=0.7)
        bars2 = ax.bar(x + width/2, post_vals, width, label='Post-Event',
                       color=COLORS['high_algo'], alpha=0.7)

        ax.set_xlabel('')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.legend()
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.3)

        # Annotate values
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.4f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)

    fig.suptitle('Tail Risk Comparison -- High vs Low Algorithmic Intensity',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'var_cvar_comparison.{ext}'))
    plt.close(fig)
    print("  [OK] VaR/CVaR comparison plot saved")


# -- 4. VOLATILITY TIME-SERIES ------------------------------------------------

def plot_volatility_timeseries(features_dir, figures_dir):
    """
    Intraday volatility evolution by algo-intensity group,
    averaged across events and stocks.
    """
    setup_style()

    combined_path = os.path.join(features_dir, 'all_features_combined.parquet')
    if not os.path.exists(combined_path):
        return

    df = pd.read_parquet(combined_path, engine='pyarrow')

    fig, ax = plt.subplots(figsize=(12, 6))

    for algo, color, label in [(1, COLORS['high_algo'], 'High Algo-Intensity'),
                                (0, COLORS['low_algo'], 'Low Algo-Intensity')]:
        grp = df[df['high_algo'] == algo].groupby('t')['intraday_vol'].agg(['mean', 'std'])
        grp['ci_lower'] = grp['mean'] - grp['std'] / np.sqrt(len(df['ticker'].unique()))
        grp['ci_upper'] = grp['mean'] + grp['std'] / np.sqrt(len(df['ticker'].unique()))

        ax.plot(grp.index, grp['mean'], color=color, linewidth=2, label=label)
        ax.fill_between(grp.index, grp['ci_lower'], grp['ci_upper'],
                       color=color, alpha=0.15)

    ax.axvline(x=0, color='red', linewidth=1.5, linestyle='--',
              alpha=0.7, label='Event (t=0)')
    ax.axvspan(ax.get_xlim()[0], 0, alpha=0.03, color='green')
    ax.axvspan(0, ax.get_xlim()[1], alpha=0.03, color='red')

    ax.set_xlabel('Event Time (Trading Days)', fontsize=12)
    ax.set_ylabel('Intraday Volatility (Parkinson)', fontsize=12)
    ax.set_title('Intraday Volatility by Algorithmic Intensity -- All Events Pooled',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'volatility_timeseries.{ext}'))
    plt.close(fig)
    print("  [OK] Volatility time-series plot saved")


# -- 5. SPREAD EVOLUTION ------------------------------------------------------

def plot_spread_timeseries(features_dir, figures_dir):
    """
    Bid-ask spread evolution by algo-intensity group.
    """
    setup_style()

    combined_path = os.path.join(features_dir, 'all_features_combined.parquet')
    if not os.path.exists(combined_path):
        return

    df = pd.read_parquet(combined_path, engine='pyarrow')

    fig, ax = plt.subplots(figsize=(12, 6))

    for algo, color, label in [(1, COLORS['high_algo'], 'High Algo-Intensity'),
                                (0, COLORS['low_algo'], 'Low Algo-Intensity')]:
        grp = df[df['high_algo'] == algo].groupby('t')['bid_ask_spread'].agg(['mean', 'std'])
        n_stocks = df[df['high_algo'] == algo]['ticker'].nunique()
        grp['ci_lower'] = grp['mean'] - grp['std'] / np.sqrt(n_stocks)
        grp['ci_upper'] = grp['mean'] + grp['std'] / np.sqrt(n_stocks)

        ax.plot(grp.index, grp['mean'], color=color, linewidth=2, label=label)
        ax.fill_between(grp.index, grp['ci_lower'], grp['ci_upper'],
                       color=color, alpha=0.15)

    ax.axvline(x=0, color='red', linewidth=1.5, linestyle='--',
              alpha=0.7, label='Event (t=0)')

    ax.set_xlabel('Event Time (Trading Days)', fontsize=12)
    ax.set_ylabel('Bid-Ask Spread (Corwin-Schultz)', fontsize=12)
    ax.set_title('Bid-Ask Spread by Algorithmic Intensity -- All Events Pooled',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'spread_timeseries.{ext}'))
    plt.close(fig)
    print("  [OK] Spread time-series plot saved")


# -- 6. SUMMARY HEATMAP ------------------------------------------------------

def plot_summary_heatmap(results_dir, figures_dir):
    """
    Heatmap of B1 significance across events and hypotheses.
    """
    setup_style()

    hyp_keys = list(HYPOTHESIS_LABELS.keys())
    all_data = {}

    for hyp in hyp_keys:
        path = os.path.join(results_dir, f'per_event_{hyp}.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            for _, row in df.iterrows():
                event = row['event_name'].split('(')[0].strip()
                if event not in all_data:
                    all_data[event] = {}
                all_data[event][hyp] = row['beta_1']

    if not all_data:
        print("  No data for heatmap. Skipping.")
        return

    heatmap_df = pd.DataFrame(all_data).T
    heatmap_df.columns = [HYPOTHESIS_LABELS.get(c, c).replace('\n', ' ')
                          for c in heatmap_df.columns]

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.heatmap(heatmap_df, annot=True, fmt='.4f', cmap='RdBu_r',
                center=0, ax=ax, linewidths=0.5,
                cbar_kws={'label': 'B1 (DiD Coefficient)'})

    ax.set_title('DiD Coefficient (B1) Across Events and Hypotheses',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Event')
    ax.set_xlabel('')

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'summary_heatmap.{ext}'))
    plt.close(fig)
    print("  [OK] Summary heatmap saved")


# -- 7. PER-EVENT VOLATILITY PANELS ------------------------------------------

def plot_per_event_volatility(features_dir, figures_dir):
    """
    Individual volatility panels for each event -- small multiples.
    """
    setup_style()

    combined_path = os.path.join(features_dir, 'all_features_combined.parquet')
    if not os.path.exists(combined_path):
        return

    df = pd.read_parquet(combined_path, engine='pyarrow')
    events = df['event_key'].unique()
    n = len(events)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows),
                              squeeze=False)
    axes_flat = axes.flatten()

    for i, event in enumerate(events):
        ax = axes_flat[i]
        event_df = df[df['event_key'] == event]
        event_name = event_df['event_name'].iloc[0]

        for algo, color in [(1, COLORS['high_algo']), (0, COLORS['low_algo'])]:
            grp = event_df[event_df['high_algo'] == algo].groupby('t')['intraday_vol'].mean()
            label = 'High Algo' if algo else 'Low Algo'
            ax.plot(grp.index, grp.values, color=color, linewidth=1.5,
                   label=label, alpha=0.8)

        ax.axvline(x=0, color='red', linewidth=1, linestyle='--', alpha=0.5)
        ax.set_title(event_name, fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=7)

        if i == 0:
            ax.legend(fontsize=7)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle('Intraday Volatility by Event and Algo Intensity',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(figures_dir, f'per_event_volatility.{ext}'))
    plt.close(fig)
    print("  [OK] Per-event volatility panels saved")


# -- 8. REGRESSION TABLE (LaTeX) ----------------------------------------------

def generate_latex_table(results_dir, figures_dir):
    """
    Generates a publication-ready LaTeX regression table.
    """
    summary_path = os.path.join(results_dir, 'regression_summary.csv')
    if not os.path.exists(summary_path):
        print("  No regression summary found. Skipping LaTeX table.")
        return

    df = pd.read_csv(summary_path)

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Difference-in-Differences Results: Algorithmic Intensity and Market Stress}',
        r'\label{tab:did_results}',
        r'\begin{tabular}{lcccccc}',
        r'\hline\hline',
        r'Outcome & $\hat{\beta}_1$ & SE & $t$-stat & $p$-value & 95\% CI & $R^2_{within}$ \\',
        r'\hline',
    ]

    for _, row in df.iterrows():
        p = row['p_value']
        stars = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''

        label = row['outcome'].split('(')[0].strip()
        lines.append(
            f"{label} & {row['beta_1']:.4f}{stars} & "
            f"({row['se']:.4f}) & {row['t_stat']:.2f} & "
            f"{row['p_value']:.3f} & "
            f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}] & "
            f"{row['r_sq_within']:.4f} \\\\"
        )

    lines.extend([
        r'\hline',
        r'\multicolumn{7}{l}{\footnotesize Fixed effects: Stock $(\alpha_i)$ + Time $(\gamma_t)$. '
        r'SE clustered by stock.} \\',
        r'\multicolumn{7}{l}{\footnotesize $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$} \\',
        r'\hline\hline',
        r'\end{tabular}',
        r'\end{table}',
    ])

    tex_path = os.path.join(figures_dir, 'regression_table.tex')
    with open(tex_path, 'w') as f:
        f.write('\n'.join(lines))

    print("  [OK] LaTeX regression table saved")


# -- MAIN PIPELINE ------------------------------------------------------------

def run_visualization_pipeline(features_dir=None, results_dir=None,
                                figures_dir=None):
    """
    Generates all figures and tables for the paper.
    """
    if features_dir is None:
        features_dir = FEATURES_DIR
    if results_dir is None:
        results_dir = RESULTS_DIR
    if figures_dir is None:
        figures_dir = FIGURES_DIR
    os.makedirs(figures_dir, exist_ok=True)

    print("Module 4 -- diagnostics & visualization\n")

    # 1. Parallel trends
    print("Generating parallel trends plots...")
    plot_parallel_trends(results_dir, figures_dir)

    # 2. B1 coefficient plots
    print("Generating B1 coefficient plots...")
    plot_beta_coefficients(results_dir, figures_dir)

    # 3. VaR/CVaR comparison
    print("Generating VaR/CVaR comparison...")
    plot_var_cvar(features_dir, figures_dir)

    # 4. Volatility time-series
    print("Generating volatility time-series...")
    plot_volatility_timeseries(features_dir, figures_dir)

    # 5. Spread time-series
    print("Generating spread time-series...")
    plot_spread_timeseries(features_dir, figures_dir)

    # 6. Summary heatmap
    print("Generating summary heatmap...")
    plot_summary_heatmap(results_dir, figures_dir)

    # 7. Per-event volatility panels
    print("Generating per-event volatility panels...")
    plot_per_event_volatility(features_dir, figures_dir)

    # 8. LaTeX table
    print("Generating LaTeX regression table...")
    generate_latex_table(results_dir, figures_dir)

    print(f"\nAll figures saved to: {figures_dir}")


if __name__ == '__main__':
    run_visualization_pipeline()
