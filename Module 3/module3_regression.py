"""
Algorithmic Trading and Market Stress in Indian Equity Markets
Tanishq Budholia — NMIMS University Mumbai

Module 3: Difference-in-Differences Regression Engine

Runs the core empirical strategy:

    Y_it = α_i + γ_t + β_1(Event_t × AlgoIntensity_i) + ε_it

Five regressions (one per outcome channel):
    H1. Intraday Volatility     — amplification test
    H2. Bid-Ask Spread          — market-maker withdrawal test
    H3. OTR Proxy               — order book depth / liquidity withdrawal
    H4. Return Autocorrelation  — momentum cascade test
    H5. VaR (95%)               — tail risk amplification

Plus:
    - Parallel trends test (event-study specification)
    - Per-event β_1 estimation
    - Robustness: continuous vs binary treatment
    - All standard errors clustered at the stock level

The panel has two-way fixed effects:
    α_i — stock fixed effects (absorbs firm-level heterogeneity)
    γ_t — time fixed effects (absorbs common macro shocks)
"""

import pandas as pd
import numpy as np
import os
import warnings
import json
from collections import OrderedDict

import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from scipy import stats

warnings.filterwarnings('ignore')


# ── PATHS ──────────────────────────────────────────────────────────────────────

FEATURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'Module 2', 'data')
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), 'results')


# ── HYPOTHESIS SPECIFICATIONS ──────────────────────────────────────────────────
#
# Each hypothesis maps to an outcome variable, expected sign, and interpretation.

HYPOTHESES = OrderedDict({
    'H1_volatility': {
        'y_var': 'intraday_vol',
        'label': 'Intraday Volatility (Parkinson)',
        'expected_sign': 'positive',
        'interpretation': 'Algorithms amplified price swings during stress',
    },
    'H2_spread': {
        'y_var': 'bid_ask_spread',
        'label': 'Bid-Ask Spread (Corwin-Schultz)',
        'expected_sign': 'positive',
        'interpretation': 'Market-maker withdrawal widened spreads',
    },
    'H3_liquidity': {
        'y_var': 'otr_proxy',
        'label': 'Order Book Depth (OTR Proxy)',
        'expected_sign': 'negative',
        'interpretation': 'Algorithms withdrew liquidity from order books',
    },
    'H4_momentum': {
        'y_var': 'return_autocorr',
        'label': 'Return Autocorrelation',
        'expected_sign': 'positive',
        'interpretation': 'Momentum cascades from trend-following algos',
    },
    'H5_tailrisk': {
        'y_var': 'var_95',
        'label': 'Value at Risk (95%)',
        'expected_sign': 'negative',  # VaR is negative; more negative = worse
        'interpretation': 'Algorithms deepened tail losses under stress',
    },
})


# ── DiD REGRESSION ─────────────────────────────────────────────────────────────

def run_did_regression(panel, y_var, entity_var='ticker', time_var='t'):
    """
    Runs the core DiD panel regression with two-way fixed effects:

        Y_it = α_i + γ_t + β_1(post_event × high_algo) + controls + ε_it

    Uses linearmodels PanelOLS for proper two-way FE estimation.
    Standard errors are clustered at the stock (entity) level.
    """
    # Prepare panel data
    df = panel[[y_var, 'post_event', 'high_algo', 'event_x_algo',
                entity_var, time_var, 'algo_intensity']].dropna().copy()

    if len(df) < 50:
        return None

    # Set multi-index for panel estimation
    df = df.set_index([entity_var, time_var])

    # Dependent variable
    y = df[y_var]

    # Regressors: the DiD interaction (post × high_algo) is the key variable
    # post_event and high_algo main effects are absorbed by time and entity FE
    X = df[['event_x_algo']].copy()

    # Run PanelOLS with two-way fixed effects
    try:
        model = PanelOLS(y, X, entity_effects=True, time_effects=True,
                         check_rank=False)
        result = model.fit(cov_type='clustered', cluster_entity=True)

        return {
            'beta_1':     result.params['event_x_algo'],
            'se':         result.std_errors['event_x_algo'],
            't_stat':     result.tstats['event_x_algo'],
            'p_value':    result.pvalues['event_x_algo'],
            'ci_lower':   result.conf_int().loc['event_x_algo', 'lower'],
            'ci_upper':   result.conf_int().loc['event_x_algo', 'upper'],
            'r_squared':  result.rsquared,
            'r_sq_within': result.rsquared_within,
            'n_obs':      result.nobs,
            'n_entities': result.entity_info['total'],
            'model':      result,
        }
    except Exception as e:
        print(f"    Regression failed for {y_var}: {e}")
        return None


def run_continuous_did(panel, y_var, entity_var='ticker', time_var='t'):
    """
    Robustness check: continuous treatment (algo_intensity) instead of binary.

        Y_it = α_i + γ_t + β_1(post_event × algo_intensity_i) + ε_it
    """
    df = panel[[y_var, 'post_event', 'algo_intensity',
                entity_var, time_var]].dropna().copy()

    if len(df) < 50:
        return None

    df['post_x_intensity'] = df['post_event'] * df['algo_intensity']
    df = df.set_index([entity_var, time_var])

    y = df[y_var]
    X = df[['post_x_intensity']]

    try:
        model = PanelOLS(y, X, entity_effects=True, time_effects=True,
                         check_rank=False)
        result = model.fit(cov_type='clustered', cluster_entity=True)
        return {
            'beta_1':  result.params['post_x_intensity'],
            'se':      result.std_errors['post_x_intensity'],
            't_stat':  result.tstats['post_x_intensity'],
            'p_value': result.pvalues['post_x_intensity'],
        }
    except Exception:
        return None


# ── PARALLEL TRENDS TEST ───────────────────────────────────────────────────────
#
# The identifying assumption of DiD. We replace the single post_event dummy
# with a full set of event-time dummies interacted with high_algo:
#
#     Y_it = α_i + γ_t + Σ_k β_k(1{t=k} × high_algo_i) + ε_it
#
# If β_k ≈ 0 for all k < 0, the parallel trends assumption holds.

def test_parallel_trends(panel, y_var, entity_var='ticker', time_var='t'):
    """
    Event-study specification for parallel trends validation.
    Returns β_k coefficients for each event time k.
    """
    df = panel[[y_var, 'high_algo', entity_var, time_var]].dropna().copy()

    if len(df) < 50:
        return None

    # Create event-time dummies interacted with high_algo
    # Drop t=-1 as the reference period (standard normalization)
    t_values = sorted(df[time_var].unique())
    ref_t = -1 if -1 in t_values else t_values[len(t_values) // 2 - 1]

    interactions = pd.DataFrame(index=df.index)
    for t in t_values:
        if t == ref_t:
            continue  # reference period
        col_name = f't_{t}_x_algo'
        interactions[col_name] = ((df[time_var] == t) * df['high_algo']).astype(float)

    df_panel = pd.concat([df, interactions], axis=1)
    df_panel = df_panel.set_index([entity_var, time_var])

    y = df_panel[y_var]
    X = df_panel[list(interactions.columns)]

    try:
        model = PanelOLS(y, X, entity_effects=True, time_effects=True,
                         check_rank=False)
        result = model.fit(cov_type='clustered', cluster_entity=True)

        coeffs = []
        for t in t_values:
            if t == ref_t:
                coeffs.append({'t': t, 'beta': 0.0, 'se': 0.0,
                              'p_value': np.nan, 'reference': True})
            else:
                col = f't_{t}_x_algo'
                coeffs.append({
                    't':       t,
                    'beta':    result.params[col],
                    'se':      result.std_errors[col],
                    'p_value': result.pvalues[col],
                    'reference': False,
                })

        return pd.DataFrame(coeffs)
    except Exception as e:
        print(f"    Parallel trends test failed for {y_var}: {e}")
        return None


# ── PER-EVENT REGRESSION ───────────────────────────────────────────────────────

def run_per_event_regressions(combined, y_var):
    """
    Runs separate DiD regressions for each event.
    Returns a DataFrame with β_1, SE, and significance for each event.
    """
    results = []
    for event_key in combined['event_key'].unique():
        event_panel = combined[combined['event_key'] == event_key].copy()
        event_name  = event_panel['event_name'].iloc[0]

        r = run_did_regression(event_panel, y_var)
        if r is not None:
            results.append({
                'event_key':  event_key,
                'event_name': event_name,
                'beta_1':     r['beta_1'],
                'se':         r['se'],
                't_stat':     r['t_stat'],
                'p_value':    r['p_value'],
                'ci_lower':   r['ci_lower'],
                'ci_upper':   r['ci_upper'],
                'n_obs':      r['n_obs'],
                'significant': r['p_value'] < 0.05,
            })

    return pd.DataFrame(results) if results else pd.DataFrame()


# ── VaR/CVaR COMPARISON ───────────────────────────────────────────────────────

def var_cvar_comparison(combined):
    """
    Compares tail risk metrics between high and low algo-intensity stocks
    across pre and post-event periods.
    """
    groups = combined.groupby(['event_key', 'high_algo', 'post_event']).agg({
        'var_95':  'mean',
        'cvar_95': 'mean',
        'daily_return': ['std', 'min', 'count'],
    }).round(6)

    return groups


# ── MAIN REGRESSION PIPELINE ──────────────────────────────────────────────────

def run_regression_pipeline(features_dir=None, output_dir=None):
    """
    Runs all DiD regressions, parallel trends tests, and robustness checks.
    Saves results for Module 4 visualization.
    """
    if features_dir is None:
        features_dir = FEATURES_DIR
    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Load enriched panel
    combined_path = os.path.join(features_dir, 'all_features_combined.parquet')
    if not os.path.exists(combined_path):
        print(f"ERROR: {combined_path} not found. Run Module 2 first.")
        return None

    combined = pd.read_parquet(combined_path, engine='pyarrow')
    print("Module 3 -- DiD regression engine\n")
    print(f"Loaded {combined.shape[0]:,} rows | "
          f"{combined['ticker'].nunique()} stocks | "
          f"{combined['event_key'].nunique()} events\n")

    all_results = {}

    # ── 1. POOLED DiD REGRESSIONS ─────────────────────────────────────────
    print("=" * 72)
    print("  POOLED DiD REGRESSIONS (all events combined)")
    print("=" * 72)

    pooled_results = {}
    for hyp_key, hyp in HYPOTHESES.items():
        y_var = hyp['y_var']

        result = run_did_regression(combined, y_var)
        if result is None:
            print(f"\n  {hyp['label']}: FAILED")
            continue

        robust = run_continuous_did(combined, y_var)
        pooled_results[hyp_key] = {**result, 'robust': robust}

        # Significance stars
        p = result['p_value']
        stars = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''

        # Check against expected sign
        expected = hyp['expected_sign']
        sign_match = ((expected == 'positive' and result['beta_1'] > 0) or
                      (expected == 'negative' and result['beta_1'] < 0))

        print(f"\n  {hyp['label']}")
        print(f"    B1 = {result['beta_1']:.6f} {stars}")
        print(f"    SE = {result['se']:.6f} | t = {result['t_stat']:.3f} | "
              f"p = {result['p_value']:.4f}")
        print(f"    95% CI: [{result['ci_lower']:.6f}, {result['ci_upper']:.6f}]")
        print(f"    R-sq (within) = {result['r_sq_within']:.4f} | "
              f"N = {result['n_obs']:,}")
        print(f"    Expected sign: {expected} | "
              f"{'[+] CONFIRMED' if sign_match and p < 0.05 else '[ ] not significant' if not (p < 0.05) else '[-] OPPOSITE'}")
        if robust:
            print(f"    Robustness (continuous): B = {robust['beta_1']:.6f}, "
                  f"p = {robust['p_value']:.4f}")

    all_results['pooled'] = pooled_results

    # -- 2. PER-EVENT B1 ESTIMATES -----------------------------------------
    print(f"\n\n{'=' * 72}")
    print("  PER-EVENT B1 ESTIMATES")
    print("=" * 72)

    per_event_results = {}
    for hyp_key, hyp in HYPOTHESES.items():
        event_betas = run_per_event_regressions(combined, hyp['y_var'])
        if not event_betas.empty:
            per_event_results[hyp_key] = event_betas
            path = os.path.join(output_dir, f'per_event_{hyp_key}.csv')
            event_betas.to_csv(path, index=False)

            sig_count = event_betas['significant'].sum()
            print(f"\n  {hyp['label']}:")
            print(f"    Significant in {sig_count}/{len(event_betas)} events")
            for _, row in event_betas.iterrows():
                p = row['p_value']
                stars = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''
                print(f"      {row['event_name']:45s} B1={row['beta_1']:+.6f} {stars}")

    all_results['per_event'] = per_event_results

    # ── 3. PARALLEL TRENDS TESTS ──────────────────────────────────────────
    print(f"\n\n{'=' * 72}")
    print("  PARALLEL TRENDS TESTS")
    print("=" * 72)

    trends_results = {}
    for hyp_key, hyp in HYPOTHESES.items():
        trends = test_parallel_trends(combined, hyp['y_var'])
        if trends is not None:
            trends_results[hyp_key] = trends
            path = os.path.join(output_dir, f'parallel_trends_{hyp_key}.csv')
            trends.to_csv(path, index=False)

            # Test: are pre-event coefficients jointly zero?
            pre = trends[(trends['t'] < 0) & (~trends['reference'])]
            if len(pre) > 0:
                sig_pre = (pre['p_value'] < 0.05).sum()
                print(f"\n  {hyp['label']}:")
                print(f"    Pre-event coefficients significant: "
                      f"{sig_pre}/{len(pre)}")
                if sig_pre == 0:
                    print(f"    [+] Parallel trends assumption SUPPORTED")
                elif sig_pre <= 2:
                    print(f"    [~] Mostly supported ({sig_pre} marginal violations)")
                else:
                    print(f"    [-] POTENTIAL VIOLATION ({sig_pre} significant pre-trends)")

    all_results['parallel_trends'] = trends_results

    # ── 4. VaR/CVaR ANALYSIS ──────────────────────────────────────────────
    print(f"\n\n{'=' * 72}")
    print("  TAIL RISK ANALYSIS (VaR / CVaR)")
    print("=" * 72)

    var_comparison = var_cvar_comparison(combined)
    var_path = os.path.join(output_dir, 'var_cvar_comparison.csv')
    var_comparison.to_csv(var_path)

    # Summary: average across events
    tail = combined.groupby(['high_algo', 'post_event']).agg({
        'var_95':  'mean',
        'cvar_95': 'mean',
    }).round(6)
    tail.index = tail.index.map(
        lambda x: f"{'High' if x[0] else 'Low'} Algo, {'Post' if x[1] else 'Pre'}"
    )
    print(f"\n{tail.to_string()}")

    all_results['var_cvar'] = var_comparison

    # ── 5. SAVE SUMMARY TABLE ─────────────────────────────────────────────
    summary_rows = []
    for hyp_key, hyp in HYPOTHESES.items():
        if hyp_key in pooled_results:
            r = pooled_results[hyp_key]
            p = r['p_value']
            expected = hyp['expected_sign']
            sign_match = ((expected == 'positive' and r['beta_1'] > 0) or
                          (expected == 'negative' and r['beta_1'] < 0))
            summary_rows.append({
                'hypothesis':     hyp_key,
                'outcome':        hyp['label'],
                'beta_1':         r['beta_1'],
                'se':             r['se'],
                't_stat':         r['t_stat'],
                'p_value':        r['p_value'],
                'ci_lower':       r['ci_lower'],
                'ci_upper':       r['ci_upper'],
                'expected_sign':  expected,
                'sign_correct':   sign_match,
                'significant':    p < 0.05,
                'interpretation': hyp['interpretation'] if (sign_match and p < 0.05) else 'Not supported',
                'n_obs':          r['n_obs'],
                'r_sq_within':    r['r_sq_within'],
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(output_dir, 'regression_summary.csv'), index=False)

    print(f"\n\n{'=' * 72}")
    print("  RESULTS SUMMARY")
    print("=" * 72)
    print(summary[['hypothesis', 'beta_1', 'p_value', 'significant',
                    'sign_correct']].to_string(index=False))
    print(f"\nAll results saved to: {output_dir}")

    return all_results


if __name__ == '__main__':
    results = run_regression_pipeline()
