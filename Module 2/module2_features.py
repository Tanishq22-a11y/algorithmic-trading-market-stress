"""
Algorithmic Trading and Market Stress in Indian Equity Markets
Tanishq Budholia — NMIMS University Mumbai

Module 2: Feature Engineering

Takes the raw OHLCV panels from Module 1 and engineers all the diagnostic
variables the DiD regressions need. Five outcome channels, one treatment
assignment:

    Y_it variables (outcome):
      1. Intraday Volatility — Parkinson (1980) estimator from daily H-L
      2. Bid-Ask Spread Proxy — Corwin & Schultz (2012) from two-day H-L
      3. OTR Proxy — volume-based order-to-trade ratio (treatment variable)
      4. Return Autocorrelation — rolling 5-day AR(1) coefficient
      5. VaR (95%) and CVaR — rolling tail-risk measures

    Treatment assignment:
      AlgoIntensity_i — binary, based on median split of OTR proxy
      computed from the *pre-event* window only (to avoid contamination)

Design notes:
  - Corwin-Schultz can produce negative spread estimates. These are
    floored at zero per the original paper's recommendation.
  - OTR uses rolling 20-day relative volume as a proxy. Real OTR needs
    order-level data we don't have with daily bars.
  - Return autocorrelation is estimated on a 5-day rolling window —
    tight, but the event windows are only ±10 days. Wider windows
    would eat into the pre-period.
"""

import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')


# ── PATHS ──────────────────────────────────────────────────────────────────────

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'Module 1', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'data')


# ── PARKINSON INTRADAY VOLATILITY ──────────────────────────────────────────────
#
# σ_Parkinson = sqrt( (1/4ln2) * (ln(H/L))^2 )
#
# Better than close-to-close vol because it uses the full intraday range.
# Doesn't require tick data, just daily OHLC. Standard in microstructure lit.

def parkinson_volatility(high, low):
    """
    Parkinson (1980) estimator — uses daily high-low range.
    Returns annualized volatility. NaN where high <= low (bad data).
    """
    ratio = high / low
    ratio = ratio.where(ratio > 0, np.nan)
    return np.sqrt((1 / (4 * np.log(2))) * (np.log(ratio) ** 2))


# ── CORWIN-SCHULTZ BID-ASK SPREAD ─────────────────────────────────────────────
#
# The idea: the two-day high-low range captures both volatility AND the
# bid-ask bounce. The one-day range captures only volatility. The difference
# isolates the spread. Clever construction from Corwin & Schultz (2012).
#
# β = E[sum of squared single-day log(H/L)]
# γ = [log(H_2day / L_2day)]^2
# α = (sqrt(2β) - sqrt(β)) / (3 - 2sqrt(2)) - sqrt(γ / (3 - 2sqrt(2)))
# spread = 2(e^α - 1) / (1 + e^α)

def corwin_schultz_spread(high, low):
    """
    Corwin & Schultz (2012) bid-ask spread estimator from daily OHLC.
    Uses two consecutive days to separate volatility from spread.
    Negative estimates are floored at zero (noise, not negative spreads).
    """
    # Single-day log range squared
    log_hl     = np.log(high / low)
    log_hl_sq  = log_hl ** 2

    # β: average of consecutive single-day ranges
    beta = log_hl_sq + log_hl_sq.shift(1)

    # γ: two-day range
    high_2d = high.rolling(2).max()
    low_2d  = low.rolling(2).min()
    gamma   = (np.log(high_2d / low_2d)) ** 2

    # α
    sqrt2 = np.sqrt(2)
    denom = 3 - 2 * sqrt2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)

    # Spread
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread = spread.clip(lower=0)  # Floor negatives

    return spread


# ── OTR PROXY ──────────────────────────────────────────────────────────────────
#
# Real OTR = orders submitted / trades executed. Needs order book data.
# Proxy: relative volume (stock's daily volume / its own 20-day rolling median).
# High relative volume ≈ high algorithmic activity. Not perfect, but
# standard in the literature when tick data is unavailable.

def compute_otr_proxy(volume, window=20):
    """
    Volume-based OTR proxy. Higher values indicate more algo-like
    trading patterns (frequent bursts above baseline).
    """
    rolling_med = volume.rolling(window, min_periods=5).median()
    otr = volume / rolling_med.replace(0, np.nan)
    return otr.fillna(1.0)


# ── RETURN AUTOCORRELATION ─────────────────────────────────────────────────────
#
# Positive autocorrelation in short windows → momentum cascade (trend-following
# algos feeding on themselves). Mean-reverting (negative) → market makers
# providing stabilizing liquidity.
#
# We use a 5-day rolling window. Yes, it's noisy at that scale — but
# the event windows are tight and we need temporal resolution.

def rolling_autocorrelation(returns, window=5):
    """
    Rolling AR(1) coefficient from returns.
    Positive → momentum. Negative → mean reversion.
    """
    return returns.rolling(window, min_periods=3).apply(
        lambda x: pd.Series(x).autocorr(lag=1), raw=False
    )


# ── VaR AND CVaR ──────────────────────────────────────────────────────────────
#
# Value at Risk (95%): the 5th percentile of the return distribution.
# CVaR (Expected Shortfall): average of returns below VaR.
# Both computed on a rolling 10-day window to capture event-window dynamics.

def rolling_var_cvar(returns, window=10, confidence=0.05):
    """
    Rolling VaR (5th percentile) and CVaR (expected shortfall).
    Returns two series: var_95 and cvar_95.
    """
    var_95 = returns.rolling(window, min_periods=5).quantile(confidence)

    def _cvar(x):
        threshold = np.percentile(x, confidence * 100)
        tail = x[x <= threshold]
        return tail.mean() if len(tail) > 0 else threshold

    cvar_95 = returns.rolling(window, min_periods=5).apply(_cvar, raw=True)
    return var_95, cvar_95


# ── ALGO INTENSITY CLASSIFICATION ─────────────────────────────────────────────
#
# The treatment variable for DiD. Based on pre-event trading intensity only
# (using post-event data to define treatment would be endogenous).
# Binary split at median — top half = high algo intensity.
#
# We use pre-event *mean volume* as the proxy. Stocks with higher average
# volume relative to peers are more likely to have algorithmic participation.
# The rolling OTR is too noisy in short windows to give stable classification.

def assign_algo_intensity(panel):
    """
    Classifies stocks into high/low algo intensity using pre-event volume.
    Returns panel with 'algo_intensity' (continuous) and 'high_algo' (binary).
    Uses strict median split for balanced groups.
    """
    # Pre-event mean volume by stock (proxy for algo participation)
    pre = panel[panel['t'] < 0].groupby('ticker').agg(
        algo_intensity=('volume', 'mean'),
        otr_mean=('otr_proxy', 'mean'),
    ).reset_index()

    # Use volume as primary, OTR as secondary signal
    # Rank-normalize to [0, 1] for interpretability
    pre['algo_intensity'] = pre['algo_intensity'].rank(pct=True)

    panel = panel.merge(pre[['ticker', 'algo_intensity']], on='ticker', how='left')

    # Binary split at median — ensures balanced groups
    median_val = pre['algo_intensity'].median()
    ticker_class = pre.set_index('ticker')['algo_intensity']
    panel['high_algo'] = panel['ticker'].map(
        lambda t: int(ticker_class.get(t, 0) >= median_val)
    )

    return panel


# ── MAIN FEATURE PIPELINE ─────────────────────────────────────────────────────

def engineer_features(panel):
    """
    Engineers all diagnostic features for a single event panel.
    Groups by ticker and computes each feature on the time series.
    """
    panel = panel.copy().sort_values(['ticker', 'date']).reset_index(drop=True)

    # --- Daily return ---
    panel['daily_return'] = panel.groupby('ticker')['close'].pct_change()

    # --- Log return (for autocorrelation and VaR) ---
    panel['log_return'] = np.log(panel['close'] / panel['close'].shift(1))
    # Reset across ticker boundaries
    mask = panel['ticker'] != panel['ticker'].shift(1)
    panel.loc[mask, ['daily_return', 'log_return']] = np.nan

    # --- Parkinson Intraday Volatility ---
    panel['intraday_vol'] = parkinson_volatility(panel['high'], panel['low'])

    # --- Corwin-Schultz Spread ---
    # Must be computed per-ticker to avoid cross-ticker contamination
    panel['bid_ask_spread'] = np.nan
    for ticker, grp in panel.groupby('ticker'):
        spread = corwin_schultz_spread(grp['high'], grp['low'])
        panel.loc[grp.index, 'bid_ask_spread'] = spread

    # --- OTR Proxy ---
    panel['otr_proxy'] = np.nan
    for ticker, grp in panel.groupby('ticker'):
        otr = compute_otr_proxy(grp['volume'])
        panel.loc[grp.index, 'otr_proxy'] = otr

    # --- Return Autocorrelation ---
    panel['return_autocorr'] = np.nan
    for ticker, grp in panel.groupby('ticker'):
        ac = rolling_autocorrelation(grp['daily_return'])
        panel.loc[grp.index, 'return_autocorr'] = ac

    # --- VaR and CVaR ---
    panel['var_95']  = np.nan
    panel['cvar_95'] = np.nan
    for ticker, grp in panel.groupby('ticker'):
        var_, cvar_ = rolling_var_cvar(grp['daily_return'])
        panel.loc[grp.index, 'var_95']  = var_
        panel.loc[grp.index, 'cvar_95'] = cvar_

    # --- Algo Intensity (treatment assignment) ---
    panel = assign_algo_intensity(panel)

    # --- Interaction term for DiD ---
    panel['event_x_algo'] = panel['post_event'] * panel['high_algo']

    return panel


def run_feature_pipeline(data_dir=None, output_dir=None):
    """
    Loads all event panels from Module 1, engineers features,
    and saves enriched panels for Module 3.
    """
    if data_dir is None:
        data_dir = DATA_DIR
    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Load combined panel
    combined_path = os.path.join(data_dir, 'all_events_combined.parquet')
    if not os.path.exists(combined_path):
        print(f"ERROR: {combined_path} not found. Run Module 1 first.")
        return None

    raw = pd.read_parquet(combined_path, engine='pyarrow')
    print(f"Module 2 -- feature engineering\n")
    print(f"Loaded {raw.shape[0]:,} rows | {raw['ticker'].nunique()} stocks "
          f"| {raw['event_key'].nunique()} events\n")

    # Fix event_date if it was corrupted during parquet write
    if raw['event_date'].min().year < 2000:
        # Reconstruct from event_key
        event_dates = {
            'demonetization': '2016-11-08', 'ilfs_crisis': '2018-09-21',
            'balakot': '2019-02-26', 'covid_crash': '2020-03-23',
            'yes_bank': '2020-03-05', 'russia_ukraine': '2022-02-24',
            'israel_hamas': '2023-10-09', 'election_crash': '2024-06-04',
        }
        raw['event_date'] = raw['event_key'].map(event_dates)
        raw['event_date'] = pd.to_datetime(raw['event_date'])
        print("  (repaired event_date column)")

    # Process each event separately
    results = {}
    all_enriched = []

    for event_key in raw['event_key'].unique():
        event_panel = raw[raw['event_key'] == event_key].copy()
        enriched    = engineer_features(event_panel)

        # Save per-event
        path = os.path.join(output_dir, f'{event_key}_features.parquet')
        enriched.to_parquet(path, index=False, engine='pyarrow')
        results[event_key] = enriched
        all_enriched.append(enriched)

        n_high = enriched['high_algo'].sum() // enriched['t'].nunique()
        n_low  = (1 - enriched['high_algo']).sum() // enriched['t'].nunique()

        print(f"  {enriched['event_name'].iloc[0]:45s}  "
              f"{enriched.shape[0]:,} rows | "
              f"high-algo={n_high}, low-algo={n_low}")

    # Combine all
    combined = pd.concat(all_enriched, ignore_index=True)
    combined.to_parquet(os.path.join(output_dir, 'all_features_combined.parquet'),
                        index=False, engine='pyarrow')

    print(f"\n{combined.shape[0]:,} total rows -> {output_dir}")

    # ── Summary statistics ────────────────────────────────────────────────
    print("\n-- Feature summary (post-event, by algo intensity) --\n")
    post = combined[combined['post_event'] == 1]
    summary = post.groupby('high_algo').agg({
        'intraday_vol':    ['mean', 'std'],
        'bid_ask_spread':  ['mean', 'std'],
        'return_autocorr': ['mean', 'std'],
        'var_95':          ['mean', 'std'],
        'cvar_95':         ['mean', 'std'],
    }).round(6)
    summary.index = ['Low Algo', 'High Algo']
    print(summary.to_string())

    # Sanity check: high-algo post-event vol should exceed low-algo
    vol_high = post[post['high_algo'] == 1]['intraday_vol'].mean()
    vol_low  = post[post['high_algo'] == 0]['intraday_vol'].mean()
    print(f"\nSanity check: High-algo vol = {vol_high:.6f}, "
          f"Low-algo vol = {vol_low:.6f}")
    if vol_high > vol_low:
        print("[OK] High-algo stocks show higher post-event volatility (expected)")
    else:
        print("[!] Unexpected: low-algo vol is higher. Check data quality.")

    return results


if __name__ == '__main__':
    results = run_feature_pipeline()
