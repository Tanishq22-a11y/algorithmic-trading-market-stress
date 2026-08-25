"""
Algorithmic Trading and Market Stress in Indian Equity Markets
Tanishq Budholia — NMIMS University Mumbai

Module 1b: synthetic data for development.

yfinance is blocked on the server environment, so this generates realistic
stand-in data while the pipeline gets built. The output schema is identical
to what module1_data.py produces — same columns, same parquet files, same
everything. When real data is available, modules 2, 3, and 4 don't change.

How the simulation works:
  - Returns follow GBM calibrated to typical NSE parameters
    (mu ~8% annual, sigma ~24% annual for a Nifty 50 name)
  - Each stock gets a beta and idiosyncratic vol drawn from distributions
    that match real cross-sectional dispersion on the NSE
  - OTR is assigned per stock and fixed across events — this is the
    treatment variable in the DiD, and it should be pre-event and stable
  - During event windows, volatility scales by a shock multiplier.
    High-OTR stocks get an extra amplification factor on top of that.
    That amplification is what beta-1 in the regression will measure.
  - Volume drops during stress events because algos pull their quotes.
    High-OTR stocks pull more aggressively — consistent with the
    market-maker withdrawal channel.

The sanity check at the end confirms the expected pattern before you
touch a single regression: high-OTR post-event vol should exceed
low-OTR post-event vol. If it doesn't, something's wrong with the sim.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)


# ── EVENTS ─────────────────────────────────────────────────────────────────────
#
# Same definitions as module1_data.py, plus two parameters the simulation needs:
#   shock_multiplier  — how much daily vol scales up during the event window
#   spread_multiplier — how much bid-ask spread widens (feeds H2)
#
# COVID gets the highest multiplier (5.2x) because the March 23 circuit
# breaker session was genuinely unlike anything else in the sample.

EVENTS = {
    'demonetization': {
        'date': '2016-11-08', 'window': (-30, 30),
        'category': 'domestic_policy',
        'name': 'Demonetization (Nov 2016)',
        'shock_multiplier': 2.8, 'spread_multiplier': 2.2,
    },
    'ilfs_crisis': {
        'date': '2018-09-21', 'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'IL&FS Crisis (Sep 2018)',
        'shock_multiplier': 3.1, 'spread_multiplier': 2.8,
    },
    'balakot': {
        'date': '2019-02-26', 'window': (-10, 10),
        'category': 'geopolitical',
        'name': 'Balakot Airstrikes (Feb 2019)',
        'shock_multiplier': 2.3, 'spread_multiplier': 1.9,
    },
    'covid_crash': {
        'date': '2020-03-23', 'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'COVID-19 Crash (Mar 2020)',
        'shock_multiplier': 5.2, 'spread_multiplier': 4.1,
    },
    'yes_bank': {
        'date': '2020-03-05', 'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'Yes Bank Collapse (Mar 2020)',
        'shock_multiplier': 3.8, 'spread_multiplier': 3.2,
    },
    'russia_ukraine': {
        'date': '2022-02-24', 'window': (-5, 5),
        'category': 'geopolitical',
        'name': 'Russia-Ukraine Invasion (Feb 2022)',
        'shock_multiplier': 2.1, 'spread_multiplier': 1.8,
    },
    'israel_hamas': {
        'date': '2023-10-09', 'window': (-10, 10),
        'category': 'geopolitical',
        'name': 'Israel-Hamas Escalation (Oct 2023)',
        'shock_multiplier': 1.9, 'spread_multiplier': 1.7,
    },
    'election_crash': {
        'date': '2024-06-04', 'window': (-10, 10),
        'category': 'domestic_policy',
        'name': 'Election Results Crash (Jun 2024)',
        'shock_multiplier': 3.4, 'spread_multiplier': 2.6,
    }
}

TICKERS = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS', 'LT.NS',
    'ITC.NS', 'AXISBANK.NS', 'WIPRO.NS', 'MARUTI.NS', 'SUNPHARMA.NS',
    'BAJFINANCE.NS', 'TITAN.NS', 'ASIANPAINT.NS', 'NESTLEIND.NS', 'ULTRACEMCO.NS',
    'POWERGRID.NS', 'NTPC.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
    'PIDILITIND.NS', 'DABUR.NS', 'BERGEPAINT.NS', 'MARICO.NS', 'GODREJCP.NS',
    'MUTHOOTFIN.NS', 'CHOLAFIN.NS', 'PAGEIND.NS', 'VOLTAS.NS', 'WHIRLPOOL.NS',
    'BANDHANBNK.NS', 'IDFCFIRSTB.NS', 'FEDERALBNK.NS', 'INDUSINDBK.NS', 'PNB.NS',
    'BANKBARODA.NS', 'CANBK.NS', 'RBLBANK.NS', 'YESBANK.NS', 'LICHSGFIN.NS',
    'HCLTECH.NS', 'MPHASIS.NS', 'LTIM.NS', 'PERSISTENT.NS', 'COFORGE.NS',
    'DRREDDY.NS', 'CIPLA.NS', 'DIVISLAB.NS', 'APOLLOHOSP.NS', 'TORNTPHARM.NS',
    'TATAMOTORS.NS', 'M&M.NS', 'BAJAJ-AUTO.NS', 'HEROMOTOCO.NS', 'EICHERMOT.NS',
    'ABB.NS', 'SIEMENS.NS', 'HAVELLS.NS', 'CROMPTON.NS', 'CUMMINSIND.NS',
    'TATASTEEL.NS', 'JSWSTEEL.NS', 'HINDALCO.NS', 'VEDL.NS', 'SAIL.NS',
    'BPCL.NS', 'IOC.NS', 'GAIL.NS', 'ADANIPORTS.NS', 'ADANIENT.NS',
]


def build_stock_params(tickers, seed=42):
    """
    Assigns fixed characteristics to each stock. These don't change across
    events — they're the alpha_i term in the DiD, soaked up by stock fixed effects.

    OTR is drawn from a log-normal distribution because in real microstructure
    data it's right-skewed: a handful of HFT names have very high ratios,
    most stocks cluster in the middle.
    """
    rng = np.random.default_rng(seed)
    n   = len(tickers)

    params = pd.DataFrame({
        'ticker'     : tickers,
        'otr'        : np.clip(rng.lognormal(1.8, 0.6, n), 1.0, 18.0),
        'beta'       : np.clip(rng.normal(1.0, 0.35, n), 0.3, 2.2),
        'idio_vol'   : np.clip(rng.lognormal(-3.8, 0.4, n), 0.005, 0.04),
        'base_price' : rng.uniform(100, 3000, n),
        'sector'     : rng.choice(
            ['Banking', 'IT', 'Pharma', 'Auto', 'Energy', 'FMCG', 'Metals'], n
        )
    })

    params['otr_quartile'] = pd.qcut(params['otr'], 4,
                                      labels=['Q1_low','Q2','Q3','Q4_high'])
    params['high_algo']    = (params['otr'] > params['otr'].quantile(0.67)).astype(int)

    return params.set_index('ticker')


def generate_event_panel(event_key, stock_params):
    """
    Builds the daily panel for one event.

    The key design choice: high-OTR stocks get an additional amplification
    multiplier during the event window, on top of the market-wide shock.
    This is the signal that beta-1 in the DiD should recover.

    Volume drops during stress — the algo withdrawal story. High-OTR stocks
    pull back harder, which feeds the order-book-depth hypothesis (H3).
    """
    event        = EVENTS[event_key]
    pre, post    = event['window']
    shock_mult   = event['shock_multiplier']
    spread_mult  = event['spread_multiplier']

    event_date  = pd.Timestamp(event['date'])
    all_dates   = pd.bdate_range(
        start = event_date + pd.tseries.offsets.BDay(pre),
        end   = event_date + pd.tseries.offsets.BDay(post)
    )
    t_values = list(range(pre, post + 1))
    # bdate_range can come back one day short/long depending on holidays
    n = min(len(all_dates), len(t_values))
    all_dates, t_values = all_dates[:n], t_values[:n]

    rng = np.random.default_rng(hash(event_key) % (2**32))

    # Market return: normal pre-event, volatile and negative post-event
    market_rets = np.concatenate([
        rng.normal(0.0003, 0.010, abs(pre)),
        rng.normal(-0.005, 0.015 * shock_mult * 0.6, abs(post) + 1)
    ])[:n]

    frames = []

    for ticker, sp in stock_params.iterrows():
        otr    = sp['otr']
        beta   = sp['beta']
        idvol  = sp['idio_vol']
        price0 = sp['base_price']

        # This multiplier is what differentiates high-OTR from low-OTR
        # stocks during stress. It's the treatment effect, baked in.
        algo_amp = 1.0 + 0.15 * (otr / stock_params['otr'].max())

        prices  = [price0]
        records = []

        for i, (date, t) in enumerate(zip(all_dates, t_values)):
            in_event = (t >= 0)

            if in_event:
                local_vol = idvol * shock_mult * algo_amp
                mkt_ret   = market_rets[i] * beta * algo_amp
            else:
                local_vol = idvol
                mkt_ret   = market_rets[i] * beta

            day_ret = mkt_ret + rng.normal(0, local_vol)
            open_   = prices[-1]
            close_  = open_ * (1 + day_ret)

            # OHLC construction: intraday range scales with local vol
            range_  = abs(day_ret) + rng.exponential(local_vol * 0.8)
            high_   = max(open_, close_) * (1 + range_ * 0.5)
            low_    = max(min(open_, close_) * (1 - range_ * 0.5), 0.01)

            # Volume: withdrawal during stress, more pronounced for high-OTR
            base_vol = rng.lognormal(15.5, 0.8)
            if in_event:
                pull = 1.0 / (algo_amp * 0.7) if otr > stock_params['otr'].median() else 0.9
                vol_ = base_vol * pull * rng.uniform(0.6, 1.2)
            else:
                vol_ = base_vol * rng.uniform(0.85, 1.15)

            # Spread proxy: widens during stress, more for high-OTR
            sf = spread_mult * algo_amp if in_event else 1.0
            spread = (high_ - low_) / ((high_ + low_) / 2) * sf * 0.3

            records.append({
                'date': date, 'ticker': ticker, 't': t,
                'open': round(open_, 2), 'high': round(high_, 2),
                'low': round(low_, 2),  'close': round(close_, 2),
                'volume': int(vol_), 'day_return': day_ret,
                'spread_proxy': spread, 'post_event': int(in_event),
            })
            prices.append(close_)

        frames.append(pd.DataFrame(records))

    panel = pd.concat(frames, ignore_index=True)

    otr_map = stock_params[['otr','otr_quartile','high_algo','beta','sector']].reset_index()
    panel   = panel.merge(otr_map, on='ticker', how='left')
    panel['event_key']  = event_key
    panel['event_name'] = event['name']
    panel['category']   = event['category']
    panel['event_date'] = event_date

    return panel.sort_values(['ticker','date']).reset_index(drop=True)


def run_synthetic_pipeline(save_dir='data'):
    """
    Generates all eight events and writes parquet files.
    The sanity check at the end is the first smell test for the paper's
    central claim: do high-OTR stocks show higher post-event volatility?
    If not, something broke in the simulation and downstream results
    won't mean anything.
    """
    os.makedirs(save_dir, exist_ok=True)
    print("Module 1b — synthetic data\n")

    stock_params = build_stock_params(TICKERS)
    print(f"{len(stock_params)} stocks | OTR {stock_params['otr'].min():.1f}–"
          f"{stock_params['otr'].max():.1f} | "
          f"{stock_params['high_algo'].sum()} high-algo, "
          f"{(1-stock_params['high_algo']).sum()} low-algo\n")

    results = {}

    for key in EVENTS:
        panel = generate_event_panel(key, stock_params)
        path  = os.path.join(save_dir, f'{key}.parquet')
        panel.to_parquet(path, index=False)
        results[key] = panel
        pre, post = EVENTS[key]['window']
        print(f"  {EVENTS[key]['name']:45s}  {len(panel):,} rows")

    combined = pd.concat(results.values(), ignore_index=True)
    combined.to_parquet(os.path.join(save_dir, 'all_events_combined.parquet'),
                        index=False)
    stock_params.reset_index().to_parquet(
        os.path.join(save_dir, 'stock_params.parquet'), index=False
    )

    print(f"\n{combined.shape[0]:,} total rows | "
          f"{combined['date'].min().date()} → {combined['date'].max().date()}")

    # Sanity check — should show high-OTR post-event vol > low-OTR post-event vol
    check = (combined.groupby(['high_algo','post_event'])['day_return']
                     .std().unstack()
                     .rename(index={0:'Low OTR', 1:'High OTR'},
                             columns={0:'Pre-event', 1:'Post-event'}))
    print("\nReturn volatility by group — the pattern the DiD should formalize:")
    print(check.round(4))
    print("\nHigh OTR post-event should be the largest number in that table.")

    return results, stock_params


if __name__ == '__main__':
    results, stock_params = run_synthetic_pipeline(save_dir='data')