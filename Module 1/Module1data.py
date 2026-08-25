"""
Algorithmic Trading and Market Stress in Indian Equity Markets
Tanishq Budholia — NMIMS University Mumbai

Module 1: pulling the raw data.

The plan is simple: grab daily OHLCV for ~75 NSE stocks across eight
crisis windows. yfinance covers everything from 2016 onward with no API key,
which is good because Refinitiv access through NMIMS is the eventual target
but this gets the pipeline running right now.

One honest limitation upfront: yfinance gives daily bars, not tick data.
That means the OTR proxy later (Module 2) will be volume-based rather than
order-level. For a conference paper or club publication that's fine — the
literature uses it. For a journal submission you'd want the real NSE feed.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import warnings
from datetime import timedelta

warnings.filterwarnings('ignore')


# ── EVENT WINDOWS ──────────────────────────────────────────────────────────────
#
# Eight events, three shock categories. The windows aren't uniform because
# the shocks aren't. Demonetization built slowly — the cash crunch took weeks
# to bite — so it gets ±30 days. Russia-Ukraine hit and rebounded in a week,
# so ±5 is enough. Everything else sits at ±10.
#
# Event dates are the first trading day the market could react. For Demonetization
# that's Nov 9 (announced late night Nov 8). For Israel-Hamas it's Oct 9, the
# Monday after the Saturday attack.

EVENTS = {
    'demonetization': {
        'date': '2016-11-08',
        'window': (-30, 30),
        'category': 'domestic_policy',
        'name': 'Demonetization (Nov 2016)'
    },
    'ilfs_crisis': {
        'date': '2018-09-21',
        'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'IL&FS Crisis (Sep 2018)'
    },
    'balakot': {
        'date': '2019-02-26',
        'window': (-10, 10),
        'category': 'geopolitical',
        'name': 'Balakot Airstrikes (Feb 2019)'
    },
    'covid_crash': {
        'date': '2020-03-23',
        'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'COVID-19 Crash (Mar 2020)'
    },
    'yes_bank': {
        'date': '2020-03-05',
        'window': (-10, 10),
        'category': 'systemic_liquidity',
        'name': 'Yes Bank Collapse (Mar 2020)'
    },
    'russia_ukraine': {
        'date': '2022-02-24',
        'window': (-5, 5),
        'category': 'geopolitical',
        'name': 'Russia-Ukraine Invasion (Feb 2022)'
    },
    'israel_hamas': {
        'date': '2023-10-09',
        'window': (-10, 10),
        'category': 'geopolitical',
        'name': 'Israel-Hamas Escalation (Oct 2023)'
    },
    'election_crash': {
        'date': '2024-06-04',
        'window': (-10, 10),
        'category': 'domestic_policy',
        'name': 'Election Results Crash (Jun 2024)'
    }
}


# ── STOCK UNIVERSE ─────────────────────────────────────────────────────────────
#
# 75 stocks across sectors. In a proper version this would be point-in-time
# index membership — NIFTY 500 constituents as of each event date, not today's
# list. For now: names that were liquid and listed across the full 2016-2024
# window. Yes Bank stays in because it's a treatment stock for its own event.

NIFTY500_PROXY = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS', 'LT.NS',
    'ITC.NS', 'AXISBANK.NS', 'WIPRO.NS', 'MARUTI.NS', 'SUNPHARMA.NS',
    'BAJFINANCE.NS', 'TITAN.NS', 'ASIANPAINT.NS', 'NESTLEIND.NS', 'ULTRACEMCO.NS',
    'POWERGRID.NS', 'NTPC.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
    'PIDILITIND.NS', 'DABUR.NS', 'BERGEPAINT.NS', 'MARICO.NS', 'GODREJCP.NS',
    'MUTHOOTFIN.NS', 'CHOLAFIN.NS', 'PAGEIND.NS', 'VOLTAS.NS', 'WHIRLPOOL.NS',
    'BANDHANBNK.NS', 'IDFCFIRSTB.NS', 'FEDERALBNK.NS', 'INDUSINDBK.NS', 'PNB.NS',
    'BANKBARODA.NS', 'CANBK.NS', 'RBLBANK.NS', 'YESBANK.NS', 'LICHSGFIN.NS',
    'HCLTECH.NS', 'MPHASIS.NS', 'OFSS.NS', 'PERSISTENT.NS', 'COFORGE.NS',
    'DRREDDY.NS', 'CIPLA.NS', 'DIVISLAB.NS', 'APOLLOHOSP.NS', 'TORNTPHARM.NS',
    'TVSMOTOR.NS', 'M&M.NS', 'BAJAJ-AUTO.NS', 'HEROMOTOCO.NS', 'EICHERMOT.NS',
    'ABB.NS', 'SIEMENS.NS', 'HAVELLS.NS', 'CROMPTON.NS', 'CUMMINSIND.NS',
    'TATASTEEL.NS', 'JSWSTEEL.NS', 'HINDALCO.NS', 'VEDL.NS', 'SAIL.NS',
    'BPCL.NS', 'IOC.NS', 'GAIL.NS', 'ADANIPORTS.NS', 'ADANIENT.NS',
]


# ── TICKER OVERRIDES ──────────────────────────────────────────────────────────
#
# Replaced tickers whose Yahoo Finance data was broken due to corporate actions:
#   LTIM.NS / LTI.NS  → OFSS.NS  (Oracle Financial Services Software, IT sector)
#     LTI+Mindtree merged Nov 2022; both old tickers are dead on yfinance.
#   TATAMOTORS.NS      → TVSMOTOR.NS  (TVS Motor, auto sector)
#     Tata Motors demerged Oct 2025; old ticker broken, TMPV.NS has no history.
#
# BANDHANBNK.NS IPO was Mar 27, 2018 — it simply won't exist for the
# Demonetization window (Nov 2016). That's expected, not a bug.

TICKER_OVERRIDES = {
    # Add (event_key, base_ticker): 'override_ticker' entries here if needed
}


def resolve_ticker(event_key, ticker):
    """Return the correct ticker for a given event, applying overrides."""
    return TICKER_OVERRIDES.get((event_key, ticker), ticker)


def get_calendar_window(event_date_str, pre_days, post_days, buffer=15):
    """
    Trading-day windows to calendar dates for yfinance.
    The buffer handles Indian market holidays that yfinance doesn't know about.
    Better to fetch extra and trim than to end up short.
    """
    event_date = pd.Timestamp(event_date_str)
    cal_pre    = int(abs(pre_days)  * 1.5) + buffer
    cal_post   = int(abs(post_days) * 1.5) + buffer
    start = (event_date - timedelta(days=cal_pre)).strftime('%Y-%m-%d')
    end   = (event_date + timedelta(days=cal_post)).strftime('%Y-%m-%d')
    return start, end


def assign_event_day(df,event_date_str):
    """
    Adds 't' — trading days relative to t=0 (the shock date).
    Negative values are pre-event, positive are post. The DiD interaction
    term is built from this.
    """
    event_date    = pd.Timestamp(event_date_str)
    df            = df.copy().sort_index()
    trading_dates = df.index.unique()
    event_idx     = trading_dates.searchsorted(event_date)
    if event_idx >= len(trading_dates):
        event_idx = len(trading_dates) - 1
    date_to_t = {d: i - event_idx for i, d in enumerate(trading_dates)}
    df['t']   = df.index.map(date_to_t)
    return df


def download_stock(ticker, start, end):
    """
    Single-stock download. Returns empty on failure — the batch runner
    logs failed tickers and moves on rather than stopping everything.
    """
    try:
        raw = yf.download(ticker, start=start, end=end,
                          progress=False, auto_adjust=True)
        if raw.empty or len(raw) < 5:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns={
            'Open': 'open', 'High': 'high', 'Low': 'low',
            'Close': 'close', 'Volume': 'volume'
        })[['open', 'high', 'low', 'close', 'volume']].copy()
        raw.index      = pd.to_datetime(raw.index)
        raw.index.name = 'date'
        raw['ticker']  = ticker
        raw = raw.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
        raw = raw[raw['volume'] > 0]  # zero-volume rows are trading halts
        return raw
    except Exception:
        return pd.DataFrame()


def download_event_data(event_key, tickers, trim_to_window=True):
    """
    Downloads one full event panel. Failed tickers are noted but don't
    crash the run — partial coverage beats stopping halfway through.
    Applies ticker overrides for mergers/demergers automatically.
    """
    event      = EVENTS[event_key]
    pre, post  = event['window']
    start, end = get_calendar_window(event['date'], pre, post)

    print(f"\n{event['name']}  (t={pre} to +{post})")

    frames, failed = [], []

    for i, ticker in enumerate(tickers):
        actual_ticker = resolve_ticker(event_key, ticker)
        df = download_stock(actual_ticker, start, end)
        if df.empty:
            failed.append(actual_ticker)
            continue
        # Store the canonical ticker so panels are consistent across events
        df['ticker'] = ticker
        df = assign_event_day(df, event['date'])
        if trim_to_window:
            df = df[(df['t'] >= pre) & (df['t'] <= post)]
        if len(df) > 0:
            frames.append(df)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(tickers)}...")

    if not frames:
        print(f"  nothing came back — check tickers or network")
        return pd.DataFrame()

    panel = (pd.concat(frames).reset_index()
               .sort_values(['ticker', 'date']).reset_index(drop=True))

    panel['event_key']  = event_key
    panel['event_name'] = event['name']
    panel['category']   = event['category']
    panel['event_date'] = pd.Timestamp(event['date'])
    panel['post_event'] = (panel['t'] >= 0).astype(int)

    print(f"  {panel.shape[0]:,} rows | {panel['ticker'].nunique()} stocks", end='')
    if failed:
        print(f" | {len(failed)} failed: {failed[:3]}", end='')
    print()
    return panel


def run_full_pipeline(events=None, tickers=None, save_dir='data'):
    """
    Runs all (or a subset of) events. Pass events=['covid_crash'] to test
    one window before committing to the full download.
    """
    if events  is None: events  = list(EVENTS.keys())
    if tickers is None: tickers = NIFTY500_PROXY
    os.makedirs(save_dir, exist_ok=True)
    results = {}

    for key in events:
        panel = download_event_data(key, tickers)
        if not panel.empty:
            path = os.path.join(save_dir, f'{key}.parquet')
            panel.to_parquet(path, index=False)
            results[key] = panel

    if results:
        combined = pd.concat(results.values(), ignore_index=True)
        combined.to_parquet(os.path.join(save_dir, 'all_events_combined.parquet'),
                            index=False)
        print(f"\n{combined.shape[0]:,} rows | {combined['event_key'].nunique()} events "
              f"| {combined['ticker'].nunique()} stocks")

    return results


def data_quality_report(results):
    """Coverage check before running any regressions."""
    rows = []
    for key, panel in results.items():
        rows.append({
            'event'    : EVENTS[key]['name'],
            'category' : EVENTS[key]['category'],
            'stocks'   : panel['ticker'].nunique(),
            't_range'  : f"{panel['t'].min()} to +{panel['t'].max()}",
            'rows'     : len(panel),
            'pre'      : (panel['t'] < 0).sum(),
            'post'     : (panel['t'] >= 0).sum(),
        })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    print("Module 1 — data download\n")
    print("Run locally. yfinance is blocked in the server environment.")
    print("Once downloaded, parquet files feed directly into module2_features.py\n")
    results = run_full_pipeline()
    if results:
        data_quality_report(results)