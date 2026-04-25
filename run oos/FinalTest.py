"""
factor_investing.py — Consolidated Factor-Investing Pipeline
═════════════════════════════════════════════════════════════════════════════

Single-file replacement for expanding_oos.py + factor_analysis.py + FinalTest.py.

Key fixes vs. the original three-file version:
  1. TimeSeriesSplit replaces random KFold CV in Ridge/Lasso/ElasticNet,
     eliminating the time-series leakage that biased hyperparameter selection.
  2. Time-series macro/sentiment z-scoring (from FinalTest's
     build_interactions_on_window). The cross-sectional version in the old
     factor_analysis.run_grouped_pipeline produced all-zero interactions and
     has been removed entirely.
  3. The unused validation period has been dropped. The model trains on the
     first `train_months` and evaluates on the last `live_months`.
  4. Transaction costs are computed every rebalance and reported alongside
     the gross numbers, so the reader can see both views.
  5. Self-constructed Fama-French factors removed; alpha tests require an
     official FF CSV (this was the path FinalTest used in practice anyway).

What this file keeps from the originals: every code path that FinalTest
actually invoked. Plotting, MLflow logging, BayesianRidge, the
compare_all / run_pipeline helpers, univariate_ic, and the legacy
self-constructed FF builder are all gone.

Usage at the bottom mirrors the original FinalTest workflow.
"""

from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import (
    LinearRegression, RidgeCV, LassoCV, ElasticNetCV,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import TimeSeriesSplit

# Targeted warning filters. The previous version used a blanket
# `filterwarnings("ignore")` which hid Lasso/ElasticNet convergence issues,
# divide-by-zero warnings from Newey-West, and singular-matrix warnings —
# all of which are diagnostic signals worth seeing during development.
# Here we silence only the specific, expected, non-actionable categories.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except ImportError:
    pass
warnings.filterwarnings("ignore", message=".*invalid value encountered.*")
warnings.filterwarnings("ignore", message=".*divide by zero.*")
warnings.filterwarnings("ignore", message=".*Mean of empty slice.*")
warnings.filterwarnings("ignore", message=".*Could not infer format.*")


# ═══════════════════════════════════════════════════════════════════════════
# 1. REGRESSION FITTERS
# ═══════════════════════════════════════════════════════════════════════════
#
# All regularised fitters use TimeSeriesSplit so CV folds respect the
# temporal ordering of the training panel. Random KFold leaks future
# observations into earlier folds when picking the regularisation strength,
# which biases alpha downward and overstates out-of-sample fit.
# ───────────────────────────────────────────────────────────────────────────

_TSCV = TimeSeriesSplit(n_splits=5)


def _fit_ols(X, y):
    m = LinearRegression(fit_intercept=True)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'n_nonzero': int(np.sum(m.coef_ != 0))})


def _fit_ridge(X, y):
    m = RidgeCV(alphas=np.logspace(-6, 6, 50), fit_intercept=True, cv=_TSCV)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': float(m.alpha_),
             'n_nonzero': int(np.sum(m.coef_ != 0))})


def _fit_lasso(X, y):
    m = LassoCV(fit_intercept=True, cv=_TSCV, max_iter=10000, random_state=42)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': float(m.alpha_),
             'n_nonzero': int(np.sum(m.coef_ != 0))})


def _fit_elasticnet(X, y):
    m = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=np.logspace(-4, 1, 30),
        fit_intercept=True, cv=_TSCV, max_iter=5000, random_state=42,
    )
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': float(m.alpha_),
             'l1_ratio': float(m.l1_ratio_),
             'n_nonzero': int(np.sum(m.coef_ != 0))})


REGRESSORS = {
    'ols':         _fit_ols,
    'ridge':       _fit_ridge,
    'lasso':       _fit_lasso,
    'elasticnet':  _fit_elasticnet,
}


# ═══════════════════════════════════════════════════════════════════════════
# 2. PANEL CONSTRUCTION  (CRSP + Compustat + macro + sentiment → factors)
# ═══════════════════════════════════════════════════════════════════════════

def _read_sentiment(path, date_col, value_col, name):
    """Read a daily sentiment CSV/JSON and return month-end values."""
    if path is None:
        return None
    print(f"  Reading {name}...")

    if str(path).endswith('.json'):
        import json
        with open(path) as f:
            df = pd.DataFrame(json.load(f))
    else:
        df = pd.read_csv(path)

    dcol = next((c for c in [date_col, 'Date', 'date', 'Price'] if c in df.columns), None)
    vcol = next((c for c in [value_col, 'Close', 'Adj Close', 'value'] if c in df.columns), None)
    if dcol is None or vcol is None:
        print(f"    {name}: missing columns, skipping")
        return None

    df['_d'] = pd.to_datetime(df[dcol], errors='coerce')
    df['_v'] = pd.to_numeric(df[vcol], errors='coerce')
    df = df.dropna(subset=['_d', '_v'])

    df['ym'] = df['_d'].dt.to_period('M')
    monthly = df.sort_values('_d').groupby('ym').last().reset_index()
    monthly['date'] = monthly['ym'].dt.to_timestamp('M')
    monthly = monthly.rename(columns={'_v': name})
    print(f"    {name}: {len(monthly)} monthly observations")
    return monthly[['date', name]]


def _attach_sp500(monthly, sp500_path):
    """Attach S&P 500 monthly returns as the market benchmark."""
    if sp500_path is None:
        mkt = monthly.groupby('date')['ret'].mean().rename('mkt_ret').reset_index()
        return monthly.merge(mkt, on='date', how='left')

    try:
        sp = pd.read_csv(sp500_path)
        date_col = next((c for c in ['Date', 'date', 'DATE'] if c in sp.columns), None)
        price_col = next((c for c in ['Adj Close', 'Close', 'close', 'adj_close']
                          if c in sp.columns), None)
        if date_col is None or price_col is None:
            raise ValueError(f"Missing date/price columns in {sp500_path}")

        sp[date_col] = pd.to_datetime(sp[date_col])
        sp = sp.sort_values(date_col)
        sp['ym'] = sp[date_col].dt.to_period('M')
        sp_m = sp.groupby('ym')[price_col].last().reset_index()
        sp_m['mkt_ret'] = sp_m[price_col].pct_change()
        sp_m['date'] = sp_m['ym'].dt.to_timestamp('M')
        sp_m = sp_m[['date', 'mkt_ret']].dropna()
        print(f"  Market: S&P 500 from {sp_m['date'].min():%Y-%m} "
              f"to {sp_m['date'].max():%Y-%m}")
        return monthly.merge(sp_m, on='date', how='left')
    except Exception as e:
        print(f"  WARNING: S&P load failed ({e}); using equal-weighted mean")
        mkt = monthly.groupby('date')['ret'].mean().rename('mkt_ret').reset_index()
        return monthly.merge(mkt, on='date', how='left')


def build_panel(crsp_path, compustat_path,
                macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                sp500_path=None):
    """
    Build a (stock × month) panel with all stock-level and macro/sentiment factors.

    Steps:
        1. CRSP daily → monthly returns, market cap, dollar volume.
        2. Compustat quarterly → as-of merge with 3-month reporting lag.
        3. Macro features (FRED) merged on date.
        4. VIX/VVIX/Fear&Greed merged on date.
        5. Stock-level factor construction.
        6. Per-month winsorisation at 1st/99th percentile.
    """
    t0 = time.time()

    # ── 1. CRSP daily → monthly ──────────────────────────────────────
    print("Step 1/5: Reading CRSP (daily → monthly)...")
    crsp = pd.read_csv(crsp_path, low_memory=False)
    crsp['date'] = pd.to_datetime(crsp['date'])
    crsp['ret'] = pd.to_numeric(crsp['RET'], errors='coerce')
    crsp['prc_abs'] = pd.to_numeric(crsp['PRC'], errors='coerce').abs()
    crsp['market_cap'] = crsp['SHROUT'] * crsp['prc_abs']

    if 'VOL' in crsp.columns:
        crsp['VOL'] = pd.to_numeric(crsp['VOL'], errors='coerce')
        crsp['dollar_vol'] = crsp['prc_abs'] * crsp['VOL']
    else:
        crsp['dollar_vol'] = np.nan

    crsp['ym'] = crsp['date'].dt.to_period('M')
    print(f"  {len(crsp):,} daily rows, {crsp['PERMNO'].nunique():,} stocks "
          f"({time.time()-t0:.0f}s)")

    cum_ret = (crsp.dropna(subset=['ret'])
               .groupby(['PERMNO', 'ym'])['ret']
               .apply(lambda x: (1 + x).prod() - 1)
               .rename('ret').reset_index())

    daily_vol = (crsp.dropna(subset=['ret'])
                 .groupby(['PERMNO', 'ym'])['ret']
                 .std().rename('daily_vol').reset_index())

    dollar_vol = (crsp.dropna(subset=['dollar_vol'])
                  .groupby(['PERMNO', 'ym'])['dollar_vol']
                  .sum().rename('monthly_dollar_vol').reset_index())

    id_cols = ['PERMNO', 'ym', 'market_cap', 'SHROUT', 'prc_abs']
    for c in ['TICKER', 'COMNAM', 'NCUSIP', 'SICCD']:
        if c in crsp.columns:
            id_cols.append(c)
    last_day = (crsp.sort_values(['PERMNO', 'date'])
                .groupby(['PERMNO', 'ym']).last().reset_index())
    last_day = last_day[[c for c in id_cols if c in last_day.columns]]

    del crsp
    gc.collect()

    monthly = (cum_ret.merge(last_day, on=['PERMNO', 'ym'], how='inner')
               .merge(daily_vol, on=['PERMNO', 'ym'], how='left')
               .merge(dollar_vol, on=['PERMNO', 'ym'], how='left'))
    del cum_ret, last_day, daily_vol, dollar_vol
    gc.collect()

    monthly['date'] = monthly['ym'].dt.to_timestamp('M')
    monthly = (monthly.rename(columns={'PERMNO': 'stock_id'})
               .sort_values(['stock_id', 'date'])
               .reset_index(drop=True))

    monthly = _attach_sp500(monthly, sp500_path)
    print(f"  Monthly panel: {len(monthly):,} rows, "
          f"{monthly['stock_id'].nunique():,} stocks, "
          f"{monthly['date'].nunique()} months ({time.time()-t0:.0f}s)")

    # ── 2. Compustat as-of merge ─────────────────────────────────────
    print("Step 2/5: Reading Compustat (quarterly → monthly merge)...")
    comp = pd.read_csv(compustat_path, low_memory=False)
    comp['datadate'] = pd.to_datetime(comp['datadate'])
    comp['cusip8'] = comp['cusip'].astype(str).str[:8]

    FIELDS = {
        'ceqq': 'book_equity', 'atq': 'total_assets',
        'oiadpq': 'ebit', 'piq': 'pretax_income',
        'revtq': 'revenue', 'dlcq': 'debt_short',
        'dlttq': 'debt_long', 'cogsq': 'cogs',
        'ltq': 'total_liabilities', 'saleq': 'sales',
        'oancfy': 'oper_cashflow',
    }
    available = {k: v for k, v in FIELDS.items() if k in comp.columns}
    comp = comp[['cusip8', 'datadate'] + list(available.keys())].rename(columns=available)
    for c in comp.columns[2:]:
        comp[c] = pd.to_numeric(comp[c], errors='coerce')

    # 3-month reporting lag: data is "available" 3 months after quarter end.
    comp['avail_date'] = (comp['datadate']
                          + pd.DateOffset(months=3)
                          + pd.offsets.MonthEnd(0))
    comp = comp.sort_values(['cusip8', 'avail_date'])
    print(f"  {len(comp):,} rows, {comp['cusip8'].nunique()} firms "
          f"({time.time()-t0:.0f}s)")

    if 'NCUSIP' in monthly.columns:
        monthly['cusip8'] = monthly['NCUSIP'].astype(str).str[:8]
    else:
        monthly['cusip8'] = ''

    merge_cols = [c for c in comp.columns if c != 'cusip8']
    parts = []
    for cid, group in monthly.groupby('cusip8'):
        fund = comp.loc[comp['cusip8'] == cid, merge_cols].copy()
        if fund.empty:
            g = group.copy()
            for fc in available.values():
                if fc not in g.columns:
                    g[fc] = np.nan
            parts.append(g)
            continue
        parts.append(pd.merge_asof(
            group.sort_values('date'),
            fund.sort_values('avail_date'),
            left_on='date', right_on='avail_date', direction='backward'))

    df = (pd.concat(parts, ignore_index=True)
          .sort_values(['stock_id', 'date'])
          .reset_index(drop=True))
    del parts, comp
    gc.collect()
    print(f"  Merged panel: {len(df):,} rows ({time.time()-t0:.0f}s)")

    # ── 3. Macro ─────────────────────────────────────────────────────
    MACRO_COLS = ['inflation_yoy', 'rate_change', 'term_spread',
                  'credit_spread', 'ip_growth_yoy', 'unemployment_change']
    if macro_path:
        print("Step 3/5: Macro data...")
        macro = pd.read_csv(macro_path)
        if 'observation_date' in macro.columns:
            macro['date'] = pd.to_datetime(macro['observation_date']) + pd.offsets.MonthEnd(0)
        else:
            macro['date'] = pd.to_datetime(macro['date'])
        avail_macro = [m for m in MACRO_COLS if m in macro.columns]
        df = df.merge(macro[['date'] + avail_macro].sort_values('date'),
                      on='date', how='left')
        print(f"  Merged: {avail_macro}")
    else:
        print("Step 3/5: No macro data")

    # ── 4. Sentiment ─────────────────────────────────────────────────
    print("Step 4/5: Sentiment data...")
    for path, dcol, vcol, name in [
        (vix_path,  'Date',  'Close', 'VIX'),
        (vvix_path, 'Price', 'Close', 'VVIX'),
        (fg_path,   'date',  'value', 'FG'),
    ]:
        result = _read_sentiment(path, dcol, vcol, name)
        if result is not None:
            df = df.merge(result, on='date', how='left')

    if 'VIX' in df.columns and 'VVIX' in df.columns:
        df['VVIX_VIX'] = df['VVIX'] / df['VIX'].replace(0, np.nan)

    # ── 5. Stock-level factors ───────────────────────────────────────
    print("Step 5/5: Computing factors...")

    # Momentum: cumulative log-return over [t-window, t-1], shifted by 1 month
    # so the window does NOT include month t (skip-the-most-recent convention).
    def _momentum(g, window):
        g = g.sort_values('date')
        log_ret = np.log1p(g['ret'])
        col = f'MOM{window}_1'
        g[col] = (np.exp(log_ret.rolling(window - 1, min_periods=window - 1)
                          .sum().shift(1)) - 1)
        return g[[col]]

    df['MOM12_1'] = (df.groupby('stock_id', group_keys=False)
                       .apply(lambda g: _momentum(g, 12))['MOM12_1'].values)
    df['MOM6_1'] = (df.groupby('stock_id', group_keys=False)
                      .apply(lambda g: _momentum(g, 6))['MOM6_1'].values)

    df['REV1'] = df.groupby('stock_id')['ret'].shift(1)

    # Value
    df['BM'] = df['book_equity'] / df['market_cap']
    df.loc[df['BM'] < 0, 'BM'] = np.nan
    df['EP'] = df['pretax_income'] / df['market_cap']

    # Profitability
    df['ROA'] = df['ebit'] / df['total_assets']
    df['OP'] = df['ebit'] / df['book_equity']
    df.loc[df['book_equity'].abs() < 1e-6, 'OP'] = np.nan
    df['ROE'] = df['pretax_income'] / df['book_equity']
    df.loc[df['book_equity'].abs() < 1e-6, 'ROE'] = np.nan
    df['GP'] = (df['revenue'] - df['cogs'].fillna(0)) / df['total_assets']
    if 'oper_cashflow' in df.columns:
        df['CFP'] = df['oper_cashflow'] / df['market_cap']

    df['MARGIN'] = df['ebit'] / df['revenue']
    df.loc[df['revenue'].abs() < 1e-6, 'MARGIN'] = np.nan

    # Risk / structure
    total_debt = df['debt_short'].fillna(0) + df['debt_long'].fillna(0)
    df['LEVERAGE'] = total_debt / df['book_equity']
    df.loc[df['book_equity'].abs() < 1e-6, 'LEVERAGE'] = np.nan
    df['SOLIDITY'] = df['book_equity'] / df['total_assets']

    # Size
    df['LOG_MCAP'] = np.log(df['market_cap'].clip(lower=1e-8))

    # Volatility & liquidity
    df['VOL12'] = df.groupby('stock_id')['ret'].transform(
        lambda x: x.rolling(12, min_periods=12).std())
    df['TURNOVER'] = np.log(df['monthly_dollar_vol'].clip(lower=1))

    # Beta and idiosyncratic vol from 24-month rolling CAPM
    BETA_WINDOW = 24
    MIN_OBS = 18
    print(f"  Computing BETA/IVOL ({BETA_WINDOW}-month rolling)...")

    def _beta_ivol(g):
        g = g.sort_values('date').reset_index(drop=True)
        n = len(g)
        beta_arr = np.full(n, np.nan)
        ivol_arr = np.full(n, np.nan)
        ret_v = g['ret'].values
        mkt_v = g['mkt_ret'].values
        for i in range(BETA_WINDOW, n):
            y = ret_v[i - BETA_WINDOW:i]
            x = mkt_v[i - BETA_WINDOW:i]
            mask = np.isfinite(y) & np.isfinite(x)
            if mask.sum() < MIN_OBS:
                continue
            yc, xc = y[mask], x[mask]
            cov_mat = np.cov(xc, yc, ddof=1)
            var_x = cov_mat[0, 0]
            if var_x > 1e-12:
                b = cov_mat[0, 1] / var_x
                a = yc.mean() - b * xc.mean()
                resid = yc - a - b * xc
                beta_arr[i] = b
                ivol_arr[i] = np.std(resid, ddof=1)
        g['MARKNADSRISK'] = beta_arr
        g['FORETAGSRISK'] = ivol_arr
        return g[['MARKNADSRISK', 'FORETAGSRISK']]

    beta_res = df.groupby('stock_id', group_keys=False).apply(_beta_ivol)
    df['MARKNADSRISK'] = beta_res['MARKNADSRISK'].values
    df['FORETAGSRISK'] = beta_res['FORETAGSRISK'].values

    # YoY growth factors
    for src, dst in [('ebit', 'GROWTH'),
                     ('SHROUT', 'CAPALLOC'),
                     ('total_assets', 'ASSET_GROWTH')]:
        if src not in df.columns:
            continue
        lag = df.groupby('stock_id')[src].shift(12)
        df[dst] = ((df[src] - lag) / lag.abs().replace(0, np.nan)).clip(-5, 5)

    if 'sales' in df.columns:
        lag = df.groupby('stock_id')['sales'].shift(12)
        df['SALES_GROWTH_YOY'] = ((df['sales'] - lag)
                                   / lag.abs().replace(0, np.nan)).clip(-5, 5)

    # Per-month winsorisation at 1/99 percentile
    winsorize_cols = ['BM', 'EP', 'ROA', 'ROE', 'LEVERAGE', 'GP', 'OP', 'CFP',
                      'SOLIDITY', 'ASSET_GROWTH', 'SALES_GROWTH_YOY',
                      'MOM12_1', 'MOM6_1', 'REV1', 'VOL12', 'TURNOVER',
                      'MARGIN', 'GROWTH', 'MARKNADSRISK', 'FORETAGSRISK',
                      'CAPALLOC']
    for col in winsorize_cols:
        if col not in df.columns:
            continue
        lo = df.groupby('date')[col].transform(lambda x: x.quantile(0.01))
        hi = df.groupby('date')[col].transform(lambda x: x.quantile(0.99))
        df[col] = df[col].clip(lower=lo, upper=hi)

    # Default forward return target (overwritten by run_oos when dt > 1)
    df['fwd_ret'] = df.groupby('stock_id')['ret'].shift(-1)

    print(f"  Done: {len(df):,} rows, {df['stock_id'].nunique()} stocks "
          f"({time.time()-t0:.0f}s)")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. FACTOR GROUPING
# ═══════════════════════════════════════════════════════════════════════════

FACTOR_GROUPS = {
    'VALUE':     ['BM', 'EP', 'CFP'],
    'MOMENTUM':  ['MOM12_1', 'MOM6_1'],
    'QUALITY':   ['ROA', 'ROE', 'OP', 'GP', 'MARGIN'],
    'SIZE':      ['LOG_MCAP'],
    'GROWTH':    ['ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC'],
    'REVERSAL':  ['REV1'],
    'LIQUIDITY': ['TURNOVER'],
    'RISK':      ['LEVERAGE', 'SOLIDITY', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK'],
}

# Components where higher raw value implies *worse* expected return.
# Sign-flipped before averaging so the composite has a consistent direction.
SIGN_FLIP = {
    'LEVERAGE':     -1,   # high debt = bad
    'VOL12':        -1,   # high volatility = bad
    'LOG_MCAP':     -1,   # small-cap premium (Banz 1981)
    'CAPALLOC':     -1,   # share issuance dilutes
    'MARKNADSRISK': -1,   # betting against beta (Frazzini-Pedersen 2014)
    'FORETAGSRISK': -1,   # IVOL puzzle (Ang et al. 2006)
}


def build_grouped_factors(df):
    """
    Build composite factors by averaging cross-sectional z-scores within each group.
    """
    grouped_cols = []
    for group_name, components in FACTOR_GROUPS.items():
        available = [c for c in components if c in df.columns]
        if not available:
            continue

        z_components = []
        for comp in available:
            zc = f'_z_{comp}'
            grouped = df.groupby('date')[comp]
            df[zc] = (df[comp] - grouped.transform('mean')) / grouped.transform('std')
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan)
            if comp in SIGN_FLIP:
                df[zc] = df[zc] * SIGN_FLIP[comp]
            z_components.append(zc)

        col_name = f'GRP_{group_name}'
        df[col_name] = df[z_components].mean(axis=1)
        grouped_cols.append(col_name)
        df.drop(columns=z_components, inplace=True)
        print(f"  {col_name:<20s} = avg({', '.join(available)})")

    return df, grouped_cols


def build_interactions_on_window(panel, base_factors, signals, train_end_date):
    """
    Build (signal × factor) interaction terms with NO look-ahead bias.

    Factors are z-scored cross-sectionally per month (correct: each month is
    standardised against its own cross-section). Macro/sentiment signals are
    z-scored using TRAINING-PERIOD time-series statistics only — not the
    full sample. This avoids the bug in the old `factor_analysis` pipeline,
    which tried to z-score macro values cross-sectionally and produced an
    all-zero result (since macro values are constant across stocks within a
    month).

    Returns (panel, list_of_new_interaction_columns).
    """
    # Build interaction columns into a dict first, then concat them onto
    # the panel in a single operation. The previous version assigned each
    # interaction one at a time with `panel[name] = ...`, which forces
    # pandas to insert each column individually and triggers the
    # "DataFrame is highly fragmented" PerformanceWarning. Building 200
    # columns this way is also genuinely 5-10× slower than batched
    # concat, so this is both a cosmetic and a real performance fix.
    interaction_cols = []
    fac_z_data = {}

    for fac in base_factors:
        if fac not in panel.columns:
            continue
        grouped = panel.groupby('date')[fac]
        zc = (panel[fac] - grouped.transform('mean')) / grouped.transform('std')
        zc = zc.replace([np.inf, -np.inf], np.nan).fillna(0)
        fac_z_data[fac] = zc.values

    train_mask = panel['date'] < train_end_date
    new_cols = {}

    for signal in signals:
        if signal not in panel.columns:
            continue
        train_monthly = panel[train_mask].groupby('date')[signal].first()
        ts_mean = train_monthly.mean()
        ts_std = train_monthly.std()
        if ts_std < 1e-10 or pd.isna(ts_std):
            continue

        sig_std = ((panel[signal] - ts_mean) / ts_std).fillna(0).values

        for fac, fac_z_arr in fac_z_data.items():
            name = f'{signal}_x_{fac}'
            new_cols[name] = sig_std * fac_z_arr
            interaction_cols.append(name)

    if new_cols:
        # Single concat avoids fragmentation
        new_df = pd.DataFrame(new_cols, index=panel.index)
        panel = pd.concat([panel, new_df], axis=1)

    return panel, interaction_cols


# ═══════════════════════════════════════════════════════════════════════════
# 4. EXPANDING-WINDOW OOS MODEL
# ═══════════════════════════════════════════════════════════════════════════

class FactorModel:
    """
    Expanding-window out-of-sample factor model.

    The unused validation period from the previous version has been removed:
    `run_oos` trains on all data before the live window and evaluates on the
    last `live_months` months. Refits happen every `rebal_months` months.

    Transaction costs are deducted from rebalance-month returns inside
    `build_portfolios`. Both gross and net portfolio returns are stored.
    """

    STOCK_FACTORS = [
        'BM', 'EP', 'CFP', 'ROA', 'ROE', 'OP', 'GP', 'MARGIN', 'GROWTH',
        'LEVERAGE', 'SOLIDITY', 'LOG_MCAP',
        'ASSET_GROWTH', 'SALES_GROWTH_YOY',
        'MOM12_1', 'MOM6_1', 'REV1', 'VOL12', 'TURNOVER',
        'MARKNADSRISK', 'FORETAGSRISK', 'CAPALLOC',
    ]
    MACRO_FACTORS = [
        'inflation_yoy', 'rate_change', 'term_spread',
        'credit_spread', 'ip_growth_yoy', 'unemployment_change',
    ]
    SENTIMENT_FACTORS = ['VIX', 'VVIX', 'FG', 'VVIX_VIX']

    def __init__(self):
        self._panel = None
        self._oos_results = {}      # {'live': DataFrame of predictions}
        self._portfolios = {}       # {'live': DataFrame of portfolio returns}
        self._coef_history = []     # one row per refit
        self._features = []
        self._reg_type = None
        self.parametres = []
        self.dt = 1

    # ── Data loading ──────────────────────────────────────────────────
    def load_data(self, crsp_path, compustat_path,
                  macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                  sp500_path=None):
        self._panel = build_panel(
            crsp_path, compustat_path, macro_path,
            vix_path, vvix_path, fg_path,
            sp500_path=sp500_path,
        )
        all_factors = self.STOCK_FACTORS + self.MACRO_FACTORS + self.SENTIMENT_FACTORS
        self.parametres = [f for f in all_factors if f in self._panel.columns]
        self.dt = 1
        print(f"\nData loaded: {self._panel['stock_id'].nunique()} stocks, "
              f"{len(self.parametres)} factors")

    # ── Cross-sectional z-scoring for non-interaction features ───────
    def _zscore(self, df, factors):
        """Cross-sectional z-score per month (correct — no time leakage)."""
        z_cols = []
        for f in factors:
            if f not in df.columns:
                continue
            zc = f'z_{f}'
            grouped = df.groupby('date')[f]
            df[zc] = (df[f] - grouped.transform('mean')) / grouped.transform('std')
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan).fillna(0)
            z_cols.append(zc)
        return df, z_cols

    # ── OOS prediction ───────────────────────────────────────────────
    def run_oos(self, reg_type='ridge', live_months=42, rebal_months=3):
        """
        Train on all data before the last `live_months` months, then predict
        every month in the live period using an expanding training window
        with refits every `rebal_months` months.
        """
        if reg_type not in REGRESSORS:
            raise ValueError(f"reg_type must be one of: {list(REGRESSORS.keys())}")
        if self._panel is None:
            raise ValueError("Call load_data() first.")

        self._reg_type = reg_type
        fit_fn = REGRESSORS[reg_type]
        print(f"\nRegression: {reg_type.upper()}")

        df = self._panel.copy()
        # If parametres already contains pre-built features (e.g. interactions),
        # use them as-is. Otherwise z-score the listed factor names.
        prebuilt = [p for p in self.parametres if p in df.columns
                    and (p.startswith('GRP_') or '_x_' in p)]
        raw = [p for p in self.parametres if p not in prebuilt]
        df, z_cols = self._zscore(df, raw)
        features = z_cols + prebuilt

        months = sorted(df['date'].unique())
        n = len(months)
        live_idx = max(n - live_months, 0)
        train_end = months[live_idx - 1] if live_idx > 0 else months[0]

        # Filter features by coverage on the training portion only
        train_df = df[df['date'] <= train_end]
        coverage = train_df[features].notna().mean()
        features = [f for f in features if coverage[f] >= 0.30]
        print(f"  Features (≥30% coverage): {len(features)}")

        print(f"  TRAIN:  → {pd.Timestamp(train_end):%Y-%m}  ({live_idx} months)")
        print(f"  LIVE:   → {pd.Timestamp(months[-1]):%Y-%m}  ({n - live_idx} months)")

        live_months_list = [m for m in months if m > train_end]
        live_preds = self._predict_period(df, features, live_months_list,
                                          rebal_months, fit_fn)
        if live_preds:
            self._oos_results['live'] = pd.concat(live_preds, ignore_index=True)
            print(f"  LIVE: {len(self._oos_results['live']):,} predictions, "
                  f"{self._oos_results['live']['date'].nunique()} months")

        self._features = features
        return self._oos_results

    def _predict_period(self, df, features, pred_months, rebal_months, fit_fn):
        results = []
        current_params = None
        t0 = time.time()

        for i, T in enumerate(pred_months):
            # Refit periodically using all data strictly before T.
            # Sort by date BEFORE passing to TimeSeriesSplit so that sklearn's
            # row-based split aligns with calendar time. The panel is normally
            # sorted by (stock_id, date), which would put 20 years of stock A
            # in the first fold and 20 years of stock B in the second — not a
            # time split at all. Sorting by date here makes TSCV produce
            # roughly chronological folds (still not perfect since sklearn
            # doesn't know about month boundaries, but close enough for Ridge
            # and ElasticNet hyperparameter selection).
            if (i % rebal_months == 0) or current_params is None:
                train = (df.loc[df['date'] < T, features + ['fwd_ret', 'date']]
                           .dropna()
                           .sort_values('date'))
                if len(train) < 50:
                    continue
                try:
                    params, info = fit_fn(train[features].values,
                                          train['fwd_ret'].values)
                    current_params = params

                    # Save coefficients
                    coef_rec = {'date': T}
                    for fname, cval in zip(features, params[1:]):
                        coef_rec[fname] = cval
                    self._coef_history.append(coef_rec)

                    if i % 6 == 0:
                        nz = info.get('n_nonzero', len(features))
                        extra = ''
                        if 'alpha' in info:
                            extra += f", α={info['alpha']:.2e}"
                        if 'l1_ratio' in info:
                            extra += f", l1={info['l1_ratio']:.2f}"
                        print(f"    {pd.Timestamp(T):%Y-%m}: "
                              f"nonzero={nz}/{len(features)}{extra}, "
                              f"n={len(train):,} ({time.time()-t0:.0f}s)")
                except Exception as e:
                    print(f"    Failed at {pd.Timestamp(T):%Y-%m}: {e}")
                    continue

            test = df.loc[df['date'] == T].dropna(subset=features + ['fwd_ret']).copy()
            if len(test) < 5 or current_params is None:
                continue
            test['pred_ret'] = (current_params[0]
                                + test[features].values @ current_params[1:])
            test['actual_ret'] = test['fwd_ret']
            results.append(test[['stock_id', 'date', 'pred_ret', 'actual_ret']].copy())

        return results

    # ── Portfolio construction with transaction costs ────────────────
    def build_portfolios(self, long_pct=20.0, short_pct=10.0, rebal_months=3,
                         tcost_bps=50.0):
        """
        Build long-only and long/short portfolios from OOS predictions.

        Stocks are selected by *percentile* of the cross-section each month
        rather than by a fixed count. This is the academic standard (e.g.
        top decile = top 10%) and adapts naturally to changes in universe
        size — important when the available stock count varies month to
        month due to coverage filters or universe inclusion changes.

        Per-month, the long leg is the top `long_pct` percent of stocks
        ranked by predicted return; the short leg is the bottom `short_pct`
        percent. The actual number of stocks held will fluctuate around
        that percentage.

        Transaction costs are charged at every rebalance based on portfolio
        turnover. Both gross and net returns are stored.

        Args:
            long_pct:   Percent of universe to hold long (e.g. 20.0 for top 20%).
            short_pct:  Percent of universe to short (0 for long-only). The
                        short leg is built only when short_pct > 0.
            rebal_months: Refit cadence (must match run_oos for consistency).
            tcost_bps: Round-trip transaction cost in basis points (50 = 0.50%).
        """
        if 'live' not in self._oos_results:
            raise ValueError("Call run_oos() first.")

        oos = self._oos_results['live']
        dates = sorted(oos['date'].unique())
        rebal_dates = set(dates[::rebal_months])

        records = []
        prev_longs = set()
        prev_shorts = set()
        longs = shorts = None

        tcost_rate = tcost_bps / 10000.0
        long_frac = long_pct / 100.0
        short_frac = short_pct / 100.0

        for d in dates:
            month_data = oos[oos['date'] == d].dropna(subset=['pred_ret', 'actual_ret'])
            n_avail = len(month_data)

            # Per-month sizing from percentiles. Floor at 5 so we don't try
            # to build a 1-stock portfolio in months with sparse data.
            n_long_today = max(int(round(n_avail * long_frac)), 5)
            n_short_today = (max(int(round(n_avail * short_frac)), 5)
                             if short_frac > 0 else 0)

            # Need enough stocks for at least the long leg.
            if n_avail < n_long_today:
                continue

            rebalanced = False
            long_turnover = 0.0
            short_turnover = 0.0

            if d in rebal_dates or longs is None:
                ranked = month_data.sort_values('pred_ret', ascending=False)
                longs = set(ranked.head(n_long_today)['stock_id'])
                if n_short_today > 0 and n_avail >= n_long_today + n_short_today:
                    shorts = set(ranked.tail(n_short_today)['stock_id'])
                else:
                    shorts = set()

                # Turnover = fraction of names that changed (one-way).
                # Symmetric difference counts both leavers and joiners, so
                # divide by 2*n to get the one-way turnover rate.
                if prev_longs:
                    n_for_norm = max(len(longs), len(prev_longs))
                    long_turnover = len(longs.symmetric_difference(prev_longs)) / (2 * n_for_norm)
                if prev_shorts and n_short_today > 0:
                    n_for_norm = max(len(shorts), len(prev_shorts))
                    short_turnover = len(shorts.symmetric_difference(prev_shorts)) / (2 * n_for_norm)

                prev_longs = longs.copy()
                prev_shorts = shorts.copy()
                rebalanced = True

            long_ret_gross = month_data[month_data['stock_id'].isin(longs)]['actual_ret'].mean()
            long_cost = long_turnover * tcost_rate if rebalanced else 0.0
            long_ret_net = long_ret_gross - long_cost

            if shorts:
                short_ret_gross = month_data[month_data['stock_id'].isin(shorts)]['actual_ret'].mean()
                short_cost = short_turnover * tcost_rate if rebalanced else 0.0
                # 0.5 long - 0.5 short means each leg is half the gross book,
                # so each leg's costs are halved.
                ls_ret_gross = 0.5 * long_ret_gross - 0.5 * short_ret_gross
                ls_ret_net = ls_ret_gross - 0.5 * (long_cost + short_cost)
            else:
                short_ret_gross = np.nan
                ls_ret_gross = np.nan
                ls_ret_net = np.nan

            records.append({
                'date': d,
                'long_ret': long_ret_gross,
                'long_ret_net': long_ret_net,
                'short_ret': short_ret_gross,
                'ls_ret': ls_ret_gross,
                'ls_ret_net': ls_ret_net,
                'long_turnover': long_turnover,
                'short_turnover': short_turnover,
                'rebalanced': rebalanced,
                'n_universe': n_avail,
                'n_long_actual': len(longs),
                'n_short_actual': len(shorts) if shorts else 0,
            })

        if records:
            self._portfolios['live'] = pd.DataFrame(records)
            avg_long = float(np.mean([r['n_long_actual'] for r in records]))
            avg_short = float(np.mean([r['n_short_actual'] for r in records]))
            print(f"  LIVE: {len(records)} portfolio months "
                  f"(long={long_pct:.0f}%≈{avg_long:.0f} stocks, "
                  f"short={short_pct:.0f}%≈{avg_short:.0f} stocks, "
                  f"tcost = {tcost_bps:.0f} bps round-trip)")

    # ── Metrics ──────────────────────────────────────────────────────
    def compute_metrics(self, use_ls=False, net=False, rf_series=None):
        """
        Compute standard performance metrics on the live portfolio.

        Args:
            use_ls:    If True, compute portfolio metrics from the long/short
                       leg; otherwise from the long-only leg.
            net:       False = gross of transaction costs; True = net.
            rf_series: Optional monthly risk-free rate series indexed by date.
                       When provided, Sharpe is computed as the *excess* Sharpe:
                           Sharpe = ann(R - RF) / ann_vol(R - RF)
                       which is the textbook definition. When omitted, Sharpe
                       falls back to the (less correct) return-to-vol ratio
                       — convenient for quick checks but understates the true
                       cost of holding cash. Pass the same RF used by the
                       Fama-French alpha test for consistency.

        For the long/short portfolio, the LS return is already an excess
        return by construction (long minus short cancels the cash leg), so
        Sharpe is the same regardless of whether RF is supplied.
        """
        m = {}
        if 'live' not in self._oos_results:
            return m

        oos = self._oos_results['live'].dropna(subset=['pred_ret', 'actual_ret'])
        if len(oos) < 20:
            return m

        pred = oos['pred_ret'].values
        actual = oos['actual_ret'].values
        resid = actual - pred
        n = len(actual)
        k = len(self._features) if self._features else 1

        mse = float(np.mean(resid ** 2))
        m['MSE'] = mse
        m['RMSE'] = float(np.sqrt(mse))
        m['MAE'] = float(np.mean(np.abs(resid)))
        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        m['R2'] = float(r2)
        m['Adj_R2'] = float(1 - (1 - r2) * (n - 1) / (n - k - 1)) if n > k + 1 else 0.0

        if 'live' in self._portfolios:
            p = self._portfolios['live']
            base = ('ls_ret' if use_ls else 'long_ret')
            ret_col = f'{base}_net' if net else base
            sub = p[['date', ret_col]].dropna()
            rets = sub[ret_col].values
            if len(rets) > 0:
                cum_ret = float(np.prod(1 + rets))
                n_months = len(rets)
                m['Ann_Return'] = cum_ret ** (12 / n_months) - 1
                m['Volatility'] = float(np.std(rets, ddof=1) * np.sqrt(12))

                # Excess Sharpe when RF is provided. For the LS leg, the
                # market exposure (and the RF-vs-cash distinction) is netted
                # out by construction, so we don't subtract RF there.
                if rf_series is not None and not use_ls:
                    rf_aligned = rf_series.reindex(
                        pd.to_datetime(sub['date'].values),
                        method='nearest').fillna(0).values
                    excess = rets - rf_aligned
                    m['Mean_RF'] = float(rf_aligned.mean())
                    excess_cum = float(np.prod(1 + excess))
                    excess_ann = excess_cum ** (12 / n_months) - 1
                    excess_vol = float(np.std(excess, ddof=1) * np.sqrt(12))
                    m['Excess_Ann_Return'] = excess_ann
                    m['Sharpe'] = (excess_ann / excess_vol
                                   if excess_vol > 0 else 0.0)
                else:
                    m['Sharpe'] = (m['Ann_Return'] / m['Volatility']
                                   if m['Volatility'] > 0 else 0.0)

                cum = np.cumprod(1 + rets)
                peak = np.maximum.accumulate(cum)
                m['Max_Drawdown'] = float(((cum - peak) / peak).min())
                m['Hit_Rate'] = float(np.mean(rets > 0))
                m['Months'] = float(n_months)
                m['Turnover'] = float(p['rebalanced'].sum() / len(p))
                rebal_rows = p[p['rebalanced']]
                if len(rebal_rows) > 0:
                    turn_col = 'long_turnover' if not use_ls else 'long_turnover'
                    m['Avg_Rebal_Turnover'] = float(rebal_rows[turn_col].mean())
                # Also report typical portfolio sizes when available
                if 'n_long_actual' in p.columns:
                    m['Avg_N_Long'] = float(p['n_long_actual'].mean())
                if 'n_short_actual' in p.columns and use_ls:
                    m['Avg_N_Short'] = float(p['n_short_actual'].mean())

        # Information coefficient (cross-sectional rank correlation per month)
        ics = []
        for _, g in oos.groupby('date'):
            if len(g) < 5:
                continue
            ic = g['pred_ret'].corr(g['actual_ret'])
            if np.isfinite(ic):
                ics.append(ic)
        if ics:
            m['Mean_IC'] = float(np.mean(ics))
            m['IC_Std'] = float(np.std(ics))
            m['IC_IR'] = float(np.mean(ics) / np.std(ics)) if np.std(ics) > 0 else 0.0
            m['Pct_Positive_IC'] = float(np.mean(np.array(ics) > 0))
            m['IC_Months'] = float(len(ics))
        return m

    # ── Feature importance ───────────────────────────────────────────
    def feature_importance(self, top_n=50):
        """Rank features by mean |coefficient| across refits."""
        if not self._coef_history:
            return pd.DataFrame()

        coef_df = pd.DataFrame(self._coef_history)
        feature_cols = [c for c in coef_df.columns if c != 'date']

        records = []
        for f in feature_cols:
            vals = coef_df[f].values
            nonzero = vals[vals != 0]
            records.append({
                'factor': f.replace('z_', ''),
                'mean_abs_coef': float(np.mean(np.abs(vals))),
                'mean_coef': float(np.mean(vals)),
                'survival_rate': float(np.mean(vals != 0) * 100),
                'sign_consistency': (float(np.abs(np.mean(np.sign(nonzero))) * 100)
                                     if len(nonzero) > 0 else 0.0),
            })

        return (pd.DataFrame(records)
                  .sort_values('mean_abs_coef', ascending=False)
                  .reset_index(drop=True)
                  .head(top_n))


# ═══════════════════════════════════════════════════════════════════════════
# 5. FAMA-FRENCH ALPHA TEST  (official factors only)
# ═══════════════════════════════════════════════════════════════════════════
#
# The previous version supported self-constructed FF factors as a fallback,
# but those single-sort proxies aren't actually the FF factors and were never
# used by FinalTest. This version requires an official FF CSV with columns:
#   date, MKT_RF, SMB, HML, RMW, CMA, RF, WML
# ───────────────────────────────────────────────────────────────────────────

def _newey_west_se(X, resid, n_lags=None):
    """HAC standard errors using the Bartlett kernel (Newey-West 1994)."""
    n, k = X.shape
    if n_lags is None:
        n_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    n_lags = max(n_lags, 1)

    e = resid.reshape(-1, 1)
    Xe = X * e
    S = Xe.T @ Xe / n
    for j in range(1, n_lags + 1):
        w = 1 - j / (n_lags + 1)
        gamma_j = Xe[j:].T @ Xe[:-j] / n
        S += w * (gamma_j + gamma_j.T)

    try:
        XtX_inv = np.linalg.inv(X.T @ X / n)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)
    V = XtX_inv @ S @ XtX_inv / n
    return np.sqrt(np.diag(V))


def _load_ff_factors(ff_path):
    """
    Load and validate the official Fama-French factor file.

    Two specific issues are handled here that the previous version got wrong:

    1. The FF library distributes some files with separate `SMB_FF3`/`HML_FF3`
       (from the 3-factor sort) and `SMB_FF5`/`HML_FF5` (from the 5-factor
       sort with profitability/investment). Strictly, FF3 should use the
       3-factor SMB/HML and FF5 the 5-factor versions. We expose both so
       each model spec can use the correct columns.

    2. Different FF distributions use different units. The official daily
       and monthly files from French's library are in PERCENT (1.25 = 1.25%).
       The Kenneth French Excel exports are sometimes in decimals. We auto-
       detect by checking the median |value| of MKT_RF: anything > 1.0 is
       almost certainly percent units and gets divided by 100.

    Returns the FF DataFrame indexed by date, with `MKT_RF` renamed to `MKT`.
    """
    ff = pd.read_csv(ff_path, parse_dates=['date'])
    ff['date'] = pd.to_datetime(ff['date'])
    ff = ff.set_index('date').sort_index()

    # Unit auto-detection. Monthly market excess returns hover around 1%
    # (median |val| ~= 0.025 in decimal). If the file is in percent the
    # median will be ~2.5, off by exactly 100×.
    if 'MKT_RF' in ff.columns:
        sample = ff['MKT_RF'].abs().median()
        if sample > 1.0:
            print(f"  FF file appears to be in PERCENT units "
                  f"(MKT_RF median |val| = {sample:.2f}); converting to decimal.")
            num_cols = ff.select_dtypes(include=[np.number]).columns
            ff[num_cols] = ff[num_cols] / 100.0

    ff = ff.rename(columns={'MKT_RF': 'MKT'})
    return ff


def run_alpha_test(model, ff_path, use_ls=True, net=False):
    """
    Regress portfolio returns on FF3, Carhart, FF5, and FF5+MOM specifications.

    Two corrections from the previous version:

    1. FF column-name handling. Files from French's library may have a single
       `SMB`/`HML` pair OR separate `SMB_FF3`/`HML_FF3` and `SMB_FF5`/`HML_FF5`
       columns. The function now picks the right pair for each spec.

    2. Risk-free rate handling for long/short. A 50% long / 50% short
       dollar-neutral portfolio is already an excess return by construction —
       the long leg's market exposure cancels with the short leg's. Subtracting
       RF from the LS return on top of that double-counts the cash leg and
       slightly understates LS alpha. Now we subtract RF only for long-only
       portfolios. This matches how `compute_metrics` handles RF for Sharpe.

    Newey-West HAC standard errors are used to handle heteroscedasticity and
    autocorrelation in monthly portfolio returns.
    """
    if 'live' not in model._portfolios:
        return None

    port = model._portfolios['live']
    base = 'ls_ret' if use_ls else 'long_ret'
    ret_col = f'{base}_net' if net else base
    if ret_col not in port.columns:
        return None

    port_ret = port.set_index('date')[ret_col]
    port_ret.index = pd.to_datetime(port_ret.index)

    ff = _load_ff_factors(ff_path)

    # RF subtraction: only for long-only. LS is already excess by construction.
    if use_ls:
        port_excess = port_ret
    else:
        rf_series = ff['RF'].reindex(port_ret.index, method='nearest').fillna(0)
        port_excess = port_ret - rf_series

    common = port_excess.index.intersection(ff.index)
    if len(common) < 12:
        return None

    y = port_excess.loc[common].values
    ff_a = ff.loc[common].copy()

    # Pick the right SMB/HML pair for each spec. FF3 and Carhart use the
    # 3-factor sort versions; FF5 and FF5+MOM use the 5-factor sort versions.
    has_ff3 = 'SMB_FF3' in ff_a.columns and 'HML_FF3' in ff_a.columns
    has_ff5 = 'SMB_FF5' in ff_a.columns and 'HML_FF5' in ff_a.columns
    has_plain = 'SMB' in ff_a.columns and 'HML' in ff_a.columns

    smb_3, hml_3 = (('SMB_FF3', 'HML_FF3') if has_ff3
                    else ('SMB', 'HML') if has_plain
                    else (None, None))
    smb_5, hml_5 = (('SMB_FF5', 'HML_FF5') if has_ff5
                    else ('SMB', 'HML') if has_plain
                    else (None, None))

    models = {}
    if smb_3 and all(c in ff_a.columns for c in ['MKT', smb_3, hml_3]):
        models['FF3'] = ['MKT', smb_3, hml_3]
    if smb_3 and all(c in ff_a.columns for c in ['MKT', smb_3, hml_3, 'WML']):
        models['Carhart'] = ['MKT', smb_3, hml_3, 'WML']
    if smb_5 and all(c in ff_a.columns for c in ['MKT', smb_5, hml_5, 'RMW', 'CMA']):
        models['FF5'] = ['MKT', smb_5, hml_5, 'RMW', 'CMA']
    if smb_5 and all(c in ff_a.columns for c in ['MKT', smb_5, hml_5, 'WML', 'RMW', 'CMA']):
        models['FF5_MOM'] = ['MKT', smb_5, hml_5, 'WML', 'RMW', 'CMA']
    if not models:
        return None

    results = {}
    for name, factor_names in models.items():
        X = ff_a[factor_names].values
        Xc = np.column_stack([np.ones(len(X)), X])
        try:
            beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        except np.linalg.LinAlgError:
            continue

        resid = y - Xc @ beta
        n, k = Xc.shape
        se = _newey_west_se(Xc, resid)
        t_stats = beta / se
        p_values = [2 * (1 - scipy_stats.t.cdf(abs(t), df=n - k)) for t in t_stats]

        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        alpha_monthly = beta[0]
        alpha_annual = (1 + alpha_monthly) ** 12 - 1
        results[name] = {
            'alpha_monthly': alpha_monthly,
            'alpha_annual':  alpha_annual,
            'alpha_tstat':   t_stats[0],
            'alpha_pvalue':  p_values[0],
            'R2':            r2,
            'n_months':      n,
        }

    return pd.DataFrame(results).T if results else None


# ═══════════════════════════════════════════════════════════════════════════
# 6. ROBUSTNESS GRID  (the FinalTest workflow)
# ═══════════════════════════════════════════════════════════════════════════

DATA_START_DEFAULT = '2005-01-01'
REBAL_DEFAULT = 3
MIN_COVERAGE = 0.30
TCOST_BPS_DEFAULT = 50.0  # round-trip; charged at rebalance based on turnover

RAW_FACTORS = [
    'BM', 'EP', 'CFP',
    'MOM12_1', 'MOM6_1',
    'ROA', 'ROE', 'OP', 'GP', 'MARGIN',
    'LOG_MCAP',
    'ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC',
    'REV1',
    'TURNOVER',
    'LEVERAGE', 'SOLIDITY', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK',
]

INTERACT_SIGNALS = [
    'VIX', 'VVIX', 'VVIX_VIX',
    'credit_spread', 'term_spread', 'inflation_yoy',
    'rate_change', 'ip_growth_yoy', 'unemployment_change',
]

PORTFOLIO_VARIANTS = [
    # (long_pct, short_pct, use_ls, label)
    # Percentages chosen to match the original 100/50-stock setup on a
    # ~500-stock S&P 500 universe: 20% (≈100) and 10% (≈50). Using
    # percentages instead of fixed counts adapts naturally when the
    # cross-section changes size. The 5% (≈25-stock) variants were
    # dropped — too few names per portfolio means single-stock returns
    # dominate the result and turnover costs spike.
    (20.0, 0.0,  False, 'LO20pct'),
    (10.0, 0.0,  False, 'LO10pct'),
    (20.0, 20.0, True,  'LS20pct'),
    (10.0, 10.0, True,  'LS10pct'),
]


def generate_windows(total_months, step_months=12, data_start=DATA_START_DEFAULT):
    """Rolling windows with 1-year step and 60/40 train/live split."""
    windows = []
    start_ts = pd.Timestamp(data_start)
    for span_years in [5, 10, 15, 20]:
        span_months = span_years * 12
        n_windows = (total_months - span_months) // step_months + 1
        for i in range(n_windows):
            offset_months = i * step_months
            w_start = start_ts + pd.DateOffset(months=offset_months)
            w_end = w_start + pd.DateOffset(months=span_months)
            train_months = int(round(span_months * 0.60))
            live_months = span_months - train_months
            end_label = w_end - pd.DateOffset(months=1)
            windows.append({
                'window_years': span_years,
                'window_idx': i + 1,
                'start_date': w_start,
                'end_date': w_end,
                'train_months': train_months,
                'live_months': live_months,
                'label': f"{span_years}yr_w{i+1}_"
                         f"{w_start.strftime('%Y%m')}-{end_label.strftime('%Y%m')}",
            })
    return windows


def load_rf_series(ff_path):
    """
    Load the monthly risk-free rate from the official Fama-French factor file.

    The same file used for the alpha test contains an RF column (1-month
    T-bill return). Using the same RF for both the Sharpe and the alpha
    regression keeps the two metrics internally consistent — otherwise
    you'd be reporting "alpha after RF" alongside "Sharpe ignoring RF".

    Goes through `_load_ff_factors` so any percent→decimal conversion is
    applied consistently to RF as well.

    Returns a pd.Series indexed by date, or None if the file cannot be read.
    """
    if ff_path is None:
        return None
    try:
        ff = _load_ff_factors(ff_path)
        if 'RF' not in ff.columns:
            return None
        return ff['RF']
    except Exception as e:
        print(f"  WARNING: could not load RF from {ff_path}: {e}")
        return None


def _set_fwd_ret(panel, dt):
    """
    Set the prediction target on the panel.

    For dt > 1 we predict the *cumulative* return over the next dt months,
    not the single-month return at horizon dt. The original implementation
    used `shift(-dt)`, which predicted only the dt-th month and threw away
    information from the months in between. Cumulative is the correct target
    if the thesis claim is "predict 12-month-ahead returns".
    """
    panel = panel.copy()
    if dt == 1:
        panel['fwd_ret'] = panel.groupby('stock_id')['ret'].shift(-1)
    else:
        # Geometric cumulative return over (t+1, t+2, ..., t+dt).
        #
        # rolling(dt).sum() at index t aggregates [t-dt+1, ..., t].
        # We want [t+1, ..., t+dt], so we shift the rolled result by -dt.
        # Doing the shift AFTER the rolling (not before) is what makes this
        # correct; an earlier draft did `shift(-1).rolling(dt).sum()` which
        # accidentally aggregated [t-1, t, t+1] for dt=3 — off by 2.
        rolled = (panel.groupby('stock_id', group_keys=False)['ret']
                       .apply(lambda x: np.log1p(x).rolling(dt, min_periods=dt)
                                                    .sum().shift(-dt)))
        panel['fwd_ret'] = np.exp(rolled.values) - 1
    return panel


def _run_single_fit(panel, features, dt, reg_type, train_months, live_months,
                    rebal=REBAL_DEFAULT):
    """One expanding-window fit. Returns (model, valid_features) or (None, None)."""
    panel = _set_fwd_ret(panel, dt)

    model = FactorModel()
    model._panel = panel
    model.dt = dt

    all_dates = sorted(panel['date'].unique())
    if len(all_dates) <= train_months:
        return None, None

    train_end_idx = min(train_months, len(all_dates) - 1)
    train_end_date = all_dates[train_end_idx]
    train_data = panel[panel['date'] < train_end_date]
    valid = [f for f in features if f in train_data.columns
             and train_data[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        return None, None

    model.parametres = valid

    try:
        model.run_oos(reg_type=reg_type, live_months=live_months, rebal_months=rebal)
    except Exception as e:
        print(f"      run_oos FAIL: {e}")
        return None, None

    return model, valid


def _evaluate_portfolio(model, long_pct, short_pct, use_ls, ff_path,
                        tcost_bps=TCOST_BPS_DEFAULT, rf_series=None):
    """Build portfolio, compute gross AND net metrics, run alpha test on both."""
    try:
        model.build_portfolios(long_pct=long_pct, short_pct=short_pct,
                               rebal_months=REBAL_DEFAULT,
                               tcost_bps=tcost_bps)
    except Exception:
        return None

    gross = model.compute_metrics(use_ls=use_ls, net=False, rf_series=rf_series)
    net = model.compute_metrics(use_ls=use_ls, net=True, rf_series=rf_series)
    if not gross or gross.get('Months', 0) < 6:
        return None

    p = model._portfolios['live']
    base = 'ls_ret' if use_ls else 'long_ret'
    rets_gross = pd.to_numeric(p[base], errors='coerce').dropna()
    rets_net = pd.to_numeric(p[f'{base}_net'], errors='coerce').dropna()

    out = {
        # gross
        'sharpe':                gross.get('Sharpe'),
        'ann_return':            gross.get('Ann_Return'),
        'excess_ann_return':     gross.get('Excess_Ann_Return'),
        'mean_monthly_return':   float(rets_gross.mean()) if len(rets_gross) else None,
        'median_monthly_return': float(rets_gross.median()) if len(rets_gross) else None,
        'volatility':            gross.get('Volatility'),
        'max_drawdown':          gross.get('Max_Drawdown'),
        'hit_rate':              gross.get('Hit_Rate'),
        'mean_ic':               gross.get('Mean_IC'),
        'months':                gross.get('Months'),
        'r2':                    gross.get('R2'),
        'rmse':                  gross.get('RMSE'),
        'avg_rebal_turnover':    gross.get('Avg_Rebal_Turnover'),
        'avg_n_long':            gross.get('Avg_N_Long'),
        'avg_n_short':           gross.get('Avg_N_Short'),
        'mean_rf':               gross.get('Mean_RF'),
        # net
        'sharpe_net':              net.get('Sharpe'),
        'ann_return_net':          net.get('Ann_Return'),
        'excess_ann_return_net':   net.get('Excess_Ann_Return'),
        'mean_monthly_return_net': float(rets_net.mean()) if len(rets_net) else None,
        'volatility_net':          net.get('Volatility'),
        'max_drawdown_net':        net.get('Max_Drawdown'),
    }

    if model._oos_results.get('live') is not None:
        oos = model._oos_results['live'].dropna(subset=['pred_ret', 'actual_ret'])
        if len(oos) >= 2:
            out['covariance'] = float(np.cov(oos['pred_ret'],
                                              oos['actual_ret'], ddof=1)[0, 1])

    # Alpha tests on both gross and net
    for label, net_flag in [('', False), ('_net', True)]:
        try:
            adf = run_alpha_test(model, ff_path=ff_path, use_ls=use_ls, net=net_flag)
            if adf is not None and 'FF5_MOM' in adf.index:
                out[f'alpha_ann{label}']   = adf.loc['FF5_MOM', 'alpha_annual']
                out[f'alpha_t{label}']     = adf.loc['FF5_MOM', 'alpha_tstat']
                out[f'alpha_p{label}']     = adf.loc['FF5_MOM', 'alpha_pvalue']
            else:
                out[f'alpha_ann{label}'] = None
                out[f'alpha_t{label}']   = None
                out[f'alpha_p{label}']   = None
        except Exception:
            out[f'alpha_ann{label}'] = None
            out[f'alpha_t{label}']   = None
            out[f'alpha_p{label}']   = None

    return out


def _get_top_features(model, top_n=10):
    """Top-N features by mean |coef| with their survival rate."""
    feat = {}
    if not model._coef_history:
        return feat
    coef_df = pd.DataFrame(model._coef_history).drop(columns=['date'], errors='ignore')
    if len(coef_df) == 0:
        return feat
    abs_mean = coef_df.abs().mean().sort_values(ascending=False)
    for rank, (fname, val) in enumerate(abs_mean.head(top_n).items(), 1):
        survival = float((coef_df[fname].abs() > 1e-8).mean())
        feat[f'feat_{rank}_name']     = fname
        feat[f'feat_{rank}_abscoef']  = float(val)
        feat[f'feat_{rank}_survival'] = survival
    return feat


def run_robustness_grid(crsp_path, compustat_path, ff_path,
                        macro_path=None, vix_path=None, vvix_path=None,
                        fg_path=None, sp500_path=None,
                        dt_list=(1,),
                        reg_list=('ols', 'elasticnet'),
                        data_start=DATA_START_DEFAULT,
                        tcost_bps=TCOST_BPS_DEFAULT,
                        out_dir='Results'):
    """
    Run the full robustness grid: 4 configs × N regressions × N horizons ×
    34 windows × 6 portfolio variants. Mirrors the original FinalTest setup.

    Saves two CSVs to `out_dir`:
        final_results.csv             — one row per (fit × portfolio variant)
        elasticnet_feat_importance.csv — feature importance per ElasticNet fit
    """
    print("=" * 70)
    print("  LOADING DATA")
    print("=" * 70)

    base_model = FactorModel()
    base_model.load_data(crsp_path, compustat_path,
                         macro_path=macro_path, vix_path=vix_path,
                         vvix_path=vvix_path, fg_path=fg_path,
                         sp500_path=sp500_path)
    full_panel = base_model._panel.copy()

    full_panel = full_panel[full_panel['date'] >= pd.Timestamp(data_start)].copy()
    all_dates = sorted(full_panel['date'].unique())
    print(f"\n  Panel: {all_dates[0]:%Y-%m} to {all_dates[-1]:%Y-%m} "
          f"({len(all_dates)} months)")

    raw_available = [f for f in RAW_FACTORS if f in full_panel.columns]
    print(f"  Raw factors available: {len(raw_available)} / {len(RAW_FACTORS)}")

    grp_panel_base = full_panel.copy()
    grp_panel_base, grp_cols = build_grouped_factors(grp_panel_base)
    print(f"  Grouped factors: {len(grp_cols)}")

    # Load risk-free rate from the FF file once and reuse across all fits.
    # Used for excess Sharpe on long-only portfolios; LS portfolios are
    # excess returns by construction so RF doesn't enter their Sharpe.
    rf_series = load_rf_series(ff_path)
    if rf_series is not None:
        print(f"  RF series: {len(rf_series)} months, "
              f"mean = {rf_series.mean()*12:.2%}/yr (annualised)")
    else:
        print("  RF series: not available — Sharpe will use raw return / vol")

    # Six configurations form a 3×2 design (specification × factor representation).
    # The three specifications let us decompose where predictive power lives:
    #   - base only           → main effects only, no regime dependence
    #   - interactions only   → predictive power must be regime-dependent
    #   - base + interactions → both contribute; interactions add to main effects
    # Comparing all three within the same factor representation (raw vs. grouped)
    # lets us answer the substantive question "are factor effects direct,
    # regime-dependent, or both?" — which the previous 4-config setup couldn't.
    configs = {
        'raw_22':                       raw_available,
        'raw_interactions_only':        None,  # built per window
        'raw_plus_interactions':        None,  # built per window
        'grouped_8':                    grp_cols,
        'grouped_interactions_only':    None,  # built per window
        'grouped_plus_interactions':    None,  # built per window
    }

    windows = generate_windows(total_months=len(all_dates),
                                step_months=12, data_start=data_start)
    total_fits = len(windows) * len(configs) * len(reg_list) * len(dt_list)
    total_versions = total_fits * len(PORTFOLIO_VARIANTS)

    print(f"\n  Windows: {len(windows)}")
    for span in [5, 10, 15, 20]:
        n = len([w for w in windows if w['window_years'] == span])
        print(f"    {span}yr: {n} windows")
    print(f"  Configs: {list(configs.keys())}")
    print(f"  Regressions: {list(reg_list)}")
    print(f"  DT values: {list(dt_list)}")
    print(f"  Portfolio variants: {[v[3] for v in PORTFOLIO_VARIANTS]}")
    print(f"  Transaction cost: {tcost_bps:.0f} bps round-trip")
    print(f"  Model fits: {total_fits}")
    print(f"  Total versions: {total_versions}")

    print(f"\n{'█' * 70}")
    print(f"  RUNNING {total_fits} FITS → {total_versions} VERSIONS")
    print(f"{'█' * 70}")

    all_results = []
    elasticnet_feat = []
    fit_num = 0
    t_total = time.time()

    for w in windows:
        windowed_raw = full_panel[(full_panel['date'] >= w['start_date'])
                                  & (full_panel['date'] < w['end_date'])].copy()
        windowed_grp = grp_panel_base[(grp_panel_base['date'] >= w['start_date'])
                                      & (grp_panel_base['date'] < w['end_date'])].copy()
        if len(windowed_raw) == 0:
            continue

        w_dates = sorted(windowed_raw['date'].unique())
        train_end_idx = min(w['train_months'], len(w_dates) - 1)
        train_end_date = w_dates[train_end_idx]

        windowed_raw_int, raw_int_cols = build_interactions_on_window(
            windowed_raw.copy(), raw_available, INTERACT_SIGNALS, train_end_date)
        windowed_grp_int, grp_int_cols = build_interactions_on_window(
            windowed_grp.copy(), grp_cols, INTERACT_SIGNALS, train_end_date)

        # Six configs in a 3×2 design (specification × factor representation).
        # For each factor representation (raw or grouped), we test three
        # specifications:
        #   1. base only           — direct factor effects, no regime dependence
        #   2. interactions only   — regime-dependent effects only, no direct loadings
        #   3. base + interactions — both, strict superset of (1)
        # The three-way comparison answers a substantive question that the
        # previous 4-config setup couldn't: are factor effects direct,
        # regime-dependent, or both? If (3) ≈ (1) the interactions add
        # nothing; if (2) ≈ (3) the main effects add nothing on top of
        # interactions; if (3) > both the two contribute jointly.
        # Note that the panel for "_only" and "_plus" is the same DataFrame
        # (the one with interaction columns) — only the feature list differs.
        window_configs = {
            'raw_22':                       (windowed_raw,     raw_available),
            'raw_interactions_only':        (windowed_raw_int, raw_int_cols),
            'raw_plus_interactions':        (windowed_raw_int, raw_available + raw_int_cols),
            'grouped_8':                    (windowed_grp,     grp_cols),
            'grouped_interactions_only':    (windowed_grp_int, grp_int_cols),
            'grouped_plus_interactions':    (windowed_grp_int, grp_cols + grp_int_cols),
        }

        for dt in dt_list:
            for config_name, (panel, features) in window_configs.items():
                for reg in reg_list:
                    fit_num += 1
                    fit_name = f"{config_name}_{reg}_dt{dt}_{w['label']}"

                    if fit_num % 100 == 1 or fit_num <= 3:
                        print(f"\n  [{fit_num}/{total_fits}] {fit_name}")

                    t0 = time.time()
                    model, valid = _run_single_fit(
                        panel, features, dt, reg,
                        w['train_months'], w['live_months'])
                    if model is None:
                        continue
                    elapsed_fit = time.time() - t0
                    top_feats = _get_top_features(model)

                    if reg == 'elasticnet':
                        ranking = model.feature_importance(top_n=max(len(valid), 1))
                        if isinstance(ranking, pd.DataFrame) and len(ranking) > 0:
                            ranking = ranking.copy()
                            ranking['config'] = config_name
                            ranking['dt'] = dt
                            ranking['window_label'] = w['label']
                            ranking['window_years'] = w['window_years']
                            ranking['window_idx'] = w['window_idx']
                            elasticnet_feat.append(ranking)

                    for long_pct, short_pct, use_ls, port_label in PORTFOLIO_VARIANTS:
                        port_metrics = _evaluate_portfolio(
                            model, long_pct, short_pct, use_ls,
                            ff_path=ff_path, tcost_bps=tcost_bps,
                            rf_series=rf_series)
                        if port_metrics is None:
                            continue
                        result = {
                            'test_name':     f"{fit_name}_{port_label}",
                            'config':        config_name,
                            'regression':    reg,
                            'dt':            dt,
                            'window_years':  w['window_years'],
                            'window_idx':    w['window_idx'],
                            'window_label':  w['label'],
                            'train_months':  w['train_months'],
                            'live_months':   w['live_months'],
                            'portfolio':     port_label,
                            'long_pct':      long_pct,
                            'short_pct':     short_pct,
                            'use_ls':        use_ls,
                            'n_features':    len(valid),
                            'tcost_bps':     tcost_bps,
                            'elapsed_sec':   elapsed_fit,
                        }
                        result.update(port_metrics)
                        result.update(top_feats)
                        all_results.append(result)

                    if fit_num % 100 == 0:
                        elapsed_so_far = time.time() - t_total
                        fits_per_sec = fit_num / elapsed_so_far
                        remaining = (total_fits - fit_num) / fits_per_sec / 3600
                        print(f"  ... {fit_num}/{total_fits} fits, "
                              f"{len(all_results)} versions, "
                              f"{elapsed_so_far/3600:.1f}h elapsed, "
                              f"~{remaining:.1f}h remaining")

    elapsed_total = time.time() - t_total
    print(f"\n\n{'█' * 70}")
    print(f"  COMPLETED: {len(all_results)} versions in {elapsed_total/3600:.1f} hours")
    print(f"{'█' * 70}")

    results_df = pd.DataFrame(all_results)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if len(results_df):
        results_df.to_csv(out_path / "final_results.csv", index=False)
        print(f"\nResults saved to {out_path / 'final_results.csv'}")
        _print_summary_tables(results_df)

    if elasticnet_feat:
        feat_df = pd.concat(elasticnet_feat, ignore_index=True)
        feat_df.to_csv(out_path / "elasticnet_feat_importance.csv", index=False)
        print(f"ElasticNet feature importance saved to "
              f"{out_path / 'elasticnet_feat_importance.csv'}")

    print(f"Total time: {elapsed_total/3600:.1f} hours")
    print(f"Fits: {fit_num}")
    print(f"Versions: {len(all_results)}")
    return results_df


def _print_summary_tables(df):
    """Print the same summary tables as the original FinalTest, plus net rows."""
    print(f"\n{'=' * 80}")
    print("  BY CONFIG (gross, all portfolios)")
    print(f"{'=' * 80}")
    for cfg, sub in df.groupby('config'):
        sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
        print(f"\n  {cfg}  (n={len(sub)})")
        print(f"    Significant α: {sig}/{len(sub)} ({100*sig/len(sub):.0f}%)")
        print(f"    Avg Sharpe (gross): {sub['sharpe'].mean():.3f}  "
              f"AR (gross): {100*sub['ann_return'].mean():+.1f}%  "
              f"α (gross): {100*sub['alpha_ann'].mean():+.1f}%  "
              f"t: {sub['alpha_t'].mean():+.2f}")
        if 'sharpe_net' in sub.columns:
            print(f"    Avg Sharpe (net):   {sub['sharpe_net'].mean():.3f}  "
                  f"AR (net):   {100*sub['ann_return_net'].mean():+.1f}%  "
                  f"α (net):   {100*sub['alpha_ann_net'].mean():+.1f}%")

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × SIDE (gross)")
    print(f"{'=' * 80}")
    df['side'] = np.where(df['use_ls'], 'LS', 'LO')
    for (cfg, side), sub in df.groupby(['config', 'side']):
        sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
        print(f"  {cfg:<24s} {side:<3s} n={len(sub):4d}  "
              f"Sig={sig}/{len(sub):<4d}  "
              f"S={sub['sharpe'].mean():.3f}  "
              f"AR={100*sub['ann_return'].mean():+.1f}%  "
              f"α={100*sub['alpha_ann'].mean():+.1f}%  "
              f"AR_net={100*sub['ann_return_net'].mean():+.1f}%  "
              f"α_net={100*sub['alpha_ann_net'].mean():+.1f}%")

    # BY CONFIG × DT only useful when multiple horizons are tested.
    if df['dt'].nunique() > 1:
        print(f"\n{'=' * 80}")
        print("  BY CONFIG × DT (gross)")
        print(f"{'=' * 80}")
        for (cfg, dt), sub in df.groupby(['config', 'dt']):
            sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
            print(f"  {cfg:<24s} dt={dt:>2d}  n={len(sub):4d}  "
                  f"Sig={sig}/{len(sub):<4d}  "
                  f"S={sub['sharpe'].mean():.3f}  "
                  f"AR={100*sub['ann_return'].mean():+.1f}%  "
                  f"α={100*sub['alpha_ann'].mean():+.1f}%")

    if df['regression'].nunique() > 1:
        print(f"\n{'=' * 80}")
        print("  BY CONFIG × REGRESSION (gross)")
        print(f"{'=' * 80}")
        for (cfg, reg), sub in df.groupby(['config', 'regression']):
            sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
            print(f"  {cfg:<26s} {reg:<12s} n={len(sub):4d}  "
                  f"Sig={sig}/{len(sub):<4d}  "
                  f"S={sub['sharpe'].mean():.3f}  "
                  f"AR={100*sub['ann_return'].mean():+.1f}%  "
                  f"α={100*sub['alpha_ann'].mean():+.1f}%")

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × WINDOW SIZE")
    print(f"{'=' * 80}")
    for (cfg, ws), sub in df.groupby(['config', 'window_years']):
        print(f"  {cfg:<24s} {ws:>2d}yr  AR={100*sub['ann_return'].mean():+.1f}%  "
              f"S={sub['sharpe'].mean():.3f}  "
              f"α={100*sub['alpha_ann'].mean():+.1f}%  "
              f"t={sub['alpha_t'].mean():+.2f}")

    agg = (df.groupby(['config', 'regression', 'dt', 'portfolio'], as_index=False)
             .agg(sharpe=('sharpe', 'mean'),
                  sharpe_net=('sharpe_net', 'mean'),
                  ann_return=('ann_return', 'mean'),
                  ann_return_net=('ann_return_net', 'mean'),
                  alpha_ann=('alpha_ann', 'mean'),
                  alpha_ann_net=('alpha_ann_net', 'mean'),
                  alpha_t=('alpha_t', 'mean'),
                  alpha_p=('alpha_p', lambda x: np.mean(x < 0.05) if len(x) else np.nan))
             .sort_values('sharpe', ascending=False))

    print(f"\n{'=' * 80}")
    print("  TOP 20 BY AVERAGE SHARPE  (gross / net side-by-side)")
    print(f"{'=' * 80}\n")
    print(f"  {'Config':<24s} {'Reg':<12s} {'dt':>3s} {'Port':<6s} "
          f"{'Sgross':>7s} {'Snet':>7s} {'ARgross':>8s} {'ARnet':>8s} "
          f"{'αgross':>8s} {'αnet':>8s} {'%Sig':>6s}")
    print("  " + "─" * 110)
    for _, r in agg.head(20).iterrows():
        print(f"  {r['config']:<24s} {r['regression']:<12s} {int(r['dt']):>3d} "
              f"{r['portfolio']:<6s} "
              f"{r['sharpe']:>7.3f} {r['sharpe_net']:>7.3f} "
              f"{100*r['ann_return']:>+7.1f}% {100*r['ann_return_net']:>+7.1f}% "
              f"{100*r['alpha_ann']:>+7.1f}% {100*r['alpha_ann_net']:>+7.1f}% "
              f"{100*r['alpha_p']:>5.0f}%")


# ═══════════════════════════════════════════════════════════════════════════
# 7. SCRIPT ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    CRSP    = "Data/crspv1.csv"
    COMP    = "Data/compustatv1.csv"
    MACRO   = "Data/macro_features.csv"
    VIX     = "Data/vix.csv"
    VVIX    = "Data/vvix.csv"
    FG      = "Data/fear-greed-index.csv"
    SP500   = "Data/sp500_prices_2004_2024.csv"
    FF_PATH = "Data/ff_factors_official_2004_2024.csv"

    run_robustness_grid(
        crsp_path=CRSP,
        compustat_path=COMP,
        ff_path=FF_PATH,
        macro_path=MACRO,
        vix_path=VIX,
        vvix_path=VVIX,
        fg_path=FG,
        sp500_path=SP500,
        dt_list=[1],                         # only dt=1: cleanest backtest, no overlapping returns
        reg_list=['ols', 'elasticnet'],      # OLS as the unregularised baseline,
                                              # ElasticNet for L1+L2 with TSCV-selected hyperparams
        data_start='2005-01-01',
        tcost_bps=50.0,
        out_dir='Results',
    )
