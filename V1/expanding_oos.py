"""
expanding_oos.py  –  V2 Expanding-Window Out-of-Sample Model
═══════════════════════════════════════════════════════════════

Builds on the group's FactorInvestingModel class. Reads raw CRSP + Compustat
CSVs directly to support the full S&P 500 universe (~700 stocks).

Supports all four regression types the group uses:
    OLS, Ridge, Lasso, ElasticNet

Adds what was missing in V1:
    - Expanding-window OOS (no data leakage)
    - Cross-sectional z-scoring per month
    - VIX / FRED interaction terms
    - Portfolio construction (long/short)
    - Feature importance & univariate IC analysis
    - MLflow logging (same 18 metrics as the group's runtest_V1.py)

Place in:  V1/expanding_oos.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import (
    LinearRegression, RidgeCV, LassoCV, ElasticNetCV
)
import warnings, time, gc

from V1.test_v1_class import FactorInvestingModel

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# REGRESSION FITTING FUNCTIONS
# Each returns (params_array, info_dict).
# params_array = [intercept, coef_1, coef_2, ...]
# ═══════════════════════════════════════════════════════════════

def _fit_ols(X, y):
    m = LinearRegression(fit_intercept=True)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'n_nonzero': int(np.sum(m.coef_ != 0))})

def _fit_ridge(X, y):
    m = RidgeCV(alphas=np.logspace(-6, 6, 50), fit_intercept=True, cv=5)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': m.alpha_, 'n_nonzero': int(np.sum(m.coef_ != 0))})

def _fit_lasso(X, y):
    m = LassoCV(fit_intercept=True, cv=5, max_iter=10000, random_state=42)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': m.alpha_, 'n_nonzero': int(np.sum(m.coef_ != 0))})

def _fit_elasticnet(X, y):
    m = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=np.logspace(-4, 1, 30),
        fit_intercept=True, cv=5, max_iter=5000, random_state=42
    )
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': m.alpha_, 'l1_ratio': m.l1_ratio_,
             'n_nonzero': int(np.sum(m.coef_ != 0))})

def _fit_bayesianridge(X, y):
    from sklearn.linear_model import BayesianRidge
    m = BayesianRidge(compute_score=True, fit_intercept=True,
                      max_iter=500, tol=1e-6)
    m.fit(X, y)
    return (np.concatenate([[m.intercept_], m.coef_]),
            {'alpha': float(m.alpha_), 'lambda': float(m.lambda_),
             'n_nonzero': int(np.sum(np.abs(m.coef_) > 1e-8))})

REGRESSORS = {
    'ols': _fit_ols,
    'ridge': _fit_ridge,
    'lasso': _fit_lasso,
    'elasticnet': _fit_elasticnet,
    'bayesianridge': _fit_bayesianridge,
}


# ═══════════════════════════════════════════════════════════════
# DATA LOADING  –  raw CSVs → monthly panel with factors
# ═══════════════════════════════════════════════════════════════

def _load_sentiment_file(path, date_col, value_col, name):
    """Read a daily sentiment CSV/JSON and return month-end values."""
    if path is None:
        return None
    print(f"  Reading {name}...")

    # Support both CSV and JSON
    if str(path).endswith('.json'):
        import json
        with open(path) as f:
            raw = json.load(f)
        df = pd.DataFrame(raw)
    else:
        df = pd.read_csv(path)

    # Find date and value columns (files have varying column names)
    dcol = next((c for c in [date_col, 'Date', 'date', 'Price'] if c in df.columns), None)
    vcol = next((c for c in [value_col, 'Close', 'Adj Close', 'value'] if c in df.columns), None)
    if dcol is None or vcol is None:
        print(f"    {name}: could not find columns, skipping")
        return None

    df['_date'] = pd.to_datetime(df[dcol], errors='coerce')
    df['_val'] = pd.to_numeric(df[vcol], errors='coerce')
    df = df.dropna(subset=['_date', '_val'])

    # Aggregate to monthly: take last trading day per month
    df['ym'] = df['_date'].dt.to_period('M')
    monthly = df.sort_values('_date').groupby('ym').last().reset_index()
    monthly['date'] = monthly['ym'].dt.to_timestamp('M')
    monthly = monthly.rename(columns={'_val': name})
    print(f"    {name}: {len(monthly)} monthly observations")
    return monthly[['date', name]]


def build_panel(crsp_path, compustat_path,
                macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                sp500_path=None):
    """
    Build a complete stock-month panel from raw CRSP + Compustat CSVs.

    Steps:
        1. Read daily CRSP → aggregate to monthly returns, volatility, market cap
        2. Read quarterly Compustat → as-of merge with 3-month reporting lag
        3. Merge macro data (inflation, rates, spreads) if provided
        4. Merge sentiment data (VIX, VVIX, Fear & Greed) if provided
        5. Compute all stock-level factors (BM, EP, MOM12_1, etc.)
        6. Compute forward returns for prediction target

    If sp500_path is provided, uses the S&P 500 index as the market return
    for beta calculations instead of the equal-weighted average of panel stocks.

    Returns:
        pd.DataFrame  –  one row per (stock, month)
    """
    t0 = time.time()

    # ── Step 1: CRSP daily → monthly ──────────────────────────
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
    n_stocks = crsp['PERMNO'].nunique()
    print(f"  {len(crsp):,} daily rows, {n_stocks:,} stocks ({time.time()-t0:.0f}s)")

    # Monthly aggregations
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

    # Last trading day: market cap, ticker, cusip, industry
    id_cols = ['PERMNO', 'ym', 'market_cap', 'SHROUT', 'prc_abs']
    for c in ['TICKER', 'COMNAM', 'NCUSIP', 'SICCD']:
        if c in crsp.columns:
            id_cols.append(c)
    last_day = (crsp.sort_values(['PERMNO', 'date'])
                .groupby(['PERMNO', 'ym']).last().reset_index())
    last_day = last_day[[c for c in id_cols if c in last_day.columns]]

    # Free memory
    del crsp
    gc.collect()

    # Assemble monthly panel
    monthly = cum_ret.merge(last_day, on=['PERMNO', 'ym'], how='inner')
    monthly = monthly.merge(daily_vol, on=['PERMNO', 'ym'], how='left')
    monthly = monthly.merge(dollar_vol, on=['PERMNO', 'ym'], how='left')
    del cum_ret, last_day, daily_vol, dollar_vol
    gc.collect()

    monthly['date'] = monthly['ym'].dt.to_timestamp('M')
    monthly = (monthly.rename(columns={'PERMNO': 'stock_id'})
               .sort_values(['stock_id', 'date'])
               .reset_index(drop=True))

    # Market return for beta calculations.
    # If sp500_path is provided, use S&P 500 index (theoretically correct
    # for CAPM beta). Otherwise fall back to equal-weighted average of panel.
    if sp500_path is not None:
        try:
            sp = pd.read_csv(sp500_path)
            # Detect date column
            date_col = next((c for c in ['Date', 'date', 'DATE'] if c in sp.columns), None)
            # Detect price column (prefer Adj Close)
            price_col = next((c for c in ['Adj Close', 'Close', 'close', 'adj_close']
                              if c in sp.columns), None)
            if date_col is None or price_col is None:
                raise ValueError(f"SP500 file missing date/price columns. Got: {list(sp.columns)}")

            sp[date_col] = pd.to_datetime(sp[date_col])
            sp = sp.sort_values(date_col)
            # Monthly: last price of each month
            sp['ym'] = sp[date_col].dt.to_period('M')
            sp_monthly = sp.groupby('ym')[price_col].last().reset_index()
            sp_monthly['mkt_ret'] = sp_monthly[price_col].pct_change()
            sp_monthly['date'] = sp_monthly['ym'].dt.to_timestamp('M')
            sp_monthly = sp_monthly[['date', 'mkt_ret']].dropna()
            monthly = monthly.merge(sp_monthly, on='date', how='left')
            print(f"  Market return: S&P 500 from {sp_monthly['date'].min():%Y-%m} "
                  f"to {sp_monthly['date'].max():%Y-%m} ({len(sp_monthly)} months)")
        except Exception as e:
            print(f"  WARNING: Could not load S&P 500 ({e}), using equal-weighted average")
            mkt = monthly.groupby('date')['ret'].mean().rename('mkt_ret').reset_index()
            monthly = monthly.merge(mkt, on='date', how='left')
    else:
        # Equal-weighted market return (fallback benchmark)
        mkt = monthly.groupby('date')['ret'].mean().rename('mkt_ret').reset_index()
        monthly = monthly.merge(mkt, on='date', how='left')

    print(f"  Monthly panel: {len(monthly):,} rows, "
          f"{monthly['stock_id'].nunique():,} stocks, "
          f"{monthly['date'].nunique()} months ({time.time()-t0:.0f}s)")

    # ── Step 2: Compustat → as-of merge ──────────────────────
    print("Step 2/5: Reading Compustat (quarterly → monthly merge)...")
    comp = pd.read_csv(compustat_path, low_memory=False)
    comp['datadate'] = pd.to_datetime(comp['datadate'])
    comp['cusip8'] = comp['cusip'].astype(str).str[:8]

    # Map Compustat field names → readable names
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

    # 3-month lag: quarterly reports become available ~3 months after quarter end
    comp['avail_date'] = comp['datadate'] + pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
    comp = comp.sort_values(['cusip8', 'avail_date'])

    print(f"  {len(comp):,} rows, {comp['cusip8'].nunique()} firms ({time.time()-t0:.0f}s)")

    # As-of merge: for each stock-month, use the most recent Compustat data
    if 'NCUSIP' in monthly.columns:
        monthly['cusip8'] = monthly['NCUSIP'].astype(str).str[:8]
    else:
        monthly['cusip8'] = ''

    merge_cols = [c for c in comp.columns if c not in ['cusip8', 'datadate']]
    parts = []
    for cid, group in monthly.groupby('cusip8'):
        fund = comp.loc[comp['cusip8'] == cid,
                        ['avail_date'] + [c for c in merge_cols if c != 'avail_date']].copy()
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

    # ── Step 3: Macro data ───────────────────────────────────
    MACRO_COLS = ['inflation_yoy', 'rate_change', 'term_spread',
                  'credit_spread', 'ip_growth_yoy', 'unemployment_change']
    if macro_path:
        print("Step 3/5: Reading macro data...")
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
        print("Step 3/5: No macro data (skipped)")

    # ── Step 4: Sentiment data ───────────────────────────────
    print("Step 4/5: Sentiment data...")
    for path, dcol, vcol, name in [
        (vix_path,  'Date',  'Close', 'VIX'),
        (vvix_path, 'Price', 'Close', 'VVIX'),
        (fg_path,   'date',  'value', 'FG'),
    ]:
        result = _load_sentiment_file(path, dcol, vcol, name)
        if result is not None:
            df = df.merge(result, on='date', how='left')

    # VVIX/VIX ratio (regime instability indicator)
    if 'VIX' in df.columns and 'VVIX' in df.columns:
        df['VVIX_VIX'] = df['VVIX'] / df['VIX'].replace(0, np.nan)

    # ── Step 5: Factor construction ──────────────────────────
    print("Step 5/5: Computing factors...")

    # Momentum: cumulative log-return over window, skip last month
    def _momentum(g, window):
        g = g.sort_values('date')
        log_ret = np.log1p(g['ret'])
        col = f'MOM{window}_1'
        g[col] = np.exp(log_ret.rolling(window - 1, min_periods=window - 1).sum().shift(1)) - 1
        return g[[col]]

    df['MOM12_1'] = df.groupby('stock_id', group_keys=False).apply(
        lambda g: _momentum(g, 12))['MOM12_1'].values
    df['MOM6_1'] = df.groupby('stock_id', group_keys=False).apply(
        lambda g: _momentum(g, 6))['MOM6_1'].values

    # Short-term reversal
    df['REV1'] = df.groupby('stock_id')['ret'].shift(1)

    # Value factors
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

    # Margin: EBIT / revenue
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

    # MARKNADSRISK (beta) & FORETAGSRISK (idiosyncratic vol)
    # 24-month rolling CAPM regression per stock against S&P 500.
    # 24 months is a compromise: long enough to stabilize the estimate
    # (smaller sampling noise than 12 months), short enough to adapt to
    # regime changes (faster than the original 36-month window).
    BETA_WINDOW = 24
    MIN_OBS = 18  # minimum valid observations within the window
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

    # Growth: EBIT growth year-over-year
    df['_ebit_lag12'] = df.groupby('stock_id')['ebit'].shift(12)
    df['GROWTH'] = ((df['ebit'] - df['_ebit_lag12'])
                    / df['_ebit_lag12'].abs().replace(0, np.nan)).clip(-5, 5)
    df.drop(columns=['_ebit_lag12'], inplace=True)

    # CAPALLOC: yearly change in shares outstanding
    df['_shrout_lag12'] = df.groupby('stock_id')['SHROUT'].shift(12)
    df['CAPALLOC'] = ((df['SHROUT'] - df['_shrout_lag12'])
                      / df['_shrout_lag12'].abs().replace(0, np.nan)).clip(-5, 5)
    df.drop(columns=['_shrout_lag12'], inplace=True)

    # Growth (asset growth)
    df['_atq_lag12'] = df.groupby('stock_id')['total_assets'].shift(12)
    df['ASSET_GROWTH'] = ((df['total_assets'] - df['_atq_lag12'])
                          / df['_atq_lag12'].abs().replace(0, np.nan)).clip(-5, 5)
    df.drop(columns=['_atq_lag12'], inplace=True)

    if 'sales' in df.columns:
        df['_sales_lag12'] = df.groupby('stock_id')['sales'].shift(12)
        df['SALES_GROWTH_YOY'] = ((df['sales'] - df['_sales_lag12'])
                                  / df['_sales_lag12'].abs().replace(0, np.nan)).clip(-5, 5)
        df.drop(columns=['_sales_lag12'], inplace=True)

    # Winsorize extreme values at 1st/99th percentile per month
    # (more robust than fixed ±10 clip — adapts to the cross-section each month)
    winsorize_cols = ['BM', 'EP', 'ROA', 'ROE', 'LEVERAGE', 'GP', 'OP', 'CFP', 'SOLIDITY',
                      'ASSET_GROWTH', 'SALES_GROWTH_YOY', 'MOM12_1', 'MOM6_1',
                      'REV1', 'VOL12', 'TURNOVER', 'MARGIN', 'GROWTH',
                      'MARKNADSRISK', 'FORETAGSRISK', 'CAPALLOC']
    for col in winsorize_cols:
        if col not in df.columns:
            continue
        lo = df.groupby('date')[col].transform(lambda x: x.quantile(0.01))
        hi = df.groupby('date')[col].transform(lambda x: x.quantile(0.99))
        df[col] = df[col].clip(lower=lo, upper=hi)

    # Forward return (prediction target)
    df['fwd_ret'] = df.groupby('stock_id')['ret'].shift(-1)

    print(f"  Done: {len(df):,} rows, {df['stock_id'].nunique()} stocks ({time.time()-t0:.0f}s)")
    return df


# ═══════════════════════════════════════════════════════════════
# MAIN MODEL CLASS
# Inherits FactorInvestingModel so the group's existing code
# (runRidge, makePred, etc.) still works unchanged.
# ═══════════════════════════════════════════════════════════════

class ExpandingOOSModel(FactorInvestingModel):

    # Factors to interact with VIX
    VIX_FACTORS = ['REV1', 'VOL12', 'LEVERAGE', 'MOM12_1', 'MOM6_1']

    # (macro_variable, stock_factor) pairs to interact
    FRED_PAIRS = [
        ('credit_spread', 'LEVERAGE'),
        ('term_spread',   'MOM12_1'),
        ('inflation_yoy', 'EP'),
        ('ip_growth_yoy', 'ROA'),
    ]

    # All stock-level factors we compute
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
        super().__init__()
        self._panel = None          # Main DataFrame (stock × month)
        self._oos_results = None    # Dict with 'val' and 'live' prediction DataFrames
        self._portfolios = {}       # Portfolio return DataFrames
        self._train_stats = []      # Diagnostics per refit
        self._coef_history = []     # Coefficients per refit (for feature importance)
        self._features = []         # Active feature names after filtering
        self._reg_type = None       # Current regression type string
        self._oos_df = None         # Full z-scored panel (for univariate IC)

    # ───────────────────────────────────────────────────────────
    # DATA LOADING
    # ───────────────────────────────────────────────────────────

    def load_data(self, crsp_path, compustat_path,
                  macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                  sp500_path=None):
        """
        Load and build the panel from raw CSV files.
        Call this instead of chooseParametres() + buildFloatMatrice().

        If sp500_path is provided, uses S&P 500 index returns for CAPM beta
        calculations (instead of equal-weighted panel average).
        """
        self._panel = build_panel(
            crsp_path, compustat_path, macro_path,
            vix_path, vvix_path, fg_path,
            sp500_path=sp500_path,
        )
        # Store for later use (e.g. plotting as benchmark)
        self._sp500_path = sp500_path
        # Set parameter list to whichever factors actually exist in the panel
        all_factors = self.STOCK_FACTORS + self.MACRO_FACTORS + self.SENTIMENT_FACTORS
        self.parametres = [f for f in all_factors if f in self._panel.columns]
        self.dt = 1

        print(f"\nData loaded: {self._panel['stock_id'].nunique()} stocks, "
              f"{len(self.parametres)} factors")

    def set_dt(self, dt):
        """Change the prediction horizon (months ahead)."""
        self.dt = dt
        if self._panel is not None:
            self._panel['fwd_ret'] = self._panel.groupby('stock_id')['ret'].shift(-dt)
            print(f"Prediction horizon set to {dt} months")

    # ───────────────────────────────────────────────────────────
    # Z-SCORING & INTERACTION TERMS
    # ───────────────────────────────────────────────────────────

    def _zscore(self, df, factors):
        """
        Cross-sectional z-score per month.

        For each factor, standardize values against the full cross-section
        in each month so that features are on a comparable scale.
        """
        z_cols = []

        for f in factors:
            if f not in df.columns:
                continue
            zc = f'z_{f}'
            grouped = df.groupby('date')[f]
            df[zc] = (df[f] - grouped.transform('mean')) / grouped.transform('std')
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan).fillna(0)
            z_cols.append(zc)

        print(f"  Z-scoring: full cross-section per month")
        return df, z_cols

    def _add_interactions(self, df, z_cols):
        """Create VIX × factor and FRED macro × factor interaction terms."""
        new_cols = []

        # VIX interactions
        vix_col = next((c for c in ['z_VIX', 'VIX'] if c in df.columns), None)
        if vix_col:
            for fac in self.VIX_FACTORS:
                zf = f'z_{fac}'
                if zf in z_cols:
                    name = f'VIX_x_{fac}'
                    df[name] = df[vix_col] * df[zf]
                    new_cols.append(name)

        # FRED interactions
        for macro_var, stock_fac in self.FRED_PAIRS:
            zm, zs = f'z_{macro_var}', f'z_{stock_fac}'
            if zm in z_cols and zs in z_cols:
                name = f'FRED_{macro_var}_x_{stock_fac}'
                df[name] = df[zm] * df[zs]
                new_cols.append(name)

        if new_cols:
            print(f"  Interaction terms: {len(new_cols)}")
        return df, new_cols

    # ───────────────────────────────────────────────────────────
    # EXPANDING-WINDOW OOS PREDICTION
    # ───────────────────────────────────────────────────────────

    def run_oos(self, reg_type='elasticnet',
                val_months=42, live_months=42, rebal_months=3):
        """
        Run expanding-window out-of-sample prediction.

        At each prediction month T:
          - Only data from months < T is used for training
          - Model is refitted every rebal_months months
          - Predictions are made for all stocks in month T

        The data is split into three periods (counted backwards):
          LIVE  = last live_months months  (true out-of-sample)
          VAL   = live_months before that  (model selection)
          TRAIN = everything before VAL    (model fitting)

        Args:
            reg_type:     'ols', 'ridge', 'lasso', or 'elasticnet'
            val_months:   Number of months for validation period
            live_months:  Number of months for live/test period
            rebal_months: Refit model every N months
        """
        if reg_type not in REGRESSORS:
            raise ValueError(f"reg_type must be one of: {list(REGRESSORS.keys())}")

        self._reg_type = reg_type
        fit_fn = REGRESSORS[reg_type]

        if self._panel is None:
            raise ValueError("Call load_data() first.")

        print(f"\nRegression: {reg_type.upper()}")

        # Z-score all factors and add interaction terms
        df = self._panel.copy()
        available_factors = [f for f in self.parametres if f in df.columns]
        df, z_cols = self._zscore(df, available_factors)
        df, interaction_cols = self._add_interactions(df, z_cols)

        # Feature list: z-scored factors + interactions, filtered by coverage
        features = z_cols + interaction_cols

        # Define train / live periods first so we can filter on train only
        months = sorted(df['date'].unique())
        n = len(months)
        live_idx = max(n - live_months, 0)

        if val_months > 0:
            val_idx = max(live_idx - val_months, 24)
        else:
            val_idx = live_idx  # No validation period

        train_end = months[val_idx - 1]

        # Filter features by coverage on TRAINING data only
        train_df = df[df['date'] <= train_end]
        coverage = train_df[features].notna().mean()
        features = [f for f in features if coverage[f] >= 0.30]
        print(f"  Features (≥30% coverage): {len(features)}")

        print(f"\n  TRAIN:      → {pd.Timestamp(train_end):%Y-%m}  ({val_idx} months)")
        if val_months > 0:
            val_end = months[live_idx - 1] if live_idx > 0 else months[-1]
            print(f"  VALIDATION: → {pd.Timestamp(val_end):%Y-%m}  ({live_idx - val_idx} months)")
        else:
            val_end = train_end  # No validation
        print(f"  LIVE:       → {pd.Timestamp(months[-1]):%Y-%m}  ({n - live_idx} months)")

        # Run predictions
        self._train_stats = []
        self._coef_history = []

        self._oos_results = {}

        if val_months > 0:
            val_months_list = [m for m in months if train_end < m <= val_end]
            print(f"\n  ── VALIDATION ({reg_type.upper()}) ──")
            val_preds = self._predict_period(df, features, val_months_list, rebal_months, fit_fn, 'val')
            if val_preds:
                self._oos_results['val'] = pd.concat(val_preds, ignore_index=True)
                print(f"  VAL: {len(self._oos_results['val']):,} predictions, "
                      f"{self._oos_results['val']['date'].nunique()} months")

        live_months_list = [m for m in months if m > val_end]
        print(f"\n  ── LIVE ({reg_type.upper()}) ──")
        live_preds = self._predict_period(df, features, live_months_list, rebal_months, fit_fn, 'live')
        if live_preds:
            self._oos_results['live'] = pd.concat(live_preds, ignore_index=True)
            print(f"  LIVE: {len(self._oos_results['live']):,} predictions, "
                  f"{self._oos_results['live']['date'].nunique()} months")

        self._features = features
        self._oos_df = df
        return self._oos_results

    def _predict_period(self, df, features, pred_months, rebal_months, fit_fn, label):
        """Predict each month in pred_months using expanding training window."""
        results = []
        current_params = None
        t0 = time.time()

        for i, T in enumerate(pred_months):
            # Refit model periodically
            if (i % rebal_months == 0) or current_params is None:
                train = df.loc[df['date'] < T, features + ['fwd_ret']].dropna()
                if len(train) < 50:
                    continue
                try:
                    params, info = fit_fn(train[features].values, train['fwd_ret'].values)
                    current_params = params

                    # In-sample R² for diagnostics
                    y_hat = params[0] + train[features].values @ params[1:]
                    y_true = train['fwd_ret'].values
                    ss_res = np.sum((y_true - y_hat) ** 2)
                    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

                    # Save diagnostics
                    stat = {'date': T, 'period': label, 'R2': r2,
                            'n_train': len(train), 'n_features': len(features)}
                    stat.update(info)
                    self._train_stats.append(stat)

                    # Save coefficients for feature importance
                    coef_rec = {'date': T, 'period': label}
                    for fname, cval in zip(features, params[1:]):
                        coef_rec[fname] = cval
                    self._coef_history.append(coef_rec)

                    # Print progress
                    if i % 6 == 0:
                        nz = info.get('n_nonzero', len(features))
                        extra = ''
                        if 'alpha' in info:
                            extra += f", α={info['alpha']:.2e}"
                        if 'l1_ratio' in info:
                            extra += f", l1={info['l1_ratio']:.2f}"
                        print(f"    {pd.Timestamp(T):%Y-%m}: R²={r2:.4f}, "
                              f"nonzero={nz}/{len(features)}{extra}, "
                              f"n={len(train):,} ({time.time()-t0:.0f}s)")

                except Exception as e:
                    print(f"    Failed at {pd.Timestamp(T):%Y-%m}: {e}")
                    continue

            # Predict on month T
            test = df.loc[df['date'] == T].dropna(subset=features + ['fwd_ret']).copy()
            if len(test) < 5 or current_params is None:
                continue

            test['pred_ret'] = current_params[0] + test[features].values @ current_params[1:]
            test['actual_ret'] = test['fwd_ret']
            results.append(test[['stock_id', 'date', 'pred_ret', 'actual_ret']].copy())

        return results

    # ───────────────────────────────────────────────────────────
    # PORTFOLIO CONSTRUCTION
    # ───────────────────────────────────────────────────────────

    def build_portfolios(self, n_long=100, n_short=50, rebal_months=3):
        """
        Build long-only and long/short portfolios from OOS predictions.
        Top n_long stocks = long, bottom n_short = short.
        Equal-weighted, rebalanced every rebal_months months.
        """
        if self._oos_results is None:
            raise ValueError("Call run_oos() first.")

        for period in ['val', 'live']:
            if period not in self._oos_results:
                continue

            oos = self._oos_results[period]
            dates = sorted(oos['date'].unique())
            rebal_dates = set(dates[::rebal_months])
            records = []
            longs = shorts = None

            for d in dates:
                month_data = oos[oos['date'] == d].dropna(subset=['pred_ret', 'actual_ret'])
                if len(month_data) < n_long:
                    continue

                # Rebalance: pick new long/short stocks
                if d in rebal_dates or longs is None:
                    ranked = month_data.sort_values('pred_ret', ascending=False)
                    longs = set(ranked.head(n_long)['stock_id'])
                    if n_short > 0 and len(month_data) >= n_long + n_short:
                        shorts = set(ranked.tail(n_short)['stock_id'])
                    else:
                        shorts = set()
                    rebalanced = True
                else:
                    rebalanced = False

                long_ret = month_data[month_data['stock_id'].isin(longs)]['actual_ret'].mean()

                if shorts:
                    short_ret = month_data[month_data['stock_id'].isin(shorts)]['actual_ret'].mean()
                    ls_ret = 0.5 * long_ret - 0.5 * short_ret
                else:
                    short_ret = np.nan
                    ls_ret = np.nan

                records.append({
                    'date': d,
                    'long_ret': long_ret,
                    'short_ret': short_ret,
                    'ls_ret': ls_ret,
                    'n_long': len(month_data[month_data['stock_id'].isin(longs)]),
                    'n_short': len(month_data[month_data['stock_id'].isin(shorts)]) if shorts else 0,
                    'rebalanced': rebalanced,
                })

            if records:
                self._portfolios[period] = pd.DataFrame(records)
                print(f"  {period.upper()}: {len(records)} portfolio months")

    # ───────────────────────────────────────────────────────────
    # METRICS  (same 18 as the group's MLflow setup)
    # ───────────────────────────────────────────────────────────

    def compute_metrics(self, period='live', use_ls=False):
        """Compute all metrics matching the group's ValidationV1_sc format.
        
        If use_ls=True, portfolio metrics (Sharpe, return, drawdown, etc.)
        are computed from ls_ret instead of long_ret.
        """
        m = {}
        if self._oos_results is None or period not in self._oos_results:
            return m

        oos = self._oos_results[period].dropna(subset=['pred_ret', 'actual_ret'])
        if len(oos) < 20:
            return m

        pred = oos['pred_ret'].values
        actual = oos['actual_ret'].values
        resid = actual - pred
        n = len(actual)
        k = len(self._features) if hasattr(self, '_features') and self._features else 1

        # Regression metrics
        mse = np.mean(resid ** 2)
        m['MSE'] = mse
        m['RMSE'] = np.sqrt(mse)
        m['MAE'] = np.mean(np.abs(resid))
        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        m['R2'] = r2
        m['Adj_R2'] = (1 - (1 - r2) * (n - 1) / (n - k - 1)) if n > k + 1 else 0.0

        # Portfolio metrics
        if period in self._portfolios:
            p = self._portfolios[period]
            ret_col = 'ls_ret' if use_ls else 'long_ret'
            rets = p[ret_col].dropna().values
            if len(rets) > 0:
                # Geometric annualized return
                cum_ret = np.prod(1 + rets)
                n_months = len(rets)
                m['Ann_Return'] = cum_ret ** (12 / n_months) - 1
                m['Volatility'] = np.std(rets, ddof=1) * np.sqrt(12)
                m['Sharpe'] = m['Ann_Return'] / m['Volatility'] if m['Volatility'] > 0 else 0.0
                cum = np.cumprod(1 + rets)
                peak = np.maximum.accumulate(cum)
                m['Max_Drawdown'] = float(((cum - peak) / peak).min())
                m['Hit_Rate'] = float(np.mean(rets > 0))
                m['Months'] = float(n_months)
                m['Turnover'] = float(p['rebalanced'].sum() / len(p))

        # IC metrics (monthly correlation between predicted and actual)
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

        m['Mean over/undershoot'] = float(np.mean(actual - pred))
        return m

    # ───────────────────────────────────────────────────────────
    # FACTOR ANALYSIS
    # ───────────────────────────────────────────────────────────

    def feature_importance(self, top_n=50):
        """
        Rank factors by their regression coefficient strength over time.

        Shows:
          - Mean |coefficient|: how strongly the factor influences predictions
          - Survival rate: how often the coefficient is non-zero (relevant for Lasso/ElasticNet)
          - Sign consistency: how often the coefficient points in the same direction
        """
        if not self._coef_history:
            print("No coefficient history. Run run_oos() first.")
            return pd.DataFrame()

        coef_df = pd.DataFrame(self._coef_history)
        feature_cols = [c for c in coef_df.columns if c not in ['date', 'period']]

        records = []
        for f in feature_cols:
            vals = coef_df[f].values
            nonzero = vals[vals != 0]
            records.append({
                'factor': f.replace('z_', ''),
                'mean_abs_coef': np.mean(np.abs(vals)),
                'mean_coef': np.mean(vals),
                'survival_rate': np.mean(vals != 0) * 100,
                'sign_consistency': np.abs(np.mean(np.sign(nonzero))) * 100 if len(nonzero) > 0 else 0,
            })

        ranking = (pd.DataFrame(records)
                   .sort_values('mean_abs_coef', ascending=False)
                   .reset_index(drop=True))

        # Print table
        reg = (self._reg_type or '').upper()
        print(f"\n{'='*70}")
        print(f"  FEATURE IMPORTANCE — {reg} ({len(coef_df)} refits)")
        print(f"{'='*70}")
        print(f"  {'Factor':<26s} {'|Coef|':>8s} {'Survival':>10s} {'Sign%':>7s} {'Mean':>9s}")
        print(f"  {'-'*66}")
        for _, r in ranking.head(top_n).iterrows():
            print(f"  {r['factor']:<26s} {r['mean_abs_coef']:>8.5f} "
                  f"{r['survival_rate']:>9.0f}% {r['sign_consistency']:>6.0f}% "
                  f"{r['mean_coef']:>+9.5f}")

        # Plot: coefficient time series for top factors
        top = ranking.head(min(top_n, 8))['factor'].values
        top_cols = [c for c in feature_cols if c.replace('z_', '') in top]

        if top_cols:
            fig, ax = plt.subplots(figsize=(14, 6))
            for col in top_cols:
                ax.plot(coef_df['date'], coef_df[col],
                        label=col.replace('z_', ''), lw=1.2, alpha=0.8)
            ax.axhline(0, color='black', lw=0.5)
            ax.set_title(f'{reg} — Coefficients over time')
            ax.set_ylabel('Coefficient')
            ax.legend(fontsize=8, ncol=2)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            try:
                plt.show(block=False)
            except Exception:
                pass

            # Plot: importance bar chart
            fig, ax = plt.subplots(figsize=(12, max(5, len(ranking.head(top_n)) * 0.3)))
            plot_data = ranking.head(top_n)
            colors = ['#1d9e75' if s > 50 else '#d85a30' if s > 0 else '#888780'
                      for s in plot_data['survival_rate']]
            ax.barh(range(len(plot_data)), plot_data['mean_abs_coef'].values,
                    color=colors, alpha=0.8)
            ax.set_yticks(range(len(plot_data)))
            ax.set_yticklabels(plot_data['factor'].values, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel('Mean |coefficient|')
            ax.set_title(f'{reg} — Feature importance (green = >50% survival)')
            ax.grid(alpha=0.3, axis='x')
            fig.tight_layout()
            try:
                plt.show(block=False)
            except Exception:
                pass

        return ranking

    def univariate_ic(self, top_n=50):
        """
        Compute univariate IC for each factor: the monthly correlation between
        each individual factor and forward returns, independent of the model.

        A factor with high univariate IC has raw predictive power on its own.
        IC IR = mean IC / std IC, measures stability of the predictive signal.
        """
        if self._oos_df is None:
            print("No data. Run run_oos() first.")
            return pd.DataFrame()

        df = self._oos_df
        features = self._features

        records = []
        for f in features:
            if f not in df.columns:
                continue
            monthly_ics = []
            for _, g in df.dropna(subset=[f, 'fwd_ret']).groupby('date'):
                if len(g) < 10:
                    continue
                ic = g[f].corr(g['fwd_ret'])
                if np.isfinite(ic):
                    monthly_ics.append(ic)
            if not monthly_ics:
                continue

            mean_ic = np.mean(monthly_ics)
            std_ic = np.std(monthly_ics)
            records.append({
                'factor': f.replace('z_', ''),
                'mean_IC': mean_ic,
                'IC_std': std_ic,
                'IC_IR': mean_ic / std_ic if std_ic > 0 else 0,
                'pct_positive': np.mean(np.array(monthly_ics) > 0) * 100,
                'n_months': len(monthly_ics),
            })

        if not records:
            print("No valid IC calculations.")
            return pd.DataFrame()

        ic_df = (pd.DataFrame(records)
                 .sort_values('IC_IR', ascending=False)
                 .reset_index(drop=True))

        # Print table
        print(f"\n{'='*70}")
        print(f"  UNIVARIATE IC PER FACTOR")
        print(f"{'='*70}")
        print(f"  {'Factor':<26s} {'Mean IC':>9s} {'IC Std':>8s} {'IC IR':>7s} "
              f"{'Pos%':>6s} {'Months':>7s}")
        print(f"  {'-'*66}")
        for _, r in ic_df.head(top_n).iterrows():
            print(f"  {r['factor']:<26s} {r['mean_IC']:>+9.4f} {r['IC_std']:>8.4f} "
                  f"{r['IC_IR']:>+7.3f} {r['pct_positive']:>5.0f}% {r['n_months']:>6.0f}")

        # Plot
        plot_data = ic_df.head(top_n)
        fig, axes = plt.subplots(1, 2, figsize=(16, max(5, len(plot_data) * 0.3)))

        for ax, col, title in [
            (axes[0], 'mean_IC', 'Univariate IC per factor'),
            (axes[1], 'IC_IR',   'IC Information Ratio per factor'),
        ]:
            colors = ['#1d9e75' if v > 0 else '#d85a30' for v in plot_data[col]]
            ax.barh(range(len(plot_data)), plot_data[col].values, color=colors, alpha=0.8)
            ax.set_yticks(range(len(plot_data)))
            ax.set_yticklabels(plot_data['factor'].values, fontsize=9)
            ax.invert_yaxis()
            ax.axvline(0, color='black', lw=0.5)
            ax.set_xlabel(col)
            ax.set_title(title)
            ax.grid(alpha=0.3, axis='x')

        fig.tight_layout()
        try:
            plt.show(block=False)
        except Exception:
            pass
        return ic_df

    # ───────────────────────────────────────────────────────────
    # MLFLOW LOGGING (compatible with the group's runtest_V1.py)
    # ───────────────────────────────────────────────────────────

    def log_to_mlflow(self, experiment_name='V1 Evaluation',
                      run_name=None, period='live'):
        """Log metrics to MLflow in the same format as the group's runs."""
        try:
            import mlflow
        except ImportError:
            print("MLflow not installed. Run: pip install mlflow")
            return

        metrics = self.compute_metrics(period)
        if not metrics:
            print("No metrics to log.")
            return

        reg = self._reg_type or 'unknown'
        if run_name is None:
            run_name = f"{reg} Evaluation"

        params = {
            'Regression type': reg,
            'Months predicted ahead': str(self.dt),
            'Training parametres': str(self.parametres[:20]),
            'Test dates': f"{period} period - expanding window",
            'N_features': str(len(self._features)),
            'N_stocks': str(self._panel['stock_id'].nunique()) if self._panel is not None else '?',
        }

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            for k, v in params.items():
                mlflow.log_param(k, v)
            mlflow.set_tag('method', 'expanding_window')
            mlflow.set_tag('period', period)
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    mlflow.log_metric(k, v)

            # Log feature importance as metrics (importance_FACTOR = mean |coef|)
            if self._coef_history:
                coef_df = pd.DataFrame(self._coef_history)
                for col in [c for c in coef_df.columns if c not in ['date', 'period']]:
                    vals = coef_df[col].values
                    name = col.replace('z_', '')
                    mlflow.log_metric(f"importance_{name}", float(np.mean(np.abs(vals))))
                    mlflow.log_metric(f"survival_{name}", float(np.mean(vals != 0) * 100))

            # Log univariate IC per factor (IC_FACTOR = mean monthly correlation)
            if hasattr(self, '_oos_df') and self._oos_df is not None:
                df = self._oos_df
                for f in self._features:
                    if f not in df.columns:
                        continue
                    monthly_ics = []
                    for _, g in df.dropna(subset=[f, 'fwd_ret']).groupby('date'):
                        if len(g) < 10:
                            continue
                        ic = g[f].corr(g['fwd_ret'])
                        if np.isfinite(ic):
                            monthly_ics.append(ic)
                    if monthly_ics:
                        name = f.replace('z_', '')
                        mlflow.log_metric(f"IC_{name}", float(np.mean(monthly_ics)))
                        ic_std = np.std(monthly_ics)
                        if ic_std > 0:
                            mlflow.log_metric(f"ICIR_{name}", float(np.mean(monthly_ics) / ic_std))

        print(f"  MLflow logged: '{run_name}' ({reg}, {period})")

    # ───────────────────────────────────────────────────────────
    # PLOTS
    # ───────────────────────────────────────────────────────────

    def plot_cumulative(self, sp500_path=None):
        """Plot cumulative returns for long and long/short portfolios,
        with optional S&P 500 benchmark overlay."""
        periods = [p for p in ['val', 'live'] if p in self._portfolios]
        if not periods:
            print("No portfolios to plot.")
            return

        # Resolve S&P 500 path: arg > stored from load_data > None
        sp_path = sp500_path or getattr(self, '_sp500_path', None)

        # Load S&P 500 benchmark if available
        sp500_data = None
        if sp_path:
            try:
                sp = pd.read_csv(sp_path)
                date_col = next((c for c in ['Date', 'date', 'DATE'] if c in sp.columns), None)
                price_col = next((c for c in ['Adj Close', 'Close', 'close', 'adj_close']
                                  if c in sp.columns), None)
                if date_col and price_col:
                    sp[date_col] = pd.to_datetime(sp[date_col])
                    sp = sp.sort_values(date_col)
                    sp['ym'] = sp[date_col].dt.to_period('M')
                    sp_monthly = sp.groupby('ym')[price_col].last().reset_index()
                    sp_monthly['date'] = sp_monthly['ym'].dt.to_timestamp('M')
                    sp_monthly['ret'] = sp_monthly[price_col].pct_change()
                    sp500_data = sp_monthly[['date', 'ret']].dropna()
            except Exception as e:
                print(f"  S&P 500 benchmark could not be loaded: {e}")

        reg = (self._reg_type or '').upper()
        fig, axes = plt.subplots(1, len(periods), figsize=(8 * len(periods), 5))
        if len(periods) == 1:
            axes = [axes]

        for ax, period in zip(axes, periods):
            p = self._portfolios[period]
            title = 'VALIDATION' if period == 'val' else 'LIVE (True OOS)'
            ax.plot(p['date'], (1 + p['long_ret']).cumprod(), label='Long', lw=2)
            ax.plot(p['date'], (1 + p['ls_ret']).cumprod(),
                    label='Long/Short', lw=1.5, ls='--')

            # Overlay S&P 500 benchmark aligned to the period's dates
            if sp500_data is not None:
                period_start = p['date'].min()
                period_end = p['date'].max()
                sp_aligned = sp500_data[
                    (sp500_data['date'] >= period_start) &
                    (sp500_data['date'] <= period_end)
                ].copy()
                if len(sp_aligned) > 0:
                    ax.plot(sp_aligned['date'],
                            (1 + sp_aligned['ret']).cumprod(),
                            label='S&P 500', lw=1.5, ls=':', color='gray')

            ax.set_title(f'{reg} — {title}')
            ax.set_ylabel('Growth (1 kr)')
            ax.legend()
            ax.grid(alpha=0.3)

        fig.tight_layout()
        try:
            plt.show(block=False)
        except Exception:
            pass

    def plot_monthly_ic(self):
        """Plot monthly IC as a bar chart (green = positive, red = negative)."""
        periods = [p for p in ['val', 'live'] if p in self._oos_results]
        if not periods:
            return

        reg = (self._reg_type or '').upper()
        fig, axes = plt.subplots(len(periods), 1, figsize=(14, 4 * len(periods)))
        if len(periods) == 1:
            axes = [axes]

        for ax, period in zip(axes, periods):
            oos = self._oos_results[period]
            ic = oos.groupby('date').apply(lambda g: g['pred_ret'].corr(g['actual_ret']))
            colors = ['green' if v > 0 else 'red' for v in ic.values]
            title = 'VALIDATION IC' if period == 'val' else 'LIVE IC'
            ax.bar(ic.index, ic.values, width=25, alpha=0.6, color=colors)
            ax.axhline(ic.mean(), color='blue', ls='--', lw=1.5,
                       label=f'Mean IC = {ic.mean():.4f}')
            ax.axhline(0, color='black', lw=0.5)
            ax.set_title(f'{reg} — {title}')
            ax.legend()
            ax.grid(alpha=0.3)

        fig.tight_layout()
        try:
            plt.show(block=False)
        except Exception:
            pass

    def plot_diagnostics(self):
        """Plot training diagnostics: alpha, l1_ratio, non-zero coefficients."""
        if not self._train_stats:
            return

        stats = pd.DataFrame(self._train_stats)
        reg = (self._reg_type or '').upper()

        has_alpha = 'alpha' in stats.columns and stats['alpha'].notna().any()
        has_l1 = 'l1_ratio' in stats.columns and stats['l1_ratio'].notna().any()
        n_plots = 1 + int(has_alpha) + int(has_l1)

        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
        if n_plots == 1:
            axes = [axes]

        i = 0
        if has_alpha:
            axes[i].semilogy(stats['date'], stats['alpha'], marker='.', ms=3)
            axes[i].set_title(f'{reg}: alpha')
            axes[i].grid(alpha=0.3, which='both')
            i += 1
        if has_l1:
            axes[i].plot(stats['date'], stats['l1_ratio'], marker='.', ms=3)
            axes[i].set_title(f'{reg}: L1 ratio')
            axes[i].set_ylim(-0.05, 1.05)
            axes[i].grid(alpha=0.3)
            i += 1

        axes[i].plot(stats['date'], stats['n_nonzero'], marker='.', ms=3)
        axes[i].axhline(stats['n_features'].iloc[0], color='red', ls='--',
                        label=f"Total: {stats['n_features'].iloc[0]}")
        axes[i].set_title(f'{reg}: non-zero coefficients')
        axes[i].legend()
        axes[i].grid(alpha=0.3)

        fig.tight_layout()
        try:
            plt.show(block=False)
        except Exception:
            pass

    # ───────────────────────────────────────────────────────────
    # PIPELINE RUNNER
    # ───────────────────────────────────────────────────────────

    def run_pipeline(self, crsp_path, compustat_path,
                     macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                     dt=1, reg_type='elasticnet',
                     val_months=42, live_months=42, rebal_months=3,
                     n_long=100, n_short=50,
                     log_mlflow=False, experiment_name='V1 Evaluation'):
        """
        Run the full pipeline: load data → OOS → portfolios → metrics → plots.

        This is the main entry point. Example:

            model = ExpandingOOSModel()
            model.run_pipeline(
                crsp_path='Data/crspv1.csv',
                compustat_path='Data/compustatv1.csv',
                macro_path='Data/macro_features.csv',
                vix_path='Data/vix.csv',
                vvix_path='Data/vvix.csv',
                fg_path='Data/fear-greed-index.csv',
                dt=1,
                reg_type='elasticnet',
                n_long=100, n_short=50,
                log_mlflow=True
            )
        """
        reg = reg_type.upper()
        print(f"{'='*60}")
        print(f"  {reg} EXPANDING-WINDOW OOS — S&P 500")
        print(f"{'='*60}\n")

        # 1. Load data
        self.load_data(crsp_path, compustat_path, macro_path,
                       vix_path, vvix_path, fg_path)
        if dt != 1:
            self.set_dt(dt)

        # 2. Run expanding-window OOS
        self.run_oos(reg_type=reg_type, val_months=val_months,
                     live_months=live_months, rebal_months=rebal_months)

        # 3. Build portfolios
        self.build_portfolios(n_long=n_long, n_short=n_short,
                              rebal_months=rebal_months)

        # 4. Print metrics
        for period in ['val', 'live']:
            metrics = self.compute_metrics(period)
            if metrics:
                label = 'VALIDATION' if period == 'val' else 'LIVE'
                print(f"\n{'='*50}")
                print(f"  {reg} — {label} METRICS")
                print(f"{'='*50}")
                for k, v in metrics.items():
                    if isinstance(v, float):
                        print(f"  {k:<25s}: {v:.6f}")
                    else:
                        print(f"  {k:<25s}: {v}")

        # 5. MLflow
        if log_mlflow:
            for period in ['val', 'live']:
                if period in self._oos_results:
                    self.log_to_mlflow(experiment_name=experiment_name, period=period)

        # 6. Plots
        self.plot_cumulative()
        self.plot_monthly_ic()
        self.plot_diagnostics()

        # 7. Factor analysis
        self.feature_importance(top_n=100)
        self.univariate_ic(top_n=100)

    # ───────────────────────────────────────────────────────────
    # COMPARE ALL REGRESSION TYPES
    # ───────────────────────────────────────────────────────────

    def compare_all(self, crsp_path, compustat_path,
                    macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                    dt=1, val_months=42, live_months=42, rebal_months=3,
                    n_long=100, n_short=50,
                    log_mlflow=False, experiment_name='V1 Evaluation'):
        """
        Run all four regression types and print a comparison table.

        Data is loaded once and reused for all regressions to save time.

        Returns:
            pd.DataFrame with metrics per regression × period
        """
        print(f"{'='*60}")
        print(f"  COMPARING ALL REGRESSIONS — S&P 500")
        print(f"{'='*60}\n")

        # Load data once
        self.load_data(crsp_path, compustat_path, macro_path,
                       vix_path, vvix_path, fg_path)
        if dt != 1:
            self.set_dt(dt)

        # Save the panel so we can reuse it
        saved_panel = self._panel.copy()

        all_metrics = {}

        for reg_type in ['ols', 'ridge', 'lasso', 'elasticnet']:
            print(f"\n{'─'*60}")
            print(f"  {reg_type.upper()}")
            print(f"{'─'*60}")

            # Reset state but reuse the same panel
            self._panel = saved_panel.copy()
            self._oos_results = None
            self._portfolios = {}
            self._train_stats = []
            self._coef_history = []

            self.run_oos(reg_type=reg_type, val_months=val_months,
                         live_months=live_months, rebal_months=rebal_months)
            self.build_portfolios(n_long=n_long, n_short=n_short,
                                  rebal_months=rebal_months)

            for period in ['val', 'live']:
                m = self.compute_metrics(period)
                if m:
                    all_metrics[f"{reg_type}_{period}"] = m
                    if log_mlflow:
                        self.log_to_mlflow(experiment_name=experiment_name,
                                           period=period)

        # Print comparison table
        if all_metrics:
            comparison = pd.DataFrame(all_metrics).T
            key_cols = [c for c in ['R2', 'Sharpe', 'Ann_Return', 'Max_Drawdown',
                                     'Mean_IC', 'IC_IR', 'Hit_Rate']
                        if c in comparison.columns]

            print(f"\n{'='*70}")
            print(f"  COMPARISON — ALL REGRESSIONS")
            print(f"{'='*70}")
            print(comparison[key_cols].round(4).to_string())
            return comparison

        return pd.DataFrame()
