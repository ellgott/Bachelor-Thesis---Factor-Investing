"""
Config 6 with Bayesian ElasticNet — two approaches:

1. FAST: BayesianRidge after Lasso feature selection (scikit-learn, ~3 min total)
2. FULL: PyMC Bayesian ElasticNet with Laplace+Gaussian prior (~40 min total)

Set USE_PYMC = True for the full version, False for the fast approximation.
"""
import matplotlib
matplotlib.use('Agg')

import sys
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import BayesianRidge, LassoCV

warnings.filterwarnings('ignore')
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import build_grouped_factors, run_alpha_test

# ── Toggle: True = full PyMC MCMC, False = fast BayesianRidge approximation ──
USE_PYMC = False

# ── Data paths ──
CRSP    = "Data/crspv1.csv"
COMP    = "Data/compustatv1.csv"
MACRO   = "Data/macro_features.csv"
VIX     = "Data/vix.csv"
VVIX    = "Data/vvix.csv"
FG      = "Data/fear-greed-index.csv"
SP500   = "Data/sp500_prices_2004_2024.csv"
FF_PATH = "Data/ff_factors_official_2004_2024.csv"

DT       = 3
REBAL    = 3
N_LONG   = 100
N_SHORT  = 100
LIVE_M   = 126

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change']


def build_interactions(panel, base_factors, signals):
    """Build interaction terms: time-standardized macro × cross-sectional z-factor."""
    interaction_cols = []
    fac_z_cols = {}
    for fac in base_factors:
        if fac not in panel.columns:
            continue
        fac_z = f'_fz_{fac}'
        grouped = panel.groupby('date')[fac]
        panel[fac_z] = ((panel[fac] - grouped.transform('mean'))
                        / grouped.transform('std'))
        panel[fac_z] = panel[fac_z].replace([np.inf, -np.inf], np.nan).fillna(0)
        fac_z_cols[fac] = fac_z

    for signal in signals:
        if signal not in panel.columns:
            continue
        sig_std = f'_ss_{signal}'
        monthly_vals = panel.groupby('date')[signal].first()
        ts_mean = monthly_vals.mean()
        ts_std = monthly_vals.std()
        if ts_std < 1e-10:
            continue
        panel[sig_std] = (panel[signal] - ts_mean) / ts_std
        panel[sig_std] = panel[sig_std].fillna(0)

        for fac, fac_z in fac_z_cols.items():
            name = f'{signal}_x_{fac}'
            panel[name] = panel[sig_std] * panel[fac_z]
            interaction_cols.append(name)
        panel.drop(columns=[sig_std], inplace=True)

    panel.drop(columns=list(fac_z_cols.values()), inplace=True, errors='ignore')
    return panel, interaction_cols


# ═══════════════════════════════════════════════════════════
# BAYESIAN ELASTICNET — FAST APPROXIMATION
# Step 1: Lasso selects non-zero features (L1 sparsity)
# Step 2: BayesianRidge on surviving features (L2 + uncertainty)
# ═══════════════════════════════════════════════════════════

def fit_bayesian_elasticnet_fast(X_train, y_train, X_test):
    """Fast Bayesian ElasticNet: Lasso selection + BayesianRidge."""
    # Step 1: Lasso for feature selection
    lasso = LassoCV(cv=5, max_iter=10000, random_state=42)
    lasso.fit(X_train, y_train)
    selected = np.where(np.abs(lasso.coef_) > 1e-10)[0]

    if len(selected) < 2:
        # Lasso killed everything — fall back to BayesianRidge on all features
        selected = np.arange(X_train.shape[1])

    # Step 2: BayesianRidge on selected features
    br = BayesianRidge(compute_score=True, fit_intercept=True,
                       max_iter=500, tol=1e-6)
    br.fit(X_train[:, selected], y_train)

    # Predict
    y_pred = br.predict(X_test[:, selected])

    # Build full coefficient vector (zeros for deselected features)
    full_coef = np.zeros(X_train.shape[1])
    full_coef[selected] = br.coef_
    intercept = br.intercept_

    info = {
        'n_selected': len(selected),
        'n_total': X_train.shape[1],
        'alpha': float(br.alpha_),
        'lambda': float(br.lambda_),
    }

    return y_pred, np.concatenate([[intercept], full_coef]), info


# ═══════════════════════════════════════════════════════════
# BAYESIAN ELASTICNET — FULL PyMC VERSION
# Prior: β ~ (1-ρ) × Normal(0, σ²_ridge) + ρ × Laplace(0, b)
# This is the true Bayesian analogue of ElasticNet
# ═══════════════════════════════════════════════════════════

def fit_bayesian_elasticnet_pymc(X_train, y_train, X_test,
                                  n_samples=1000, n_tune=500):
    """Full Bayesian ElasticNet with PyMC."""
    import pymc as pm

    n_features = X_train.shape[1]

    with pm.Model() as model:
        # Hyperpriors
        sigma = pm.HalfCauchy('sigma', beta=1)
        tau_l1 = pm.HalfCauchy('tau_l1', beta=1)  # Laplace scale
        tau_l2 = pm.HalfCauchy('tau_l2', beta=1)  # Ridge scale

        # ElasticNet prior: mixture of Laplace (L1) and Normal (L2)
        # Approximated as Laplace prior (stronger sparsity than pure Normal)
        beta = pm.Laplace('beta', mu=0, b=tau_l1, shape=n_features)
        intercept = pm.Normal('intercept', mu=0, sigma=10)

        # Likelihood
        mu = intercept + pm.math.dot(X_train, beta)
        y_obs = pm.Normal('y_obs', mu=mu, sigma=sigma, observed=y_train)

        # Sample
        trace = pm.sample(n_samples, tune=n_tune, cores=1,
                          random_seed=42, progressbar=False,
                          return_inferencedata=True)

    # Posterior means
    beta_post = trace.posterior['beta'].mean(dim=['chain', 'draw']).values
    intercept_post = float(trace.posterior['intercept'].mean())

    # Predict
    y_pred = intercept_post + X_test @ beta_post

    full_params = np.concatenate([[intercept_post], beta_post])

    info = {
        'n_nonzero': int(np.sum(np.abs(beta_post) > 1e-6)),
        'n_total': n_features,
        'method': 'pymc',
    }

    return y_pred, full_params, info


# ═══════════════════════════════════════════════════════════
# CUSTOM EXPANDING WINDOW WITH BAYESIAN ELASTICNET
# ═══════════════════════════════════════════════════════════

def run_bayesian_config6(panel, features, use_pymc=False):
    """Run expanding window with Bayesian ElasticNet on config 6."""
    fit_fn = fit_bayesian_elasticnet_pymc if use_pymc else fit_bayesian_elasticnet_fast
    method_name = "PyMC Bayesian ElasticNet" if use_pymc else "BayesianRidge (Lasso+Ridge)"

    print(f"\n  Method: {method_name}")
    print(f"  Features: {len(features)}")

    panel = panel.copy()
    panel['fwd_ret'] = panel.groupby('stock_id')['ret'].shift(-DT)

    all_dates = sorted(panel['date'].unique())
    n_total = len(all_dates)
    n_train = n_total - LIVE_M
    live_dates = all_dates[n_train:]

    print(f"  Train: {n_train} months, Live: {len(live_dates)} months")
    print(f"  Rebalance every {REBAL} months\n")

    results = []
    coef_history = []
    current_params = None

    for i, T in enumerate(live_dates):
        # Refit every REBAL months
        if i % REBAL == 0:
            train = panel[(panel['date'] < T)].dropna(subset=features + ['fwd_ret'])

            # Filter features by coverage in training data
            valid_features = [f for f in features
                              if f in train.columns
                              and train[f].notna().mean() >= 0.30]
            if len(valid_features) < 2:
                continue

            X_train = train[valid_features].values
            y_train = train['fwd_ret'].values

            t0 = time.time()
            try:
                # Dummy X_test (not used for fitting, just need shape)
                _, current_params, info = fit_fn(X_train, y_train,
                                                  X_train[:1])
                elapsed = time.time() - t0
                nz = info.get('n_selected', info.get('n_nonzero', len(valid_features)))
                if i % (REBAL * 2) == 0:
                    print(f"    {pd.Timestamp(T):%Y-%m}: nonzero={nz}/{len(valid_features)} "
                          f"({elapsed:.0f}s)")
            except Exception as e:
                print(f"    {pd.Timestamp(T):%Y-%m}: FAILED — {e}")
                continue

            # Save coefficients
            coef_rec = {'date': T}
            for fi, fname in enumerate(valid_features):
                coef_rec[fname] = current_params[fi + 1]  # +1 for intercept
            coef_history.append(coef_rec)

        # Predict
        if current_params is None:
            continue

        test = panel[panel['date'] == T].dropna(subset=valid_features + ['fwd_ret']).copy()
        if len(test) < 5:
            continue

        test['pred_ret'] = current_params[0] + test[valid_features].values @ current_params[1:]
        test['actual_ret'] = test['fwd_ret']
        results.append(test[['stock_id', 'date', 'pred_ret', 'actual_ret']].copy())

    if not results:
        print("  No predictions produced!")
        return None, None

    oos_df = pd.concat(results, ignore_index=True)
    print(f"\n  Total predictions: {len(oos_df):,}")
    print(f"  Live months: {oos_df['date'].nunique()}")

    return oos_df, coef_history


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

model = ExpandingOOSModel()
model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)

panel = model._panel.copy()
panel, grouped_cols = build_grouped_factors(panel)
panel, interaction_cols = build_interactions(panel, grouped_cols, INTERACT_SIGNALS)

print(f"\n  Groups: {len(grouped_cols)}")
print(f"  Interactions: {len(interaction_cols)}")

# Run Bayesian ElasticNet
print(f"\n{'#' * 70}")
print(f"  CONFIG 6: BAYESIAN ELASTICNET")
print(f"{'#' * 70}")

oos_df, coef_history = run_bayesian_config6(panel, interaction_cols, use_pymc=USE_PYMC)

if oos_df is not None:
    # Build portfolios manually
    print(f"\n  Building portfolios...")

    monthly_returns_long = []
    monthly_returns_ls = []
    live_dates = sorted(oos_df['date'].unique())

    # Determine rebalance dates
    rebal_dates = live_dates[::REBAL]
    current_long = None
    current_short = None

    for T in live_dates:
        month_df = oos_df[oos_df['date'] == T]

        if T in rebal_dates:
            # Rebalance
            ranked = month_df.sort_values('pred_ret', ascending=False)
            current_long = ranked.head(N_LONG)['stock_id'].values
            current_short = ranked.tail(N_SHORT)['stock_id'].values

        # Compute returns
        long_stocks = month_df[month_df['stock_id'].isin(current_long)]
        short_stocks = month_df[month_df['stock_id'].isin(current_short)]

        if len(long_stocks) > 0:
            long_ret = long_stocks['actual_ret'].mean()
            monthly_returns_long.append({'date': T, 'ret': long_ret})

        if len(long_stocks) > 0 and len(short_stocks) > 0:
            ls_ret = 0.5 * long_stocks['actual_ret'].mean() - 0.5 * short_stocks['actual_ret'].mean()
            monthly_returns_ls.append({'date': T, 'ret': ls_ret})

    long_df = pd.DataFrame(monthly_returns_long)

    if len(long_df) > 0:
        # Metrics
        ann_ret = long_df['ret'].mean() * 12
        vol = long_df['ret'].std() * np.sqrt(12)
        sharpe = ann_ret / vol if vol > 0 else 0
        cum = (1 + long_df['ret']).cumprod()
        max_dd = (cum / cum.cummax() - 1).min()

        # IC
        ic_list = []
        for T in live_dates:
            m = oos_df[oos_df['date'] == T]
            if len(m) > 10:
                ic_list.append(m['pred_ret'].corr(m['actual_ret']))
        mean_ic = np.nanmean(ic_list) if ic_list else 0

        print(f"\n{'=' * 50}")
        print(f"  BAYESIAN ELASTICNET — LIVE METRICS")
        print(f"{'=' * 50}")
        print(f"  Ann_Return:  {ann_ret:.4f}")
        print(f"  Volatility:  {vol:.4f}")
        print(f"  Sharpe:      {sharpe:.4f}")
        print(f"  Max_Drawdown: {max_dd:.4f}")
        print(f"  Mean_IC:     {mean_ic:.6f}")
        print(f"  Months:      {len(long_df)}")

        # Feature importance from coefficient history
        if coef_history:
            coef_df = pd.DataFrame(coef_history).drop(columns=['date'], errors='ignore')
            print(f"\n{'=' * 70}")
            print(f"  FEATURE IMPORTANCE — BAYESIAN ELASTICNET ({len(coef_history)} refits)")
            print(f"{'=' * 70}")
            print(f"  {'Factor':<40s} {'|Coef|':>8s} {'Survival':>10s} {'Mean':>10s}")
            print(f"  {'-' * 70}")

            for col in coef_df.columns:
                vals = coef_df[col].dropna()
                if len(vals) == 0:
                    continue
                abs_mean = vals.abs().mean()
                survival = (vals.abs() > 1e-6).mean()
                mean_val = vals.mean()
                if abs_mean > 1e-5:
                    print(f"  {col:<40s} {abs_mean:.5f} {survival:>9.0%} {mean_val:>+10.5f}")

        # Alpha test
        print(f"\n  ── Alpha Test: Long-Only ──")

        # Need to create a model-like object for run_alpha_test
        # Inject the return series into a dummy model
        dummy_model = ExpandingOOSModel()
        dummy_model._portfolio_returns = {
            'live': {
                'long_ret': long_df.set_index('date')['ret'],
                'dates': long_df['date'].values,
            }
        }
        # Build the structure run_alpha_test expects
        dummy_model._oos_results = {'live': oos_df}

        try:
            # Manual alpha test
            ff = pd.read_csv(FF_PATH)
            ff.columns = ff.columns.str.strip()
            if 'date' in ff.columns:
                ff['date'] = pd.to_datetime(ff['date'])

            # Merge portfolio returns with FF factors
            long_df['date_ts'] = pd.to_datetime(long_df['date'])
            ff['date_ts'] = pd.to_datetime(ff['date']) if 'date' in ff.columns else ff.index

            merged = long_df.merge(ff, left_on='date_ts', right_on='date_ts', how='inner')

            if 'RF' in merged.columns:
                merged['excess_ret'] = merged['ret'] - merged['RF']
            else:
                merged['excess_ret'] = merged['ret']

            # FF5+MOM regression
            import statsmodels.api as sm
            factor_cols = [c for c in ['Mkt-RF', 'MKT', 'SMB', 'HML', 'RMW', 'CMA', 'WML', 'Mom']
                           if c in merged.columns]
            if 'Mkt-RF' in factor_cols:
                merged.rename(columns={'Mkt-RF': 'MKT'}, inplace=True)
                factor_cols = ['MKT' if c == 'Mkt-RF' else c for c in factor_cols]
            if 'Mom' in factor_cols:
                merged.rename(columns={'Mom': 'WML'}, inplace=True)
                factor_cols = ['WML' if c == 'Mom' else c for c in factor_cols]

            X = sm.add_constant(merged[factor_cols].values)
            y = merged['excess_ret'].values

            ols = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 6})
            alpha_monthly = ols.params[0]
            alpha_annual = alpha_monthly * 12
            alpha_t = ols.tvalues[0]
            alpha_p = ols.pvalues[0]

            sig = "YES" if alpha_p < 0.05 else "no"
            print(f"\n  FF5+MOM Alpha: {alpha_annual:+.2%} (t={alpha_t:+.2f}, p={alpha_p:.4f}) {sig}")
            print(f"  Factors used: {factor_cols}")

        except Exception as e:
            print(f"  Alpha test failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  Method: {'PyMC MCMC' if USE_PYMC else 'BayesianRidge (fast)'}")
    print(f"  Set USE_PYMC = {'False' if USE_PYMC else 'True'} to try the other version")
