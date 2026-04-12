"""
factor_analysis.py  –  Factor Grouping + Fama-French / Carhart Alpha Tests
═══════════════════════════════════════════════════════════════════════════

Two analyses:

1. FACTOR GROUPING
   Combines individual factors into composite scores (Value, Momentum,
   Quality, Risk, etc.) using equal-weighted z-score averages. Then runs
   the expanding-window OOS pipeline using grouped factors instead of
   individual ones to reduce multicollinearity and improve signal-to-noise.

2. FAMA-FRENCH / CARHART ALPHA TEST
   Constructs proper factor-mimicking portfolios (SMB, HML, WML, RMW, CMA)
   from the data, then regresses your model's portfolio returns on these
   factors. A significant positive alpha means your model captures something
   beyond known risk premia.

Place in:  V1/factor_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# 1. FACTOR GROUPING
# ═══════════════════════════════════════════════════════════════

# Factor group definitions:
# Each group combines related individual factors into a single composite score.
# The composite is the equal-weighted average of the z-scored components.

FACTOR_GROUPS = {
    'VALUE':     ['BM', 'EP', 'CFP'],                    # Price relative to fundamentals
    'MOMENTUM':  ['MOM12_1', 'MOM6_1'],                   # Past winners keep winning
    'QUALITY':   ['ROA', 'OP', 'GP', 'MARGIN'],           # Profitability measures
    'RISK':      ['LEVERAGE', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK'],  # All risk measures
    'SIZE':      ['LOG_MCAP'],                            # Market capitalisation
    'GROWTH':    ['ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH'],  # Expansion + EBIT growth
    'REVERSAL':  ['REV1'],                                # Short-term reversal
    'LIQUIDITY': ['TURNOVER'],                            # Trading activity
    'CAPALLOC':  ['CAPALLOC'],                            # Share issuance/buyback
    'SOLIDITY':  ['SOLIDITY'],                            # Equity / assets
}

# Sign corrections: some factors have inverted meaning.
# Negative sign = higher value means LOWER expected return.
# We flip these so all groups point in the same direction (higher = better).
SIGN_FLIP = {
    'LEVERAGE': -1,       # More leverage → more risk → flip
    'VOL12': -1,          # Higher volatility → more risk → flip
    'FORETAGSRISK': -1,   # Higher idiosyncratic vol → more risk → flip
    'LOG_MCAP': -1,       # Smaller stocks outperform → flip
    'CAPALLOC': -1,       # Share issuance dilutes → flip (buybacks are positive)
}


def build_grouped_factors(df):
    """
    Create composite factor scores from individual z-scored factors.

    For each group:
      1. Z-score each component cross-sectionally per month
      2. Flip signs where needed (e.g. LEVERAGE, VOL12)
      3. Average the z-scores into a single composite

    Args:
        df: Panel DataFrame with individual factors and 'date' column

    Returns:
        df with new columns: GRP_VALUE, GRP_MOMENTUM, GRP_QUALITY, etc.
        list of new column names
    """
    grouped_cols = []

    for group_name, components in FACTOR_GROUPS.items():
        # Find which components actually exist in the data
        available = [c for c in components if c in df.columns]
        if not available:
            continue

        # Z-score each component per month
        z_components = []
        for comp in available:
            zc = f'_z_{comp}'
            grouped = df.groupby('date')[comp]
            df[zc] = (df[comp] - grouped.transform('mean')) / grouped.transform('std')
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan)

            # Apply sign correction
            if comp in SIGN_FLIP:
                df[zc] = df[zc] * SIGN_FLIP[comp]

            z_components.append(zc)

        # Composite = equal-weighted average of z-scored components
        col_name = f'GRP_{group_name}'
        df[col_name] = df[z_components].mean(axis=1)
        grouped_cols.append(col_name)

        # Clean up temp columns
        df.drop(columns=z_components, inplace=True)

        print(f"  {col_name:<20s} = avg({', '.join(available)})")

    return df, grouped_cols


def run_grouped_pipeline(model, crsp_path, compustat_path,
                         macro_path=None, vix_path=None,
                         vvix_path=None, fg_path=None,
                         dt=3, reg_type='ridge',
                         val_months=42, live_months=42, rebal_months=3,
                         n_long=100, n_short=50,
                         exclude_groups=None,
                         log_mlflow=False, experiment_name='V1 Evaluation'):
    """
    Run the expanding-window OOS pipeline using GROUPED factors
    instead of individual ones.

    Args:
        exclude_groups: List of group names to exclude, e.g. ['SIZE', 'LIQUIDITY'].
                        Removes these from the feature set to prevent them from
                        dominating the regression.
    """
    print(f"{'='*60}")
    print(f"  GROUPED FACTORS — {reg_type.upper()} OOS PIPELINE")
    print(f"{'='*60}\n")

    # Load data (builds individual factors)
    model.load_data(crsp_path, compustat_path, macro_path,
                    vix_path, vvix_path, fg_path)
    if dt != 1:
        model.set_dt(dt)

    # Build grouped factors on the panel
    print("\nBuilding factor groups:")
    model._panel, grouped_cols_all = build_grouped_factors(model._panel)

    # ── Build macro/sentiment × group interactions ──
    # Raw macro/sentiment values are identical for all stocks in the same month,
    # so cross-sectional regression ignores them (zero coefficient).
    # The solution: interact them with grouped factors. This captures HOW
    # macro/sentiment conditions change each factor's effect on returns.
    # E.g. VIX × MOMENTUM = does momentum work differently when VIX is high?
    #
    # Interactions are built with ALL groups (including SIZE, LIQUIDITY).
    # exclude_groups then removes both the group column AND its interactions.
    print("\n  Building macro/sentiment interactions:")

    interaction_cols = []
    sentiment_interact = ['VIX', 'VVIX', 'FG', 'VVIX_VIX']
    macro_interact = ['credit_spread', 'term_spread', 'inflation_yoy',
                      'rate_change', 'ip_growth_yoy', 'unemployment_change']

    # Use ALL groups for interactions (before exclusion)
    all_interact_groups = [c for c in grouped_cols_all if c in model._panel.columns]

    for signal in sentiment_interact + macro_interact:
        if signal not in model._panel.columns:
            continue
        sig_z = f'_z_{signal}'
        model._panel[sig_z] = model._panel.groupby('date')[signal].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
        model._panel[sig_z] = model._panel[sig_z].fillna(0)

        for grp in all_interact_groups:
            name = f'{signal}_x_{grp.replace("GRP_", "")}'
            model._panel[name] = model._panel[sig_z] * model._panel[grp]
            interaction_cols.append(name)

        model._panel.drop(columns=[sig_z], inplace=True)

    print(f"    Created {len(interaction_cols)} interactions (all groups)")

    # Now apply exclusions: remove group columns AND their interactions
    if exclude_groups:
        excluded_tags = [g for g in exclude_groups]  # e.g. ['SIZE', 'LIQUIDITY']
        grouped_cols = [c for c in grouped_cols_all if c not in [f'GRP_{g}' for g in exclude_groups]]
        interaction_cols = [c for c in interaction_cols
                           if not any(c.endswith(f'_x_{tag}') for tag in excluded_tags)]
        print(f"    After excluding {exclude_groups}: "
              f"{len(grouped_cols)} groups, {len(interaction_cols)} interactions")
    else:
        grouped_cols = grouped_cols_all

    # Final parameter list
    model.parametres = grouped_cols + interaction_cols

    print(f"\nUsing {len(model.parametres)} factors: "
          f"{len(grouped_cols)} groups + {len(interaction_cols)} interactions")

    # Run OOS
    model.run_oos(reg_type=reg_type, val_months=val_months,
                  live_months=live_months, rebal_months=rebal_months)
    model.build_portfolios(n_long=n_long, n_short=n_short,
                           rebal_months=rebal_months)

    # Print metrics
    for period in ['val', 'live']:
        metrics = model.compute_metrics(period)
        if metrics:
            label = 'VALIDATION' if period == 'val' else 'LIVE'
            print(f"\n{'='*50}")
            print(f"  GROUPED {reg_type.upper()} — {label} METRICS")
            print(f"{'='*50}")
            for k, v in metrics.items():
                if isinstance(v, float):
                    print(f"  {k:<25s}: {v:.6f}")
                else:
                    print(f"  {k:<25s}: {v}")

    if log_mlflow:
        # Override run name to distinguish from non-grouped runs
        for period in ['val', 'live']:
            if period in model._oos_results:
                model.log_to_mlflow(
                    experiment_name=experiment_name,
                    run_name=f"GROUPED {reg_type} Evaluation",
                    period=period
                )

    model.plot_cumulative()
    model.plot_monthly_ic()
    model.plot_diagnostics()
    model.feature_importance(top_n=100)
    model.univariate_ic(top_n=100)

    return model


# ═══════════════════════════════════════════════════════════════
# 2. FAMA-FRENCH / CARHART ALPHA TEST
# ═══════════════════════════════════════════════════════════════

def _build_factor_portfolio(df, sort_col, date_col='date', ret_col='ret',
                            n_long_pct=30, n_short_pct=30):
    """
    Build a long/short factor-mimicking portfolio by sorting stocks
    into top and bottom percentiles each month.

    This is how Fama-French factors are actually constructed:
    sort stocks by characteristic → go long top 30% → short bottom 30%.

    Returns:
        pd.Series with monthly factor returns, indexed by date
    """
    records = []
    for date, group in df.dropna(subset=[sort_col, ret_col]).groupby(date_col):
        if len(group) < 20:
            continue
        n = len(group)
        n_top = max(int(n * n_long_pct / 100), 5)
        n_bot = max(int(n * n_short_pct / 100), 5)
        ranked = group.sort_values(sort_col, ascending=False)
        long_ret = ranked.head(n_top)[ret_col].mean()
        short_ret = ranked.tail(n_bot)[ret_col].mean()
        records.append({'date': date, 'factor_ret': long_ret - short_ret})

    return pd.DataFrame(records).set_index('date')['factor_ret']


def build_ff_factors(df):
    """
    Construct Fama-French and Carhart factor-mimicking portfolios
    from the panel data.

    Factors constructed:
        MKT:  Equal-weighted market return (already in data as mkt_ret)
        SMB:  Small Minus Big (sort on LOG_MCAP, FLIP: short big, long small)
        HML:  High Minus Low book-to-market (sort on BM)
        WML:  Winners Minus Losers / momentum (sort on MOM12_1) — Carhart
        RMW:  Robust Minus Weak profitability (sort on OP) — FF5
        CMA:  Conservative Minus Aggressive investment (sort on ASSET_GROWTH, FLIP)

    Returns:
        pd.DataFrame with columns: MKT, SMB, HML, WML, RMW, CMA indexed by date
    """
    print("\nConstructing factor-mimicking portfolios:")
    factors = {}

    # MKT: market excess return (we use EW market return)
    if 'mkt_ret' in df.columns:
        mkt = df.groupby('date')['mkt_ret'].first()
        factors['MKT'] = mkt
        print(f"  MKT:  {len(mkt)} months")

    # SMB: Small Minus Big (flip — we want long small, short big)
    if 'LOG_MCAP' in df.columns:
        # Sort ascending: small at top = long small
        smb_data = df.copy()
        smb_data['_neg_mcap'] = -smb_data['LOG_MCAP']  # Flip so small = high
        smb = _build_factor_portfolio(smb_data, '_neg_mcap')
        factors['SMB'] = smb
        print(f"  SMB:  {len(smb)} months (small minus big)")

    # HML: High Minus Low book-to-market
    if 'BM' in df.columns:
        hml = _build_factor_portfolio(df, 'BM')
        factors['HML'] = hml
        print(f"  HML:  {len(hml)} months (high BM minus low BM)")

    # WML: Winners Minus Losers (Carhart momentum)
    if 'MOM12_1' in df.columns:
        wml = _build_factor_portfolio(df, 'MOM12_1')
        factors['WML'] = wml
        print(f"  WML:  {len(wml)} months (momentum)")

    # RMW: Robust Minus Weak (profitability — FF5)
    if 'OP' in df.columns:
        rmw = _build_factor_portfolio(df, 'OP')
        factors['RMW'] = rmw
        print(f"  RMW:  {len(rmw)} months (profitable minus weak)")

    # CMA: Conservative Minus Aggressive (investment — FF5, FLIP)
    if 'ASSET_GROWTH' in df.columns:
        # Flip: conservative (low growth) outperforms aggressive (high growth)
        cma_data = df.copy()
        cma_data['_neg_ag'] = -cma_data['ASSET_GROWTH']
        cma = _build_factor_portfolio(cma_data, '_neg_ag')
        factors['CMA'] = cma
        print(f"  CMA:  {len(cma)} months (conservative minus aggressive)")

    # Combine into DataFrame
    ff = pd.DataFrame(factors)
    ff.index = pd.to_datetime(ff.index)
    ff = ff.sort_index().dropna(how='all')

    print(f"\nFactor data: {len(ff)} months, {ff.shape[1]} factors")
    return ff


def run_alpha_test(model, period='live'):
    """
    Test whether the model's portfolio generates alpha beyond
    Fama-French and Carhart factors.

    Runs three regressions:
        1. FF3:     R_portfolio = α + β₁·MKT + β₂·SMB + β₃·HML + ε
        2. Carhart: R_portfolio = α + β₁·MKT + β₂·SMB + β₃·HML + β₄·WML + ε
        3. FF5:     R_portfolio = α + ... + β₅·RMW + β₆·CMA + ε

    A significant α (t-stat > 2) means the model captures return beyond
    known risk premia — this is the gold standard in empirical finance.
    """
    if model._panel is None:
        print("No data loaded. Run load_data() or run_pipeline() first.")
        return None

    if period not in model._portfolios:
        print(f"No portfolio for period '{period}'. Run build_portfolios() first.")
        return None

    # Get portfolio returns
    port = model._portfolios[period]
    port_ret = port.set_index('date')['long_ret']
    port_ret.index = pd.to_datetime(port_ret.index)

    # Build FF factors from the panel
    ff = build_ff_factors(model._panel)

    # Align dates
    common = port_ret.index.intersection(ff.index)
    if len(common) < 12:
        print(f"Not enough overlapping months ({len(common)}). Need at least 12.")
        return None

    port_aligned = port_ret.loc[common].values
    ff_aligned = ff.loc[common]

    # Define model specifications
    models = {}

    if all(c in ff_aligned.columns for c in ['MKT', 'SMB', 'HML']):
        models['FF3'] = ['MKT', 'SMB', 'HML']

    if all(c in ff_aligned.columns for c in ['MKT', 'SMB', 'HML', 'WML']):
        models['Carhart'] = ['MKT', 'SMB', 'HML', 'WML']

    if all(c in ff_aligned.columns for c in ['MKT', 'SMB', 'HML', 'RMW', 'CMA']):
        models['FF5'] = ['MKT', 'SMB', 'HML', 'RMW', 'CMA']

    if all(c in ff_aligned.columns for c in ['MKT', 'SMB', 'HML', 'WML', 'RMW', 'CMA']):
        models['FF5_MOM'] = ['MKT', 'SMB', 'HML', 'WML', 'RMW', 'CMA']

    if not models:
        print("Could not construct any factor models. Check data.")
        return None

    # Run regressions
    print(f"\n{'='*70}")
    print(f"  ALPHA TEST — {period.upper()} PORTFOLIO")
    print(f"  ({len(common)} months)")
    print(f"{'='*70}")

    results = {}
    for model_name, factor_names in models.items():
        X = ff_aligned[factor_names].values
        # Add constant (intercept = alpha)
        X_with_const = np.column_stack([np.ones(len(X)), X])
        y = port_aligned

        # OLS regression
        try:
            beta, residuals, rank, sv = np.linalg.lstsq(X_with_const, y, rcond=None)
        except np.linalg.LinAlgError:
            continue

        y_hat = X_with_const @ beta
        resid = y - y_hat
        n = len(y)
        k = len(beta)

        # Standard errors (heteroscedasticity-robust would be better, but OLS SE is fine for now)
        ss_res = np.sum(resid ** 2)
        mse = ss_res / (n - k)
        try:
            var_beta = mse * np.linalg.inv(X_with_const.T @ X_with_const)
            se = np.sqrt(np.diag(var_beta))
        except np.linalg.LinAlgError:
            se = np.full(k, np.nan)

        t_stats = beta / se
        p_values = [2 * (1 - scipy_stats.t.cdf(abs(t), df=n - k)) for t in t_stats]

        # R²
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # Alpha (annualized)
        alpha_monthly = beta[0]
        alpha_annual = (1 + alpha_monthly) ** 12 - 1

        # Store results
        result = {
            'alpha_monthly': alpha_monthly,
            'alpha_annual': alpha_annual,
            'alpha_tstat': t_stats[0],
            'alpha_pvalue': p_values[0],
            'R2': r2,
            'n_months': n,
        }
        for i, fname in enumerate(factor_names):
            result[f'beta_{fname}'] = beta[i + 1]
            result[f'tstat_{fname}'] = t_stats[i + 1]

        results[model_name] = result

        # Print
        sig = '***' if p_values[0] < 0.01 else '**' if p_values[0] < 0.05 else '*' if p_values[0] < 0.10 else ''
        print(f"\n  ── {model_name} ──")
        print(f"  Alpha (monthly):  {alpha_monthly:>+10.4f}  (t={t_stats[0]:>+6.2f}) {sig}")
        print(f"  Alpha (annual):   {alpha_annual:>+10.2%}")
        print(f"  R²:               {r2:>10.4f}")
        print(f"  {'Factor':<8s} {'Beta':>8s} {'t-stat':>8s}")
        print(f"  {'─'*28}")
        for i, fname in enumerate(factor_names):
            s = '***' if abs(t_stats[i+1]) > 2.58 else '**' if abs(t_stats[i+1]) > 1.96 else ''
            print(f"  {fname:<8s} {beta[i+1]:>+8.4f} {t_stats[i+1]:>+8.2f} {s}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"  ALPHA SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<12s} {'Alpha(ann)':>12s} {'t-stat':>8s} {'p-value':>9s} {'R²':>8s} {'Significant':>12s}")
    print(f"  {'─'*66}")
    for name, r in results.items():
        sig_label = 'YES' if r['alpha_pvalue'] < 0.05 else 'no'
        print(f"  {name:<12s} {r['alpha_annual']:>+12.2%} {r['alpha_tstat']:>+8.2f} "
              f"{r['alpha_pvalue']:>9.4f} {r['R2']:>8.4f} {sig_label:>12s}")

    # Plot: alpha comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    names = list(results.keys())
    alphas = [results[n]['alpha_annual'] * 100 for n in names]
    tstats = [results[n]['alpha_tstat'] for n in names]

    colors = ['#1d9e75' if results[n]['alpha_pvalue'] < 0.05 else '#d85a30' for n in names]

    axes[0].bar(names, alphas, color=colors, alpha=0.8)
    axes[0].axhline(0, color='black', lw=0.5)
    axes[0].set_ylabel('Annual alpha (%)')
    axes[0].set_title('Alpha after factor adjustment (green = significant at 5%)')
    axes[0].grid(alpha=0.3, axis='y')

    axes[1].bar(names, tstats, color=colors, alpha=0.8)
    axes[1].axhline(0, color='black', lw=0.5)
    axes[1].axhline(1.96, color='gray', ls='--', lw=1, label='5% significance')
    axes[1].axhline(-1.96, color='gray', ls='--', lw=1)
    axes[1].set_ylabel('t-statistic')
    axes[1].set_title('Alpha t-statistics')
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis='y')

    fig.tight_layout()
    plt.show()

    return pd.DataFrame(results).T


def log_alpha_to_mlflow(results, experiment_name='V1 Evaluation',
                         run_name='Alpha Test', reg_type='unknown', period='live'):
    """Log alpha test results to MLflow."""
    try:
        import mlflow
    except ImportError:
        print("MLflow not installed.")
        return

    if results is None or results.empty:
        return

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag('method', 'alpha_test')
        mlflow.set_tag('regression', reg_type)
        mlflow.set_tag('period', period)

        for model_name, row in results.iterrows():
            for col, val in row.items():
                if isinstance(val, (int, float)) and np.isfinite(val):
                    mlflow.log_metric(f"{model_name}_{col}", val)

    print(f"  MLflow logged: '{run_name}'")
