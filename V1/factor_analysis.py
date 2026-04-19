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
    'VALUE':     ['BM', 'EP', 'CFP'],                                        # 3: price vs fundamentals
    'MOMENTUM':  ['MOM12_1', 'MOM6_1'],                                       # 2: return continuation
    'QUALITY':   ['ROA', 'ROE', 'OP', 'GP', 'MARGIN'],                        # 5: profitability
    'SIZE':      ['LOG_MCAP'],                                                # 1: market cap
    'GROWTH':    ['ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC'],  # 4: expansion
    'REVERSAL':  ['REV1'],                                                    # 1: short-term reversal
    'LIQUIDITY': ['TURNOVER'],                                                # 1: trading activity
    'RISK':      ['LEVERAGE', 'SOLIDITY', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK'],  # 5: multi-dimensional risk
}

SIGN_FLIP = {
    'LEVERAGE':     -1,    # High debt = bad
    'VOL12':        -1,    # High volatility = bad
    'LOG_MCAP':     -1,    # Small cap premium (Banz 1981)
    'CAPALLOC':     -1,    # Share issuance dilutes
    'MARKNADSRISK': -1,    # Betting against beta (Frazzini-Pedersen 2014)
    'FORETAGSRISK': -1,    # IVOL puzzle (Ang et al. 2006)
    # SOLIDITY not flipped: high equity/assets = safe = good (natural direction)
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
                         log_mlflow=False, experiment_name='V1 Evaluation',
                         sp500_path=None):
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
    sentiment_interact = ['VIX', 'VVIX', 'VVIX_VIX']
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

    model.plot_cumulative(sp500_path=sp500_path)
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


def build_ff_factors(df, live_start=None):
    """
    Construct Fama-French and Carhart factor-mimicking portfolios
    from the panel data.

    Factor returns for each month T use only data available at month T
    (concurrent cross-sectional sort on lagged characteristics →
    contemporaneous returns). No look-ahead bias.

    Factors constructed:
        MKT:  Value-weighted market excess return (mkt_ret_vw if available,
              else equal-weighted mkt_ret). No risk-free rate subtracted here;
              the alpha test subtracts RF from both sides.
        SMB:  Small Minus Big (sort on LOG_MCAP, FLIP: short big, long small)
        HML:  High Minus Low book-to-market (sort on BM)
        WML:  Winners Minus Losers / momentum (sort on MOM12_1) — Carhart
        RMW:  Robust Minus Weak profitability (sort on OP) — FF5
        CMA:  Conservative Minus Aggressive investment (sort on ASSET_GROWTH, FLIP)

    Args:
        df:         Panel DataFrame with factors and returns
        live_start: If provided (pd.Timestamp), only build factors for
                    months >= live_start to save compute time.

    Returns:
        pd.DataFrame with columns: MKT, SMB, HML, WML, RMW, CMA indexed by date
    """
    print("\nConstructing factor-mimicking portfolios:")
    factors = {}

    # MKT: prefer value-weighted market return
    mkt_col = 'mkt_ret_vw' if 'mkt_ret_vw' in df.columns else 'mkt_ret'
    if mkt_col in df.columns:
        mkt = df.groupby('date')[mkt_col].first()
        factors['MKT'] = mkt
        vw_label = '(value-weighted)' if mkt_col == 'mkt_ret_vw' else '(equal-weighted)'
        print(f"  MKT:  {len(mkt)} months {vw_label}")

    # Optionally restrict to relevant months
    build_df = df if live_start is None else df[df['date'] >= live_start]

    # SMB: Small Minus Big (flip — we want long small, short big)
    if 'LOG_MCAP' in build_df.columns:
        smb_data = build_df.copy()
        smb_data['_neg_mcap'] = -smb_data['LOG_MCAP']
        smb = _build_factor_portfolio(smb_data, '_neg_mcap')
        factors['SMB'] = smb
        print(f"  SMB:  {len(smb)} months (small minus big)")

    # HML: High Minus Low book-to-market
    if 'BM' in build_df.columns:
        hml = _build_factor_portfolio(build_df, 'BM')
        factors['HML'] = hml
        print(f"  HML:  {len(hml)} months (high BM minus low BM)")

    # WML: Winners Minus Losers (Carhart momentum)
    if 'MOM12_1' in build_df.columns:
        wml = _build_factor_portfolio(build_df, 'MOM12_1')
        factors['WML'] = wml
        print(f"  WML:  {len(wml)} months (momentum)")

    # RMW: Robust Minus Weak (profitability — FF5)
    if 'OP' in build_df.columns:
        rmw = _build_factor_portfolio(build_df, 'OP')
        factors['RMW'] = rmw
        print(f"  RMW:  {len(rmw)} months (profitable minus weak)")

    # CMA: Conservative Minus Aggressive (investment — FF5, FLIP)
    if 'ASSET_GROWTH' in build_df.columns:
        cma_data = build_df.copy()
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


def _newey_west_se(X, resid, n_lags=None):
    """
    Compute Newey-West heteroscedasticity and autocorrelation consistent
    (HAC) standard errors for OLS coefficients.

    This is the standard in empirical asset pricing because monthly
    portfolio returns exhibit serial correlation and heteroscedasticity.

    Args:
        X:       (n, k) design matrix including the constant column
        resid:   (n,) OLS residual vector
        n_lags:  Number of lags for the Bartlett kernel. If None, uses
                 floor(4*(n/100)^(2/9)) — the Newey-West (1994) plug-in.

    Returns:
        (k,) array of robust standard errors
    """
    n, k = X.shape
    if n_lags is None:
        n_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    n_lags = max(n_lags, 1)

    # Meat of the sandwich: S = Γ₀ + Σ w_j (Γ_j + Γ_j')
    # where Γ_j = (1/n) Σ_t e_t e_{t-j} x_t x_{t-j}'
    e = resid.reshape(-1, 1)
    Xe = X * e  # (n, k)  — each row is e_t * x_t'

    S = Xe.T @ Xe / n  # Γ₀

    for j in range(1, n_lags + 1):
        w = 1 - j / (n_lags + 1)  # Bartlett kernel weight
        gamma_j = Xe[j:].T @ Xe[:-j] / n
        S += w * (gamma_j + gamma_j.T)

    # Sandwich: V = (X'X)^{-1} S (X'X)^{-1} * n
    try:
        XtX_inv = np.linalg.inv(X.T @ X / n)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)

    V = XtX_inv @ S @ XtX_inv / n
    se = np.sqrt(np.diag(V))
    return se


def run_alpha_test(model, period='live', use_ls=True, rf_annual=0.0, ff_path=None):
    """
    Test whether the model's portfolio generates alpha beyond
    Fama-French and Carhart factors.

    Runs four regressions:
        1. FF3:      R_excess = α + β₁·MKT + β₂·SMB + β₃·HML + ε
        2. Carhart:  R_excess = α + β₁·MKT + β₂·SMB + β₃·HML + β₄·WML + ε
        3. FF5:      R_excess = α + ... + β₅·RMW + β₆·CMA + ε
        4. FF5_MOM:  R_excess = α + ... + β₅·RMW + β₆·CMA + β₄·WML + ε

    A significant α (t-stat > 2) means the model captures return beyond
    known risk premia — this is the gold standard in empirical finance.

    Args:
        model:      ExpandingOOSModel with completed pipeline
        period:     'live' or 'val'
        use_ls:     If True, test long/short return; if False, test long-only
        rf_annual:  Annual risk-free rate for excess return calculation.
                    Default 0.0 (conservative — alpha is slightly understated).
                    Set to e.g. 0.04 for ~4% annual T-bill rate.
                    Ignored when ff_path is provided (RF from the file is used).
        ff_path:    Optional path to official Fama-French factor CSV
                    (with columns: date, MKT_RF, SMB, HML, RMW, CMA, RF, WML).
                    If provided, uses these instead of self-constructed factors,
                    and subtracts the monthly RF from portfolio returns.
    """
    if model._panel is None:
        print("No data loaded. Run load_data() or run_pipeline() first.")
        return None

    if period not in model._portfolios:
        print(f"No portfolio for period '{period}'. Run build_portfolios() first.")
        return None

    # Get portfolio returns — use long/short by default
    port = model._portfolios[period]
    ret_col = 'ls_ret' if use_ls else 'long_ret'
    if ret_col not in port.columns:
        print(f"Column '{ret_col}' not found in portfolio. Falling back to 'long_ret'.")
        ret_col = 'long_ret'
        use_ls = False

    port_ret = port.set_index('date')[ret_col]
    port_ret.index = pd.to_datetime(port_ret.index)

    # Load factors: official French data or self-constructed
    if ff_path is not None:
        # ── Official Fama-French factors ──
        ff_raw = pd.read_csv(ff_path, parse_dates=['date'])
        ff_raw['date'] = pd.to_datetime(ff_raw['date'])
        ff_raw = ff_raw.set_index('date').sort_index()

        # Rename MKT_RF → MKT (it's already excess return)
        ff = ff_raw.rename(columns={'MKT_RF': 'MKT'})

        # Subtract monthly RF from portfolio returns (proper excess return)
        rf_series = ff['RF'].reindex(port_ret.index, method='nearest').fillna(0)
        port_excess = port_ret - rf_series
        source_label = 'Official French Library'

        print(f"  Using official Fama-French factors from: {ff_path}")
        print(f"  Mean monthly RF: {ff['RF'].mean():.4f} ({ff['RF'].mean()*12:.2%} annualized)")
    else:
        # ── Self-constructed factors ──
        rf_monthly = (1 + rf_annual) ** (1 / 12) - 1
        port_excess = port_ret - rf_monthly

        live_start = port_ret.index.min()
        ff = build_ff_factors(model._panel, live_start=live_start)

        # Subtract risk-free rate from MKT (excess market return)
        if 'MKT' in ff.columns:
            ff['MKT'] = ff['MKT'] - rf_monthly
        source_label = 'Self-constructed'

    # Align dates
    common = port_excess.index.intersection(ff.index)
    if len(common) < 12:
        print(f"Not enough overlapping months ({len(common)}). Need at least 12.")
        return None

    port_aligned = port_excess.loc[common].values
    ff_aligned = ff.loc[common].copy()

    # Define model specifications
    # FF3 and Carhart use SMB_FF3/HML_FF3 (from the 3-factor sort)
    # FF5 and FF5+MOM use SMB_FF5/HML_FF5 (from the 5-factor sort)
    # If the file has separate columns, use them; otherwise fall back to SMB/HML
    has_separate = 'SMB_FF3' in ff_aligned.columns and 'SMB_FF5' in ff_aligned.columns

    models = {}

    if has_separate:
        # Proper separate factors per specification
        if all(c in ff_aligned.columns for c in ['MKT', 'SMB_FF3', 'HML_FF3']):
            models['FF3'] = ['MKT', 'SMB_FF3', 'HML_FF3']

        if all(c in ff_aligned.columns for c in ['MKT', 'SMB_FF3', 'HML_FF3', 'WML']):
            models['Carhart'] = ['MKT', 'SMB_FF3', 'HML_FF3', 'WML']

        if all(c in ff_aligned.columns for c in ['MKT', 'SMB_FF5', 'HML_FF5', 'RMW', 'CMA']):
            models['FF5'] = ['MKT', 'SMB_FF5', 'HML_FF5', 'RMW', 'CMA']

        if all(c in ff_aligned.columns for c in ['MKT', 'SMB_FF5', 'HML_FF5', 'WML', 'RMW', 'CMA']):
            models['FF5_MOM'] = ['MKT', 'SMB_FF5', 'HML_FF5', 'WML', 'RMW', 'CMA']
    else:
        # Legacy: single SMB/HML for all specs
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
    ret_label = 'LONG/SHORT' if use_ls else 'LONG-ONLY'
    rf_label = f'RF from data' if ff_path else (f'RF={rf_annual:.1%}/yr' if rf_annual > 0 else 'RF=0')
    print(f"\n{'='*70}")
    print(f"  ALPHA TEST — {period.upper()} {ret_label} PORTFOLIO")
    print(f"  ({len(common)} months, {rf_label}, Newey-West SEs)")
    print(f"  Factors: {source_label}")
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

        # Newey-West HAC standard errors
        se = _newey_west_se(X_with_const, resid)

        t_stats = beta / se
        p_values = [2 * (1 - scipy_stats.t.cdf(abs(t), df=n - k)) for t in t_stats]

        # R²
        ss_res = np.sum(resid ** 2)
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
            'se_type': 'Newey-West',
            'ret_type': ret_label,
            'rf_annual': rf_annual,
        }
        for i, fname in enumerate(factor_names):
            # Clean display name (SMB_FF3 → SMB, HML_FF5 → HML)
            display_name = fname.replace('_FF3', '').replace('_FF5', '')
            result[f'beta_{display_name}'] = beta[i + 1]
            result[f'tstat_{display_name}'] = t_stats[i + 1]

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
            display_name = fname.replace('_FF3', '').replace('_FF5', '')
            s = '***' if abs(t_stats[i+1]) > 2.58 else '**' if abs(t_stats[i+1]) > 1.96 else ''
            print(f"  {display_name:<8s} {beta[i+1]:>+8.4f} {t_stats[i+1]:>+8.2f} {s}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"  ALPHA SUMMARY ({ret_label}, Newey-West)")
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
    axes[0].set_title(f'Alpha ({ret_label}, green = significant at 5%)')
    axes[0].grid(alpha=0.3, axis='y')

    axes[1].bar(names, tstats, color=colors, alpha=0.8)
    axes[1].axhline(0, color='black', lw=0.5)
    axes[1].axhline(1.96, color='gray', ls='--', lw=1, label='5% significance')
    axes[1].axhline(-1.96, color='gray', ls='--', lw=1)
    axes[1].set_ylabel('t-statistic (Newey-West)')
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
        return

    if results is None or results.empty:
        return

    try:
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
    except Exception as e:
        print(f"  MLflow skipped: {e}")
