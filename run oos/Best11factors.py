from pathlib import Path
import textwrap

src = Path('/mnt/data/run_23040_tests_updated_noglobal.py').read_text()

new_script = r'''
"""
Systematic robustness — BEST 11 survival subset.

Data: 2005-01 to 2024-12 (20 years, 240 months).
2004 excluded entirely.

Configs in this version:
  1) raw11
  2) raw11_interactions
  3) grouped
  4) grouped_interactions

The 11 raw factors are selected from raw_22 using ElasticNet survival rate only.
ElasticNet feature-importance / survival is saved for ALL four configs.
Portfolio results also log mean monthly return and annualized return.
"""
import matplotlib
matplotlib.use('Agg')

import sys
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import run_alpha_test

try:
    import mlflow
    MLFLOW_OK = True
except ImportError:
    MLFLOW_OK = False
    print("  MLflow not installed — results print only")

# ── Data paths ──
CRSP    = "Data/crspv1.csv"
COMP    = "Data/compustatv1.csv"
MACRO   = "Data/macro_features.csv"
VIX     = "Data/vix.csv"
VVIX    = "Data/vvix.csv"
FG      = "Data/fear-greed-index.csv"
SP500   = "Data/sp500_prices_2004_2024.csv"
FF_PATH = "Data/ff_factors_official_2004_2024.csv"

EXPERIMENT_NAME = 'Best11 Survival Robustness'

# ── Grid settings ──
DATA_START = '2005-01-01'   # Exclude 2004 entirely
REBAL = 3
MIN_COVERAGE = 0.20

DT_LIST  = [1, 3, 6]
REG_LIST = ['ols', 'elasticnet']
N_LIST   = [100, 50, 25]

# ── Best 11 factors from raw_22 by ElasticNet survival rate ──
BEST11_RAW_FACTORS = [
    'EP', 'REV1', 'MARKNADSRISK', 'CFP', 'GP',
    'MOM6_1', 'LOG_MCAP', 'MOM12_1',
    'SOLIDITY', 'VOL12', 'FORETAGSRISK',
]

INTERACT_SIGNALS = [
    'VIX', 'VVIX', 'VVIX_VIX',
    'credit_spread', 'term_spread', 'inflation_yoy',
    'rate_change', 'ip_growth_yoy', 'unemployment_change',
]

# Keep original group structure, remove groups with no factors remaining
BEST11_FACTOR_GROUPS = {
    'VALUE':     ['EP', 'CFP'],
    'MOMENTUM':  ['MOM12_1', 'MOM6_1'],
    'QUALITY':   ['GP'],
    'SIZE':      ['LOG_MCAP'],
    'REVERSAL':  ['REV1'],
    'RISK':      ['SOLIDITY', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK'],
}

SIGN_FLIP = {
    'LEVERAGE':     -1,
    'VOL12':        -1,
    'LOG_MCAP':     -1,
    'CAPALLOC':     -1,
    'MARKNADSRISK': -1,
    'FORETAGSRISK': -1,
}

# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════

def build_selected_grouped_factors(df, factor_groups, sign_flip=None):
    """Build grouped factors using a custom subset of the original groups."""
    if sign_flip is None:
        sign_flip = {}

    grouped_cols = []
    print("\nBuilding grouped BEST11 factors:")
    for group_name, components in factor_groups.items():
        available = [c for c in components if c in df.columns]
        if not available:
            continue

        z_components = []
        for comp in available:
            zc = f'_z_{comp}'
            grouped = df.groupby('date')[comp]
            df[zc] = (df[comp] - grouped.transform('mean')) / grouped.transform('std')
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan)

            if comp in sign_flip:
                df[zc] = df[zc] * sign_flip[comp]

            z_components.append(zc)

        col_name = f'GRP_{group_name}'
        df[col_name] = df[z_components].mean(axis=1)
        grouped_cols.append(col_name)
        df.drop(columns=z_components, inplace=True, errors='ignore')
        print(f"  {col_name:<20s} = avg({', '.join(available)})")

    return df, grouped_cols


def build_interactions_on_window(panel, base_factors, signals, train_end_date):
    """Build interactions using ONLY training-period macro stats."""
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

    train_mask = panel['date'] < train_end_date
    for signal in signals:
        if signal not in panel.columns:
            continue
        train_monthly = panel[train_mask].groupby('date')[signal].first()
        ts_mean = train_monthly.mean()
        ts_std = train_monthly.std()
        if ts_std < 1e-10 or pd.isna(ts_std):
            continue

        sig_std = f'_ss_{signal}'
        panel[sig_std] = (panel[signal] - ts_mean) / ts_std
        panel[sig_std] = panel[sig_std].fillna(0)

        for fac, fac_z in fac_z_cols.items():
            name = f'{signal}_x_{fac}'
            panel[name] = panel[sig_std] * panel[fac_z]
            interaction_cols.append(name)

        panel.drop(columns=[sig_std], inplace=True)

    panel.drop(columns=list(fac_z_cols.values()), inplace=True, errors='ignore')
    return panel, interaction_cols


def generate_windows(total_months=240, step_months=12, data_start='2005-01-01'):
    """Generate rolling windows with 1-year step and 60/40 train/live split."""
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
                'label': f"{span_years}yr_w{i+1}_{w_start.strftime('%Y%m')}-{end_label.strftime('%Y%m')}",
            })
    return windows


def filter_panel_to_window(panel, start_date, end_date):
    return panel[(panel['date'] >= start_date) & (panel['date'] < end_date)].copy()


def run_single_fit(panel, features, dt, reg_type, train_months, live_months):
    """Run one expanding-window fit. Returns (model, valid_features) or (None, None)."""
    model = ExpandingOOSModel()
    model._panel = panel.copy()
    model.dt = dt
    model._panel['fwd_ret'] = model._panel.groupby('stock_id')['ret'].shift(-dt)

    all_dates = sorted(model._panel['date'].unique())
    if len(all_dates) <= train_months:
        return None, None

    train_end_idx = min(train_months, len(all_dates) - 1)
    train_end_date = all_dates[train_end_idx]

    train_data = model._panel[model._panel['date'] < train_end_date]
    valid = [f for f in features if f in train_data.columns
             and train_data[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        return None, None

    model.parametres = valid
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    try:
        model.run_oos(reg_type=reg_type, val_months=0,
                      live_months=live_months, rebal_months=REBAL)
    except Exception as e:
        print(f"      run_oos FAIL: {e}")
        return None, None

    return model, valid


def _get_portfolio_rets(model, use_ls=False):
    """Return live portfolio monthly returns for the selected portfolio type."""
    if 'live' not in model._portfolios:
        return None
    p = model._portfolios['live']
    ret_col = 'ls_ret' if use_ls else 'long_ret'
    if ret_col not in p.columns:
        return None
    rets = pd.to_numeric(p[ret_col], errors='coerce').dropna()
    return rets if len(rets) > 0 else None


def evaluate_portfolio(model, n_long, n_short, use_ls):
    """Build portfolio and compute metrics + alpha + monthly return diagnostics."""
    try:
        model.build_portfolios(n_long=n_long, n_short=n_short, rebal_months=REBAL)
    except Exception:
        return None

    metrics = model.compute_metrics('live', use_ls=use_ls)
    if not metrics or metrics.get('Months', 0) < 6:
        return None

    rets = _get_portfolio_rets(model, use_ls=use_ls)
    mean_monthly_return = float(rets.mean()) if rets is not None else None
    median_monthly_return = float(rets.median()) if rets is not None else None

    # Regression-side diagnostics from OOS predictions
    oos = model._oos_results.get('live')
    covariance = None
    if oos is not None:
        oos = oos.dropna(subset=['pred_ret', 'actual_ret'])
        if len(oos) >= 2:
            covariance = float(np.cov(oos['pred_ret'], oos['actual_ret'], ddof=1)[0, 1])

    alpha_ann = alpha_t = alpha_p = None
    try:
        alpha_df = run_alpha_test(model, period='live', use_ls=use_ls, ff_path=FF_PATH)
        if alpha_df is not None and 'FF5_MOM' in alpha_df.index:
            alpha_ann = alpha_df.loc['FF5_MOM', 'alpha_annual']
            alpha_t = alpha_df.loc['FF5_MOM', 'alpha_tstat']
            alpha_p = alpha_df.loc['FF5_MOM', 'alpha_pvalue']
    except Exception:
        pass

    return {
        'sharpe': metrics.get('Sharpe'),
        'ann_return': metrics.get('Ann_Return'),
        'mean_monthly_return': mean_monthly_return,
        'median_monthly_return': median_monthly_return,
        'volatility': metrics.get('Volatility'),
        'max_drawdown': metrics.get('Max_Drawdown'),
        'hit_rate': metrics.get('Hit_Rate'),
        'mean_ic': metrics.get('Mean_IC'),
        'months': metrics.get('Months'),
        'r2': metrics.get('R2'),
        'rmse': metrics.get('RMSE'),
        'covariance': covariance,
        'alpha_ann': alpha_ann,
        'alpha_t': alpha_t,
        'alpha_p': alpha_p,
    }


def get_top_features(model, top_n=10):
    """Extract top features by |mean coef|."""
    feat = {}
    if not hasattr(model, '_coef_history') or not model._coef_history:
        return feat
    coef_df = pd.DataFrame(model._coef_history).drop(
        columns=['date', 'period'], errors='ignore')
    if len(coef_df) == 0:
        return feat

    abs_mean = coef_df.abs().mean().sort_values(ascending=False)
    for rank, (fname, val) in enumerate(abs_mean.head(top_n).items(), 1):
        survival = (coef_df[fname].abs() > 1e-8).mean()
        feat[f"feat_{rank}_name"] = fname
        feat[f"feat_{rank}_abscoef"] = float(val)
        feat[f"feat_{rank}_survival"] = float(survival)
    return feat


# ═══════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
full_panel = base_model._panel.copy()

# Exclude 2004
full_panel = full_panel[full_panel['date'] >= pd.Timestamp(DATA_START)].copy()
all_dates = sorted(full_panel['date'].unique())
print(f"\n  Panel after excluding 2004: {all_dates[0]:%Y-%m} to {all_dates[-1]:%Y-%m} "
      f"({len(all_dates)} months)")

raw11_available = [f for f in BEST11_RAW_FACTORS if f in full_panel.columns]
print(f"  Best11 raw factors available: {len(raw11_available)} / {len(BEST11_RAW_FACTORS)}")

# Pre-build grouped BEST11 panel
grp_panel_base = full_panel.copy()
grp_panel_base, grp_cols = build_selected_grouped_factors(
    grp_panel_base, BEST11_FACTOR_GROUPS, sign_flip=SIGN_FLIP)
print(f"  Grouped BEST11 factors: {len(grp_cols)}")

CONFIGS = {
    'raw11':                 {'features': raw11_available},
    'raw11_interactions':    {'features': None},
    'grouped':               {'features': grp_cols},
    'grouped_interactions':  {'features': None},
}

PORTFOLIO_VARIANTS = [
    (100, 0,   False, 'LO100'),
    (50,  0,   False, 'LO50'),
    (25,  0,   False, 'LO25'),
    (100, 100, True,  'LS100'),
    (50,  50,  True,  'LS50'),
    (25,  25,  True,  'LS25'),
]

windows = generate_windows(total_months=len(all_dates), step_months=12, data_start=DATA_START)
total_fits = len(windows) * len(CONFIGS) * len(REG_LIST) * len(DT_LIST)
total_versions = total_fits * len(PORTFOLIO_VARIANTS)

print(f"\n  Windows: {len(windows)}")
for span in [5, 10, 15, 20]:
    n = len([w for w in windows if w['window_years'] == span])
    print(f"    {span}yr: {n} windows")
print(f"  Configs: {list(CONFIGS.keys())}")
print(f"  Regressions: {REG_LIST}")
print(f"  DT values: {DT_LIST}")
print(f"  Portfolio variants: {[v[3] for v in PORTFOLIO_VARIANTS]}")
print(f"  Model fits: {total_fits}")
print(f"  Total versions: {total_versions}")

# ═══════════════════════════════════════════════════════════
# RUN ALL TESTS
# ═══════════════════════════════════════════════════════════
print(f"\n{'█' * 70}")
print(f"  RUNNING {total_fits} FITS → {total_versions} VERSIONS")
print(f"{'█' * 70}")

all_results = []
elasticnet_feat_importance = []
fit_num = 0
version_num = 0
t_total = time.time()

for w in windows:
    windowed_raw = filter_panel_to_window(full_panel, w['start_date'], w['end_date'])
    windowed_grp = filter_panel_to_window(grp_panel_base, w['start_date'], w['end_date'])

    if len(windowed_raw) == 0:
        continue

    w_dates = sorted(windowed_raw['date'].unique())
    train_end_idx = min(w['train_months'], len(w_dates) - 1)
    train_end_date = w_dates[train_end_idx]

    windowed_raw_int = windowed_raw.copy()
    windowed_raw_int, raw_int_cols = build_interactions_on_window(
        windowed_raw_int, raw11_available, INTERACT_SIGNALS, train_end_date)

    windowed_grp_int = windowed_grp.copy()
    windowed_grp_int, grp_int_cols = build_interactions_on_window(
        windowed_grp_int, grp_cols, INTERACT_SIGNALS, train_end_date)

    window_configs = {
        'raw11':                (windowed_raw, raw11_available),
        'raw11_interactions':   (windowed_raw_int, raw_int_cols),
        'grouped':              (windowed_grp, grp_cols),
        'grouped_interactions': (windowed_grp_int, grp_int_cols),
    }

    for dt in DT_LIST:
        for config_name, (panel, features) in window_configs.items():
            for reg in REG_LIST:
                fit_num += 1
                fit_name = f"{config_name}_{reg}_dt{dt}_{w['label']}"

                if fit_num % 100 == 1 or fit_num <= 3:
                    print(f"\n  [{fit_num}/{total_fits}] {fit_name}")

                t0 = time.time()
                model, valid_feats = run_single_fit(
                    panel, features, dt, reg, w['train_months'], w['live_months']
                )
                if model is None:
                    continue

                elapsed_fit = time.time() - t0
                top_feats = get_top_features(model)

                # Save ElasticNet feature importance / survival for ALL configs
                if reg == 'elasticnet':
                    print(f"\n  {'=' * 90}")
                    print(f"  ELASTICNET FEATURE IMPORTANCE — {config_name} — dt={dt} — {w['label']}")
                    print(f"  {'=' * 90}")
                    ranking = model.feature_importance(top_n=max(len(valid_feats), 1))
                    if isinstance(ranking, pd.DataFrame) and len(ranking) > 0:
                        ranking = ranking.copy()
                        ranking['config'] = config_name
                        ranking['dt'] = dt
                        ranking['window_label'] = w['label']
                        ranking['window_years'] = w['window_years']
                        ranking['window_idx'] = w['window_idx']
                        elasticnet_feat_importance.append(ranking)

                # Evaluate all 6 portfolio variants
                for n_long, n_short, use_ls, port_label in PORTFOLIO_VARIANTS:
                    version_num += 1
                    test_name = f"{fit_name}_{port_label}"

                    port_metrics = evaluate_portfolio(model, n_long, n_short, use_ls)
                    if port_metrics is None:
                        continue

                    result = {
                        'test_name': test_name,
                        'config': config_name,
                        'regression': reg,
                        'dt': dt,
                        'window_years': w['window_years'],
                        'window_idx': w['window_idx'],
                        'window_label': w['label'],
                        'train_months': w['train_months'],
                        'live_months': w['live_months'],
                        'portfolio': port_label,
                        'n_long': n_long,
                        'n_short': n_short,
                        'use_ls': use_ls,
                        'n_features': len(valid_feats),
                        'elapsed_sec': elapsed_fit,
                    }
                    result.update(port_metrics)
                    result.update(top_feats)
                    all_results.append(result)

                    if MLFLOW_OK:
                        try:
                            mlflow.set_experiment(EXPERIMENT_NAME)
                            with mlflow.start_run(run_name=test_name):
                                mlflow.set_tag('config', config_name)
                                mlflow.set_tag('regression', reg)
                                mlflow.set_tag('window', w['label'])
                                mlflow.set_tag('portfolio', port_label)
                                mlflow.set_tag(
                                    'alpha_significant',
                                    'YES' if port_metrics.get('alpha_p') is not None and port_metrics['alpha_p'] < 0.05 else 'no'
                                )

                                mlflow.log_param('dt', dt)
                                mlflow.log_param('regression', reg)
                                mlflow.log_param('config_name', config_name)
                                mlflow.log_param('portfolio', port_label)
                                mlflow.log_param('n_long', n_long)
                                mlflow.log_param('n_short', n_short)
                                mlflow.log_param('use_ls', use_ls)
                                mlflow.log_param('window_years', w['window_years'])
                                mlflow.log_param('window_idx', w['window_idx'])
                                mlflow.log_param('train_months', w['train_months'])
                                mlflow.log_param('live_months', w['live_months'])
                                mlflow.log_param('n_features', len(valid_feats))

                                for k in [
                                    'sharpe', 'ann_return', 'mean_monthly_return', 'median_monthly_return',
                                    'volatility', 'max_drawdown', 'hit_rate', 'mean_ic',
                                    'months', 'r2', 'rmse', 'covariance'
                                ]:
                                    v = port_metrics.get(k)
                                    if v is not None and np.isfinite(v):
                                        mlflow.log_metric(k, float(v))

                                if port_metrics.get('alpha_ann') is not None:
                                    mlflow.log_metric('alpha_annual', float(port_metrics['alpha_ann']))
                                    mlflow.log_metric('alpha_tstat', float(port_metrics['alpha_t']))
                                    mlflow.log_metric('alpha_pvalue', float(port_metrics['alpha_p']))

                                for i in range(1, 6):
                                    fn = top_feats.get(f'feat_{i}_name')
                                    fc = top_feats.get(f'feat_{i}_abscoef')
                                    fs = top_feats.get(f'feat_{i}_survival')
                                    if fn is not None and fc is not None:
                                        mlflow.set_tag(f'feat_{i}', fn)
                                        mlflow.log_metric(f'feat_{i}_abscoef', float(fc))
                                        if fs is not None:
                                            mlflow.log_metric(f'feat_{i}_survival', float(fs))
                        except Exception:
                            pass

                if fit_num % 100 == 0:
                    elapsed_so_far = time.time() - t_total
                    fits_per_sec = fit_num / elapsed_so_far
                    remaining = (total_fits - fit_num) / fits_per_sec / 3600
                    print(f"  ... {fit_num}/{total_fits} fits, "
                          f"{len(all_results)} versions, "
                          f"{elapsed_so_far/3600:.1f}h elapsed, "
                          f"~{remaining:.1f}h remaining")

elapsed_total = time.time() - t_total

# ═══════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════
print(f"\n\n{'█' * 70}")
print(f"  COMPLETED: {len(all_results)} versions in {elapsed_total/3600:.1f} hours")
print(f"{'█' * 70}")

results_df = pd.DataFrame(all_results)

if len(results_df) == 0:
    print("\nNo valid results generated.")
else:
    print(f"\n{'=' * 80}")
    print("  BY CONFIG (all portfolios, all settings)")
    print(f"{'=' * 80}")
    for cfg, sub in results_df.groupby('config'):
        sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
        avg_alpha = sub['alpha_ann'].mean() if 'alpha_ann' in sub.columns else np.nan
        avg_t = sub['alpha_t'].mean() if 'alpha_t' in sub.columns else np.nan
        print(f"\n  {cfg}  (n={len(sub)})")
        print(f"    Significant: {sig}/{len(sub)} ({100*sig/len(sub):.0f}%)")
        print(f"    Avg Sharpe: {sub['sharpe'].mean():.3f}  "
              f"Avg monthly return: {100*sub['mean_monthly_return'].mean():+.2f}%  "
              f"Avg α: {100*avg_alpha:+.1f}%  Avg t: {avg_t:+.2f}")

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × REGRESSION")
    print(f"{'=' * 80}")
    for (cfg, reg), sub in results_df.groupby(['config', 'regression']):
        sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
        avg_alpha = sub['alpha_ann'].mean() if 'alpha_ann' in sub.columns else np.nan
        print(f"  {cfg:<24s} {reg:<14s} n={len(sub):4d}  "
              f"Sig={sig}/{len(sub):<4d}  "
              f"S={sub['sharpe'].mean():.3f}  "
              f"MR={100*sub['mean_monthly_return'].mean():+.2f}%  "
              f"α={100*avg_alpha:+.1f}%")

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × DT")
    print(f"{'=' * 80}")
    for (cfg, dt), sub in results_df.groupby(['config', 'dt']):
        sig = int((sub['alpha_p'] < 0.05).sum()) if 'alpha_p' in sub.columns else 0
        avg_alpha = sub['alpha_ann'].mean() if 'alpha_ann' in sub.columns else np.nan
        print(f"  {cfg:<24s} dt={dt:>2d}  n={len(sub):4d}  "
              f"Sig={sig}/{len(sub):<4d}  "
              f"S={sub['sharpe'].mean():.3f}  "
              f"MR={100*sub['mean_monthly_return'].mean():+.2f}%  "
              f"α={100*avg_alpha:+.1f}%")

    # Top 20 by average Sharpe at config × reg × dt × portfolio
    agg = (results_df
           .groupby(['config', 'regression', 'dt', 'portfolio'], as_index=False)
           .agg(
               sharpe=('sharpe', 'mean'),
               mean_monthly_return=('mean_monthly_return', 'mean'),
               ann_return=('ann_return', 'mean'),
               alpha_ann=('alpha_ann', 'mean'),
               alpha_t=('alpha_t', 'mean'),
               alpha_p=('alpha_p', lambda x: np.mean(x < 0.05) if len(x) > 0 else np.nan)
           )
           .sort_values('sharpe', ascending=False))

    print(f"\n{'=' * 80}")
    print("  TOP 20 BY AVERAGE SHARPE (grouped by config×reg×dt×portfolio)")
    print(f"{'=' * 80}\n")
    print(f"{'Config':<24s} {'Reg':<12s} {'dt':>3s} {'Port':<6s} "
          f"{'Sharpe':>8s} {'MRet':>8s} {'Ann':>8s} {'α':>8s} {'t':>6s} {'%Sig':>6s}")
    print("  " + "─" * 92)
    for _, r in agg.head(20).iterrows():
        print(f"  {r['config']:<24s} {r['regression']:<12s} {int(r['dt']):>3d} {r['portfolio']:<6s} "
              f"{r['sharpe']:>8.3f} {100*r['mean_monthly_return']:>+7.2f}% "
              f"{100*r['ann_return']:>+7.1f}% {100*r['alpha_ann']:>+7.1f}% "
              f"{r['alpha_t']:>+6.2f} {100*r['alpha_p']:>5.0f}%")

# Save outputs
out_dir = Path("Results")
out_dir.mkdir(parents=True, exist_ok=True)

results_path = out_dir / "final_best11_survival_robustness.csv"
results_df.to_csv(results_path, index=False)
print(f"\nResults saved to {results_path}")

if elasticnet_feat_importance:
    feat_df = pd.concat(elasticnet_feat_importance, ignore_index=True)
    feat_path = out_dir / "elasticnet_survival_best11_all_configs.csv"
    feat_df.to_csv(feat_path, index=False)
    print(f"ElasticNet feature importance saved to {feat_path}")

print(f"MLflow experiment: '{EXPERIMENT_NAME}'")
print(f"Total time: {elapsed_total/3600:.1f} hours")
print(f"Fits: {fit_num}")
print(f"Versions: {len(all_results)}")
'''

out = Path('/mnt/data/run_best11_survival_configs.py')
out.write_text(textwrap.dedent(new_script))
print(f"Created {out}")
print("This version keeps 4 configs, uses the best-11 survival subset, logs monthly return, annual return, and ElasticNet survival for all configs.")
