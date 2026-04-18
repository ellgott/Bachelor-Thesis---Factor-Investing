"""
Systematic robustness — 1332 model fits, each evaluated LO + LS.
 
Grid:
  Window splits:
  - 5-year windows:  17 periods (yr 1-5, 2-6, ..., 17-21), 50/50 train/live
  - 10-year windows: 12 periods (yr 1-10, 2-11, ..., 12-21), 50/50 train/live
  - 15-year windows:  7 periods (yr 1-15, 2-16, ..., 7-21), 50/50 train/live
  - 21-year window:   1 period (full data), 50/50 train/live
 
    37 periods
  × 3 configs (raw_22, grouped_8, grouped_interactions_72)
  × 3 regressions (OLS, ElasticNet, BayesianRidge)
  × 4 dt (1, 3, 6, 12)
  = 1332 model fits
 
Each fit is evaluated with both long-only and long/short metrics.
Totalling 2664 versions.
 
Both portfolio variants get their own Sharpe, return, drawdown, and alpha.
 
Interactions are built INSIDE each window to avoid look-ahead bias
in macro signal standardization.
 
No plots displayed. Start and walk away.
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
from V1.factor_analysis import (
    FACTOR_GROUPS, SIGN_FLIP, build_grouped_factors, run_alpha_test
)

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

EXPERIMENT_NAME = 'Systematic Robustness (1332 fits)'

# ── Fixed settings ──
REBAL   = 3
N_LONG  = 100
N_SHORT = 100
MIN_COVERAGE = 0.30

DT_LIST  = [1, 3, 6, 12]
REG_LIST = ['ols', 'elasticnet', 'bayesianridge']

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

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change']


# ═══════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════

def build_interactions_on_window(panel, base_factors, signals, train_end_date):
    """Build interaction terms using ONLY training-period macro stats.

    Macro signals are standardized using mean/std computed from months
    BEFORE train_end_date. This prevents look-ahead bias.
    """
    interaction_cols = []
    fac_z_cols = {}

    # Z-score stock factors cross-sectionally per month (no look-ahead issue)
    for fac in base_factors:
        if fac not in panel.columns:
            continue
        fac_z = f'_fz_{fac}'
        grouped = panel.groupby('date')[fac]
        panel[fac_z] = ((panel[fac] - grouped.transform('mean'))
                        / grouped.transform('std'))
        panel[fac_z] = panel[fac_z].replace([np.inf, -np.inf], np.nan).fillna(0)
        fac_z_cols[fac] = fac_z

    # Standardize macro signals over TIME using TRAINING period only
    train_mask = panel['date'] < train_end_date
    for signal in signals:
        if signal not in panel.columns:
            continue

        # Compute mean/std from training period only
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


def generate_windows(total_years=21, data_start_year=2004):
    """Generate 37 rolling window definitions."""
    windows = []
    for span in [5, 10, 15, 21]:
        n_windows = total_years - span + 1
        for i in range(n_windows):
            start_year = data_start_year + i
            end_year = start_year + span  # exclusive
            total_months = span * 12
            train_months = total_months // 2
            live_months = total_months - train_months
            windows.append({
                'window_years': span,
                'window_idx': i + 1,
                'start_year': start_year,
                'end_year': end_year,
                'train_months': train_months,
                'live_months': live_months,
                # Label uses inclusive end: 2004-2008 means 2004-01 to 2008-12
                'label': f"{span}yr_w{i+1}_{start_year}-{end_year - 1}",
            })
    return windows


def filter_panel_to_window(panel, start_year, end_year):
    """Filter panel to [start_year-01, end_year-01) i.e. inclusive start, exclusive end."""
    start_ts = pd.Timestamp(f'{start_year}-01-01')
    end_ts = pd.Timestamp(f'{end_year}-01-01')
    return panel[(panel['date'] >= start_ts) & (panel['date'] < end_ts)].copy()


def compute_ls_metrics(model):
    """Compute Sharpe/return/vol/drawdown for the long/short portfolio."""
    try:
        port = model._portfolio_returns.get('live')
        if port is None:
            return None
        ls_ret = port.get('ls_ret')
        if ls_ret is None or len(ls_ret) == 0:
            return None

        if isinstance(ls_ret, pd.Series):
            rets = ls_ret.values
        else:
            rets = np.array(ls_ret)

        ann_ret = np.nanmean(rets) * 12
        vol = np.nanstd(rets, ddof=1) * np.sqrt(12)
        sharpe = ann_ret / vol if vol > 0 else 0
        cum = np.cumprod(1 + rets)
        max_dd = np.min(cum / np.maximum.accumulate(cum) - 1)
        hit = np.mean(rets > 0)

        return {
            'ls_sharpe': sharpe,
            'ls_ann_return': ann_ret,
            'ls_volatility': vol,
            'ls_max_drawdown': max_dd,
            'ls_hit_rate': hit,
        }
    except Exception:
        return None


def run_single_test(panel, features, dt, reg_type, train_months, live_months, test_name):
    """Run one expanding-window test. Returns result_dict or None."""
    t0 = time.time()

    model = ExpandingOOSModel()
    model._panel = panel.copy()
    model.dt = dt
    model._panel['fwd_ret'] = model._panel.groupby('stock_id')['ret'].shift(-dt)

    # Compute train_end_date for coverage filtering on train only
    all_dates = sorted(model._panel['date'].unique())
    if len(all_dates) < train_months + 6:
        return None
    train_end_date = all_dates[train_months]

    # Filter features by coverage on TRAINING data only
    train_data = model._panel[model._panel['date'] < train_end_date]
    valid = [f for f in features if f in train_data.columns
             and train_data[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        return None

    model.parametres = valid
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    try:
        model.run_oos(reg_type=reg_type, val_months=0,
                      live_months=live_months, rebal_months=REBAL)
        model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)
    except Exception as e:
        print(f"    FAIL: {e}")
        return None

    # LO metrics
    lo_metrics = model.compute_metrics('live')
    if not lo_metrics or lo_metrics.get('Months', 0) < 6:
        return None

    # LS metrics
    ls_metrics = compute_ls_metrics(model) or {}

    # Alpha tests
    lo_a = lo_t = lo_p = None
    ls_a = ls_t = ls_p = None
    try:
        alpha_lo = run_alpha_test(model, period='live', use_ls=False, ff_path=FF_PATH)
        if alpha_lo is not None and 'FF5_MOM' in alpha_lo.index:
            lo_a = alpha_lo.loc['FF5_MOM', 'alpha_annual']
            lo_t = alpha_lo.loc['FF5_MOM', 'alpha_tstat']
            lo_p = alpha_lo.loc['FF5_MOM', 'alpha_pvalue']
    except Exception:
        pass
    try:
        alpha_ls = run_alpha_test(model, period='live', use_ls=True, ff_path=FF_PATH)
        if alpha_ls is not None and 'FF5_MOM' in alpha_ls.index:
            ls_a = alpha_ls.loc['FF5_MOM', 'alpha_annual']
            ls_t = alpha_ls.loc['FF5_MOM', 'alpha_tstat']
            ls_p = alpha_ls.loc['FF5_MOM', 'alpha_pvalue']
    except Exception:
        pass

    # Feature importance — top 10 by |mean coef|
    top_features = {}
    if hasattr(model, '_coef_history') and model._coef_history:
        coef_df = pd.DataFrame(model._coef_history).drop(
            columns=['date', 'period'], errors='ignore')
        if len(coef_df) > 0:
            abs_mean = coef_df.abs().mean().sort_values(ascending=False)
            for rank, (fname, val) in enumerate(abs_mean.head(10).items(), 1):
                survival = (coef_df[fname].abs() > 1e-8).mean()
                mean_val = coef_df[fname].mean()
                top_features[f"feat_{rank}_name"] = fname
                top_features[f"feat_{rank}_abscoef"] = float(val)
                top_features[f"feat_{rank}_survival"] = float(survival)
                top_features[f"feat_{rank}_mean"] = float(mean_val)

    # Top/bottom stocks — last live month
    top_bottom = {}
    oos = model._oos_results.get('live')
    if oos is not None and len(oos) > 0:
        last_date = oos['date'].max()
        last_month = oos[oos['date'] == last_date].copy()
        if len(last_month) >= 20:
            if 'TICKER' in model._panel.columns:
                meta = (model._panel[['stock_id', 'date', 'TICKER']]
                        .drop_duplicates(subset=['stock_id', 'date'], keep='last'))
                last_month = last_month.merge(meta, on=['stock_id', 'date'], how='left')

            top10 = last_month.nlargest(10, 'pred_ret')
            bot10 = last_month.nsmallest(10, 'pred_ret')

            top_list = [f"{r.get('TICKER','?') or '?'}:{r['pred_ret']:+.3f}"
                        for _, r in top10.iterrows()]
            bot_list = [f"{r.get('TICKER','?') or '?'}:{r['pred_ret']:+.3f}"
                        for _, r in bot10.iterrows()]

            top_bottom['top10_stocks'] = ', '.join(top_list)
            top_bottom['bot10_stocks'] = ', '.join(bot_list)

            top_actual = top10['actual_ret'].mean()
            bot_actual = bot10['actual_ret'].mean()
            if pd.notna(top_actual):
                top_bottom['top10_actual_mean'] = float(top_actual)
            if pd.notna(bot_actual):
                top_bottom['bot10_actual_mean'] = float(bot_actual)

    elapsed = time.time() - t0

    result = {
        'test_name': test_name,
        'n_features': len(valid),
        # LO metrics
        'lo_sharpe': lo_metrics.get('Sharpe'),
        'lo_ann_return': lo_metrics.get('Ann_Return'),
        'lo_volatility': lo_metrics.get('Volatility'),
        'lo_max_drawdown': lo_metrics.get('Max_Drawdown'),
        'lo_hit_rate': lo_metrics.get('Hit_Rate'),
        'lo_mean_ic': lo_metrics.get('Mean_IC'),
        'live_months_actual': lo_metrics.get('Months'),
        # LS metrics
        'ls_sharpe': ls_metrics.get('ls_sharpe'),
        'ls_ann_return': ls_metrics.get('ls_ann_return'),
        'ls_volatility': ls_metrics.get('ls_volatility'),
        'ls_max_drawdown': ls_metrics.get('ls_max_drawdown'),
        'ls_hit_rate': ls_metrics.get('ls_hit_rate'),
        # Alpha
        'lo_alpha_ann': lo_a, 'lo_alpha_t': lo_t, 'lo_alpha_p': lo_p,
        'ls_alpha_ann': ls_a, 'ls_alpha_t': ls_t, 'ls_alpha_p': ls_p,
        'elapsed_sec': elapsed,
    }
    result.update(top_features)
    result.update(top_bottom)

    sig_lo = "LO✓" if lo_p is not None and lo_p < 0.05 else ""
    sig_ls = "LS✓" if ls_p is not None and ls_p < 0.05 else ""
    lo_str = f"LOα={lo_a:+.1%} t={lo_t:+.2f}" if lo_a is not None else "LOα=n/a"
    sharpe_str = f"S={result['lo_sharpe']:.2f}" if result['lo_sharpe'] is not None else "S=n/a"
    print(f"    {sharpe_str} {lo_str} {sig_lo}{sig_ls} ({elapsed:.0f}s)")

    return result


# ═══════════════════════════════════════════════════════════
# LOAD DATA ONCE
# ═══════════════════════════════════════════════════════════
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
base_panel = base_model._panel.copy()

all_dates = sorted(base_panel['date'].unique())
print(f"\n  Panel: {all_dates[0]:%Y-%m} to {all_dates[-1]:%Y-%m} ({len(all_dates)} months)")

raw_available = [f for f in RAW_FACTORS if f in base_panel.columns]
print(f"  Raw factors: {len(raw_available)}")

# Pre-build grouped panel (no interactions yet — those are built per window)
grp_panel_base = base_panel.copy()
grp_panel_base, grp_cols = build_grouped_factors(grp_panel_base)
print(f"  Grouped: {len(grp_cols)} → {grp_cols}")

# Configs: panel + features + needs_interactions flag
# Interactions are built per window inside the loop
CONFIGS = {
    'raw_22':                  {'panel': base_panel,     'features': raw_available, 'build_interact': False},
    'grouped_8':               {'panel': grp_panel_base, 'features': grp_cols,      'build_interact': False},
    'grouped_interactions_72': {'panel': grp_panel_base, 'features': grp_cols,      'build_interact': True},
}

windows = generate_windows()
total_fits = len(windows) * len(DT_LIST) * len(REG_LIST) * len(CONFIGS)

print(f"\n  Windows: {len(windows)}")
print(f"  Configs: {list(CONFIGS.keys())}")
print(f"  Regressions: {REG_LIST}")
print(f"  DT values: {DT_LIST}")
print(f"  Model fits: {total_fits}")
print(f"  Each fit evaluated: LO + LS")

# ═══════════════════════════════════════════════════════════
# RUN ALL TESTS
# ═══════════════════════════════════════════════════════════
print(f"\n{'█' * 70}")
print(f"  RUNNING {total_fits} MODEL FITS")
print(f"{'█' * 70}")

all_results = []
global_feat_importance = {}
num = 0
t_total = time.time()

for w in windows:
    # Slice window from base panels ONCE per window
    windowed_base = filter_panel_to_window(base_panel, w['start_year'], w['end_year'])
    windowed_grp = filter_panel_to_window(grp_panel_base, w['start_year'], w['end_year'])

    if len(windowed_base) == 0:
        continue

    # Compute train_end_date for this window
    window_dates = sorted(windowed_base['date'].unique())
    train_end_date = window_dates[w['train_months']] if len(window_dates) > w['train_months'] else window_dates[-1]

    # Build interactions for this window using training-period stats
    windowed_grp_int = windowed_grp.copy()
    windowed_grp_int, grp_int_cols = build_interactions_on_window(
        windowed_grp_int, grp_cols, INTERACT_SIGNALS, train_end_date)

    # Map config names to windowed panels
    window_configs = {
        'raw_22':                  (windowed_base,    raw_available),
        'grouped_8':               (windowed_grp,     grp_cols),
        'grouped_interactions_72': (windowed_grp_int, grp_int_cols),
    }

    for dt in DT_LIST:
        for config_name, (panel, features) in window_configs.items():
            for reg in REG_LIST:
                num += 1
                test_name = f"{config_name}_{reg}_dt{dt}_{w['label']}"

                if num % 50 == 1 or num <= 5:
                    print(f"\n  [{num}/{total_fits}] {test_name}")
                else:
                    print(f"  [{num}/{total_fits}] {test_name}", end="  ")

                result = run_single_test(
                    panel, features, dt, reg,
                    w['train_months'], w['live_months'], test_name)

                if result is None:
                    print(f"    SKIP")
                    continue

                # Add metadata
                result['config'] = config_name
                result['regression'] = reg
                result['dt'] = dt
                result['window_years'] = w['window_years']
                result['window_idx'] = w['window_idx']
                result['start_year'] = w['start_year']
                result['end_year'] = w['end_year']
                result['train_months'] = w['train_months']
                result['live_months'] = w['live_months']
                all_results.append(result)

                # Accumulate global feature importance
                for i in range(1, 11):
                    fname = result.get(f'feat_{i}_name')
                    abscoef = result.get(f'feat_{i}_abscoef')
                    if fname is not None and abscoef is not None:
                        if fname not in global_feat_importance:
                            global_feat_importance[fname] = []
                        global_feat_importance[fname].append(abscoef)

                # MLflow
                if MLFLOW_OK:
                    try:
                        mlflow.set_experiment(EXPERIMENT_NAME)
                        with mlflow.start_run(run_name=test_name):
                            mlflow.set_tag('config', config_name)
                            mlflow.set_tag('regression', reg)
                            mlflow.set_tag('window', w['label'])
                            mlflow.set_tag('LO_significant',
                                           'YES' if result.get('lo_alpha_p') is not None
                                           and result['lo_alpha_p'] < 0.05 else 'no')
                            mlflow.set_tag('LS_significant',
                                           'YES' if result.get('ls_alpha_p') is not None
                                           and result['ls_alpha_p'] < 0.05 else 'no')

                            mlflow.log_param('dt', dt)
                            mlflow.log_param('regression', reg)
                            mlflow.log_param('config_name', config_name)
                            mlflow.log_param('window_years', w['window_years'])
                            mlflow.log_param('window_idx', w['window_idx'])
                            mlflow.log_param('start_year', w['start_year'])
                            mlflow.log_param('end_year', w['end_year'])
                            mlflow.log_param('train_months', w['train_months'])
                            mlflow.log_param('live_months', w['live_months'])
                            mlflow.log_param('n_features', result['n_features'])

                            # LO metrics
                            for k in ['lo_sharpe', 'lo_ann_return', 'lo_volatility',
                                      'lo_max_drawdown', 'lo_hit_rate', 'lo_mean_ic']:
                                v = result.get(k)
                                if v is not None and np.isfinite(v):
                                    mlflow.log_metric(k, v)

                            # LS metrics
                            for k in ['ls_sharpe', 'ls_ann_return', 'ls_volatility',
                                      'ls_max_drawdown', 'ls_hit_rate']:
                                v = result.get(k)
                                if v is not None and np.isfinite(v):
                                    mlflow.log_metric(k, v)

                            # Alpha
                            if result['lo_alpha_ann'] is not None:
                                mlflow.log_metric('LO_alpha_annual', result['lo_alpha_ann'])
                                mlflow.log_metric('LO_alpha_tstat', result['lo_alpha_t'])
                                mlflow.log_metric('LO_alpha_pvalue', result['lo_alpha_p'])
                            if result['ls_alpha_ann'] is not None:
                                mlflow.log_metric('LS_alpha_annual', result['ls_alpha_ann'])
                                mlflow.log_metric('LS_alpha_tstat', result['ls_alpha_t'])
                                mlflow.log_metric('LS_alpha_pvalue', result['ls_alpha_p'])

                            # Feature importance
                            for i in range(1, 11):
                                fname = result.get(f'feat_{i}_name')
                                abscoef = result.get(f'feat_{i}_abscoef')
                                if fname is not None and abscoef is not None:
                                    mlflow.log_metric(f'feat_{i}_abscoef', abscoef)
                                    mlflow.set_tag(f'feat_{i}', fname)

                            # Top/bottom stocks
                            if result.get('top10_stocks'):
                                mlflow.set_tag('top10_stocks',
                                               result['top10_stocks'][:250])
                            if result.get('bot10_stocks'):
                                mlflow.set_tag('bot10_stocks',
                                               result['bot10_stocks'][:250])
                            if result.get('top10_actual_mean') is not None:
                                mlflow.log_metric('top10_actual_mean',
                                                  result['top10_actual_mean'])
                            if result.get('bot10_actual_mean') is not None:
                                mlflow.log_metric('bot10_actual_mean',
                                                  result['bot10_actual_mean'])

                            mlflow.log_metric('elapsed_sec', result['elapsed_sec'])

                    except Exception as e:
                        print(f"    MLflow: {e}")

elapsed_total = time.time() - t_total

# ═══════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════
print(f"\n\n{'█' * 70}")
print(f"  COMPLETED: {len(all_results)} fits in {elapsed_total/60:.0f} min")
print(f"{'█' * 70}")

if not all_results:
    print("  No results!")
    sys.exit(0)

df = pd.DataFrame(all_results)

# ── OVERALL BY CONFIG ──
print(f"\n  {'═' * 80}")
print(f"  OVERALL BY CONFIG")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    sub = df[df['config'] == config]
    if len(sub) == 0:
        continue
    n_lo = (sub['lo_alpha_p'].dropna() < 0.05).sum()
    n_ls = (sub['ls_alpha_p'].dropna() < 0.05).sum()
    n_t = len(sub['lo_alpha_p'].dropna())
    print(f"\n  {config}  (n={len(sub)})")
    print(f"    LO sig: {n_lo}/{n_t} ({n_lo/max(n_t,1)*100:.0f}%)   "
          f"LS sig: {n_ls}/{n_t} ({n_ls/max(n_t,1)*100:.0f}%)")
    for prefix, label in [('lo_', 'LO'), ('ls_', 'LS')]:
        s = sub[f'{prefix}sharpe'].mean()
        a = sub[f'{prefix}alpha_ann' if prefix == 'lo_' else 'ls_alpha_ann'].mean()
        t = sub[f'{prefix}alpha_t' if prefix == 'lo_' else 'ls_alpha_t'].mean()
        if pd.notna(s):
            a_str = f"α={a:+.1%} t={t:+.2f}" if pd.notna(a) else "α=n/a"
            print(f"    {label}: Sharpe={s:.3f}  {a_str}")

# ── BY CONFIG × REGRESSION ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × REGRESSION")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for reg in REG_LIST:
        sub = df[(df['config'] == config) & (df['regression'] == reg)]
        if len(sub) == 0:
            continue
        n_lo = (sub['lo_alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['lo_alpha_p'].dropna())
        s = sub['lo_sharpe'].mean()
        a = sub['lo_alpha_ann'].mean()
        t_val = sub['lo_alpha_t'].mean()
        a_str = f"α={a:+.1%} t={t_val:+.2f}" if pd.notna(a) else "α=n/a"
        print(f"  {config:<25s} {reg:<15s} n={len(sub):>3d}  "
              f"LOsig={n_lo}/{n_t}  S={s:.3f}  {a_str}")

# ── BY CONFIG × DT ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × DT")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for dt in DT_LIST:
        sub = df[(df['config'] == config) & (df['dt'] == dt)]
        if len(sub) == 0:
            continue
        n_lo = (sub['lo_alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['lo_alpha_p'].dropna())
        s = sub['lo_sharpe'].mean()
        a = sub['lo_alpha_ann'].mean()
        a_str = f"α={a:+.1%}" if pd.notna(a) else "α=n/a"
        print(f"  {config:<25s} dt={dt:>2d}  n={len(sub):>3d}  "
              f"LOsig={n_lo}/{n_t}  S={s:.3f}  {a_str}")

# ── BY CONFIG × WINDOW SIZE ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × WINDOW SIZE")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for span in [5, 10, 15, 21]:
        sub = df[(df['config'] == config) & (df['window_years'] == span)]
        if len(sub) == 0:
            continue
        n_lo = (sub['lo_alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['lo_alpha_p'].dropna())
        s = sub['lo_sharpe'].mean()
        print(f"  {config:<25s} {span:>2d}yr  n={len(sub):>3d}  "
              f"LOsig={n_lo}/{n_t}  S={s:.3f}")

# ── GLOBAL FEATURE IMPORTANCE ──
print(f"\n  {'═' * 80}")
print(f"  GLOBAL FEATURE IMPORTANCE (across {len(all_results)} fits)")
print(f"  {'═' * 80}")

if global_feat_importance:
    feat_summary = []
    for fname, vals in global_feat_importance.items():
        feat_summary.append({
            'feature': fname,
            'mean_abscoef': np.mean(vals),
            'appearances': len(vals),
            'pct_appearances': len(vals) / max(len(all_results), 1) * 100,
        })
    feat_df = pd.DataFrame(feat_summary).sort_values('mean_abscoef', ascending=False)

    print(f"\n  {'Feature':<45s} {'|Coef|':>8s} {'Appears':>8s} {'%':>6s}")
    print(f"  {'─' * 70}")
    for _, r in feat_df.head(20).iterrows():
        print(f"  {r['feature']:<45s} {r['mean_abscoef']:.5f} "
              f"{r['appearances']:>8.0f} {r['pct_appearances']:>5.1f}%")

    if MLFLOW_OK:
        try:
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name="GLOBAL_FEATURE_SUMMARY"):
                mlflow.set_tag('type', 'summary')
                for i, (_, r) in enumerate(feat_df.head(20).iterrows(), 1):
                    mlflow.log_metric(f'global_feat_{i}_abscoef', r['mean_abscoef'])
                    mlflow.set_tag(f'global_feat_{i}', r['feature'])
                    mlflow.log_metric(f'global_feat_{i}_pct', r['pct_appearances'])
        except Exception:
            pass

# ── SAVE ──
out_path = "Results/systematic_robustness.csv"
Path("Results").mkdir(exist_ok=True)
df.to_csv(out_path, index=False)
print(f"\n  Results saved to {out_path}")

if MLFLOW_OK:
    print(f"  MLflow experiment: '{EXPERIMENT_NAME}'")
    print(f"  Run: mlflow server --port 5000")

print(f"\n  Total time: {elapsed_total/3600:.1f} hours")
