"""
Systematic robustness — expanded robustness grid with raw, grouped, and interaction configs.

Data: 2005-01 to 2024-12 (20 years, 240 months).
2004 excluded entirely.

# Grid:
# Window splits (6-month rolling step, 50/50 train/live):
# - 5-year windows: 31 periods
#   Examples: months 1-60 (train 1-30, live 31-60), 7-66 (train 7-36, live 37-66), ..., 181-240 (train 181-210, live 211-240)
# - 10-year windows: 21 periods
#   Examples: months 1-120 (train 1-60, live 61-120), 7-126 (train 7-66, live 67-126), ..., 121-240 (train 121-180, live 181-240)
# - 15-year windows: 11 periods
#   Examples: months 1-180 (train 1-90, live 91-180), 7-186 (train 7-96, live 97-186), ..., 61-240 (train 61-150, live 151-240)
# - 20-year window: 1 period
#   Example: months 1-240 (train 1-120, live 121-240)
# Total: 64 windows

  This script now includes 4 configs, with a fourth raw interaction
  setup built from 22 raw factors × 9 macro/sentiment signals.

  Actual totals are computed dynamically from CONFIGS, REG_LIST, DT_LIST,
  and PORTFOLIO_VARIANTS below.
  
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
from V1.factor_analysis import build_grouped_factors, run_alpha_test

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

EXPERIMENT_NAME = 'Final Robustness (23040 versions)'

# ── Grid settings ──
DATA_START = '2005-01-01'  # Exclude 2004 entirely
REBAL      = 3
MIN_COVERAGE = 0.20

DT_LIST  = [1, 3, 6]
REG_LIST = ['ols', 'elasticnet']
N_LIST   = [100, 50, 25]  # Portfolio sizes to test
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

RAW_BASE_CONFIGS_FOR_ENET_PRINT = {'raw_22', 'raw_interactions_198'}


# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════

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
                'end_date': w_end,  # exclusive
                'train_months': train_months,
                'live_months': live_months,
                'label': f"{span_years}yr_w{i+1}_{w_start.strftime('%Y%m')}-{end_label.strftime('%Y%m')}",
            })

    return windows


def filter_panel_to_window(panel, start_date, end_date):
    """Filter panel to [start_date, end_date)."""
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

    # Coverage on training data only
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


def evaluate_portfolio(model, n_long, n_short, use_ls):
    """Build portfolio and compute metrics + alpha for one variant."""
    try:
        model.build_portfolios(n_long=n_long, n_short=n_short, rebal_months=REBAL)
    except Exception:
        return None

    metrics = model.compute_metrics('live', use_ls=use_ls)
    if not metrics or metrics.get('Months', 0) < 6:
        return None

    # Alpha test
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
        'volatility': metrics.get('Volatility'),
        'max_drawdown': metrics.get('Max_Drawdown'),
        'hit_rate': metrics.get('Hit_Rate'),
        'mean_ic': metrics.get('Mean_IC'),
        'months': metrics.get('Months'),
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

raw_available = [f for f in RAW_FACTORS if f in full_panel.columns]
print(f"  Raw factors: {len(raw_available)}")

# Pre-build grouped panel (interactions built per window)
grp_panel_base = full_panel.copy()
grp_panel_base, grp_cols = build_grouped_factors(grp_panel_base)
print(f"  Grouped: {len(grp_cols)}")

CONFIGS = {
    'raw_22':                  {'panel': full_panel,     'features': raw_available, 'build_interact': False},
    'raw_interactions_198':    {'panel': full_panel,     'features': raw_available, 'build_interact': True},
    'grouped_8':               {'panel': grp_panel_base, 'features': grp_cols,      'build_interact': False},
    'grouped_interactions_72': {'panel': grp_panel_base, 'features': grp_cols,      'build_interact': True},
}

# Portfolio variants: (n_long, n_short, use_ls, label)
PORTFOLIO_VARIANTS = [
    (100, 0,   False, 'LO100'),
    (50,  0,   False, 'LO50'),
    (25,  0,   False, 'LO25'),
    (100, 100, True,  'LS100'),
    (50,  50,  True,  'LS50'),
    (25,  25,  True,  'LS25'),
]

windows = generate_windows(total_months=len(all_dates), step_months=12,
                           data_start=DATA_START)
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
global_feat_importance = {}
raw_elasticnet_feat_importance = []
fit_num = 0
version_num = 0
t_total = time.time()

for w in windows:
    # Slice window
    windowed_base = filter_panel_to_window(full_panel, w['start_date'], w['end_date'])
    windowed_grp = filter_panel_to_window(grp_panel_base, w['start_date'], w['end_date'])

    if len(windowed_base) == 0:
        continue

    # Train end for interactions
    w_dates = sorted(windowed_base['date'].unique())
    train_end_idx = min(w['train_months'], len(w_dates) - 1)
    train_end_date = w_dates[train_end_idx]

    # Build interactions for this window
    windowed_raw_int = windowed_base.copy()
    windowed_raw_int, raw_int_cols = build_interactions_on_window(
        windowed_raw_int, raw_available, INTERACT_SIGNALS, train_end_date)

    windowed_grp_int = windowed_grp.copy()
    windowed_grp_int, grp_int_cols = build_interactions_on_window(
        windowed_grp_int, grp_cols, INTERACT_SIGNALS, train_end_date)

    window_configs = {
        'raw_22':                  (windowed_base,    raw_available),
        'raw_interactions_198':    (windowed_raw_int, raw_int_cols),
        'grouped_8':               (windowed_grp,     grp_cols),
        'grouped_interactions_72': (windowed_grp_int, grp_int_cols),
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
                    panel, features, dt, reg,
                    w['train_months'], w['live_months'])

                if model is None:
                    continue

                elapsed_fit = time.time() - t0
                top_feats = get_top_features(model)

                # Accumulate global feature importance
                for i in range(1, 11):
                    fname = top_feats.get(f'feat_{i}_name')
                    abscoef = top_feats.get(f'feat_{i}_abscoef')
                    if fname is not None and abscoef is not None:
                        if fname not in global_feat_importance:
                            global_feat_importance[fname] = []
                        global_feat_importance[fname].append(abscoef)

                if reg == 'elasticnet' and config_name in RAW_BASE_CONFIGS_FOR_ENET_PRINT:
                    print(f"\n  {'=' * 90}")
                    print(f"  ELASTICNET FEATURE IMPORTANCE — {config_name} — dt={dt} — {w['label']}")
                    print(f"  {'=' * 90}")
                    ranking = model.feature_importance(top_n=22)
                    if isinstance(ranking, pd.DataFrame) and len(ranking) > 0:
                        ranking = ranking.head(22).copy()
                        ranking['config'] = config_name
                        ranking['dt'] = dt
                        ranking['window_label'] = w['label']
                        ranking['window_years'] = w['window_years']
                        ranking['window_idx'] = w['window_idx']
                        raw_elasticnet_feat_importance.append(ranking)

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

                    # MLflow
                    if MLFLOW_OK:
                        try:
                            mlflow.set_experiment(EXPERIMENT_NAME)
                            with mlflow.start_run(run_name=test_name):
                                mlflow.set_tag('config', config_name)
                                mlflow.set_tag('regression', reg)
                                mlflow.set_tag('window', w['label'])
                                mlflow.set_tag('portfolio', port_label)
                                mlflow.set_tag('alpha_significant',
                                               'YES' if port_metrics.get('alpha_p') is not None
                                               and port_metrics['alpha_p'] < 0.05 else 'no')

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

                                for k in ['sharpe', 'ann_return', 'volatility',
                                          'max_drawdown', 'hit_rate', 'mean_ic', 'months']:
                                    v = port_metrics.get(k)
                                    if v is not None and np.isfinite(v):
                                        mlflow.log_metric(k, v)

                                if port_metrics.get('alpha_ann') is not None:
                                    mlflow.log_metric('alpha_annual', port_metrics['alpha_ann'])
                                    mlflow.log_metric('alpha_tstat', port_metrics['alpha_t'])
                                    mlflow.log_metric('alpha_pvalue', port_metrics['alpha_p'])

                                for i in range(1, 6):
                                    fn = top_feats.get(f'feat_{i}_name')
                                    fc = top_feats.get(f'feat_{i}_abscoef')
                                    if fn is not None and fc is not None:
                                        mlflow.set_tag(f'feat_{i}', fn)
                                        mlflow.log_metric(f'feat_{i}_abscoef', fc)

                        except Exception as e:
                            pass  # Silent MLflow errors

                # Print progress for this fit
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

if not all_results:
    print("  No results!")
    sys.exit(0)

df = pd.DataFrame(all_results)

# ── BY CONFIG ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG (all portfolios, all settings)")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    sub = df[df['config'] == config]
    if len(sub) == 0:
        continue
    n_sig = (sub['alpha_p'].dropna() < 0.05).sum()
    n_t = len(sub['alpha_p'].dropna())
    print(f"\n  {config}  (n={len(sub)})")
    print(f"    Significant: {n_sig}/{n_t} ({n_sig/max(n_t,1)*100:.0f}%)")
    print(f"    Avg Sharpe: {sub['sharpe'].mean():.3f}  "
          f"Avg α: {sub['alpha_ann'].mean():+.1%}  "
          f"Avg t: {sub['alpha_t'].mean():+.2f}"
          if pd.notna(sub['alpha_ann'].mean()) else
          f"    Avg Sharpe: {sub['sharpe'].mean():.3f}")

# ── BY CONFIG × PORTFOLIO ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × PORTFOLIO")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for _, _, _, port_label in PORTFOLIO_VARIANTS:
        sub = df[(df['config'] == config) & (df['portfolio'] == port_label)]
        if len(sub) == 0:
            continue
        n_sig = (sub['alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['alpha_p'].dropna())
        s = sub['sharpe'].mean()
        a = sub['alpha_ann'].mean()
        t_val = sub['alpha_t'].mean()
        a_str = f"α={a:+.1%} t={t_val:+.2f}" if pd.notna(a) else "α=n/a"
        print(f"  {config:<25s} {port_label:<8s} n={len(sub):>4d}  "
              f"Sig={n_sig}/{n_t}  S={s:.3f}  {a_str}")

# ── BY CONFIG × REGRESSION ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × REGRESSION")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for reg in REG_LIST:
        sub = df[(df['config'] == config) & (df['regression'] == reg)]
        if len(sub) == 0:
            continue
        n_sig = (sub['alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['alpha_p'].dropna())
        s = sub['sharpe'].mean()
        a = sub['alpha_ann'].mean()
        a_str = f"α={a:+.1%}" if pd.notna(a) else "α=n/a"
        print(f"  {config:<25s} {reg:<15s} n={len(sub):>4d}  "
              f"Sig={n_sig}/{n_t}  S={s:.3f}  {a_str}")

# ── BY CONFIG × DT ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × DT")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for dt in DT_LIST:
        sub = df[(df['config'] == config) & (df['dt'] == dt)]
        if len(sub) == 0:
            continue
        n_sig = (sub['alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['alpha_p'].dropna())
        s = sub['sharpe'].mean()
        a = sub['alpha_ann'].mean()
        a_str = f"α={a:+.1%}" if pd.notna(a) else "α=n/a"
        print(f"  {config:<25s} dt={dt:>2d}  n={len(sub):>4d}  "
              f"Sig={n_sig}/{n_t}  S={s:.3f}  {a_str}")

# ── BY CONFIG × WINDOW SIZE ──
print(f"\n  {'═' * 80}")
print(f"  BY CONFIG × WINDOW SIZE")
print(f"  {'═' * 80}")

for config in CONFIGS.keys():
    for span in [5, 10, 15, 20]:
        sub = df[(df['config'] == config) & (df['window_years'] == span)]
        if len(sub) == 0:
            continue
        n_sig = (sub['alpha_p'].dropna() < 0.05).sum()
        n_t = len(sub['alpha_p'].dropna())
        s = sub['sharpe'].mean()
        print(f"  {config:<25s} {span:>2d}yr  n={len(sub):>4d}  "
              f"Sig={n_sig}/{n_t}  S={s:.3f}")

# ── BEST COMBINATIONS ──
print(f"\n  {'═' * 80}")
print(f"  TOP 20 BY AVERAGE SHARPE (grouped by config×reg×dt×portfolio)")
print(f"  {'═' * 80}")

grouped = df.groupby(['config', 'regression', 'dt', 'portfolio']).agg({
    'sharpe': 'mean',
    'alpha_ann': 'mean',
    'alpha_t': 'mean',
    'alpha_p': lambda x: (x.dropna() < 0.05).mean(),
}).rename(columns={'alpha_p': 'pct_significant'}).sort_values('sharpe', ascending=False)

print(f"\n  {'Config':<25s} {'Reg':<12s} {'dt':>3s} {'Port':<8s} "
      f"{'Sharpe':>7s} {'α':>7s} {'t':>6s} {'%Sig':>6s}")
print(f"  {'─' * 80}")
for (config, reg, dt, port), row in grouped.head(20).iterrows():
    a_str = f"{row['alpha_ann']:+.1%}" if pd.notna(row['alpha_ann']) else "n/a"
    t_str = f"{row['alpha_t']:+.2f}" if pd.notna(row['alpha_t']) else "n/a"
    print(f"  {config:<25s} {reg:<12s} {dt:>3d} {port:<8s} "
          f"{row['sharpe']:>7.3f} {a_str:>7s} {t_str:>6s} "
          f"{row['pct_significant']:>5.0%}")

# ── ELASTICNET FEATURE IMPORTANCE FOR RAW-FACTOR SETTINGS ──
print(f"\n  {'═' * 80}")
print("  ELASTICNET FEATURE IMPORTANCE — RAW-FACTOR SETTINGS")
print(f"  {'═' * 80}")

if raw_elasticnet_feat_importance:
    raw_enet_df = pd.concat(raw_elasticnet_feat_importance, ignore_index=True)

    for config in sorted(raw_enet_df['config'].unique()):
        sub = raw_enet_df[raw_enet_df['config'] == config].copy()
        if len(sub) == 0:
            continue
        summary = (sub.groupby('factor', as_index=False)
                     .agg(mean_abs_coef=('mean_abs_coef', 'mean'),
                          mean_coef=('mean_coef', 'mean'),
                          survival_rate=('survival_rate', 'mean'),
                          sign_consistency=('sign_consistency', 'mean'),
                          appearances=('factor', 'size'))
                     .sort_values(['mean_abs_coef', 'appearances'], ascending=[False, False]))

        print(f"\n  {config}")
        print(f"  {'Factor':<35s} {'|Coef|':>10s} {'Survival':>10s} {'Sign%':>8s} {'Mean':>10s} {'N':>5s}")
        print(f"  {'─' * 86}")
        for _, r in summary.head(22).iterrows():
            print(f"  {r['factor']:<35s} {r['mean_abs_coef']:>10.5f} {r['survival_rate']:>9.1f}% "
                  f"{r['sign_consistency']:>7.1f}% {r['mean_coef']:>+10.5f} {int(r['appearances']):>5d}")

    raw_enet_out = "Results/elasticnet_raw22_feature_importance.csv"
    Path("Results").mkdir(exist_ok=True)
    raw_enet_df.to_csv(raw_enet_out, index=False)
    print(f"\n  Raw ElasticNet feature importance saved to {raw_enet_out}")

# ── GLOBAL FEATURE IMPORTANCE ──
print(f"\n  {'═' * 80}")
print(f"  GLOBAL FEATURE IMPORTANCE (across {fit_num} fits)")
print(f"  {'═' * 80}")

if global_feat_importance:
    feat_summary = []
    for fname, vals in global_feat_importance.items():
        feat_summary.append({
            'feature': fname,
            'mean_abscoef': np.mean(vals),
            'appearances': len(vals),
            'pct_appearances': len(vals) / max(fit_num, 1) * 100,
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
        except Exception:
            pass

# ── SAVE ──
out_path = "Results/final_robustness_4configs.csv"
Path("Results").mkdir(exist_ok=True)
df.to_csv(out_path, index=False)
print(f"\n  Results saved to {out_path}")

if MLFLOW_OK:
    print(f"  MLflow experiment: '{EXPERIMENT_NAME}'")
    print(f"  Run: mlflow server --port 5000")

print(f"\n  Total time: {elapsed_total/3600:.1f} hours")
print(f"  Fits: {fit_num}")
print(f"  Versions: {len(all_results)}")
