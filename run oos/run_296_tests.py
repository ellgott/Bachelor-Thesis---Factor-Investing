"""
Systematic rolling-window robustness tests — 296 versions.

Window splits:
  - 5-year windows:  17 periods (yr 1-5, 2-6, ..., 17-21), 50/50 train/live
  - 10-year windows: 12 periods (yr 1-10, 2-11, ..., 12-21), 50/50 train/live
  - 15-year windows:  7 periods (yr 1-15, 2-16, ..., 7-21), 50/50 train/live
  - 21-year window:   1 period (full data), 50/50 train/live

Total periods: 17 + 12 + 7 + 1 = 37
× 4 dt values (1, 3, 6, 12) = 148
× 2 configs (raw 22 factors, grouped interactions only) = 296

All runs: ElasticNet, FF5+MOM alpha test, MLflow logging.
No plots displayed (matplotlib backend set to Agg).
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — no windows pop up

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

EXPERIMENT_NAME = 'Rolling Window Robustness (296 tests)'

# ── Fixed settings ──
REBAL   = 3
N_LONG  = 100
N_SHORT = 100
REG     = 'elasticnet'

DT_LIST = [1, 3, 6, 12]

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

MIN_COVERAGE = 0.30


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


def generate_windows(total_years=21, data_start_year=2004):
    """Generate all rolling window definitions.
    
    Returns list of dicts with:
      window_years, window_idx, train_months, live_months,
      start_year, end_year, split_year
    """
    windows = []
    for span in [5, 10, 15, 21]:
        n_windows = total_years - span + 1
        for i in range(n_windows):
            start_year = data_start_year + i
            end_year = start_year + span
            half = span / 2
            train_months = int(half * 12)
            live_months = int((span - half) * 12)
            # Ensure they add up
            total_months = span * 12
            train_months = total_months // 2
            live_months = total_months - train_months

            windows.append({
                'window_years': span,
                'window_idx': i + 1,
                'n_windows': n_windows,
                'start_year': start_year,
                'end_year': end_year,
                'train_months': train_months,
                'live_months': live_months,
                'label': f"{span}yr_w{i+1}_{start_year}-{end_year}",
            })
    return windows


def filter_panel_to_window(panel, start_year, end_year):
    """Filter panel to only include dates within [start_year, end_year)."""
    all_dates = sorted(panel['date'].unique())
    start_ts = pd.Timestamp(f'{start_year}-01-01')
    end_ts = pd.Timestamp(f'{end_year}-01-01')
    mask = (panel['date'] >= start_ts) & (panel['date'] < end_ts)
    return panel[mask].copy()


def run_single_test(panel, features, dt, train_months, live_months, test_name):
    """Run one expanding-window test. Returns result dict or None."""
    t0 = time.time()

    model = ExpandingOOSModel()
    model._panel = panel.copy()
    model.dt = dt
    model._panel['fwd_ret'] = model._panel.groupby('stock_id')['ret'].shift(-dt)

    # Filter features by coverage
    valid = [f for f in features if f in model._panel.columns
             and model._panel[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        print(f"    SKIP: {len(valid)} valid features")
        return None

    model.parametres = valid
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    # Check we have enough months
    n_months = model._panel['date'].nunique()
    if n_months < train_months + 12:
        print(f"    SKIP: only {n_months} months (need {train_months}+12)")
        return None

    try:
        model.run_oos(reg_type=REG, val_months=0,
                      live_months=live_months, rebal_months=REBAL)
        model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)
    except Exception as e:
        print(f"    FAIL: {e}")
        return None

    metrics = model.compute_metrics('live')
    if not metrics or metrics.get('Months', 0) < 6:
        print(f"    SKIP: insufficient live data")
        return None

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

    elapsed = time.time() - t0

    result = {
        'test_name': test_name,
        'sharpe': metrics.get('Sharpe'),
        'ann_return': metrics.get('Ann_Return'),
        'volatility': metrics.get('Volatility'),
        'max_drawdown': metrics.get('Max_Drawdown'),
        'hit_rate': metrics.get('Hit_Rate'),
        'mean_ic': metrics.get('Mean_IC'),
        'live_months_actual': metrics.get('Months'),
        'n_features': len(valid),
        'lo_alpha_ann': lo_a, 'lo_alpha_t': lo_t, 'lo_alpha_p': lo_p,
        'ls_alpha_ann': ls_a, 'ls_alpha_t': ls_t, 'ls_alpha_p': ls_p,
        'elapsed_sec': elapsed,
    }

    sig = "YES" if lo_p is not None and lo_p < 0.05 else "no"
    alpha_str = f"α={lo_a:+.1%} t={lo_t:+.2f}" if lo_a is not None else "α=n/a"
    print(f"    Sharpe={result['sharpe']:.3f} {alpha_str} {sig} ({elapsed:.0f}s)")

    return result


# ══════════════════════════════════════════════════════════
# LOAD DATA ONCE
# ══════════════════════════════════════════════════════════
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
base_panel = base_model._panel.copy()

# Verify date range
all_dates = sorted(base_panel['date'].unique())
print(f"\n  Panel: {all_dates[0]:%Y-%m} to {all_dates[-1]:%Y-%m} "
      f"({len(all_dates)} months, ~{len(all_dates)//12} years)")

raw_available = [f for f in RAW_FACTORS if f in base_panel.columns]
print(f"  Raw factors: {len(raw_available)}")

# Pre-build grouped panel with interactions (done once, filtered per window later)
grp_panel = base_panel.copy()
grp_panel, grp_cols = build_grouped_factors(grp_panel)
grp_int_panel = grp_panel.copy()
grp_int_panel, grp_int_cols = build_interactions(
    grp_int_panel, grp_cols, INTERACT_SIGNALS)
print(f"  Grouped interactions: {len(grp_int_cols)}")

# Pre-build raw interactions panel
raw_int_panel = base_panel.copy()
raw_int_panel, raw_int_cols = build_interactions(
    raw_int_panel, raw_available, INTERACT_SIGNALS)
print(f"  Raw interactions: {len(raw_int_cols)}")

# Configs
CONFIGS = {
    'raw_22':               (base_panel, raw_available),
    'grouped_interact_72':  (grp_int_panel, grp_int_cols),
}

# Generate all windows
windows = generate_windows(total_years=21, data_start_year=2004)
print(f"\n  Windows: {len(windows)}")
print(f"  DT values: {DT_LIST}")
print(f"  Configs: {list(CONFIGS.keys())}")
total = len(windows) * len(DT_LIST) * len(CONFIGS)
print(f"  TOTAL TESTS: {total}")

# ══════════════════════════════════════════════════════════
# RUN ALL TESTS
# ══════════════════════════════════════════════════════════
print(f"\n{'█' * 70}")
print(f"  RUNNING {total} TESTS")
print(f"{'█' * 70}")

all_results = []
num = 0
t_total = time.time()

for w in windows:
    for dt in DT_LIST:
        for config_name, (full_panel, features) in CONFIGS.items():
            num += 1
            test_name = f"{config_name}_dt{dt}_{w['label']}"

            print(f"\n  [{num}/{total}] {test_name}")
            print(f"    {w['start_year']}-{w['end_year']} "
                  f"({w['window_years']}yr, train={w['train_months']}m, "
                  f"live={w['live_months']}m)")

            # Filter panel to window
            windowed = filter_panel_to_window(full_panel,
                                              w['start_year'], w['end_year'])
            if len(windowed) == 0:
                print(f"    SKIP: no data in window")
                continue

            result = run_single_test(
                windowed, features, dt,
                w['train_months'], w['live_months'], test_name)

            if result is not None:
                # Add window metadata
                result['config'] = config_name
                result['dt'] = dt
                result['window_years'] = w['window_years']
                result['window_idx'] = w['window_idx']
                result['start_year'] = w['start_year']
                result['end_year'] = w['end_year']
                result['train_months'] = w['train_months']
                result['live_months'] = w['live_months']
                all_results.append(result)

                # MLflow logging
                if MLFLOW_OK:
                    try:
                        mlflow.set_experiment(EXPERIMENT_NAME)
                        with mlflow.start_run(run_name=test_name):
                            mlflow.set_tag('config', config_name)
                            mlflow.set_tag('window', w['label'])
                            mlflow.set_tag('regression', REG)
                            mlflow.set_tag('alpha_significant',
                                           'YES' if result['lo_alpha_p'] is not None
                                           and result['lo_alpha_p'] < 0.05 else 'no')

                            mlflow.log_param('dt', dt)
                            mlflow.log_param('window_years', w['window_years'])
                            mlflow.log_param('window_idx', w['window_idx'])
                            mlflow.log_param('start_year', w['start_year'])
                            mlflow.log_param('end_year', w['end_year'])
                            mlflow.log_param('train_months', w['train_months'])
                            mlflow.log_param('live_months', w['live_months'])
                            mlflow.log_param('n_features', result['n_features'])
                            mlflow.log_param('config_name', config_name)

                            for k in ['sharpe', 'ann_return', 'volatility',
                                      'max_drawdown', 'hit_rate', 'mean_ic',
                                      'live_months_actual', 'elapsed_sec']:
                                v = result.get(k)
                                if v is not None and np.isfinite(v):
                                    mlflow.log_metric(k, v)

                            if result['lo_alpha_ann'] is not None:
                                mlflow.log_metric('LO_alpha_annual', result['lo_alpha_ann'])
                                mlflow.log_metric('LO_alpha_tstat', result['lo_alpha_t'])
                                mlflow.log_metric('LO_alpha_pvalue', result['lo_alpha_p'])
                            if result['ls_alpha_ann'] is not None:
                                mlflow.log_metric('LS_alpha_annual', result['ls_alpha_ann'])
                                mlflow.log_metric('LS_alpha_tstat', result['ls_alpha_t'])
                                mlflow.log_metric('LS_alpha_pvalue', result['ls_alpha_p'])
                    except Exception as e:
                        print(f"    MLflow: {e}")

elapsed_total = time.time() - t_total

# ══════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════
print(f"\n\n{'█' * 70}")
print(f"  ALL RESULTS ({len(all_results)} completed in {elapsed_total/60:.0f} min)")
print(f"{'█' * 70}\n")

if all_results:
    df = pd.DataFrame(all_results)

    # Summary table sorted by Sharpe
    df_sorted = df.sort_values('sharpe', ascending=False)

    print(f"  {'Test':<45s} {'Yr':>3s} {'dt':>3s} {'F':>3s} "
          f"{'Sharpe':>7s} {'Ret':>7s} {'DD':>7s} "
          f"{'LO α':>7s} {'t':>6s} {'Sig':>4s}")
    print(f"  {'─' * 100}")

    for _, r in df_sorted.iterrows():
        sig = "YES" if r.get('lo_alpha_p') is not None and r['lo_alpha_p'] < 0.05 else "no"
        lo_a = f"{r['lo_alpha_ann']:+.1%}" if pd.notna(r.get('lo_alpha_ann')) else "n/a"
        lo_t = f"{r['lo_alpha_t']:+.2f}" if pd.notna(r.get('lo_alpha_t')) else "n/a"
        print(f"  {r['test_name']:<45s} {r['window_years']:>3d} {r['dt']:>3d} "
              f"{r['n_features']:>3d} {r['sharpe']:>7.3f} "
              f"{r['ann_return']:>6.1%} {r['max_drawdown']:>6.1%} "
              f"{lo_a:>7s} {lo_t:>6s} {sig:>4s}")

    # ── SUMMARY BY CONFIG × WINDOW SIZE ──
    print(f"\n\n  {'═' * 80}")
    print(f"  SUMMARY BY CONFIG × WINDOW SIZE")
    print(f"  {'═' * 80}")

    for config in CONFIGS.keys():
        print(f"\n  ── {config} ──")
        for span in [5, 10, 15, 21]:
            sub = df[(df['config'] == config) & (df['window_years'] == span)]
            if len(sub) == 0:
                continue
            n_sig = (sub['lo_alpha_p'].dropna() < 0.05).sum()
            n_total = len(sub['lo_alpha_p'].dropna())
            avg_sharpe = sub['sharpe'].mean()
            avg_alpha = sub['lo_alpha_ann'].mean()
            avg_t = sub['lo_alpha_t'].mean()
            print(f"    {span:>2d}-yr windows: n={len(sub):>3d}  "
                  f"Sig={n_sig}/{n_total}  "
                  f"Sharpe={avg_sharpe:.3f}  "
                  f"α={avg_alpha:+.1%}  t={avg_t:+.2f}" 
                  if pd.notna(avg_alpha) else
                  f"    {span:>2d}-yr windows: n={len(sub):>3d}  "
                  f"Sharpe={avg_sharpe:.3f}  α=n/a")

    # ── SUMMARY BY CONFIG × DT ──
    print(f"\n\n  {'═' * 80}")
    print(f"  SUMMARY BY CONFIG × DT")
    print(f"  {'═' * 80}")

    for config in CONFIGS.keys():
        print(f"\n  ── {config} ──")
        for dt in DT_LIST:
            sub = df[(df['config'] == config) & (df['dt'] == dt)]
            if len(sub) == 0:
                continue
            n_sig = (sub['lo_alpha_p'].dropna() < 0.05).sum()
            n_total = len(sub['lo_alpha_p'].dropna())
            avg_sharpe = sub['sharpe'].mean()
            avg_alpha = sub['lo_alpha_ann'].mean()
            avg_t = sub['lo_alpha_t'].mean()
            print(f"    dt={dt:>2d}: n={len(sub):>3d}  "
                  f"Sig={n_sig}/{n_total}  "
                  f"Sharpe={avg_sharpe:.3f}  "
                  f"α={avg_alpha:+.1%}  t={avg_t:+.2f}"
                  if pd.notna(avg_alpha) else
                  f"    dt={dt:>2d}: n={len(sub):>3d}  "
                  f"Sharpe={avg_sharpe:.3f}  α=n/a")

    # ── OVERALL WINNER ──
    print(f"\n\n  {'═' * 80}")
    print(f"  OVERALL COMPARISON")
    print(f"  {'═' * 80}")
    for config in CONFIGS.keys():
        sub = df[df['config'] == config]
        n_sig = (sub['lo_alpha_p'].dropna() < 0.05).sum()
        n_total = len(sub['lo_alpha_p'].dropna())
        print(f"\n  {config}:")
        print(f"    Tests: {len(sub)}  Significant: {n_sig}/{n_total} "
              f"({n_sig/max(n_total,1)*100:.0f}%)")
        print(f"    Avg Sharpe: {sub['sharpe'].mean():.3f}  "
              f"Avg α: {sub['lo_alpha_ann'].mean():+.1%}  "
              f"Avg t: {sub['lo_alpha_t'].mean():+.2f}"
              if pd.notna(sub['lo_alpha_ann'].mean()) else
              f"    Avg Sharpe: {sub['sharpe'].mean():.3f}")

    # Save CSV
    out_path = "Results/rolling_window_296.csv"
    Path("Results").mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\n  Results saved to {out_path}")

    if MLFLOW_OK:
        print(f"  MLflow experiment: '{EXPERIMENT_NAME}'")
        print(f"  Run: mlflow server --port 5000")

print(f"\n  Total time: {elapsed_total/60:.0f} minutes")
