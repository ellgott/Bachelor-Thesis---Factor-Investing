"""
Systematic robustness tests — expanding window across multiple live-start dates.

For each live-start date, runs an expanding window from 2004 through that date
as initial training, then evaluates on the remaining months. This tests whether
the model's alpha is robust across different time periods, not just one split.

Configs: raw factors only, raw interactions only, grouped only, grouped interactions only.
All logged to MLflow.
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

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

EXPERIMENT_NAME = 'Systematic Robustness Tests'

# ── Test grid ──
DT            = 3
REBAL         = 3
N_LONG        = 100
N_SHORT       = 100
REG           = 'elasticnet'

# Live-start dates: the model trains on everything before this date,
# then predicts forward. We need at least 48 months of training and
# 36 months of live to get meaningful results.
LIVE_START_DATES = [
    '2010-01',   # 72 train, 180 live
    '2011-01',   # 84 train, 168 live
    '2012-01',   # 96 train, 156 live
    '2013-01',   # 108 train, 144 live
    '2014-01',   # 120 train, 132 live
    '2014-07',   # 126 train, 126 live (your original 50/50)
    '2015-01',   # 132 train, 120 live
    '2016-01',   # 144 train, 108 live
    '2017-01',   # 156 train, 96 live
    '2018-01',   # 168 train, 84 live
    '2019-01',   # 180 train, 72 live
]

RAW_FACTORS = [
    'BM', 'EP', 'CFP',
    'MOM12_1', 'MOM6_1',
    'ROA', 'OP', 'GP', 'MARGIN',
    'LOG_MCAP',
    'ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC',
    'REV1',
    'TURNOVER',
    'LEVERAGE', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK',
]

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change']

MIN_COVERAGE = 0.30  # minimum fraction of non-NaN values for a feature to be used


def build_interactions(panel, base_factors, signals):
    """Build interaction terms, skipping signals with insufficient data."""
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
        # Check coverage: skip signal if too many NaNs
        coverage = panel[signal].notna().mean()
        if coverage < MIN_COVERAGE:
            print(f"    Skipping {signal}: only {coverage:.0%} coverage")
            continue

        sig_z = f'_sz_{signal}'
        panel[sig_z] = panel.groupby('date')[signal].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
        panel[sig_z] = panel[sig_z].fillna(0)

        for fac, fac_z in fac_z_cols.items():
            name = f'{signal}_x_{fac}'
            panel[name] = panel[sig_z] * panel[fac_z]
            interaction_cols.append(name)

        panel.drop(columns=[sig_z], inplace=True)

    panel.drop(columns=list(fac_z_cols.values()), inplace=True, errors='ignore')
    return panel, interaction_cols


def filter_features_by_coverage(panel, features, min_cov=MIN_COVERAGE):
    """Remove features with less than min_cov non-NaN coverage."""
    valid = []
    dropped = []
    for f in features:
        if f not in panel.columns:
            dropped.append(f)
            continue
        cov = panel[f].notna().mean()
        if cov >= min_cov:
            valid.append(f)
        else:
            dropped.append(f)
    if dropped:
        print(f"    Dropped {len(dropped)} features (low coverage): {dropped[:5]}...")
    return valid


def run_single_test(panel, features_list, live_start, test_name):
    """Run one expanding-window test with full output."""
    t0 = time.time()

    model = ExpandingOOSModel()
    model._panel = panel.copy()
    model.dt = DT
    model._panel['fwd_ret'] = model._panel.groupby('stock_id')['ret'].shift(-DT)

    # Filter features by coverage
    valid_features = filter_features_by_coverage(model._panel, features_list)
    if len(valid_features) < 2:
        print(f"    SKIPPED: too few valid features ({len(valid_features)})")
        return None

    model.parametres = valid_features
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    # Calculate live_months from live_start to end of data
    all_dates = sorted(model._panel['date'].unique())
    live_start_ts = pd.Timestamp(live_start)
    live_dates = [d for d in all_dates if d >= live_start_ts]
    train_dates = [d for d in all_dates if d < live_start_ts]
    live_months = len(live_dates)
    train_months = len(train_dates)

    if live_months < 36:
        print(f"    SKIPPED: only {live_months} live months (need ≥36)")
        return None
    if train_months < 48:
        print(f"    SKIPPED: only {train_months} train months (need ≥48)")
        return None

    try:
        model.run_oos(reg_type=REG, val_months=0,
                      live_months=live_months, rebal_months=REBAL)
        model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)
    except Exception as e:
        print(f"    FAILED: {e}")
        return None

    # ── Full metrics printout ──
    metrics = model.compute_metrics('live')
    if not metrics:
        print(f"    No metrics")
        return None

    print(f"\n  {'='*60}")
    print(f"  {test_name} — LIVE METRICS")
    print(f"  {'='*60}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"    {k:<25s}: {v:.6f}")
        else:
            print(f"    {k:<25s}: {v}")

    # ── Plot ──
    try:
        model.plot_cumulative(sp500_path=SP500)
    except TypeError:
        try:
            model.plot_cumulative()
        except Exception:
            pass

    # ── Feature importance ──
    try:
        model.feature_importance(top_n=15)
    except Exception:
        pass

    # ── Alpha tests ──
    alpha_lo = alpha_ls = None
    print(f"\n    ── Alpha: Long-Only ──")
    try:
        alpha_lo = run_alpha_test(model, period='live', use_ls=False, ff_path=FF_PATH)
    except Exception as e:
        print(f"    Alpha LO failed: {e}")

    print(f"\n    ── Alpha: Long/Short ──")
    try:
        alpha_ls = run_alpha_test(model, period='live', use_ls=True, ff_path=FF_PATH)
    except Exception as e:
        print(f"    Alpha LS failed: {e}")

    # ── Top 20 / Bottom 20 ──
    oos_df = model._oos_results.get('live')
    if oos_df is not None and len(oos_df) > 0:
        meta_cols = [c for c in ['TICKER', 'COMNAM'] if c in model._panel.columns]
        if meta_cols:
            meta = (model._panel[['stock_id', 'date'] + meta_cols]
                    .drop_duplicates(subset=['stock_id', 'date'], keep='last'))
            oos_with_meta = oos_df.merge(meta, on=['stock_id', 'date'], how='left')
        else:
            oos_with_meta = oos_df.copy()

        # Last month predictions
        last_date = oos_with_meta['date'].max()
        last_month = oos_with_meta[oos_with_meta['date'] == last_date].copy()

        if len(last_month) >= 20:
            top20 = last_month.nlargest(20, 'pred_ret')
            bot20 = last_month.nsmallest(20, 'pred_ret')

            print(f"\n  {'═'*70}")
            print(f"  TOP 20 / BOTTOM 20 — {pd.Timestamp(last_date):%Y-%m}  "
                  f"({len(last_month)} stocks)")
            print(f"  {'═'*70}")

            print(f"\n  TOP 20 (LONG candidates)")
            print(f"  {'─'*65}")
            print(f"  {'#':>3} {'Ticker':<8} {'Company':<28} {'Pred':>9} {'Actual':>9}")
            print(f"  {'─'*65}")
            for i, (_, r) in enumerate(top20.iterrows(), 1):
                tk = r.get('TICKER', '—') or '—'
                nm = str(r.get('COMNAM', ''))[:26] if 'COMNAM' in r.index else ''
                act = f"{r['actual_ret']:+.2%}" if pd.notna(r.get('actual_ret')) else 'n/a'
                print(f"  {i:>3} {tk:<8} {nm:<28} {r['pred_ret']:>+8.2%} {act:>9}")

            print(f"\n  BOTTOM 20 (SHORT candidates)")
            print(f"  {'─'*65}")
            print(f"  {'#':>3} {'Ticker':<8} {'Company':<28} {'Pred':>9} {'Actual':>9}")
            print(f"  {'─'*65}")
            for i, (_, r) in enumerate(bot20.iterrows(), 1):
                tk = r.get('TICKER', '—') or '—'
                nm = str(r.get('COMNAM', ''))[:26] if 'COMNAM' in r.index else ''
                act = f"{r['actual_ret']:+.2%}" if pd.notna(r.get('actual_ret')) else 'n/a'
                print(f"  {i:>3} {tk:<8} {nm:<28} {r['pred_ret']:>+8.2%} {act:>9}")

    # ── Extract FF5+MOM ──
    lo_a = lo_t = lo_p = None
    if alpha_lo is not None and 'FF5_MOM' in alpha_lo.index:
        lo_a = alpha_lo.loc['FF5_MOM', 'alpha_annual']
        lo_t = alpha_lo.loc['FF5_MOM', 'alpha_tstat']
        lo_p = alpha_lo.loc['FF5_MOM', 'alpha_pvalue']

    ls_a = ls_t = ls_p = None
    if alpha_ls is not None and 'FF5_MOM' in alpha_ls.index:
        ls_a = alpha_ls.loc['FF5_MOM', 'alpha_annual']
        ls_t = alpha_ls.loc['FF5_MOM', 'alpha_tstat']
        ls_p = alpha_ls.loc['FF5_MOM', 'alpha_pvalue']

    elapsed = time.time() - t0
    config_name = '_'.join(test_name.split('_')[:-1])

    result = {
        'test_name': test_name,
        'config': config_name,
        'live_start': live_start,
        'train_months': train_months,
        'live_months': live_months,
        'n_features': len(valid_features),
        'sharpe': metrics.get('Sharpe'),
        'ann_return': metrics.get('Ann_Return'),
        'volatility': metrics.get('Volatility'),
        'max_drawdown': metrics.get('Max_Drawdown'),
        'hit_rate': metrics.get('Hit_Rate'),
        'mean_ic': metrics.get('Mean_IC'),
        'lo_alpha_ann': lo_a, 'lo_alpha_t': lo_t, 'lo_alpha_p': lo_p,
        'ls_alpha_ann': ls_a, 'ls_alpha_t': ls_t, 'ls_alpha_p': ls_p,
        'elapsed_sec': elapsed,
    }

    # ── MLflow ──
    if MLFLOW_OK:
        try:
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name=test_name):
                mlflow.set_tag('config', config_name)
                mlflow.set_tag('live_start', live_start)
                mlflow.set_tag('regression', REG)
                mlflow.set_tag('alpha_significant',
                               'YES' if lo_p is not None and lo_p < 0.05 else 'no')

                mlflow.log_param('dt', DT)
                mlflow.log_param('live_start', live_start)
                mlflow.log_param('live_months', live_months)
                mlflow.log_param('train_months', train_months)
                mlflow.log_param('n_features', len(valid_features))
                mlflow.log_param('n_long', N_LONG)
                mlflow.log_param('n_short', N_SHORT)
                mlflow.log_param('config_name', config_name)

                for k, v in metrics.items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        mlflow.log_metric(k, v)

                if lo_a is not None:
                    mlflow.log_metric('LO_alpha_annual', lo_a)
                    mlflow.log_metric('LO_alpha_tstat', lo_t)
                    mlflow.log_metric('LO_alpha_pvalue', lo_p)
                if ls_a is not None:
                    mlflow.log_metric('LS_alpha_annual', ls_a)
                    mlflow.log_metric('LS_alpha_tstat', ls_t)
                    mlflow.log_metric('LS_alpha_pvalue', ls_p)

                if alpha_lo is not None:
                    for spec, row in alpha_lo.iterrows():
                        for col, val in row.items():
                            if isinstance(val, (int, float)) and np.isfinite(val):
                                mlflow.log_metric(f'LO_{spec}_{col}', val)

                mlflow.log_metric('elapsed_sec', elapsed)
        except Exception as e:
            print(f"    MLflow: {e}")

    return result


# ══════════════════════════════════════════════════════════
# LOAD DATA ONCE
# ══════════════════════════════════════════════════════════
print("="*70)
print("  LOADING DATA")
print("="*70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
base_panel = base_model._panel.copy()

raw_available = [f for f in RAW_FACTORS if f in base_panel.columns]
print(f"\nRaw factors: {len(raw_available)}")

# Build raw interactions
raw_int_panel = base_panel.copy()
raw_int_panel, raw_int_cols = build_interactions(
    raw_int_panel, raw_available, INTERACT_SIGNALS)
print(f"Raw interactions: {len(raw_int_cols)}")

# Build grouped
grp_panel = base_panel.copy()
grp_panel, grp_cols = build_grouped_factors(grp_panel)
print(f"Groups: {len(grp_cols)} → {grp_cols}")

# Build grouped interactions
grp_int_panel = grp_panel.copy()
grp_int_panel, grp_int_cols = build_interactions(
    grp_int_panel, grp_cols, INTERACT_SIGNALS)
print(f"Grouped interactions: {len(grp_int_cols)}")

CONFIGS = {
    'raw_factors':            (base_panel, raw_available),
    'raw_interactions':       (raw_int_panel, raw_int_cols),
    'grouped_factors':        (grp_panel, grp_cols),
    'grouped_interactions':   (grp_int_panel, grp_int_cols),
}

# ══════════════════════════════════════════════════════════
# RUN ALL TESTS
# ══════════════════════════════════════════════════════════
total = len(CONFIGS) * len(LIVE_START_DATES)
num = 0
all_results = []

print(f"\n{'█'*70}")
print(f"  RUNNING {total} TESTS")
print(f"  Configs: {list(CONFIGS.keys())}")
print(f"  Live starts: {LIVE_START_DATES}")
print(f"{'█'*70}")

for config_name, (panel, features) in CONFIGS.items():
    for ls in LIVE_START_DATES:
        num += 1
        test_name = f"{config_name}_{ls}"
        print(f"\n  [{num}/{total}] {test_name}")

        result = run_single_test(panel, features, ls, test_name)
        if result is not None:
            all_results.append(result)

# ══════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════
print(f"\n\n{'█'*70}")
print(f"  ALL RESULTS (sorted by Sharpe)")
print(f"{'█'*70}\n")

if all_results:
    df = pd.DataFrame(all_results)
    df = df.sort_values('sharpe', ascending=False)

    print(f"  {'Test':<38s} {'Tr':>4s} {'Li':>4s} {'F':>4s} "
          f"{'Sharpe':>7s} {'Ret':>7s} {'DD':>7s} "
          f"{'LO α':>7s} {'t':>6s} {'Sig':>4s}")
    print(f"  {'─'*100}")

    for _, r in df.iterrows():
        sig = "YES" if r.get('lo_alpha_p') is not None and r['lo_alpha_p'] < 0.05 else "no"
        lo_a = f"{r['lo_alpha_ann']:+.1%}" if pd.notna(r.get('lo_alpha_ann')) else "n/a"
        lo_t = f"{r['lo_alpha_t']:+.2f}" if pd.notna(r.get('lo_alpha_t')) else "n/a"
        print(f"  {r['test_name']:<38s} {r['train_months']:>4d} {r['live_months']:>4d} "
              f"{r['n_features']:>4d} {r['sharpe']:>7.3f} "
              f"{r['ann_return']:>6.1%} {r['max_drawdown']:>6.1%} "
              f"{lo_a:>7s} {lo_t:>6s} {sig:>4s}")

    # Summary by config
    print(f"\n  {'═'*80}")
    print(f"  AVERAGE BY CONFIGURATION")
    print(f"  {'═'*80}")

    for cfg in CONFIGS.keys():
        sub = df[df['config'] == cfg]
        if len(sub) == 0:
            continue
        n_sig = (sub['lo_alpha_p'].dropna() < 0.05).sum()
        n_total = len(sub['lo_alpha_p'].dropna())
        print(f"\n  {cfg}")
        print(f"    Tests: {len(sub)}   Significant: {n_sig}/{n_total}")
        print(f"    Sharpe:     {sub['sharpe'].mean():.3f}  "
              f"(range {sub['sharpe'].min():.3f} – {sub['sharpe'].max():.3f})")
        print(f"    Ann.Return: {sub['ann_return'].mean():.1%}  "
              f"(range {sub['ann_return'].min():.1%} – {sub['ann_return'].max():.1%})")
        if n_total > 0:
            print(f"    Avg α:      {sub['lo_alpha_ann'].mean():+.1%}  "
                  f"Avg t:  {sub['lo_alpha_t'].mean():+.2f}")

    # Save
    out_path = "Results/robustness_tests.csv"
    Path("Results").mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\n  Saved to {out_path}")

    if MLFLOW_OK:
        print(f"  MLflow experiment: '{EXPERIMENT_NAME}'")
        print(f"  Run: mlflow server --port 5000")
