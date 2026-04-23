import matplotlib
matplotlib.use('Agg')

import sys
import time
import warnings
import gc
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

CRSP    = "Data/crspv1.csv"
COMP    = "Data/compustatv1.csv"
MACRO   = "Data/macro_features.csv"
VIX     = "Data/vix.csv"
VVIX    = "Data/vvix.csv"
FG      = "Data/fear-greed-index.csv"
SP500   = "Data/sp500_prices_2004_2024.csv"
FF_PATH = "Data/ff_factors_official_2004_2024.csv"

EXPERIMENT_NAME = 'Original Robustness SIC All Industries OLS Only'
DATA_START = '2005-01-01'
REBAL = 3
MIN_COVERAGE = 0.30

DT_LIST  = [1, 3, 6, 12]
REG_LIST = ['ols']

INDUSTRY_FILTERS = [
    None,
    "Tech",
    "Financials",
    "Industrials",
    "Consumer",
    "Energy",
    "Materials",
    "Utilities",
    "Pharma_Healthcare",
    "Other",
]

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
    (15, 0,   False, 'LO15'),
    (10, 0,   False, 'LO10'),
    (5,  0,   False, 'LO5'),
    (15, 15,  True,  'LS15'),
    (10, 10,  True,  'LS10'),
    (5,  5,   True,  'LS5'),
]

def map_sic2_to_industry_group(sic2):
    if pd.isna(sic2):
        return None
    try:
        sic2 = int(sic2)
    except (ValueError, TypeError):
        return None
    if sic2 in [13, 29]:
        return "Energy"
    elif sic2 in [10, 12, 14]:
        return "Materials"
    elif 20 <= sic2 <= 23 or sic2 == 27 or 50 <= sic2 <= 59 or 70 <= sic2 <= 72:
        return "Consumer"
    elif sic2 in [28, 38, 80]:
        return "Pharma_Healthcare"
    elif sic2 in [35, 36, 37, 73]:
        return "Tech"
    elif 24 <= sic2 <= 39 or 40 <= sic2 <= 47:
        return "Industrials"
    elif sic2 == 49:
        return "Utilities"
    elif 60 <= sic2 <= 69:
        return "Financials"
    else:
        return "Other"

def add_industry_group(panel):
    panel = panel.copy()
    sic_col = None
    for cand in ['SIC2', 'SICCD', 'sic2', 'siccd']:
        if cand in panel.columns:
            sic_col = cand
            break
    if sic_col is None:
        panel['industry_group'] = None
        return panel
    sic_numeric = pd.to_numeric(panel[sic_col], errors='coerce')
    if sic_col.upper() == 'SICCD':
        panel['SIC2'] = np.floor(sic_numeric / 100.0)
    else:
        panel['SIC2'] = sic_numeric
    panel['industry_group'] = panel['SIC2'].apply(map_sic2_to_industry_group)
    return panel

def build_interactions_on_window(panel, base_factors, signals, train_end_date):
    """
    Memory-safer interaction builder:
    - works on a narrow copy
    - creates interaction columns in one concat
    - stores new numeric columns as float32
    """
    panel = panel.copy()

    fac_z_cols = {}
    for fac in base_factors:
        if fac not in panel.columns:
            continue
        fac_z = f'_fz_{fac}'
        grouped = panel.groupby('date')[fac]
        z = ((panel[fac] - grouped.transform('mean')) / grouped.transform('std'))
        panel[fac_z] = z.replace([np.inf, -np.inf], np.nan).fillna(0).astype('float32')
        fac_z_cols[fac] = fac_z

    train_mask = panel['date'] < train_end_date
    interaction_data = {}
    interaction_cols = []

    for signal in signals:
        if signal not in panel.columns:
            continue

        train_monthly = panel.loc[train_mask].groupby('date')[signal].first()
        ts_mean = train_monthly.mean()
        ts_std = train_monthly.std()
        if ts_std < 1e-10 or pd.isna(ts_std):
            continue

        sig_std = ((panel[signal] - ts_mean) / ts_std).fillna(0).astype('float32')

        for fac, fac_z in fac_z_cols.items():
            name = f'{signal}_x_{fac}'
            interaction_data[name] = (sig_std * panel[fac_z]).astype('float32')
            interaction_cols.append(name)

    if interaction_data:
        interaction_df = pd.DataFrame(interaction_data, index=panel.index)
        panel = pd.concat([panel, interaction_df], axis=1)

    panel.drop(columns=list(fac_z_cols.values()), inplace=True, errors='ignore')
    return panel, interaction_cols

def generate_windows(total_months=240, step_months=12, data_start='2005-01-01'):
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
    """
    Use a narrow, compact panel to avoid copying unnecessary columns.
    """
    base_cols = ['stock_id', 'date', 'ret']
    keep_cols = [c for c in base_cols + list(features) if c in panel.columns]
    keep_cols = list(dict.fromkeys(keep_cols))

    compact = panel.loc[:, keep_cols].copy()

    for c in compact.columns:
        if c in ['stock_id', 'date']:
            continue
        if pd.api.types.is_float_dtype(compact[c]) or pd.api.types.is_integer_dtype(compact[c]):
            compact[c] = pd.to_numeric(compact[c], errors='coerce').astype('float32')

    model = ExpandingOOSModel()
    model._panel = compact
    model.dt = dt
    model._panel['fwd_ret'] = model._panel.groupby('stock_id')['ret'].shift(-dt)

    all_dates = sorted(model._panel['date'].unique())
    if len(all_dates) <= train_months:
        return None, None

    train_end_idx = min(train_months, len(all_dates) - 1)
    train_end_date = all_dates[train_end_idx]
    train_data = model._panel[model._panel['date'] < train_end_date]

    valid = [f for f in features if f in train_data.columns and train_data[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        return None, None

    model.parametres = valid
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    try:
        model.run_oos(reg_type=reg_type, val_months=0, live_months=live_months, rebal_months=REBAL)
    except Exception as e:
        print(f'      run_oos FAIL: {e}')
        return None, None

    return model, valid

def _get_portfolio_rets(model, use_ls=False):
    if 'live' not in model._portfolios:
        return None
    p = model._portfolios['live']
    ret_col = 'ls_ret' if use_ls else 'long_ret'
    if ret_col not in p.columns:
        return None
    rets = pd.to_numeric(p[ret_col], errors='coerce').dropna()
    return rets if len(rets) > 0 else None

def evaluate_portfolio(model, n_long, n_short, use_ls):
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

def median_monthly_stock_count(panel):
    counts = panel.groupby('date')['stock_id'].nunique()
    if len(counts) == 0:
        return 0
    return float(counts.median())

def allowed_portfolios_for_universe(panel):
    med_n = median_monthly_stock_count(panel)
    allowed = []
    for n_long, n_short, use_ls, label in PORTFOLIO_VARIANTS:
        if use_ls:
            if med_n >= (n_long + n_short):
                allowed.append((n_long, n_short, use_ls, label))
        else:
            if med_n >= n_long:
                allowed.append((n_long, n_short, use_ls, label))
    return allowed, med_n

print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
full_panel_all = add_industry_group(base_model._panel.copy())
full_panel_all = full_panel_all[full_panel_all['date'] >= pd.Timestamp(DATA_START)].copy()

all_dates_full = sorted(full_panel_all['date'].unique())
windows_full = generate_windows(total_months=len(all_dates_full), step_months=12, data_start=DATA_START)

all_results = []
t_total = time.time()

for industry_filter in INDUSTRY_FILTERS:
    industry_name = 'FULL_UNIVERSE' if industry_filter is None else industry_filter
    print("\n" + "=" * 70)
    print(f"  INDUSTRY: {industry_name}")
    print("=" * 70)

    panel = full_panel_all.copy()
    if industry_filter is not None:
        panel = panel[panel['industry_group'] == industry_filter].copy()

    if len(panel) == 0 or panel['stock_id'].nunique() == 0:
        print("  No data for this industry — skipped")
        continue

    allowed_ports, med_n = allowed_portfolios_for_universe(panel)
    print(f"  Stocks in filtered universe: {panel['stock_id'].nunique()}")
    print(f"  Median monthly stock count: {med_n:.1f}")
    print(f"  Allowed portfolios: {[p[3] for p in allowed_ports]}")

    if not allowed_ports:
        print("  No viable portfolio sizes for this industry — skipped")
        continue

    raw_available = [f for f in RAW_FACTORS if f in panel.columns]
    grp_panel_base, grp_cols = build_grouped_factors(panel.copy())

    windows = generate_windows(total_months=len(sorted(panel['date'].unique())), step_months=12, data_start=DATA_START)
    fit_num = 0

    for w in windows:
        windowed_raw = filter_panel_to_window(panel, w['start_date'], w['end_date'])
        windowed_grp = filter_panel_to_window(grp_panel_base, w['start_date'], w['end_date'])

        if len(windowed_raw) == 0:
            continue

        w_dates = sorted(windowed_raw['date'].unique())
        if len(w_dates) < max(12, w['train_months'] + 1):
            continue

        window_allowed_ports, window_med_n = allowed_portfolios_for_universe(windowed_raw)
        if not window_allowed_ports:
            continue

        train_end_idx = min(w['train_months'], len(w_dates) - 1)
        train_end_date = w_dates[train_end_idx]

        windowed_raw_int, raw_int_cols = build_interactions_on_window(
            windowed_raw.copy(), raw_available, INTERACT_SIGNALS, train_end_date
        )
        windowed_grp_int, grp_int_cols = build_interactions_on_window(
            windowed_grp.copy(), grp_cols, INTERACT_SIGNALS, train_end_date
        )

        window_configs = {
            'raw_22':                  (windowed_raw, raw_available),
            'raw_interactions_198':    (windowed_raw_int, raw_int_cols),
            'grouped_8':               (windowed_grp, grp_cols),
            'grouped_interactions_72': (windowed_grp_int, grp_int_cols),
        }

        for dt in DT_LIST:
            for config_name, (cfg_panel, features) in window_configs.items():
                for reg in REG_LIST:
                    fit_num += 1
                    model, valid_feats = run_single_fit(
                        cfg_panel, features, dt, reg, w['train_months'], w['live_months']
                    )
                    if model is None:
                        continue

                    for n_long, n_short, use_ls, port_label in window_allowed_ports:
                        port_metrics = evaluate_portfolio(model, n_long, n_short, use_ls)
                        if port_metrics is None:
                            continue

                        result = {
                            'industry_filter': industry_name,
                            'test_name': f"{industry_name}_{config_name}_{reg}_dt{dt}_{w['label']}_{port_label}",
                            'config': config_name,
                            'regression': reg,
                            'dt': dt,
                            'window_years': w['window_years'],
                            'window_idx': w['window_idx'],
                            'window_label': w['label'],
                            'portfolio': port_label,
                            'n_long': n_long,
                            'n_short': n_short,
                            'use_ls': use_ls,
                            'n_features': len(valid_feats),
                            'n_stocks_universe': cfg_panel['stock_id'].nunique(),
                            'median_monthly_stock_count': window_med_n,
                        }
                        result.update(port_metrics)
                        all_results.append(result)

                del model
                gc.collect()

elapsed_total = time.time() - t_total
results_df = pd.DataFrame(all_results)

print("\n" + "█" * 70)
print(f"  COMPLETED: {len(all_results)} versions in {elapsed_total/3600:.1f} hours")
print("█" * 70)

out_dir = Path("Results")
out_dir.mkdir(parents=True, exist_ok=True)
results_path = out_dir / "final_original_sic_all_industries_ols_only.csv"
results_df.to_csv(results_path, index=False)

print(f"Results saved to {results_path}")

if len(results_df) > 0:
    print("\nSummary by industry:")
    summary = (results_df.groupby('industry_filter')
               .agg(
                   versions=('test_name', 'count'),
                   avg_sharpe=('sharpe', 'mean'),
                   avg_ann_return=('ann_return', 'mean'),
                   avg_alpha=('alpha_ann', 'mean'),
               )
               .sort_values('avg_sharpe', ascending=False))
    print(summary.to_string())
