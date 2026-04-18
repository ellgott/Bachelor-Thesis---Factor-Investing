"""
Config 6 only — Grouped interactions (72 features), no base factors.

This is the final specification selected after the full ablation study.
Runs once, prints full diagnostics, and displays:
  - Top 10 and bottom 10 stocks by predicted return (most recent month)
  - Predicted vs actual return time series for a specific stock (default: AAPL)
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import build_grouped_factors, run_alpha_test

# ── Settings ──
CRSP    = "Data/crspv1.csv"
COMP    = "Data/compustatv1.csv"
MACRO   = "Data/macro_features.csv"
VIX     = "Data/vix.csv"
VVIX    = "Data/vvix.csv"
FG      = "Data/fear-greed-index.csv"
SP500   = "Data/sp500_prices_2004_2024.csv"
FF_PATH = "Data/ff_factors_official_2004_2024.csv"

DT       = 3
REG      = 'elasticnet'
VAL_M    = 0
LIVE_M   = 126
REBAL    = 3
N_LONG   = 100
N_SHORT  = 100

# Which ticker to show predicted vs actual for
TICKER_TO_INSPECT = 'AAPL'

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change',
                    'FG']


def build_interactions(panel, base_factors, signals):
    """Build interaction terms between base factors and macro/sentiment signals.
    
    Base factors are z-scored cross-sectionally per month (they vary across stocks).
    Macro signals are standardized over TIME (they are constant within a month,
    so cross-sectional z-scoring would give zero).
    """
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


# ══════════════════════════════════════════════════════════
# LOAD DATA AND BUILD PANEL
# ══════════════════════════════════════════════════════════
print("="*70)
print("  LOADING DATA")
print("="*70)

model = ExpandingOOSModel()
model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)
model.set_dt(DT)

# Build grouped factors (8 groups)
panel = model._panel.copy()
panel, grouped_cols = build_grouped_factors(panel)

# Build interactions (72 features: 8 groups × 9 macro signals)
panel, interaction_cols = build_interactions(panel, grouped_cols, INTERACT_SIGNALS)

print(f"\nGroups:       {len(grouped_cols)} → {grouped_cols}")
print(f"Interactions: {len(interaction_cols)}")

# ══════════════════════════════════════════════════════════
# RUN CONFIG 6: GROUPED INTERACTIONS ONLY
# ══════════════════════════════════════════════════════════
print(f"\n{'#'*70}")
print(f"  CONFIG 6: Grouped interactions only ({len(interaction_cols)} features)")
print(f"{'#'*70}")

model._panel = panel
model.parametres = interaction_cols
model.VIX_FACTORS = []  # Disable built-in interactions
model.FRED_PAIRS = []

model.run_oos(reg_type=REG, val_months=VAL_M,
              live_months=LIVE_M, rebal_months=REBAL)
model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)

# Metrics
metrics = model.compute_metrics('live')
if metrics:
    print(f"\n{'='*50}")
    print(f"  LIVE METRICS")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25s}: {v:.6f}")
        else:
            print(f"  {k:<25s}: {v}")

# Plots and feature importance
try:
    model.plot_cumulative(sp500_path=SP500)
except TypeError:
    model.plot_cumulative()
model.feature_importance(top_n=20)

# Alpha tests
print(f"\n  ── Alpha Test: Long-Only ──")
run_alpha_test(model, period='live', use_ls=False, ff_path=FF_PATH)

print(f"\n  ── Alpha Test: Long/Short ──")
run_alpha_test(model, period='live', use_ls=True, ff_path=FF_PATH)


# ══════════════════════════════════════════════════════════
# TOP 20 / BOTTOM 20 — MOST RECENT MONTH + LAST 12 MONTHS
# ══════════════════════════════════════════════════════════

oos_df = model._oos_results.get('live')
if oos_df is not None and len(oos_df) > 0:

    # Join ticker info from the original panel
    meta_cols = [c for c in ['TICKER', 'COMNAM'] if c in model._panel.columns]
    if meta_cols:
        meta = (model._panel[['stock_id', 'date'] + meta_cols]
                .drop_duplicates(subset=['stock_id', 'date'], keep='last'))
        oos_with_meta = oos_df.merge(meta, on=['stock_id', 'date'], how='left')
    else:
        oos_with_meta = oos_df.copy()

    def print_top_bottom(df_month, date_label, n=20):
        """Print top N and bottom N stocks for a given month."""
        top = df_month.nlargest(n, 'pred_ret').copy()
        bot = df_month.nsmallest(n, 'pred_ret').copy()

        print(f"\n  {'═'*75}")
        print(f"  {date_label}   |   Universe: {len(df_month)} stocks")
        print(f"  {'═'*75}")

        print(f"\n  TOP {n} — Highest predicted 3-month return (LONG candidates)")
        print(f"  {'─'*70}")
        print(f"  {'#':>3} {'Ticker':<8} {'Company':<30} {'Pred.Ret':>10} {'Actual':>10}")
        print(f"  {'─'*70}")
        for i, (_, row) in enumerate(top.iterrows(), 1):
            ticker = row.get('TICKER', '—') or '—'
            name = str(row.get('COMNAM', ''))[:28] if 'COMNAM' in row.index else ''
            actual = f"{row['actual_ret']:+.2%}" if pd.notna(row.get('actual_ret')) else '  n/a'
            print(f"  {i:>3} {ticker:<8} {name:<30} {row['pred_ret']:>+9.2%} {actual:>10}")

        print(f"\n  BOTTOM {n} — Lowest predicted 3-month return (SHORT candidates)")
        print(f"  {'─'*70}")
        print(f"  {'#':>3} {'Ticker':<8} {'Company':<30} {'Pred.Ret':>10} {'Actual':>10}")
        print(f"  {'─'*70}")
        for i, (_, row) in enumerate(bot.iterrows(), 1):
            ticker = row.get('TICKER', '—') or '—'
            name = str(row.get('COMNAM', ''))[:28] if 'COMNAM' in row.index else ''
            actual = f"{row['actual_ret']:+.2%}" if pd.notna(row.get('actual_ret')) else '  n/a'
            print(f"  {i:>3} {ticker:<8} {name:<30} {row['pred_ret']:>+9.2%} {actual:>10}")

    # Get last 12 months of predictions
    all_dates = sorted(oos_with_meta['date'].unique())
    last_12_dates = all_dates[-12:]

    print(f"\n\n{'█'*75}")
    print(f"  TOP 20 / BOTTOM 20 PREDICTED STOCKS — LAST 12 MONTHS")
    print(f"{'█'*75}")

    for dt in last_12_dates:
        month_df = oos_with_meta[oos_with_meta['date'] == dt].copy()
        if len(month_df) < 20:
            continue
        print_top_bottom(month_df, f"{pd.Timestamp(dt):%Y-%m}", n=20)


# ══════════════════════════════════════════════════════════
# PREDICTED VS ACTUAL TIME SERIES FOR SPECIFIC STOCK
# ══════════════════════════════════════════════════════════
print(f"\n\n{'='*70}")
print(f"  PREDICTED vs ACTUAL RETURNS — {TICKER_TO_INSPECT}")
print(f"{'='*70}")

if oos_df is not None and 'TICKER' in model._panel.columns:
    # Find stock_id for the chosen ticker
    ticker_map = (model._panel[['stock_id', 'TICKER']]
                  .dropna()
                  .drop_duplicates(subset=['TICKER'], keep='last'))
    match = ticker_map[ticker_map['TICKER'] == TICKER_TO_INSPECT]

    if len(match) == 0:
        print(f"  Ticker '{TICKER_TO_INSPECT}' not found in panel.")
        print(f"  Available tickers (first 20): "
              f"{list(ticker_map['TICKER'].dropna().head(20))}")
    else:
        stock_id = match['stock_id'].iloc[0]
        stock_series = (oos_df[oos_df['stock_id'] == stock_id]
                        .sort_values('date').reset_index(drop=True))

        if len(stock_series) == 0:
            print(f"  No predictions found for {TICKER_TO_INSPECT}")
        else:
            print(f"\n  Stock ID: {stock_id}")
            print(f"  Predictions: {len(stock_series)} months")
            print(f"  Period:      {stock_series['date'].min():%Y-%m} to "
                  f"{stock_series['date'].max():%Y-%m}\n")

            # Summary stats
            valid = stock_series.dropna(subset=['pred_ret', 'actual_ret'])
            if len(valid) > 0:
                ic = valid['pred_ret'].corr(valid['actual_ret'])
                pred_mean = valid['pred_ret'].mean()
                actual_mean = valid['actual_ret'].mean()
                hit_rate = (np.sign(valid['pred_ret']) == np.sign(valid['actual_ret'])).mean()

                print(f"  Mean predicted:    {pred_mean:+.2%}")
                print(f"  Mean actual:       {actual_mean:+.2%}")
                print(f"  Correlation:       {ic:+.4f}")
                print(f"  Directional accuracy (sign match): {hit_rate:.1%}\n")

            # Print every row
            print(f"  {'Date':<10} {'Predicted':>10} {'Actual':>10} {'Error':>10}")
            print(f"  {'─'*45}")
            for _, row in stock_series.iterrows():
                d = pd.Timestamp(row['date']).strftime('%Y-%m')
                p = f"{row['pred_ret']:+.2%}" if pd.notna(row['pred_ret']) else '  n/a'
                a = f"{row['actual_ret']:+.2%}" if pd.notna(row['actual_ret']) else '  n/a'
                if pd.notna(row['pred_ret']) and pd.notna(row['actual_ret']):
                    err = f"{row['pred_ret'] - row['actual_ret']:+.2%}"
                else:
                    err = '  n/a'
                print(f"  {d:<10} {p:>10} {a:>10} {err:>10}")

            # Plot predicted vs actual
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(12, 5))
                ax.plot(stock_series['date'], stock_series['pred_ret'],
                        label='Predicted', lw=1.5, marker='o', markersize=3)
                ax.plot(stock_series['date'], stock_series['actual_ret'],
                        label='Actual', lw=1.5, marker='s', markersize=3, alpha=0.7)
                ax.axhline(0, color='gray', lw=0.5)
                ax.set_title(f'{TICKER_TO_INSPECT}: Predicted vs Actual 3-month Return')
                ax.set_ylabel('Return')
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                plt.show()
            except Exception as e:
                print(f"  Plot skipped: {e}")
else:
    print(f"  TICKER column not available in panel — cannot inspect stocks")
