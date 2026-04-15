"""
Full ablation study — 6 model configurations:

  1. Raw 18 factors (no interactions)
  2. Raw 18 factors + interactions (18 × 9 = 162 interactions = 180 total)
  3. Raw interactions ONLY (162 interactions, no base factors)
  4. Grouped 8 factors (no interactions)
  5. Grouped 8 factors + interactions (8 × 9 = 72 interactions = 80 total)
  6. Grouped interactions ONLY (72 interactions, no base groups)

All: ElasticNet, 100 long, 100 short, dt=3, 50/50 split (126/126 months).
Alpha tested against official Fama-French factors.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import build_grouped_factors, run_alpha_test, log_alpha_to_mlflow

# ── Common settings ──
CRSP       = "Data/crspv1.csv"
COMP       = "Data/compustatv1.csv"
MACRO      = "Data/macro_features.csv"
VIX        = "Data/vix.csv"
VVIX       = "Data/vvix.csv"
FG         = "Data/fear-greed-index.csv"
SP500      = "Data/sp500_prices_2004_2024.csv"
FF_PATH    = "Data/ff_factors_official_2004_2024.csv"
DT         = 3
REG        = 'elasticnet'
VAL_M      = 0
LIVE_M     = 126
REBAL      = 3
N_LONG     = 100
N_SHORT    = 100

# The 18 raw factors (matching the grouped factor components + MARGIN)
RAW_18 = [
    'BM', 'EP', 'CFP',                                  # VALUE
    'MOM12_1', 'MOM6_1',                                 # MOMENTUM
    'ROA', 'OP', 'GP', 'MARGIN',                         # QUALITY (now with MARGIN)
    'LOG_MCAP',                                          # SIZE
    'ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC',  # GROWTH
    'REV1',                                              # REVERSAL
    'TURNOVER',                                          # LIQUIDITY
    'LEVERAGE', 'VOL12',                                 # RISK
]

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change']


def build_interactions(panel, base_factors, signals):
    """Build interaction terms between base factors and macro/sentiment signals."""
    interaction_cols = []
    # Pre-compute factor z-scores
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
        sig_z = f'_sz_{signal}'
        panel[sig_z] = panel.groupby('date')[signal].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
        panel[sig_z] = panel[sig_z].fillna(0)

        for fac, fac_z in fac_z_cols.items():
            name = f'{signal}_x_{fac}'
            panel[name] = panel[sig_z] * panel[fac_z]
            interaction_cols.append(name)

        panel.drop(columns=[sig_z], inplace=True)

    # Clean up factor z-score temp columns
    panel.drop(columns=list(fac_z_cols.values()), inplace=True, errors='ignore')
    return panel, interaction_cols


def run_config(name, model, parametres, sp500_path=None):
    """Run a single configuration and return metrics + alpha results."""
    print(f"\n{'#'*70}")
    print(f"  CONFIG: {name}")
    print(f"  Features: {len(parametres)}")
    print(f"{'#'*70}")

    model.parametres = parametres
    model.VIX_FACTORS = []  # Disable built-in interactions
    model.FRED_PAIRS = []

    model.run_oos(reg_type=REG, val_months=VAL_M,
                  live_months=LIVE_M, rebal_months=REBAL)
    model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)

    # Metrics
    metrics = model.compute_metrics('live')
    if metrics:
        print(f"\n{'='*50}")
        print(f"  {name} — LIVE METRICS")
        print(f"{'='*50}")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k:<25s}: {v:.6f}")
            else:
                print(f"  {k:<25s}: {v}")

    # MLflow
    model.log_to_mlflow(experiment_name='Ablation Study',
                        run_name=f'{name}', period='live')

    # Plots
    model.plot_cumulative(sp500_path=sp500_path)
    model.feature_importance(top_n=20)

    # Alpha tests (both long-only and long/short)
    print(f"\n  ── Alpha Test: Long/Short ──")
    results_ls = run_alpha_test(model, period='live', use_ls=True, ff_path=FF_PATH)

    print(f"\n  ── Alpha Test: Long-Only ──")
    results_lo = run_alpha_test(model, period='live', use_ls=False, ff_path=FF_PATH)

    return {
        'name': name,
        'n_features': len(parametres),
        'metrics': metrics,
        'alpha_ls': results_ls,
        'alpha_lo': results_lo,
    }


# ══════════════════════════════════════════════════════════
# LOAD DATA ONCE
# ══════════════════════════════════════════════════════════
print("="*70)
print("  LOADING DATA (shared across all configurations)")
print("="*70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG)
base_model.set_dt(DT)

# Save a clean copy of the panel before any modifications
base_panel = base_model._panel.copy()

# Pre-build grouped factors on a separate copy
grouped_panel = base_panel.copy()
grouped_panel, grouped_cols = build_grouped_factors(grouped_panel)

# Pre-build raw interactions on a separate copy
raw_interact_panel = base_panel.copy()
raw_factors_available = [f for f in RAW_18 if f in raw_interact_panel.columns]
raw_interact_panel, raw_interaction_cols = build_interactions(
    raw_interact_panel, raw_factors_available, INTERACT_SIGNALS)

# Pre-build grouped interactions on the grouped panel
grouped_interact_panel = grouped_panel.copy()
grouped_interact_panel, grp_interaction_cols = build_interactions(
    grouped_interact_panel, grouped_cols, INTERACT_SIGNALS)

print(f"\nRaw factors available: {len(raw_factors_available)}")
print(f"Raw interaction cols: {len(raw_interaction_cols)}")
print(f"Grouped cols: {len(grouped_cols)}")
print(f"Grouped interaction cols: {len(grp_interaction_cols)}")

all_results = []

# ══════════════════════════════════════════════════════════
# CONFIG 1: Raw 18 factors (no interactions)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = base_panel.copy()
model.dt = DT
result = run_config(
    "1. Raw 18 factors",
    model,
    raw_factors_available,
    sp500_path=SP500,
)
all_results.append(result)

# ══════════════════════════════════════════════════════════
# CONFIG 2: Raw 18 factors + interactions (180 total)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = raw_interact_panel.copy()
model.dt = DT
result = run_config(
    "2. Raw 18 + interactions",
    model,
    raw_factors_available + raw_interaction_cols,
    sp500_path=SP500,
)
all_results.append(result)

# ══════════════════════════════════════════════════════════
# CONFIG 3: Raw interactions ONLY (no base factors)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = raw_interact_panel.copy()
model.dt = DT
result = run_config(
    "3. Raw interactions only",
    model,
    raw_interaction_cols,
    sp500_path=SP500,
)
all_results.append(result)

# ══════════════════════════════════════════════════════════
# CONFIG 4: Grouped 8 factors (no interactions)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = grouped_panel.copy()
model.dt = DT
result = run_config(
    "4. Grouped 8 factors",
    model,
    grouped_cols,
    sp500_path=SP500,
)
all_results.append(result)

# ══════════════════════════════════════════════════════════
# CONFIG 5: Grouped 8 factors + interactions (80 total)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = grouped_interact_panel.copy()
model.dt = DT
result = run_config(
    "5. Grouped 8 + interactions",
    model,
    grouped_cols + grp_interaction_cols,
    sp500_path=SP500,
)
all_results.append(result)

# ══════════════════════════════════════════════════════════
# CONFIG 6: Grouped interactions ONLY (no base groups)
# ══════════════════════════════════════════════════════════
model = ExpandingOOSModel()
model._panel = grouped_interact_panel.copy()
model.dt = DT
result = run_config(
    "6. Grouped interactions only",
    model,
    grp_interaction_cols,
    sp500_path=SP500,
)
all_results.append(result)


# ══════════════════════════════════════════════════════════
# FINAL COMPARISON TABLE
# ══════════════════════════════════════════════════════════
print("\n\n" + "█" * 70)
print("  FINAL COMPARISON — ALL 6 CONFIGURATIONS")
print("█" * 70)

# Performance table
print(f"\n{'─'*100}")
print(f"  {'Configuration':<30s} {'Feat':>5s} {'Sharpe':>8s} {'Ann.Ret':>9s} "
      f"{'MaxDD':>8s} {'IC':>8s} {'HitRate':>8s}")
print(f"{'─'*100}")
for r in all_results:
    m = r['metrics'] or {}
    print(f"  {r['name']:<30s} {r['n_features']:>5d} "
          f"{m.get('Sharpe', 0):>8.3f} {m.get('Ann_Return', 0):>8.1%} "
          f"{m.get('Max_Drawdown', 0):>8.1%} {m.get('Mean_IC', 0):>+8.4f} "
          f"{m.get('Hit_Rate', 0):>7.1%}")

# Alpha table
print(f"\n{'─'*100}")
print(f"  {'Configuration':<30s} │ {'L-Only α':>10s} {'t':>6s} {'Sig':>5s} "
      f"│ {'L/S α':>10s} {'t':>6s} {'Sig':>5s}")
print(f"{'─'*100}")
for r in all_results:
    lo = r['alpha_lo']
    ls = r['alpha_ls']

    if lo is not None and 'FF5_MOM' in lo.index:
        lo_a = lo.loc['FF5_MOM', 'alpha_annual']
        lo_t = lo.loc['FF5_MOM', 'alpha_tstat']
        lo_s = 'YES' if lo.loc['FF5_MOM', 'alpha_pvalue'] < 0.05 else 'no'
    else:
        lo_a, lo_t, lo_s = 0, 0, '—'

    if ls is not None and 'FF5_MOM' in ls.index:
        ls_a = ls.loc['FF5_MOM', 'alpha_annual']
        ls_t = ls.loc['FF5_MOM', 'alpha_tstat']
        ls_s = 'YES' if ls.loc['FF5_MOM', 'alpha_pvalue'] < 0.05 else 'no'
    else:
        ls_a, ls_t, ls_s = 0, 0, '—'

    print(f"  {r['name']:<30s} │ {lo_a:>+10.2%} {lo_t:>+6.2f} {lo_s:>5s} "
          f"│ {ls_a:>+10.2%} {ls_t:>+6.2f} {ls_s:>5s}")

print(f"\n{'─'*100}")
print("  Note: Alpha from FF5+MOM specification. Newey-West SEs. Official French factors.")
print(f"{'─'*100}")
