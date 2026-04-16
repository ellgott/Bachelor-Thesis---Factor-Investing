"""
BETA extension comparison.

Compares the current best configuration (config 6: 8 grouped interactions only,
72 features) against an extended version with a 9th BETA group containing
MARKNADSRISK (36-month rolling CAPM beta).

Both configs use: ElasticNet, 100 long / 100 short, dt=3, 50/50 split, only
interaction terms (no base factors), tested against official FF factors.

  Config A (baseline): 8 groups × 9 macro signals = 72 interactions
  Config B (extended): 9 groups × 9 macro signals = 81 interactions

Run this AFTER updating FACTOR_GROUPS in factor_analysis.py to include BETA.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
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

INTERACT_SIGNALS = ['VIX', 'VVIX', 'VVIX_VIX',
                    'credit_spread', 'term_spread', 'inflation_yoy',
                    'rate_change', 'ip_growth_yoy', 'unemployment_change']


def build_interactions(panel, base_factors, signals):
    """Build interaction terms between base factors and macro/sentiment signals."""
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


def run_config(name, panel, parametres):
    """Run one configuration and return metrics + alpha tests."""
    print(f"\n{'#'*70}\n  {name}\n  Features: {len(parametres)}\n{'#'*70}")

    model = ExpandingOOSModel()
    model._panel = panel.copy()
    model.dt = DT
    model.parametres = parametres
    model.VIX_FACTORS = []
    model.FRED_PAIRS = []

    model.run_oos(reg_type=REG, val_months=VAL_M,
                  live_months=LIVE_M, rebal_months=REBAL)
    model.build_portfolios(n_long=N_LONG, n_short=N_SHORT, rebal_months=REBAL)

    metrics = model.compute_metrics('live')
    if metrics:
        print(f"\n  Sharpe:       {metrics.get('Sharpe', 0):.3f}")
        print(f"  Ann.Return:   {metrics.get('Ann_Return', 0):.2%}")
        print(f"  Max Drawdown: {metrics.get('Max_Drawdown', 0):.2%}")
        print(f"  Hit Rate:     {metrics.get('Hit_Rate', 0):.1%}")
        print(f"  Mean IC:      {metrics.get('Mean_IC', 0):+.4f}")

    model.plot_cumulative(sp500_path=SP500)
    model.feature_importance(top_n=15)

    print(f"\n  ── Alpha: Long-Only ──")
    alpha_lo = run_alpha_test(model, period='live', use_ls=False, ff_path=FF_PATH)
    print(f"\n  ── Alpha: Long/Short ──")
    alpha_ls = run_alpha_test(model, period='live', use_ls=True, ff_path=FF_PATH)

    return {'name': name, 'metrics': metrics,
            'alpha_lo': alpha_lo, 'alpha_ls': alpha_ls,
            'n_features': len(parametres)}


# ══════════════════════════════════════════════════════════
# LOAD DATA ONCE
# ══════════════════════════════════════════════════════════
print("="*70)
print("  LOADING DATA")
print("="*70)

base_model = ExpandingOOSModel()
base_model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG)
base_model.set_dt(DT)

# Build grouped factors. Since FACTOR_GROUPS now has BETA, this will produce
# GRP_BETA in addition to the 8 original groups — IF MARKNADSRISK exists.
grouped_panel = base_model._panel.copy()
grouped_panel, grouped_cols = build_grouped_factors(grouped_panel)

print(f"\n  Groups created: {grouped_cols}")
print(f"  Total groups: {len(grouped_cols)}")

# Check that BETA group was actually created (requires MARKNADSRISK in data)
if 'GRP_BETA' not in grouped_cols:
    print("\n  WARNING: GRP_BETA not found. MARKNADSRISK may be missing.")
    print("  Check that expanding_oos.py computed the 36-month rolling beta.")
    sys.exit(1)

# Build interactions for all 9 groups
interact_panel, interaction_cols = build_interactions(
    grouped_panel.copy(), grouped_cols, INTERACT_SIGNALS)

print(f"  Interaction terms: {len(interaction_cols)}")

# Baseline (8 groups, exclude BETA and its interactions)
baseline_groups = [g for g in grouped_cols if g != 'GRP_BETA']
baseline_interactions = [c for c in interaction_cols if 'GRP_BETA' not in c]

# Extended (all 9 groups)
extended_interactions = interaction_cols

print(f"\n  Baseline (config A): {len(baseline_interactions)} interactions")
print(f"  Extended (config B): {len(extended_interactions)} interactions")

# ══════════════════════════════════════════════════════════
# CONFIG A: 8 groups, interactions only (current best)
# ══════════════════════════════════════════════════════════
panel_a = interact_panel.copy()
# Drop BETA-related columns so they don't leak in
for col in ['GRP_BETA'] + [c for c in interaction_cols if 'GRP_BETA' in c]:
    if col in panel_a.columns:
        panel_a = panel_a.drop(columns=[col])

result_a = run_config(
    "A. Baseline — 8 groups × 9 signals (72 interactions)",
    panel_a,
    baseline_interactions,
)

# ══════════════════════════════════════════════════════════
# CONFIG B: 9 groups, interactions only (adds BETA)
# ══════════════════════════════════════════════════════════
result_b = run_config(
    "B. Extended — 9 groups × 9 signals (81 interactions, adds BETA)",
    interact_panel.copy(),
    extended_interactions,
)

# ══════════════════════════════════════════════════════════
# COMPARISON
# ══════════════════════════════════════════════════════════
print("\n\n" + "█" * 70)
print("  COMPARISON: BASELINE vs BETA-EXTENDED")
print("█" * 70)

def get_alpha_row(alpha_df, spec='FF5_MOM'):
    if alpha_df is None or spec not in alpha_df.index:
        return None, None, None
    return (alpha_df.loc[spec, 'alpha_annual'],
            alpha_df.loc[spec, 'alpha_tstat'],
            alpha_df.loc[spec, 'alpha_pvalue'])

for label, r in [("A (baseline, 8 groups)", result_a),
                 ("B (extended, 9 groups)", result_b)]:
    m = r['metrics'] or {}
    a_lo, t_lo, p_lo = get_alpha_row(r['alpha_lo'])
    a_ls, t_ls, p_ls = get_alpha_row(r['alpha_ls'])

    print(f"\n  {label}")
    print(f"  {'─'*60}")
    print(f"  Features:       {r['n_features']}")
    print(f"  Sharpe:         {m.get('Sharpe', 0):.3f}")
    print(f"  Ann.Return:     {m.get('Ann_Return', 0):.2%}")
    print(f"  Max Drawdown:   {m.get('Max_Drawdown', 0):.2%}")
    print(f"  Long-Only α:    {a_lo:+.2%}  (t={t_lo:+.2f}, p={p_lo:.3f})"
          if a_lo is not None else "  Long-Only α:    n/a")
    print(f"  Long/Short α:   {a_ls:+.2%}  (t={t_ls:+.2f}, p={p_ls:.3f})"
          if a_ls is not None else "  Long/Short α:   n/a")

# Direct delta
print(f"\n  {'='*60}")
print("  DELTA (Extended − Baseline):")
print(f"  {'='*60}")
ma, mb = result_a['metrics'], result_b['metrics']
a_lo_a, t_lo_a, _ = get_alpha_row(result_a['alpha_lo'])
a_lo_b, t_lo_b, _ = get_alpha_row(result_b['alpha_lo'])

if ma and mb:
    print(f"    Δ Sharpe:          {mb.get('Sharpe', 0) - ma.get('Sharpe', 0):+.3f}")
    print(f"    Δ Ann.Return:      {mb.get('Ann_Return', 0) - ma.get('Ann_Return', 0):+.2%}")
    print(f"    Δ Max Drawdown:    {mb.get('Max_Drawdown', 0) - ma.get('Max_Drawdown', 0):+.2%}")
if a_lo_a is not None and a_lo_b is not None:
    print(f"    Δ Long-Only α:     {a_lo_b - a_lo_a:+.2%}")
    print(f"    Δ t-stat:          {t_lo_b - t_lo_a:+.2f}")

print(f"\n  Interpretation:")
print(f"  - If Sharpe & α increase:   BETA group adds genuine information")
print(f"  - If Sharpe & α decrease:   BETA group adds noise, regularization")
print(f"                              budget competition hurts performance")
print(f"  - If results unchanged:     BETA information already captured by")
print(f"                              existing groups (especially RISK)")
