"""
Correlation analysis — diagnostic validation of factor groupings.

Computes average cross-sectional correlations within and between groups
to confirm that:
  - Within-group correlations are high (components measure the same thing)
  - Between-group correlations are low (groups capture distinct dimensions)

This is NOT used to change the groups. It validates the existing design.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel

# ── Settings ──
CRSP  = "Data/crspv1.csv"
COMP  = "Data/compustatv1.csv"
MACRO = "Data/macro_features.csv"
VIX   = "Data/vix.csv"
VVIX  = "Data/vvix.csv"
FG    = "Data/fear-greed-index.csv"
SP500 = "Data/sp500_prices_2004_2024.csv"

# The 20 raw factors and their group assignments
GROUPS = {
    'VALUE':     ['BM', 'EP', 'CFP'],
    'MOMENTUM':  ['MOM12_1', 'MOM6_1'],
    'QUALITY':   ['ROA', 'OP', 'GP', 'MARGIN'],
    'SIZE':      ['LOG_MCAP'],
    'GROWTH':    ['ASSET_GROWTH', 'SALES_GROWTH_YOY', 'GROWTH', 'CAPALLOC'],
    'REVERSAL':  ['REV1'],
    'LIQUIDITY': ['TURNOVER'],
    'RISK':      ['LEVERAGE', 'VOL12', 'MARKNADSRISK', 'FORETAGSRISK'],
}

ALL_FACTORS = [f for factors in GROUPS.values() for f in factors]

# ══════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════
print("="*60)
print("  LOADING DATA")
print("="*60)

model = ExpandingOOSModel()
model.load_data(CRSP, COMP, MACRO, VIX, VVIX, FG, sp500_path=SP500)

panel = model._panel.copy()
available = [f for f in ALL_FACTORS if f in panel.columns]
missing = [f for f in ALL_FACTORS if f not in panel.columns]
if missing:
    print(f"\n  WARNING: Missing factors: {missing}")
print(f"  Available: {len(available)} / {len(ALL_FACTORS)} factors")

# ══════════════════════════════════════════════════════════
# MONTHLY CROSS-SECTIONAL CORRELATIONS
# ══════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("  COMPUTING MONTHLY CROSS-SECTIONAL CORRELATIONS")
print(f"{'='*60}")
print("  (For each month, correlate all factors across stocks,")
print("   then average the correlation matrices over all months)\n")

dates = sorted(panel['date'].unique())
monthly_corrs = []

for dt in dates:
    month = panel[panel['date'] == dt][available].dropna()
    if len(month) < 50:
        continue
    corr = month.corr()
    monthly_corrs.append(corr)

avg_corr = sum(monthly_corrs) / len(monthly_corrs)
print(f"  Averaged over {len(monthly_corrs)} months\n")

# ══════════════════════════════════════════════════════════
# FULL CORRELATION MATRIX
# ══════════════════════════════════════════════════════════
print(f"{'='*60}")
print("  FULL AVERAGE CORRELATION MATRIX")
print(f"{'='*60}\n")

# Print with factor names
header = f"  {'':>14s}" + "".join(f"{f:>10s}" for f in available)
print(header)
print(f"  {'─' * (14 + 10 * len(available))}")
for f1 in available:
    row = f"  {f1:>14s}"
    for f2 in available:
        val = avg_corr.loc[f1, f2]
        if f1 == f2:
            row += f"{'1.00':>10s}"
        elif abs(val) >= 0.3:
            row += f"\033[1m{val:>10.3f}\033[0m"  # bold if |corr| >= 0.3
        else:
            row += f"{val:>10.3f}"
    print(row)

# ══════════════════════════════════════════════════════════
# WITHIN-GROUP CORRELATIONS
# ══════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  WITHIN-GROUP AVERAGE CORRELATIONS")
print(f"{'='*60}")
print("  (High = components measure the same underlying construct)\n")

for group_name, components in GROUPS.items():
    avail_comp = [f for f in components if f in available]
    if len(avail_comp) < 2:
        print(f"  {group_name:<14s}  — single component, no correlation")
        continue

    # Extract sub-matrix and get average off-diagonal
    sub = avg_corr.loc[avail_comp, avail_comp]
    n = len(avail_comp)
    off_diag = []
    for i in range(n):
        for j in range(i+1, n):
            off_diag.append(sub.iloc[i, j])

    mean_corr = np.mean(off_diag)
    min_corr = np.min(off_diag)
    max_corr = np.max(off_diag)

    print(f"  {group_name:<14s}  mean={mean_corr:+.3f}   "
          f"range=[{min_corr:+.3f}, {max_corr:+.3f}]   "
          f"components: {avail_comp}")

    # Print pairwise detail
    for i in range(n):
        for j in range(i+1, n):
            val = sub.iloc[i, j]
            flag = "  ⚠ LOW" if abs(val) < 0.1 else ""
            flag = "  ⚠ NEGATIVE" if val < -0.1 else flag
            print(f"    {avail_comp[i]:>14s} × {avail_comp[j]:<14s} = {val:+.3f}{flag}")

# ══════════════════════════════════════════════════════════
# BETWEEN-GROUP CORRELATIONS
# ══════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  BETWEEN-GROUP AVERAGE CORRELATIONS")
print(f"{'='*60}")
print("  (Low = groups capture distinct dimensions)\n")

group_names = list(GROUPS.keys())
group_avail = {g: [f for f in fs if f in available] for g, fs in GROUPS.items()}

# Header
header = f"  {'':>14s}" + "".join(f"{g:>14s}" for g in group_names)
print(header)
print(f"  {'─' * (14 + 14 * len(group_names))}")

for g1 in group_names:
    row = f"  {g1:>14s}"
    for g2 in group_names:
        if g1 == g2:
            row += f"{'—':>14s}"
        else:
            # Average absolute correlation between all pairs of factors
            # from the two groups
            pairs = []
            for f1 in group_avail[g1]:
                for f2 in group_avail[g2]:
                    pairs.append(avg_corr.loc[f1, f2])
            mean_val = np.mean(pairs)
            marker = " *" if abs(mean_val) >= 0.2 else ""
            row += f"{mean_val:>+12.3f}{marker:2s}"
    print(row)

print(f"\n  * = |corr| ≥ 0.2 (notable cross-group correlation)")

# ══════════════════════════════════════════════════════════
# FACTORS THAT MIGHT BE IN THE WRONG GROUP
# ══════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  DIAGNOSTIC: FACTOR-TO-GROUP AFFINITY")
print(f"{'='*60}")
print("  For each factor, show average correlation with each group.")
print("  If a factor correlates more with another group than its own,")
print("  it might be misplaced (but economic logic takes precedence).\n")

print(f"  {'Factor':>14s} {'Own group':>14s}", end="")
for g in group_names:
    print(f" {g:>10s}", end="")
print(f" {'Best match':>14s}")
print(f"  {'─' * (14 + 14 + 10 * len(group_names) + 14)}")

for group_name, components in GROUPS.items():
    for f in components:
        if f not in available:
            continue
        row = f"  {f:>14s} {group_name:>14s}"

        affinities = {}
        for g, g_factors in GROUPS.items():
            g_avail = [gf for gf in g_factors if gf in available and gf != f]
            if not g_avail:
                affinities[g] = 0.0
                row += f"{'—':>10s}"
            else:
                corrs = [avg_corr.loc[f, gf] for gf in g_avail]
                mean_c = np.mean(corrs)
                affinities[g] = mean_c
                row += f"{mean_c:>+10.3f}"

        best = max(affinities, key=lambda k: abs(affinities[k]))
        flag = " ← MISMATCH" if best != group_name and abs(affinities[best]) > 0.15 else ""
        row += f" {best:>14s}{flag}"
        print(row)

# ══════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  SUMMARY")
print(f"{'='*60}")

within_corrs = []
for group_name, components in GROUPS.items():
    avail_comp = [f for f in components if f in available]
    if len(avail_comp) < 2:
        continue
    sub = avg_corr.loc[avail_comp, avail_comp]
    n = len(avail_comp)
    for i in range(n):
        for j in range(i+1, n):
            within_corrs.append(sub.iloc[i, j])

between_corrs = []
for i, g1 in enumerate(group_names):
    for j, g2 in enumerate(group_names):
        if i >= j:
            continue
        for f1 in group_avail[g1]:
            for f2 in group_avail[g2]:
                between_corrs.append(avg_corr.loc[f1, f2])

print(f"\n  Average within-group correlation:   {np.mean(within_corrs):+.3f}")
print(f"  Average between-group correlation:  {np.mean(between_corrs):+.3f}")
print(f"  Ratio (within / |between|):         "
      f"{abs(np.mean(within_corrs)) / max(abs(np.mean(between_corrs)), 0.001):.1f}x")
print(f"\n  Interpretation:")
print(f"  - Within >> Between: grouping is well-designed")
print(f"  - Within ≈ Between:  grouping adds no value over raw factors")
print(f"  - Any MISMATCH flags above: consider economic justification")
