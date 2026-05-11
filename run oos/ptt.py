"""
Korrelationsanalys - Steg 3 i grupperingsmetodiken.

Använder samma datapipeline som FinalTest.py.

Två figurer, tre tal. Inget mer.

    Figur 1: Heatmap över de 22 råfaktorerna (med gruppgränser).
    Figur 2: Heatmap över de 8 kompositerna.

    Tal 1: Genomsnittlig |ρ| mellan features (rå vs grupperad).
    Tal 2: Konditionstal för korrelationsmatrisen (rå vs grupperad).
    Tal 3: Max VIF (rå vs grupperad).

Argumentet i uppsatsen: kompositerna har lägre ömsesidig korrelation och
bättre konditionerad korrelationsmatris än de råa faktorerna, vilket
ger stabilare regressionskoefficienter.
"""

import sys
from pathlib import Path

# Lägg projektroten i sökvägen så vi kan importera FinalTest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from FinalTest import build_panel, build_grouped_factors


# ----------------------------------------------------------------------
# Sökvägar (samma som FinalTest)
# ----------------------------------------------------------------------
CRSP_PATH = "Data/crspv1.csv"
COMP_PATH = "Data/compustatv1.csv"
MACRO_PATH = "Data/macro_features.csv"
VIX_PATH = "Data/vix.csv"
VVIX_PATH = "Data/vvix.csv"
FG_PATH = "Data/fear-greed-index.csv"
SP500_PATH = "Data/sp500_prices_2004_2024.csv"


# ----------------------------------------------------------------------
# Bygg panel
# ----------------------------------------------------------------------
print("Bygger panel via FinalTest.build_panel()...")
panel = build_panel(
    crsp_path=CRSP_PATH,
    compustat_path=COMP_PATH,
    macro_path=MACRO_PATH,
    vix_path=VIX_PATH,
    vvix_path=VVIX_PATH,
    fg_path=FG_PATH,
    sp500_path=SP500_PATH,
)

print("\nBygger faktorgrupper...")
panel, group_cols = build_grouped_factors(panel)

print(f"\nPanel: {len(panel):,} rader, {panel['stock_id'].nunique():,} aktier")


# ----------------------------------------------------------------------
# Råfaktorer ordnade efter grupp (utan z-prefix, eftersom FinalTest
# har dem i råform; vi z-standardiserar i time_avg_corr nedan)
# ----------------------------------------------------------------------
factor_to_group = {
    "LOG_MCAP": "SIZE", "REV1": "REVERSAL", "TURNOVER": "LIQUIDITY",
    "BM": "VALUE", "EP": "VALUE", "CFP": "VALUE",
    "MOM12_1": "MOMENTUM", "MOM6_1": "MOMENTUM",
    "ROA": "QUALITY", "ROE": "QUALITY", "OP": "QUALITY",
    "GP": "QUALITY", "MARGIN": "QUALITY",
    "ASSET_GROWTH": "GROWTH", "SALES_GROWTH_YOY": "GROWTH",
    "GROWTH": "GROWTH", "CAPALLOC": "GROWTH",
    "LEVERAGE": "RISK", "SOLIDITY": "RISK", "VOL12": "RISK",
    "MARKNADSRISK": "RISK", "FORETAGSRISK": "RISK",
}
group_order = ["SIZE", "REVERSAL", "LIQUIDITY", "VALUE", "MOMENTUM",
               "QUALITY", "GROWTH", "RISK"]
group_columns = [f"GRP_{g}" for g in group_order]

raw_factors = sorted(factor_to_group.keys(),
                     key=lambda f: (group_order.index(factor_to_group[f]), f))

# Filtrera till de som faktiskt finns i panelen
raw_factors = [f for f in raw_factors if f in panel.columns]
group_columns = [g for g in group_columns if g in panel.columns]

missing_raw = [f for f in factor_to_group if f not in panel.columns]
if missing_raw:
    print(f"Varning: saknade råfaktorer: {missing_raw}")


# ----------------------------------------------------------------------
# Tids-medelvärderad tvärsnittskorrelation
# Eftersom FinalTest har faktorer i råform z-standardiserar vi
# tvärsnittligt per månad innan korrelationen räknas.
# ----------------------------------------------------------------------
def time_avg_corr(panel_df, cols, min_obs=30):
    monthly = []
    for _, group_df in panel_df.groupby("date"):
        sub = group_df[cols].copy()
        # Z-standardisera tvärsnittligt
        sub = (sub - sub.mean()) / sub.std()
        sub = sub.dropna()
        if len(sub) >= min_obs:
            monthly.append(sub.corr().values)
    return pd.DataFrame(np.nanmean(np.stack(monthly), axis=0),
                        index=cols, columns=cols), len(monthly)


# ----------------------------------------------------------------------
# Beräkna korrelationer
# ----------------------------------------------------------------------
print(f"\nBeräknar korrelationer för {len(raw_factors)} råa faktorer...")
raw_corr, n_months_raw = time_avg_corr(panel, raw_factors)
print(f"  Använde {n_months_raw} månatliga tvärsnitt")

print(f"Beräknar korrelationer för {len(group_columns)} kompositer...")
group_corr, n_months_grp = time_avg_corr(panel, group_columns)
# Byt etiketter från GRP_X till X för läsbarhet
group_corr.index = [g.replace("GRP_", "") for g in group_corr.index]
group_corr.columns = [g.replace("GRP_", "") for g in group_corr.columns]
print(f"  Använde {n_months_grp} månatliga tvärsnitt\n")


# ----------------------------------------------------------------------
# Tre regressionsmått
# ----------------------------------------------------------------------
def diagnostics(corr):
    n = corr.shape[0]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    mean_abs = np.mean(np.abs(corr.values[upper]))
    eigs = np.linalg.eigvalsh(corr.values)
    cond = eigs.max() / max(eigs.min(), 1e-12)
    try:
        max_vif = np.max(np.diag(np.linalg.inv(corr.values)))
    except np.linalg.LinAlgError:
        max_vif = np.inf
    return mean_abs, cond, max_vif


raw_stats = diagnostics(raw_corr)
group_stats = diagnostics(group_corr)


# ----------------------------------------------------------------------
# Figur 1 - råa 22 faktorerna
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(raw_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, annot=True, fmt=".2f", annot_kws={"size": 6},
            cbar_kws={"label": "ρ"})

# Gruppgränser
sizes = [sum(1 for f in raw_factors if factor_to_group[f] == g)
         for g in group_order]
for b in np.cumsum(sizes)[:-1]:
    ax.axhline(b, color="black", linewidth=1.5)
    ax.axvline(b, color="black", linewidth=1.5)

ax.set_title(f"Korrelationer mellan de {len(raw_factors)} råa faktorerna")
plt.tight_layout()
plt.savefig("fig1_raw_factors.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Figur 2 - kompositerna
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(group_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, annot=True, fmt=".2f",
            cbar_kws={"label": "ρ"})
ax.set_title(f"Korrelationer mellan de {len(group_columns)} kompositerna")
plt.tight_layout()
plt.savefig("fig2_groups.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Resultattabell
# ----------------------------------------------------------------------
summary = pd.DataFrame({
    "Mått": ["Genomsnittlig |ρ|", "Konditionstal", "Max VIF"],
    f"{len(raw_factors)} råa faktorer": [
        f"{raw_stats[0]:.3f}", f"{raw_stats[1]:.1f}", f"{raw_stats[2]:.2f}"
    ],
    f"{len(group_columns)} kompositer": [
        f"{group_stats[0]:.3f}", f"{group_stats[1]:.1f}", f"{group_stats[2]:.2f}"
    ],
})
summary.to_csv("summary.csv", index=False)

raw_corr.to_csv("correlation_raw_factors.csv")
group_corr.to_csv("correlation_groups.csv")

print("=" * 60)
print(summary.to_string(index=False))
print("=" * 60)

print("\nSkrivna filer:")
print("  fig1_raw_factors.png")
print("  fig2_groups.png")
print("  summary.csv")
print("  correlation_raw_factors.csv")
print("  correlation_groups.csv")
