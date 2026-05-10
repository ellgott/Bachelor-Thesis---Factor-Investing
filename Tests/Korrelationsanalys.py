"""
Korrelationsanalys — Steg 3 i grupperingsmetodiken.

Två figurer, tre tal. Inget mer.

    Figur 1: Heatmap över de 22 råfaktorerna (med gruppgränser).
    Figur 2: Heatmap över de 8 kompositerna.

    Tal 1: Genomsnittlig |ρ| mellan features (rå vs grupperad).
    Tal 2: Konditionstal för korrelationsmatrisen (rå vs grupperad).
    Tal 3: Max VIF (rå vs grupperad).

Argumentet i uppsatsen blir: kompositerna har lägre ömsesidig korrelation
och bättre konditionerad korrelationsmatris än de råa faktorerna, vilket
ger stabilare regressionskoefficienter.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Groups_Tom


# ----------------------------------------------------------------------
# Ladda data
# ----------------------------------------------------------------------
DATA_FILE = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"

df = pd.read_parquet(DATA_FILE)
df = df.drop_duplicates(subset=["date", "PERMNO"], keep="first")
df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                            format="%Y-%m", errors="coerce")
df = df.dropna(subset=["date", "PERMNO"])

for g in Groups_Tom.all():
    df[g.name] = g.compute(df)

print(f"Loaded {len(df):,} rader, {df['PERMNO'].nunique():,} företag")


# ----------------------------------------------------------------------
# Tids-medelvärderad tvärsnittskorrelation
# ----------------------------------------------------------------------
def time_avg_corr(panel_df, cols, min_obs=30):
    monthly = []
    for _, group in panel_df.groupby("date"):
        sub = group[cols].dropna()
        if len(sub) >= min_obs:
            monthly.append(sub.corr().values)
    return pd.DataFrame(np.nanmean(np.stack(monthly), axis=0),
                        index=cols, columns=cols), len(monthly)


# Råfaktorer ordnade efter grupp
factor_to_group = {
    "z_LOG_MCAP": "SIZE", "z_REV1": "REVERSAL", "z_TURNOVER": "LIQUIDITY",
    "z_BM": "VALUE", "z_EP": "VALUE", "z_CFP": "VALUE",
    "z_MOM12_1": "MOMENTUM", "z_MOM6_1": "MOMENTUM",
    "z_ROA": "QUALITY", "z_ROE": "QUALITY", "z_OP": "QUALITY",
    "z_GP": "QUALITY", "z_MARGIN": "QUALITY",
    "z_ASSET_GROWTH": "GROWTH", "z_SALES_GROWTH_YOY": "GROWTH",
    "z_GROWTH": "GROWTH", "z_CAPALLOC": "GROWTH",
    "z_LEVERAGE": "RISK", "z_SOLIDITY": "RISK", "z_VOL12": "RISK",
    "z_MARKNADSRISK": "RISK", "z_FORETAGSRISK": "RISK",
}
group_order = ["SIZE", "REVERSAL", "LIQUIDITY", "VALUE", "MOMENTUM",
               "QUALITY", "GROWTH", "RISK"]
raw_factors = sorted(factor_to_group.keys(),
                     key=lambda f: (group_order.index(factor_to_group[f]), f))


# ----------------------------------------------------------------------
# Beräkna korrelationer
# ----------------------------------------------------------------------
raw_corr, n_months = time_avg_corr(df, raw_factors)
group_corr, _ = time_avg_corr(df, group_order)
print(f"Använde {n_months} månatliga tvärsnitt\n")


# ----------------------------------------------------------------------
# Tre regressionsmått
# ----------------------------------------------------------------------
def diagnostics(corr):
    n = corr.shape[0]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    mean_abs = np.mean(np.abs(corr.values[upper]))
    eigs = np.linalg.eigvalsh(corr.values)
    cond = eigs.max() / max(eigs.min(), 1e-12)
    max_vif = np.max(np.diag(np.linalg.inv(corr.values)))
    return mean_abs, cond, max_vif


raw_stats = diagnostics(raw_corr)
group_stats = diagnostics(group_corr)


# ----------------------------------------------------------------------
# Figur 1 — råa 22 faktorerna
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

ax.set_title("Korrelationer mellan de 22 råa z-faktorerna")
plt.tight_layout()
plt.savefig("fig1_raw_factors.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Figur 2 — 8 kompositerna
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(group_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, annot=True, fmt=".2f",
            cbar_kws={"label": "ρ"})
ax.set_title("Korrelationer mellan de 8 kompositerna")
plt.tight_layout()
plt.savefig("fig2_groups.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Resultattabell
# ----------------------------------------------------------------------
summary = pd.DataFrame({
    "Mått": ["Genomsnittlig |ρ|", "Konditionstal", "Max VIF"],
    "22 råa faktorer": [f"{raw_stats[0]:.3f}", f"{raw_stats[1]:.1f}", f"{raw_stats[2]:.2f}"],
    "8 kompositer": [f"{group_stats[0]:.3f}", f"{group_stats[1]:.1f}", f"{group_stats[2]:.2f}"],
})
summary.to_csv("summary.csv", index=False)

print("=" * 50)
print(summary.to_string(index=False))
print("=" * 50)

print("\nSkrivna filer: fig1_raw_factors.png, fig2_groups.png, summary.csv")
