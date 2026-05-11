"""
Empirisk validering av IG via regimsplit.

Använder samma datapipeline som FinalTest.py (build_panel + build_grouped_factors).

För varje (faktorgrupp, makrofaktor) par:
    1. Splittra månader i HÖG/LÅG regim baserat på makrofaktorns median.
    2. Räkna long-short-avkastningen (top 10% minus bot 10%) i varje regim.
    3. Skillnaden HÖG - LÅG kvantifierar regimberoendet.
    4. Permutationstest med 1000 permutationer ger p-värde per par.
    5. Multipel-test-korrigering (Bonferroni och Benjamini-Hochberg FDR).

Resultat: 8x9 heatmap över regimskillnader och fullständig signifikanstabell.
"""

import sys
from pathlib import Path

# Lägg projektroten i sökvägen så vi kan importera FinalTest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests

from FinalTest import build_panel, build_grouped_factors


# ----------------------------------------------------------------------
# Inställningar
# ----------------------------------------------------------------------
N_PERMUTATIONS = 10000
RNG = np.random.default_rng(seed=67)

CRSP_PATH = "Data/crspv1.csv"
COMP_PATH = "Data/compustatv1.csv"
MACRO_PATH = "Data/macro_features.csv"
VIX_PATH = "Data/vix.csv"
VVIX_PATH = "Data/vvix.csv"
FG_PATH = "Data/fear-greed-index.csv"
SP500_PATH = "Data/sp500_prices_2004_2024.csv"


# ----------------------------------------------------------------------
# Bygg panelen via FinalTest-pipelinen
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

panel = panel.sort_values(["stock_id", "date"])
panel["ret_next"] = panel.groupby("stock_id")["ret"].shift(-1)

print(f"\nPanel: {len(panel):,} rader, {panel['stock_id'].nunique():,} aktier")
print(f"Period: {panel['date'].min().date()} till {panel['date'].max().date()}")


# ----------------------------------------------------------------------
# Faktorgrupper och makrofaktorer
# ----------------------------------------------------------------------
groups = ["GRP_SIZE", "GRP_REVERSAL", "GRP_LIQUIDITY", "GRP_VALUE",
          "GRP_MOMENTUM", "GRP_QUALITY", "GRP_GROWTH", "GRP_RISK"]
groups = [g for g in groups if g in panel.columns]
group_labels = [g.replace("GRP_", "") for g in groups]

macros = ["VIX", "VVIX", "VVIX_VIX", "credit_spread", "term_spread",
          "inflation_yoy", "rate_change", "ip_growth_yoy", "unemployment_change"]
macros = [m for m in macros if m in panel.columns]

missing = [m for m in ["VIX", "VVIX", "VVIX_VIX", "credit_spread", "term_spread",
                       "inflation_yoy", "rate_change", "ip_growth_yoy",
                       "unemployment_change"] if m not in panel.columns]
if missing:
    print(f"\nVarning: saknade makrofaktorer: {missing}")

print(f"\n{len(groups)} faktorgrupper, {len(macros)} makrofaktorer "
      f"= {len(groups)*len(macros)} par totalt")


# ----------------------------------------------------------------------
# Long-short-avkastning per månad för varje faktor
# (gör detta en gång och återanvänd)
# ----------------------------------------------------------------------
def long_short_returns(panel, factor_col, min_stocks=30):
    rets = []
    for date, gdf in panel.groupby("date"):
        sub = gdf[[factor_col, "ret_next"]].dropna()
        if len(sub) < min_stocks:
            continue
        top = sub[sub[factor_col] >= sub[factor_col].quantile(0.9)]["ret_next"].mean()
        bot = sub[sub[factor_col] <= sub[factor_col].quantile(0.1)]["ret_next"].mean()
        rets.append((date, top - bot))
    return pd.DataFrame(rets, columns=["date", "ls_ret"])


print("\nBeräknar long-short-avkastning per faktor...")
ls_by_factor = {}
for g, label in zip(groups, group_labels):
    ls_by_factor[label] = long_short_returns(panel, g)
    print(f"  {label}: {len(ls_by_factor[label])} månader")


# ----------------------------------------------------------------------
# Permutationstest
# ----------------------------------------------------------------------
def permutation_pvalue(ls_returns, regime_labels, n=N_PERMUTATIONS):
    obs_diff = ls_returns[regime_labels].mean() - ls_returns[~regime_labels].mean()
    obs_abs = abs(obs_diff)
    permuted_diffs = np.empty(n)
    labels = regime_labels.copy()
    for i in range(n):
        RNG.shuffle(labels)
        d = ls_returns[labels].mean() - ls_returns[~labels].mean()
        permuted_diffs[i] = abs(d)
    p = np.mean(permuted_diffs >= obs_abs)
    return obs_diff, p


# ----------------------------------------------------------------------
# Bygg matriser och kör permutationstest för alla par
# ----------------------------------------------------------------------
diff_matrix = pd.DataFrame(index=group_labels, columns=macros, dtype=float)
high_matrix = pd.DataFrame(index=group_labels, columns=macros, dtype=float)
low_matrix = pd.DataFrame(index=group_labels, columns=macros, dtype=float)

results = []

print(f"\nKör permutationstest ({N_PERMUTATIONS} permutationer per par)...")
for s in macros:
    monthly_s = panel.groupby("date")[s].first().dropna()
    median_s = monthly_s.median()
    high_dates = set(monthly_s[monthly_s >= median_s].index)
    low_dates = set(monthly_s[monthly_s < median_s].index)

    for g_label in group_labels:
        ls = ls_by_factor[g_label].dropna()

        # Matcha datum mot makrofaktor
        ls = ls[ls["date"].isin(monthly_s.index)]
        if len(ls) < 30:
            continue

        rets = ls["ls_ret"].values
        labels = ls["date"].isin(high_dates).values

        # Räkna regimskillnaden
        high_ret = rets[labels].mean()
        low_ret = rets[~labels].mean()
        diff = high_ret - low_ret

        diff_matrix.loc[g_label, s] = diff
        high_matrix.loc[g_label, s] = high_ret
        low_matrix.loc[g_label, s] = low_ret

        # Permutationstest
        _, p = permutation_pvalue(rets, labels)

        results.append({
            "Faktor": g_label,
            "Makrofaktor": s,
            "Hög": high_ret,
            "Låg": low_ret,
            "Skillnad": diff,
            "p_värde": p,
        })

results_df = pd.DataFrame(results)


# ----------------------------------------------------------------------
# Multipel-test-korrigering
# ----------------------------------------------------------------------
pvals = results_df["p_värde"].values
_, p_bonf, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")
_, p_fdr, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
results_df["p_fdr"] = p_fdr
results_df["p_bonferroni"] = p_bonf
results_df["sig_raw"] = results_df["p_värde"] < 0.05
results_df["sig_fdr_05"] = results_df["p_fdr"] < 0.05
results_df["sig_fdr_10"] = results_df["p_fdr"] < 0.10
results_df["sig_bonferroni"] = results_df["p_bonferroni"] < 0.05


# ----------------------------------------------------------------------
# Spara CSV
# ----------------------------------------------------------------------
diff_matrix.to_csv("regime_diff_matrix.csv")
high_matrix.to_csv("regime_high_matrix.csv")
low_matrix.to_csv("regime_low_matrix.csv")
results_df.to_csv("regime_permutation_test.csv", index=False)


# ----------------------------------------------------------------------
# Heatmap
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
sentiment_labels = [s.replace("_", " ") for s in macros]
diff_pct = diff_matrix.astype(float) * 100
vmax = np.nanmax(np.abs(diff_pct.values))

sns.heatmap(diff_pct, ax=ax, cmap="RdBu_r", center=0,
            vmin=-vmax, vmax=vmax,
            annot=True, fmt="+.2f", annot_kws={"size": 9},
            xticklabels=sentiment_labels, yticklabels=group_labels,
            cbar_kws={"label": "Skillnad i månadsvis L/S-avkastning [%]"})

ax.set_title("Regimberoende per faktorgrupp och makro-/sentimentfaktor\n"
             "(skillnad i long-short-avkastning mellan hög- och låg-regim)")
ax.set_xlabel("Makro-/sentimentfaktor (regimsplit på medianvärde)")
ax.set_ylabel("Faktorgrupp")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("regime_dependence_all.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Sammanfattning
# ----------------------------------------------------------------------
abs_diff_pct = results_df["Skillnad"].abs().values * 100
mean_abs = abs_diff_pct.mean()
max_abs = abs_diff_pct.max()
n_total = len(results_df)
n_above_03 = (abs_diff_pct > 0.3).sum()
n_above_05 = (abs_diff_pct > 0.5).sum()

sign_flips = sum(1 for _, row in results_df.iterrows()
                 if not np.isnan(row["Hög"]) and not np.isnan(row["Låg"])
                 and row["Hög"] * row["Låg"] < 0)

max_idx = results_df["Skillnad"].abs().idxmax()
max_pair = results_df.loc[max_idx]

print("\n" + "=" * 75)
print("REGIMSPLIT + PERMUTATIONSTEST MED MULTIPEL-TEST-KORRIGERING")
print("(baserat på FinalTest-datapipelinen)")
print("=" * 75)
print(f"Antal par totalt:                          {n_total}")
print(f"Genomsnittlig |skillnad|:                  {mean_abs:.3f} % per månad")
print(f"Maximal |skillnad|:                        {max_abs:.3f} % per månad")
print(f"Par med |skillnad| > 0.3 %:                {n_above_03} av {n_total}")
print(f"Par med |skillnad| > 0.5 %:                {n_above_05} av {n_total}")
print(f"Par där faktorn byter tecken:              {sign_flips} av {n_total}")
print(f"Starkaste regimberoende: {max_pair['Faktor']} x {max_pair['Makrofaktor']} "
      f"({max_pair['Skillnad']*100:+.2f} %)")
print()
print(f"Förväntat falska positiva under H0 vid α=0.05:  {n_total*0.05:.1f}")
print(f"Signifikanta utan korrigering (p < 0.05):       {results_df['sig_raw'].sum()}")
print(f"Signifikanta efter Bonferroni:                  {results_df['sig_bonferroni'].sum()}")
print(f"Signifikanta efter FDR < 0.05:                  {results_df['sig_fdr_05'].sum()}")
print(f"Signifikanta efter FDR < 0.10:                  {results_df['sig_fdr_10'].sum()}")
print("=" * 75)

# Topp signifikanta par efter FDR < 0.05
sig = results_df[results_df["sig_fdr_05"]].sort_values("p_värde")
if len(sig) > 0:
    print(f"\nSignifikanta par efter FDR < 0.05:")
    print(sig[["Faktor", "Makrofaktor", "Skillnad",
              "p_värde", "p_fdr", "p_bonferroni"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))

print("\nFiler: regime_dependence_all.png, regime_diff_matrix.csv, "
      "regime_permutation_test.csv")
