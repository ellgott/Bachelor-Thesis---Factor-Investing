"""
Empirisk validering av IG via kontinuerlig regression.

Använder samma datapipeline som FinalTest.py:
    - build_panel() läser CRSP, Compustat, makrodata, VIX/VVIX
    - build_grouped_factors() konstruerar de 8 faktorgrupperna (GRP_*)
    - Faktorerna är tvärsnittligt z-standardiserade per månad inom funktionen
    - Makrofaktorerna behålls i råform (ingen tvärsnittlig standardisering
      eftersom de är gemensamma för alla aktier en given månad)

För varje par (faktorgrupp × makrofaktor) körs regression:
    r_LS,t = α + β · z_macro,t + ε_t

där r_LS,t är månadsvis long-short-avkastning (top 10% minus bot 10%)
sorterad på faktorgruppens värde, och z_macro,t är makrofaktorns
tidsstandardiserade värde.

Multipel-test-korrigering enligt Benjamini-Hochberg (FDR) och Bonferroni.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# Importera datapipelinen från FinalTest
sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent))

from FinalTest import build_panel, build_grouped_factors, FACTOR_GROUPS


# ----------------------------------------------------------------------
# Sökvägar (samma som i FinalTest.py)
# ----------------------------------------------------------------------
CRSP_PATH = "Data/crspv1.csv"
COMP_PATH = "Data/compustatv1.csv"
MACRO_PATH = "Data/macro_features.csv"
VIX_PATH = "Data/vix.csv"
VVIX_PATH = "Data/vvix.csv"
FG_PATH = "Data/fear-greed-index.csv"
SP500_PATH = "Data/sp500_prices_2004_2024.csv"


# ----------------------------------------------------------------------
# Bygg panelen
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

# Framtida 1-månads-avkastning (samma definition som i FinalTest)
panel = panel.sort_values(["stock_id", "date"])
panel["ret_next"] = panel.groupby("stock_id")["ret"].shift(-1)

print(f"\nPanel: {len(panel):,} rader, {panel['stock_id'].nunique():,} aktier")
print(f"Period: {panel['date'].min().date()} till {panel['date'].max().date()}")
print(f"Faktorgrupper: {group_cols}")


# ----------------------------------------------------------------------
# Lista över makro-/sentimentfaktorer
# (samma som FactorModel.MACRO_FACTORS + SENTIMENT_FACTORS i FinalTest)
# ----------------------------------------------------------------------
macro_factors = [
    "inflation_yoy", "rate_change", "term_spread",
    "credit_spread", "ip_growth_yoy", "unemployment_change",
    "VIX", "VVIX", "VVIX_VIX",
]

# Kontrollera vilka som finns i panelen
available_macros = [m for m in macro_factors if m in panel.columns]
missing = [m for m in macro_factors if m not in panel.columns]
if missing:
    print(f"\nVarning: saknade makrofaktorer: {missing}")
print(f"Använder {len(available_macros)} makrofaktorer: {available_macros}")

groups = ["GRP_SIZE", "GRP_REVERSAL", "GRP_LIQUIDITY", "GRP_VALUE",
          "GRP_MOMENTUM", "GRP_QUALITY", "GRP_GROWTH", "GRP_RISK"]
groups = [g for g in groups if g in panel.columns]
print(f"Använder {len(groups)} faktorgrupper: {groups}")


# ----------------------------------------------------------------------
# Long-short-avkastning per månad för varje faktorgrupp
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


print("\nBeräknar long-short-avkastningar per faktorgrupp...")
ls_by_factor = {}
for g in groups:
    ls = long_short_returns(panel, g)
    ls_by_factor[g] = ls
    print(f"  {g}: {len(ls)} månader")


# ----------------------------------------------------------------------
# Regression r_LS,t = α + β · z_macro,t + ε_t
# Makrofaktorn standardiseras över tid (samma princip som FinalTest)
# ----------------------------------------------------------------------
print("\nKör regression för varje par...")
results = []

for s in available_macros:
    monthly_s = panel.groupby("date")[s].first().dropna()
    # Tidsstandardisera (subtrahera medel, dela med std över tid)
    if monthly_s.std() < 1e-10:
        continue
    z_macro = (monthly_s - monthly_s.mean()) / monthly_s.std()

    for g in groups:
        ls = ls_by_factor[g].dropna()
        merged = ls.merge(z_macro.rename("z_macro"),
                          left_on="date", right_index=True)
        if len(merged) < 30:
            continue

        X = sm.add_constant(merged["z_macro"].values)
        y = merged["ls_ret"].values
        model = sm.OLS(y, X).fit()

        results.append({
            "Faktor": g.replace("GRP_", ""),
            "Makrofaktor": s,
            "beta": model.params[1],
            "t_stat": model.tvalues[1],
            "p_värde": model.pvalues[1],
            "R2": model.rsquared,
            "n_obs": len(merged),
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

results_df.to_csv("ig_regression_finaldata.csv", index=False)


# ----------------------------------------------------------------------
# Sammanfattning
# ----------------------------------------------------------------------
n_total = len(results_df)
print("\n" + "=" * 75)
print("KONTINUERLIG REGRESSION MED MULTIPEL-TEST-KORRIGERING")
print("(baserat på FinalTest-datapipelinen)")
print("=" * 75)
print(f"Antal par totalt:                                    {n_total}")
print(f"Förväntat falska positiva under H0 vid α=0.05:       {n_total*0.05:.1f}")
print()
print(f"Signifikanta utan korrigering (p < 0.05):            {results_df['sig_raw'].sum()}")
print(f"Signifikanta efter Bonferroni:                       {results_df['sig_bonferroni'].sum()}")
print(f"Signifikanta efter FDR < 0.05:                       {results_df['sig_fdr_05'].sum()}")
print(f"Signifikanta efter FDR < 0.10:                       {results_df['sig_fdr_10'].sum()}")
print("=" * 75)

# Visa signifikanta par efter FDR 10%
sig = results_df[results_df["sig_fdr_10"]].sort_values("p_värde")
if len(sig) > 0:
    print(f"\nSignifikanta par efter FDR-korrigering (p_fdr < 0.10):")
    print(sig[["Faktor", "Makrofaktor", "beta", "t_stat", "p_värde",
              "p_fdr", "R2"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))

# Top 10 efter rå p
print("\nDe 10 lägsta rå p-värdena:")
top = results_df.nsmallest(10, "p_värde")
print(top[["Faktor", "Makrofaktor", "beta", "t_stat", "p_värde",
          "p_fdr", "p_bonferroni"]].to_string(
    index=False, float_format=lambda v: f"{v:+.4f}"))

print("\nFil sparad: ig_regression_finaldata.csv")
