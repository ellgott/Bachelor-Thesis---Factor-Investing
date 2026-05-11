"""
Regimberoende via kontinuerlig regression.

Istället för att splitta månader på medianen och jämföra medelvärden,
regresserar vi månadsvis long-short-avkastning på makrofaktorns
z-standardiserade värde:

    r_LS,t = α + β · z_macro,t + ε_t

H0: β = 0 (makrofaktorn säger inget om long-short-avkastningen).

Fördel mot mediansplit:
    - Behåller all information om makrofaktorns variation
    - Direkt motsvarighet till IG:s interaktionstermer i regressionen
    - Statistisk power väsentligt högre

p-värden härleds från standard OLS-statistik. Multipel-test-korrigering
appliceras enligt Benjamini-Hochberg (FDR) och Bonferroni.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Groups_Tom


# ----------------------------------------------------------------------
# Ladda data (samma som tidigare)
# ----------------------------------------------------------------------
DATA_FILE = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"
df = pd.read_parquet(DATA_FILE)
df = df.drop_duplicates(subset=["date", "PERMNO"], keep="first")
df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                            format="%Y-%m", errors="coerce")
df = df.dropna(subset=["date", "PERMNO"]).sort_values(["PERMNO", "date"])
df["ret_next"] = df.groupby("PERMNO")["ret_monthly"].shift(-1)

df["VVIX_VIX"] = np.where(
    (df["VIX"].notna()) & (df["VIX"] != 0),
    df["VVIX"] / df["VIX"], np.nan)
df["z_VVIX_VIX"] = df.groupby("date")["VVIX_VIX"].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.nan)

for g in Groups_Tom.all():
    df[g.name] = g.compute(df)

groups = ["SIZE", "REVERSAL", "LIQUIDITY", "VALUE", "MOMENTUM",
          "QUALITY", "GROWTH", "RISK"]
sentiments = ["z_VIX", "z_VVIX", "z_VVIX_VIX", "z_credit_spread",
              "z_term_spread", "z_inflation_yoy", "z_rate_change",
              "z_ip_growth_yoy", "z_unemployment_change"]


# ----------------------------------------------------------------------
# Long-short-avkastningar per månad (samma som tidigare)
# ----------------------------------------------------------------------
def long_short_returns(df, factor_col):
    rets = []
    for date, gdf in df.groupby("date"):
        sub = gdf[[factor_col, "ret_next"]].dropna()
        if len(sub) < 30:
            continue
        top = sub[sub[factor_col] >= sub[factor_col].quantile(0.9)]["ret_next"].mean()
        bot = sub[sub[factor_col] <= sub[factor_col].quantile(0.1)]["ret_next"].mean()
        rets.append((date, top - bot))
    return pd.DataFrame(rets, columns=["date", "ls_ret"])


print("Beräknar long-short-avkastningar...")
ls_by_factor = {g: long_short_returns(df, g) for g in groups}


# ----------------------------------------------------------------------
# Kontinuerlig regression: r_LS = α + β · z_macro + ε
# ----------------------------------------------------------------------
print("\nKör regression för varje par...")
results = []
for s in sentiments:
    monthly_s = df.groupby("date")[s].first().dropna()

    for g in groups:
        ls = ls_by_factor[g].dropna()
        merged = ls.merge(monthly_s.rename("z_macro"), left_on="date", right_index=True)
        if len(merged) < 30:
            continue

        X = sm.add_constant(merged["z_macro"].values)
        y = merged["ls_ret"].values
        model = sm.OLS(y, X).fit()

        beta = model.params[1]
        p_value = model.pvalues[1]
        t_stat = model.tvalues[1]
        r_squared = model.rsquared
        n_obs = len(merged)

        results.append({
            "Faktor": g,
            "Sentiment": s.replace("z_", ""),
            "beta": beta,
            "t_stat": t_stat,
            "p_värde": p_value,
            "R2": r_squared,
            "n_obs": n_obs,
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

results_df.to_csv("continuous_regression_test.csv", index=False)


# ----------------------------------------------------------------------
# Sammanfattning
# ----------------------------------------------------------------------
n_total = len(results_df)
print("\n" + "=" * 70)
print("KONTINUERLIG REGRESSION + MULTIPEL-TEST-KORRIGERING")
print("=" * 70)
print(f"Antal par totalt:                                    {n_total}")
print(f"Förväntat falska positiva under H0 vid α=0.05:       {n_total*0.05:.1f}")
print()
print(f"Signifikanta utan korrigering (p < 0.05):            {results_df['sig_raw'].sum()}")
print(f"Signifikanta efter Bonferroni:                       {results_df['sig_bonferroni'].sum()}")
print(f"Signifikanta efter FDR < 0.05:                       {results_df['sig_fdr_05'].sum()}")
print(f"Signifikanta efter FDR < 0.10:                       {results_df['sig_fdr_10'].sum()}")
print("=" * 70)

# Visa signifikanta par efter FDR 10%
sig = results_df[results_df["sig_fdr_10"]].sort_values("p_värde")
if len(sig) > 0:
    print(f"\nSignifikanta par efter FDR-korrigering (p_fdr < 0.10):")
    print(sig[["Faktor", "Sentiment", "beta", "t_stat", "p_värde",
              "p_fdr", "R2"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))

# Topp 10 efter rå p
print("\nDe 10 lägsta rå p-värdena:")
top = results_df.nsmallest(10, "p_värde")
print(top[["Faktor", "Sentiment", "beta", "t_stat", "p_värde",
          "p_fdr", "p_bonferroni"]].to_string(
    index=False, float_format=lambda v: f"{v:+.4f}"))

print("\nFil sparad: continuous_regression_test.csv")
