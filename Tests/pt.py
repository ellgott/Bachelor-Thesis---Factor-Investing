"""
Permutationstest för regimberoende, med korrigering för multipel testning.

Procedur per par (faktor × makrofaktor):
    1. Räkna observerat |Δ| = |r_hög - r_låg|
    2. Permutera regim-labels N=1000 gånger, räkna |Δ| för varje
    3. p-värde = andel permutationer med |Δ_permuterad| >= |Δ_observerad|

Multipel testning:
    Eftersom 72 tester görs förväntas ~3.6 falska positiva vid p < 0.05
    enbart av slump. För att kontrollera detta rapporteras p-värden efter
    två korrigeringar:
        - Bonferroni: strängast, justerad tröskel 0.05/72 = 0.00069
        - Benjamini-Hochberg (FDR): kontrollerar förväntad andel falska
          positiva bland de signifikanta. Standard i moderna empiriska
          studier med många hypoteser.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Groups_Tom

N_PERMUTATIONS = 1000
RNG = np.random.default_rng(seed=42)


# ----------------------------------------------------------------------
# Ladda data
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
# Long-short-avkastningar per månad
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
print("Klart.\n")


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


print(f"Kör permutationstest med {N_PERMUTATIONS} permutationer per par...")
results = []
for s in sentiments:
    monthly_s = df.groupby("date")[s].first().dropna()
    median_s = monthly_s.median()

    for g in groups:
        ls = ls_by_factor[g].dropna()
        merged = ls.merge(monthly_s.rename("sent"), left_on="date", right_index=True)
        if len(merged) < 30:
            continue
        rets = merged["ls_ret"].values
        labels = (merged["sent"].values >= median_s)

        diff, p = permutation_pvalue(rets, labels)
        results.append({"Faktor": g, "Sentiment": s.replace("z_", ""),
                        "Diff_pp": diff * 100, "p_värde": p})

results_df = pd.DataFrame(results)


# ----------------------------------------------------------------------
# Korrigering för multipel testning
# ----------------------------------------------------------------------
pvals = results_df["p_värde"].values

# Bonferroni
_, p_bonf, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")
results_df["p_bonferroni"] = p_bonf

# Benjamini-Hochberg (FDR)
_, p_fdr, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
results_df["p_fdr"] = p_fdr

# Booleanska signifikansflaggor
results_df["sig_raw"] = results_df["p_värde"] < 0.05
results_df["sig_bonferroni"] = results_df["p_bonferroni"] < 0.05
results_df["sig_fdr"] = results_df["p_fdr"] < 0.05

results_df.to_csv("permutation_test.csv", index=False)


# ----------------------------------------------------------------------
# Sammanfattning
# ----------------------------------------------------------------------
n_total = len(results_df)
n_raw = results_df["sig_raw"].sum()
n_bonf = results_df["sig_bonferroni"].sum()
n_fdr = results_df["sig_fdr"].sum()

print("\n" + "=" * 70)
print(f"PERMUTATIONSTEST MED MULTIPEL-TEST-KORRIGERING")
print("=" * 70)
print(f"Antal par totalt:                                    {n_total}")
print(f"Förväntat antal falska positiva under H0 vid α=0.05: {n_total*0.05:.1f}")
print()
print(f"Signifikanta utan korrigering (p < 0.05):           {n_raw}")
print(f"Signifikanta efter Bonferroni (p_bonf < 0.05):      {n_bonf}")
print(f"Signifikanta efter Benjamini-Hochberg FDR < 0.05:   {n_fdr}")
print("=" * 70)

# Visa de signifikanta paren under FDR-korrigering
fdr_significant = results_df[results_df["sig_fdr"]].sort_values("p_värde")
if len(fdr_significant) > 0:
    print("\nSignifikanta par efter FDR-korrigering (p_fdr < 0.05):")
    print(fdr_significant[["Faktor", "Sentiment", "Diff_pp",
                          "p_värde", "p_fdr", "p_bonferroni"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))
else:
    print("\nInga par överlever FDR-korrigering vid 5%-nivå.")

# Top 10 efter rå p
print("\nDe 10 lägsta rå p-värdena:")
top = results_df.nsmallest(10, "p_värde")
print(top[["Faktor", "Sentiment", "Diff_pp",
           "p_värde", "p_fdr", "p_bonferroni"]].to_string(
    index=False, float_format=lambda v: f"{v:+.4f}"))

print("\nFil sparad: permutation_test.csv (med kolumner p_värde, p_fdr, p_bonferroni)")
