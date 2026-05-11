"""
Permutationstest för regimberoende.

Antagande under nollhypotesen H0: regim-labels är slumpmässiga
(makrofaktorn säger inget om long-short-avkastningen).

Procedur per par (faktor × makrofaktor):
    1. Räkna observerat |Δ| = |r_hög - r_låg|
    2. Permutera regim-labels N=1000 gånger, räkna |Δ| för varje
    3. p-värde = andel permutationer med |Δ_permuterad| >= |Δ_observerad|

Output: andel par med p < 0.05, dvs där den observerade skillnaden är
för stor för att förklaras av slump.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Groups_Tom

N_PERMUTATIONS = 1000
RNG = np.random.default_rng(seed=42)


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
# Räkna long-short-avkastningar per månad (en gång per faktor)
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
    """
    ls_returns: array av månadsvisa L/S-avkastningar
    regime_labels: array av samma längd, bool eller 0/1 (hög=1, låg=0)
    Returnerar (observerad_diff, p-värde)
    """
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
        # Matcha datum
        merged = ls.merge(monthly_s.rename("sent"), left_on="date", right_index=True)
        if len(merged) < 30:
            continue
        rets = merged["ls_ret"].values
        labels = (merged["sent"].values >= median_s)

        diff, p = permutation_pvalue(rets, labels)
        results.append({"Faktor": g, "Sentiment": s.replace("z_", ""),
                        "Diff_pp": diff * 100, "p_värde": p})

results_df = pd.DataFrame(results)
results_df.to_csv("permutation_test.csv", index=False)


# ----------------------------------------------------------------------
# Sammanfattning
# ----------------------------------------------------------------------
n_total = len(results_df)
n_sig_05 = (results_df["p_värde"] < 0.05).sum()
n_sig_01 = (results_df["p_värde"] < 0.01).sum()

print("\n" + "=" * 65)
print(f"PERMUTATIONSTEST ({N_PERMUTATIONS} permutationer per par)")
print("=" * 65)
print(f"Antal par totalt:                        {n_total}")
print(f"Par med p < 0.05 (signifikant 5%):      {n_sig_05} av {n_total} "
      f"({100*n_sig_05/n_total:.1f}%)")
print(f"Par med p < 0.01 (signifikant 1%):      {n_sig_01} av {n_total} "
      f"({100*n_sig_01/n_total:.1f}%)")
print(f"Förväntat under H0 (slump) vid 5%:      {n_total * 0.05:.1f}")
print(f"Förväntat under H0 (slump) vid 1%:      {n_total * 0.01:.1f}")
print("=" * 65)

# Visa topp 10 starkaste effekter
print("\nDe 10 mest signifikanta paren:")
top = results_df.nsmallest(10, "p_värde")
print(top.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

print("\nFil sparad: permutation_test.csv")
