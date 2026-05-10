"""
Empirisk validering av IG — enklast möjliga form.

För varje faktorgrupp:
    1. Sortera aktier efter faktorns värde varje månad.
    2. Räkna avkastningen för en long-short-portfölj (top 10% minus bot 10%).
    3. Splittra månaderna i HÖG-VIX och LÅG-VIX baserat på medianen.
    4. Räkna genomsnittlig portföljavkastning i varje regim.

Om en faktor genererar olika avkastning i olika regimer är det direkt
empirisk evidens för att FGU:s antagande om konstant samband bryter,
och IG:s interaktioner är motiverade.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Groups_Tom


# ----------------------------------------------------------------------
# Ladda data och bygg faktorgrupper
# ----------------------------------------------------------------------
DATA_FILE = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"
df = pd.read_parquet(DATA_FILE)
df = df.drop_duplicates(subset=["date", "PERMNO"], keep="first")
df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                            format="%Y-%m", errors="coerce")
df = df.dropna(subset=["date", "PERMNO"]).sort_values(["PERMNO", "date"])
df["ret_next"] = df.groupby("PERMNO")["ret_monthly"].shift(-1)

for g in Groups_Tom.all():
    df[g.name] = g.compute(df)

groups = ["SIZE", "REVERSAL", "LIQUIDITY", "VALUE", "MOMENTUM",
          "QUALITY", "GROWTH", "RISK"]


# ----------------------------------------------------------------------
# Definiera regim på VIX-medianen
# ----------------------------------------------------------------------
monthly_vix = df.groupby("date")["z_VIX"].first().dropna()
vix_median = monthly_vix.median()
high_months = set(monthly_vix[monthly_vix >= vix_median].index)
low_months = set(monthly_vix[monthly_vix < vix_median].index)

print(f"Hög-VIX-månader: {len(high_months)}")
print(f"Låg-VIX-månader: {len(low_months)}")


# ----------------------------------------------------------------------
# Long-short top/bottom 10% per faktor och månad
# ----------------------------------------------------------------------
def long_short_returns(df, factor_col):
    """Räknar månadsvis L/S-avkastning för top 10% minus bot 10% sorterade på factor_col."""
    rets = []
    for date, gdf in df.groupby("date"):
        sub = gdf[[factor_col, "ret_next"]].dropna()
        if len(sub) < 30:
            continue
        n = len(sub)
        top_cutoff = sub[factor_col].quantile(0.9)
        bot_cutoff = sub[factor_col].quantile(0.1)
        top_ret = sub[sub[factor_col] >= top_cutoff]["ret_next"].mean()
        bot_ret = sub[sub[factor_col] <= bot_cutoff]["ret_next"].mean()
        rets.append((date, top_ret - bot_ret))
    return pd.DataFrame(rets, columns=["date", "ls_ret"])


# ----------------------------------------------------------------------
# Beräkna genomsnittlig L/S-avkastning per regim för varje faktor
# ----------------------------------------------------------------------
results = []
for g in groups:
    ls = long_short_returns(df, g)
    high_ret = ls[ls["date"].isin(high_months)]["ls_ret"].mean()
    low_ret = ls[ls["date"].isin(low_months)]["ls_ret"].mean()
    diff = high_ret - low_ret
    results.append({"Faktor": g, "Hög VIX": high_ret,
                    "Låg VIX": low_ret, "Skillnad": diff})

results_df = pd.DataFrame(results)
results_df.to_csv("regime_returns.csv", index=False)

print("\n" + "=" * 65)
print("MÅNADSVIS LONG-SHORT AVKASTNING PER REGIM")
print("=" * 65)
print(results_df.to_string(index=False, float_format=lambda v: f"{v*100:+.3f}%"))


# ----------------------------------------------------------------------
# Figur: en stapel per faktor, två stapelfärger per regim
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(groups))
width = 0.38

high_vals = results_df["Hög VIX"].values * 100
low_vals = results_df["Låg VIX"].values * 100

ax.bar(x - width/2, low_vals, width, label="Låg VIX", color="#5b9bd5")
ax.bar(x + width/2, high_vals, width, label="Hög VIX", color="#ed7d31")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(groups, rotation=20, ha="right")
ax.set_ylabel("Månadsvis long-short-avkastning [%]")
ax.set_title("Faktoravkastning i olika VIX-regimer\n"
             "(top 10% minus bottom 10%, splitad på VIX-medianen)")
ax.legend()
plt.tight_layout()
plt.savefig("regime_returns.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Sammanfattning för uppsatsen
# ----------------------------------------------------------------------
mean_abs_diff = results_df["Skillnad"].abs().mean() * 100
max_idx = results_df["Skillnad"].abs().idxmax()
max_factor = results_df.loc[max_idx, "Faktor"]
max_diff = results_df.loc[max_idx, "Skillnad"] * 100

print("\n" + "=" * 65)
print("SAMMANFATTNING")
print("=" * 65)
print(f"Genomsnittlig |skillnad| mellan regimer:  {mean_abs_diff:+.3f}%")
print(f"Faktor med störst regimskillnad:          {max_factor} ({max_diff:+.3f}%)")
print("=" * 65)

print("\nFiler: regime_returns.png, regime_returns.csv")
