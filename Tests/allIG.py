"""
Empirisk validering av IG — generaliserad till alla 9 makro-/sentimentvariabler.

För varje (faktorgrupp, makrovariabel) par:
    1. Splittra månader i HÖG/LÅG regim baserat på makrovariabelns median.
    2. Räkna long-short-avkastningen (top 10% minus bot 10%) i varje regim.
    3. Skillnaden HÖG − LÅG kvantifierar regimberoendet.

Resultat: 8x9 heatmap som visar var regimberoendet finns. Stora absolut-
värden (oavsett tecken) är empiriskt stöd för IG:s interaktionstermer.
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
df = df.dropna(subset=["date", "PERMNO"]).sort_values(["PERMNO", "date"])
df["ret_next"] = df.groupby("PERMNO")["ret_monthly"].shift(-1)

# Bygg VVIX/VIX-ratio och dess z-version (samma logik som class_V3.py)
df["VVIX_VIX"] = np.where(
    (df["VIX"].notna()) & (df["VIX"] != 0),
    df["VVIX"] / df["VIX"],
    np.nan
)
df["z_VVIX_VIX"] = df.groupby("date")["VVIX_VIX"].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.nan
)

for g in Groups_Tom.all():
    df[g.name] = g.compute(df)

groups = ["SIZE", "REVERSAL", "LIQUIDITY", "VALUE", "MOMENTUM",
          "QUALITY", "GROWTH", "RISK"]

sentiments = ["z_VIX", "z_VVIX", "z_VVIX_VIX", "z_credit_spread",
              "z_term_spread", "z_inflation_yoy", "z_rate_change",
              "z_ip_growth_yoy", "z_unemployment_change"]


# ----------------------------------------------------------------------
# Beräkna long-short-avkastning per månad för varje faktor
# (gör detta en gång och återanvänd, sparar tid)
# ----------------------------------------------------------------------
def long_short_returns(df, factor_col):
    rets = []
    for date, gdf in df.groupby("date"):
        sub = gdf[[factor_col, "ret_next"]].dropna()
        if len(sub) < 30:
            continue
        top_cutoff = sub[factor_col].quantile(0.9)
        bot_cutoff = sub[factor_col].quantile(0.1)
        top_ret = sub[sub[factor_col] >= top_cutoff]["ret_next"].mean()
        bot_ret = sub[sub[factor_col] <= bot_cutoff]["ret_next"].mean()
        rets.append((date, top_ret - bot_ret))
    return pd.DataFrame(rets, columns=["date", "ls_ret"])


print("Beräknar long-short-avkastning per faktor...")
ls_by_factor = {}
for g in groups:
    ls_by_factor[g] = long_short_returns(df, g)
    print(f"  {g}: {len(ls_by_factor[g])} månader")


# ----------------------------------------------------------------------
# För varje (faktor × sentiment) par: räkna skillnaden mellan regimer
# ----------------------------------------------------------------------
diff_matrix = pd.DataFrame(index=groups, columns=sentiments, dtype=float)
high_matrix = pd.DataFrame(index=groups, columns=sentiments, dtype=float)
low_matrix = pd.DataFrame(index=groups, columns=sentiments, dtype=float)

for s in sentiments:
    monthly_s = df.groupby("date")[s].first().dropna()
    median_s = monthly_s.median()
    high_dates = set(monthly_s[monthly_s >= median_s].index)
    low_dates = set(monthly_s[monthly_s < median_s].index)

    for g in groups:
        ls = ls_by_factor[g]
        high_ret = ls[ls["date"].isin(high_dates)]["ls_ret"].mean()
        low_ret = ls[ls["date"].isin(low_dates)]["ls_ret"].mean()
        diff_matrix.loc[g, s] = high_ret - low_ret
        high_matrix.loc[g, s] = high_ret
        low_matrix.loc[g, s] = low_ret


# ----------------------------------------------------------------------
# Spara CSV
# ----------------------------------------------------------------------
diff_matrix.to_csv("regime_diff_matrix.csv")
high_matrix.to_csv("regime_high_matrix.csv")
low_matrix.to_csv("regime_low_matrix.csv")


# ----------------------------------------------------------------------
# Heatmap: skillnad mellan regimer (i procentpoäng)
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
sentiment_labels = [s.replace("z_", "").replace("_", " ") for s in sentiments]

# Visa i procentpoäng för läsbarhet
diff_pct = diff_matrix.astype(float) * 100
vmax = np.max(np.abs(diff_pct.values))

sns.heatmap(diff_pct, ax=ax, cmap="RdBu_r", center=0,
            vmin=-vmax, vmax=vmax,
            annot=True, fmt="+.2f", annot_kws={"size": 9},
            xticklabels=sentiment_labels, yticklabels=groups,
            cbar_kws={"label": "Skillnad i månadsvis L/S-avkastning [pp]"})

ax.set_title("Regimberoende per faktorgrupp och makro-/sentimentvariabel\n"
             "(skillnad i long-short-avkastning mellan hög- och låg-regim)")
ax.set_xlabel("Makro-/sentimentvariabel (regimsplit på medianvärde)")
ax.set_ylabel("Faktorgrupp")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("regime_dependence_all.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Sammanfattning för uppsatsen
# ----------------------------------------------------------------------
abs_diff = diff_matrix.astype(float).abs().values * 100  # procentpoäng

mean_abs = np.nanmean(abs_diff)
max_abs = np.nanmax(abs_diff)
n_total = abs_diff.size
n_above_05 = (abs_diff > 0.5).sum()
n_above_03 = (abs_diff > 0.3).sum()

# Hitta paret med störst skillnad
flat = pd.DataFrame(diff_matrix.astype(float)).abs().stack()
max_pair = flat.idxmax()
max_val = diff_matrix.loc[max_pair[0], max_pair[1]] * 100

# Sign-flip-räkning: hur många par byter tecken mellan regimer?
sign_flips = 0
for g in groups:
    for s in sentiments:
        h = high_matrix.loc[g, s]
        l = low_matrix.loc[g, s]
        if not (np.isnan(h) or np.isnan(l)) and (h * l < 0):
            sign_flips += 1

print("\n" + "=" * 65)
print("SAMMANFATTNING")
print("=" * 65)
print(f"Antal par (faktor × sentiment):           {n_total}")
print(f"Genomsnittlig |skillnad|:                 {mean_abs:.3f} pp/månad")
print(f"Maximal |skillnad|:                       {max_abs:.3f} pp/månad")
print(f"Par med |skillnad| > 0.3 pp:              {n_above_03} av {n_total}")
print(f"Par med |skillnad| > 0.5 pp:              {n_above_05} av {n_total}")
print(f"Par där faktorn byter tecken mellan regimer: {sign_flips} av {n_total}")
print(f"Starkaste regimberoende: {max_pair[0]} × {max_pair[1].replace('z_', '')} ({max_val:+.2f} pp)")
print("=" * 65)

print("\nFiler: regime_dependence_all.png, regime_diff_matrix.csv, "
      "regime_high_matrix.csv, regime_low_matrix.csv")
