"""
Korrelationsanalys för aktiefaktorerna — Steg 3 i grupperingsmetodiken.

Tre delar:

DEL 1: Diagnostisk visualisering av de 22 råfaktorernas korrelationsstruktur,
       för att verifiera att den teoretiska/beräkningsmässiga grupperingen
       inte motsägs av påfallande mönster i datan.

DEL 2: Visualisering av kompositernas inbördes korrelationer.

DEL 3: Jämförelse mellan rå-features och komposit-features ur ett
       REGRESSIONSPERSPEKTIV. Detta är det legitima argumentet för
       gruppering: att kompositerna är ett bättre feature-set för en
       linjär modell, INTE att inom-gruppskorrelationerna är höga.

Notera: vi argumenterar INTE att "hög inom-gruppskorrelation motiverar
grupperingen" — det skulle motsäga BM/EP-resonemanget. Argumentet är
istället att kompositerna har lägre ömsesidig korrelation och bättre
konditionerad korrelationsmatris än de råa faktorerna.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import z_parametrar, Groups_Tom


# ----------------------------------------------------------------------
# Ladda data
# ----------------------------------------------------------------------
DATA_FILE = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"

df = pd.read_parquet(DATA_FILE)
df = df.drop_duplicates(subset=["date", "PERMNO"], keep="first")
df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                            format="%Y-%m", errors="coerce")
df = df.dropna(subset=["date", "PERMNO"])

print(f"Loaded {len(df):,} rows, {df['PERMNO'].nunique():,} firms, "
      f"{df['date'].min().date()} → {df['date'].max().date()}")

# Bygg de 8 kompositerna
for g in Groups_Tom.all():
    df[g.name] = g.compute(df)


# ----------------------------------------------------------------------
# Tids-medelvärderad tvärsnittskorrelation
# ----------------------------------------------------------------------
def time_averaged_correlation(panel_df, cols, method="pearson", min_obs=30):
    monthly_corrs = []
    for date, group in panel_df.groupby("date"):
        sub = group[cols].dropna()
        if len(sub) < min_obs:
            continue
        monthly_corrs.append(sub.corr(method=method).values)
    if not monthly_corrs:
        raise ValueError("Inga månader hade tillräckligt med observationer.")
    avg = np.nanmean(np.stack(monthly_corrs), axis=0)
    return pd.DataFrame(avg, index=cols, columns=cols), len(monthly_corrs)


# Mappning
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
inverted_factors = {"z_CAPALLOC", "z_LEVERAGE", "z_VOL12",
                    "z_MARKNADSRISK", "z_FORETAGSRISK"}
raw_factors_ordered = sorted(factor_to_group.keys(),
                             key=lambda f: (group_order.index(factor_to_group[f]), f))


# ======================================================================
# DEL 1 — De 22 råfaktorerna: heatmap + diagnostiska flaggor
# ======================================================================
print("\nBeräknar korrelationer för 22 råfaktorer...")
raw_corr, n_months_raw = time_averaged_correlation(df, raw_factors_ordered)
print(f"  Använde {n_months_raw} månatliga tvärsnitt.")
raw_corr.to_csv("correlation_22_raw_factors.csv")

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(raw_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, cbar_kws={"label": "Tids-medelvärderad tvärsnitts-ρ"},
            annot=True, fmt=".2f", annot_kws={"size": 6})
group_sizes = [sum(1 for f in raw_factors_ordered if factor_to_group[f] == g)
               for g in group_order]
boundaries = np.cumsum(group_sizes)
for b in boundaries[:-1]:
    ax.axhline(b, color="black", linewidth=1.5)
    ax.axvline(b, color="black", linewidth=1.5)
ax.set_title("Tvärsnittskorrelationer för de 22 z-faktorerna")
plt.tight_layout()
plt.savefig("correlation_22_raw_factors.png", dpi=150, bbox_inches="tight")
plt.close()


# Diagnostik
def adjusted_r(f1, f2, r):
    sign = 1
    if f1 in inverted_factors: sign *= -1
    if f2 in inverted_factors: sign *= -1
    return r * sign

within_pairs, between_pairs = [], []
for i, f1 in enumerate(raw_factors_ordered):
    for j, f2 in enumerate(raw_factors_ordered):
        if i >= j: continue
        r = raw_corr.loc[f1, f2]
        if factor_to_group[f1] == factor_to_group[f2]:
            within_pairs.append({"Group": factor_to_group[f1],
                                 "A": f1, "B": f2, "rho": r,
                                 "rho_signed": adjusted_r(f1, f2, r)})
        else:
            between_pairs.append({"Group_A": factor_to_group[f1], "A": f1,
                                  "Group_B": factor_to_group[f2], "B": f2,
                                  "rho": r, "abs_rho": abs(r)})

within_df = pd.DataFrame(within_pairs).sort_values("rho_signed")
between_df = pd.DataFrame(between_pairs).sort_values("abs_rho", ascending=False)
flagged_within = within_df[within_df["rho_signed"] < -0.10]
flagged_between = between_df[between_df["abs_rho"] > 0.30]
within_df.to_csv("diagnostic_within_group_pairs.csv", index=False)
between_df.to_csv("diagnostic_between_group_pairs.csv", index=False)

print(f"\nDiagnostik:")
print(f"  Inom-gruppspar med tecken-justerad ρ < -0.10:  {len(flagged_within)}")
print(f"  Mellan-gruppspar med |ρ| > 0.30:               {len(flagged_between)}")


# ======================================================================
# DEL 2 — De 8 kompositerna
# ======================================================================
print("\nBeräknar korrelationer för 8 kompositer...")
group_corr, _ = time_averaged_correlation(df, group_order)
group_corr.to_csv("correlation_8_groups.csv")

fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(group_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, annot=True, fmt=".2f",
            cbar_kws={"label": "Tids-medelvärderad tvärsnitts-ρ"})
ax.set_title("Tvärsnittskorrelationer mellan de 8 kompositerna")
plt.tight_layout()
plt.savefig("correlation_8_groups.png", dpi=150, bbox_inches="tight")
plt.close()


# ======================================================================
# DEL 3 — REGRESSIONSARGUMENTET: rå vs grupperade features
# ======================================================================
print("\n" + "=" * 70)
print("REGRESSIONSARGUMENT FÖR GRUPPERING")
print("=" * 70)

def feature_set_diagnostics(corr_matrix, label):
    """
    Beräknar tre regressionsrelevanta mått för en korrelationsmatris.
    """
    n = corr_matrix.shape[0]
    upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    off_diag = corr_matrix.values[upper_mask]

    mean_abs_corr = np.mean(np.abs(off_diag))
    median_abs_corr = np.median(np.abs(off_diag))

    # Konditionstal för korrelationsmatrisen
    eigenvalues = np.linalg.eigvalsh(corr_matrix.values)
    eigenvalues_sorted = np.sort(eigenvalues)[::-1]
    cond_number = eigenvalues_sorted[0] / max(eigenvalues_sorted[-1], 1e-12)

    # Effektiv rang: hur många egenvärden behövs för 90% av variansen
    cumvar = np.cumsum(eigenvalues_sorted) / np.sum(eigenvalues_sorted)
    effective_rank_90 = int(np.searchsorted(cumvar, 0.90) + 1)
    effective_rank_95 = int(np.searchsorted(cumvar, 0.95) + 1)

    # VIF: variance inflation factor — för varje feature, 1/(1-R²)
    # där R² är från regressionen av den featuren på alla andra.
    # Detta är ekvivalent med diagonalen av invers-korrelationsmatrisen.
    try:
        inv_corr = np.linalg.inv(corr_matrix.values)
        vifs = np.diag(inv_corr)
        max_vif = np.max(vifs)
        mean_vif = np.mean(vifs)
    except np.linalg.LinAlgError:
        max_vif = np.inf
        mean_vif = np.inf

    return {
        "label": label,
        "n_features": n,
        "mean_abs_off_diag": mean_abs_corr,
        "median_abs_off_diag": median_abs_corr,
        "condition_number": cond_number,
        "effective_rank_90pct": effective_rank_90,
        "effective_rank_95pct": effective_rank_95,
        "max_VIF": max_vif,
        "mean_VIF": mean_vif,
    }


raw_diag = feature_set_diagnostics(raw_corr, "22 råa z-faktorer")
group_diag = feature_set_diagnostics(group_corr, "8 grupperade kompositer")

comparison = pd.DataFrame([raw_diag, group_diag])
comparison.to_csv("feature_set_comparison.csv", index=False)

print("\n" + comparison.to_string(index=False))

print("\nTolkning:")
print(f"  Mean |ρ| sjunker från {raw_diag['mean_abs_off_diag']:.3f} → "
      f"{group_diag['mean_abs_off_diag']:.3f}")
print(f"  Konditionstal sjunker från {raw_diag['condition_number']:.1f} → "
      f"{group_diag['condition_number']:.1f}")
print(f"  Max VIF sjunker från {raw_diag['max_VIF']:.1f} → "
      f"{group_diag['max_VIF']:.1f}")
print(f"  Effektiv rang (90% varians): rå = {raw_diag['effective_rank_90pct']}, "
      f"grupperad = {group_diag['effective_rank_90pct']}")

# Riktlinjer
def cond_verdict(c):
    if c < 30: return "låg multikollinearitet"
    if c < 100: return "måttlig multikollinearitet"
    return "kraftig multikollinearitet"

def vif_verdict(v):
    if v < 5: return "ej problematisk"
    if v < 10: return "måttlig"
    return "problematisk"

print(f"\n  Råa 22:        konditionstal {raw_diag['condition_number']:.1f} ({cond_verdict(raw_diag['condition_number'])}), "
      f"max VIF {raw_diag['max_VIF']:.1f} ({vif_verdict(raw_diag['max_VIF'])})")
print(f"  Grupperade 8:  konditionstal {group_diag['condition_number']:.1f} ({cond_verdict(group_diag['condition_number'])}), "
      f"max VIF {group_diag['max_VIF']:.1f} ({vif_verdict(group_diag['max_VIF'])})")


# ----------------------------------------------------------------------
# Visualisering: jämförande stapeldiagram
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

metrics = [
    ("mean_abs_off_diag", "Genomsnittlig |ρ|\nmellan features", "Lägre är bättre"),
    ("condition_number", "Konditionstal\n(korrelationsmatris)", "Lägre är bättre"),
    ("max_VIF", "Max VIF", "Lägre är bättre"),
]
for ax, (key, title, sub) in zip(axes, metrics):
    vals = [raw_diag[key], group_diag[key]]
    bars = ax.bar(["22 råa", "8 grupperade"], vals,
                  color=["#c44", "#4a4"])
    ax.set_title(f"{title}\n({sub})", fontsize=10)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{val:.2f}" if val < 100 else f"{val:.0f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.20)

plt.suptitle("Regressionsegenskaper: 22 råa vs 8 grupperade features",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig("feature_set_comparison.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# Sammanfattning för uppsatsen
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("SIFFROR FÖR UPPSATSEN")
print("=" * 70)
print(f"Antal månatliga tvärsnitt:                 {n_months_raw}")
print(f"Inom-grupp diagnostiska flaggor:           {len(flagged_within)}")
print(f"Mellan-grupp diagnostiska flaggor:         {len(flagged_between)}")
print()
print(f"                          Råa 22    Grupperade 8")
print(f"Mean |ρ| (off-diag):     {raw_diag['mean_abs_off_diag']:.3f}      {group_diag['mean_abs_off_diag']:.3f}")
print(f"Konditionstal:           {raw_diag['condition_number']:.1f}      {group_diag['condition_number']:.1f}")
print(f"Max VIF:                 {raw_diag['max_VIF']:.1f}      {group_diag['max_VIF']:.1f}")
print(f"Effektiv rang (90%):     {raw_diag['effective_rank_90pct']}        {group_diag['effective_rank_90pct']}")
print("=" * 70)

print("\nFiler skrivna:")
print("  correlation_22_raw_factors.png/csv")
print("  correlation_8_groups.png/csv")
print("  feature_set_comparison.png/csv")
print("  diagnostic_within_group_pairs.csv")
print("  diagnostic_between_group_pairs.csv")
