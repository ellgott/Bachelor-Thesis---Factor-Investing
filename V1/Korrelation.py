import pandas as pd
from Parametrar_enum import Alla_parametrar
from pathlib import Path
import json
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Hämtar data
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        
file_path = BASE_DIR / "Data" / "merged_dic_v1.js"

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

exclude = [Alla_parametrar.CUSIP.value,
           Alla_parametrar.NCUSIP.value,
           Alla_parametrar.PERMCO.value,
           Alla_parametrar.TICKER.value,
           Alla_parametrar.COMNAM.value,
           Alla_parametrar.conm.value,
           Alla_parametrar.EXCHCD.value,
           Alla_parametrar.SHRCD.value,
           Alla_parametrar.SICCD.value,
           Alla_parametrar.sic.value,
           Alla_parametrar.naics.value,
           Alla_parametrar.NAICS.value
           ]
features = [param.value for param in Alla_parametrar if param.value not in exclude] 
# ------------------------------------------------------------
# Bygger DataFrame
# ------------------------------------------------------------
all_dfs = []

for firm_id, comp in data.items():
    series_dict = {}

    for var in features:
        if var not in comp:
            continue

        series_dict[var] = pd.Series(comp[var], name=var)

    if not series_dict:
        continue

    df_firm = pd.DataFrame(series_dict)
    df_firm["firm_id"] = firm_id
    all_dfs.append(df_firm)

if not all_dfs:
    raise ValueError("No data could be found in the file")

df = pd.concat(all_dfs, ignore_index=True)

for col in df.columns:
    if col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(axis=1, thresh=max(5, len(df) // 4)) # Tar bort kolumner med för mycket saknad data

valid_feature = [col for col in features if col in df.columns]

if not valid_feature:
    raise ValueError("No ...")

# ------------------------------------------------------------
# Korrelationsmatris
# ------------------------------------------------------------
corr_matrix = df[valid_feature].corr()

print(corr_matrix.round(3))

corr_matrix.round(3).to_excel(Path(__file__).resolve().parent / "correlation_matrix.xlsx")

corr_pairs = corr_matrix.unstack()

# Tar bort självkorrelationer
corr_pairs = corr_pairs[corr_pairs.index.get_level_values(0) != corr_pairs.index.get_level_values(1)] 

# Tar bort dubletter
corr_pairs = corr_pairs.reset_index()
corr_pairs.columns = ["Var1", "Var2", "Correlation"]

corr_pairs["pair_key"] = corr_pairs.apply(lambda row: tuple(sorted([row["Var1"], row["Var2"]])), axis=1)

corr_pairs = corr_pairs.drop_duplicates(subset="pair_key").drop(columns="pair_key")

# Sortera efter störst korrelation
corr_pairs["AbsCorrelation"] = corr_pairs["Correlation"].abs()
corr_pairs = corr_pairs.sort_values("AbsCorrelation", ascending=False)

print(corr_pairs[["Var1", "Var2", "Correlation"]].head(20).round(3))

# ------------------------------------------------------------
# Sparar starkt korrelerade par till csv
# ------------------------------------------------------------
corr_pairs[["Var1", "Var2", "Correlation"]].to_excel(Path(__file__).resolve().parent / "top_correlation_pairs.xlsx", index=False )
