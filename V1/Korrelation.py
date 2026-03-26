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

features = []
# ------------------------------------------------------------
# Bygger DataFrame
# ------------------------------------------------------------
all_dfs = []

for firm_id, comp in data.items():
    series_dict = {}

    for var in features:
        if var not in comp:
            continue

        values = comp[var]
        series_dict[var] = pd.Series(values, name=var)

    if not series_dict:
        continue

    df_firm = pd.DataFrame(series_dict)
    df_firm["firm_id"] = firm_id
    all_dfs.append(df_firm)

df = pd.concat(all_dfs, ignore_index=True)

for col in df.columns:
    if col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(axis=1, thresh=max(5, len(df) // 4))