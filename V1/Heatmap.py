import pandas as pd
from Parametrar_enum import Alla_parametrar
from pathlib import Path
import json
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Parametrar - byt till de ni vill ha
# ------------------------------------------------------------
features = [
    Alla_parametrar.LOG_MCAP.value,
    Alla_parametrar.MOM12_1.value,
    Alla_parametrar.MOM6_1.value,
    Alla_parametrar.REV1.value,
    Alla_parametrar.VOL12.value,
    Alla_parametrar.TURNOVER.value,
]

# ------------------------------------------------------------
# Hämtar data
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        
file_path = BASE_DIR / "Data" / "merged_dic_v1.js"

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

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

# ------------------------------------------------------------
# Heatmap
# ------------------------------------------------------------
existing_features = [col for col in features if col in df.columns]
corr = df[existing_features].corr()

plt.figure(figsize=(10,8))
plt.imshow(corr)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation Heatap")
plt.tight_layout()
plt.show()