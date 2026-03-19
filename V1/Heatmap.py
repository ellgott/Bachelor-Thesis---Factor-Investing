import pandas as pd
from Parametrar_enum import Alla_parametrar
from pathlib import Path
import json
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Parametrar - byt till de ni vill ha
# ------------------------------------------------------------
features = [
    Alla_parametrar.VOLATILITET.value,
    Alla_parametrar.RET.value,
    Alla_parametrar.BID.value,
    Alla_parametrar.ASK.value,
    Alla_parametrar.BM.value,
    Alla_parametrar.LOG_MCAP.value,
    Alla_parametrar.MOM12_1.value,
    Alla_parametrar.ROA.value,
    Alla_parametrar.inflation_yoy.value,
    Alla_parametrar.unemployment_change.value,
    Alla_parametrar.LEVERAGE.value,
    Alla_parametrar.EP.value
]

# ------------------------------------------------------------
# Hämtar data
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        
file_path = BASE_DIR / "Data" / "merged_dic_v1.js"

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)


comp = data["60628"]

# ------------------------------------------------------------
# Bygger DataFrame
# ------------------------------------------------------------
series_dict = {}

for var in features:
    if var not in comp:
        continue

    values = comp[var]
    series_dict[var] = pd.Series(values, name=var)

df = pd.DataFrame(series_dict)

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(axis=1, thresh=max(5, len(df) // 4))

# ------------------------------------------------------------
# Heatmap
# ------------------------------------------------------------
corr = df.corr()

plt.figure(figsize=(10,8))
plt.imshow(corr)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation Heatap")
plt.tight_layout()
plt.show()