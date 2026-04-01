import pandas as pd
import numpy as np


def factor_coverage(df, features):
    total_rows = len(df)
    rows = []

    for f in features:
        if f not in df.columns:
            rows.append(
                {
                    "Factor": f,
                    "Obs": 0,
                    "Coverage": "0.0%",
                    "Missing": "100.0%",
                }
            )
            continue

        obs = int(df[f].notna().sum())
        coverage_num = (obs / total_rows) if total_rows else 0.0
        rows.append(
            {
                "Factor": f,
                "Obs": obs,
                "Coverage": f"{coverage_num * 100:.1f}%",
                "Missing": f"{(1 - coverage_num) * 100:.1f}%",
            }
        )

    return pd.DataFrame(rows)

# 1) Läs fil
df = pd.read_csv("Data/macro_features.csv")

# 2) Kolumner att standardisera
macro_cols = [
    "inflation_yoy",
    "rate_change",
    "term_spread",
    "credit_spread",
    "ip_growth_yoy",
    "unemployment_change",
]

# 3) Z-standardisering över tid (strict: använder bara historik t-1 och bakåt)
for col in macro_cols:
    #beräknar rullande medelvärde över tid, där varje observation i mean-kolumnen är medelvärdet av alla tidigare observationer i col-kolumnen (inklusive den aktuella raden)
    #beräkningen sker med en minsta period på 2 observationer, vilket innebär att det krävs minst 2 rader för att beräkna ett medelvärde.
    #sedan skiftas nedåt med 1 rad för att säkerställa att endast historiska data används.
    mean = df[col].expanding(min_periods=2).mean().shift(1) 
    std = df[col].expanding(min_periods=2).std(ddof=1).shift(1)

    z = (df[col] - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan) # om division med inf/-inf sker, sätt z till NaN
    z[std == 0] = np.nan

    df["z_" + col] = z # lägger till resultaten i en ny kolumn med prefix "z_" 

# 4) Spara ny fil
# df.to_csv("Data/z_macro_features.csv", index=False)

# 5) Snabb kontroll
# print(df.head(20))
# print(df.shape)
# print(df.columns)

# kontroll1 = df[["observation_date", "inflation_yoy", "z_inflation_yoy"]]
# print(kontroll1.head(30))

# statistisk kontroll 
df = pd.read_csv("Data/z_macro_features.csv")
print("Factor coverage (makrodata):")
print(factor_coverage(df, ["z_" + c for c in macro_cols]).to_string(index=False))



