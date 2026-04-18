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


def z_standardize_time_series(df, columns, prefix="z_", min_periods=2):
    """Create z-scored versions of time-series columns using only past data."""
    for col in columns:
        mean = df[col].expanding(min_periods=min_periods).mean().shift(1)
        std = df[col].expanding(min_periods=min_periods).std(ddof=1).shift(1)

        z = (df[col] - mean) / std
        z = z.replace([np.inf, -np.inf], np.nan)
        z[std == 0] = np.nan

        df[prefix + col] = z

    return df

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
df = z_standardize_time_series(df, macro_cols, prefix="z_")

# Ta bort originalkolumnerna så att endast z-variablerna finns kvar i output
df = df.drop(columns=macro_cols)

# 4) Spara ny fil
df.to_csv("Data/z_makrodata.csv", index=False)

# 5) Snabb kontroll
print(df.head(20))
print(df.shape)
print(df.columns)

# statistisk kontroll 
df = pd.read_csv("Data/z_makrodata.csv")
print("Factor coverage (makrodata):")
print(factor_coverage(df, ["z_" + c for c in macro_cols]).to_string(index=False))



