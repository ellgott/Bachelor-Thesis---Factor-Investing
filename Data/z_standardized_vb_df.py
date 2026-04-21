# Z-standardisera features i merged_df_with_variables och spara som merged_df_with_z_variables.parquet  
# Lägga till varje feature med dess z-standardiserade version (z = (x - mean) / std.) per månad

from pathlib import Path
import numpy as np
import pandas as pd

def factor_coverage(df, columns):
        total_rows = len(df)
        rows = []

        for col in columns:
            obs = int(df[col].notna().sum())
            coverage = (obs / total_rows * 100) if total_rows else 0.0
            rows.append({"Factor": col, "Obs": obs, "Coverage": f"{coverage:.1f}%"})

        return pd.DataFrame(rows)


# Z-standardisera parametrar för aktier/företagsfaktorer
features_to_zscore = [
    "BM", "EP", "CFP",
    "MOM12_1", "MOM6_1",
    "ROA", "ROE", "OP", "GP","MARGIN",
    "LOG_MCAP",
    "ASSET_GROWTH", "SALES_GROWTH_YOY", "GROWTH", "CAPALLOC",
    "REV1",
    "TURNOVER",
    "LEVERAGE", "SOLIDITY", "VOL12", "MARKNADSRISK", "FORETAGSRISK"]

def z_standardized_vb(merged_df_with_variables, features=features_to_zscore):
        # Skapa en kopia av merged_df_with_variables för att undvika att ändra originalet
        merged_df_z = merged_df_with_variables.copy()

        # Standardisera tvärsnitt per månad: z = (x - mean) / std.
        for f in features:
            z_col = f"z_{f}"

            mu = merged_df_z.groupby("date")[f].transform("mean")
            sigma = merged_df_z.groupby("date")[f].transform("std").replace(0, np.nan)
            merged_df_z[z_col] = (merged_df_z[f] - mu) / sigma 

        return merged_df_z

if __name__ == "__main__":
        project_root = Path.cwd().resolve()
        dataframes_dir = (
                project_root / "Dataframes"
                if (project_root / "Dataframes").exists()
                else project_root / "Data" / "Dataframes"
        )

        input_path = dataframes_dir / "merged_df_with_variables.parquet"
        output_path = dataframes_dir / "merged_df_with_z_vb.parquet"

        # Läs in data, z-standardisera och spara den nya filen
        df = pd.read_parquet(input_path)
        df_z = z_standardized_vb(df)

        # Kontrollera coverage för de z-standardiserade variablerna
        z_columns = [f"z_{f}" for f in features_to_zscore]
        print(factor_coverage(df_z, z_columns).to_string(index=False))

        # Droppa originalfaktorerna efter att z-kolumnerna har skapats (obs använder inte längre denna rad))
        # cols_to_drop = [c for c in features_to_zscore if c in df_z.columns]
        # df_z = df_z.drop(columns=cols_to_drop)

        # Spara den nya filen med de z-standardiserade variablerna
        df_z.to_parquet(output_path, index=False)

        # print(df_z.head(50))
        # print(df_z.shape)
        # print(df_z.columns)


# df4 = pd.read_parquet("Data/Dataframes/merged_df_with_z_vb.parquet")
# rows_4 = df4.loc[df4["PERMNO"].astype(str).str.strip() == "10104", ["date", "z_BM", "z_LOG_MCAP","unemployment_change"]]
# print(rows_4.to_string(index=False))



# Z-STANDARDISERA MAKRODATA och VIX/VVIX
def z_standardize_time_vb(df, columns, prefix="z_", min_periods=12):
    "skapa en z-standardiserad funktion som kan ta makrodata, vix, vvix"
    for col in columns:
        # Beräkna rullande medelvärde och standardavvikelse över tid
        # minst 12 observationer krävs för att beräkna z-värdet, annars blir det NaN
        # shift(1) flyttar resultaten en rad nedåt (ingen look ahead)

        mean = df[col].rolling(window=min_periods).mean().shift(1)
        std = df[col].rolling(window=min_periods).std(ddof=1).shift(1)

        z = (df[col] - mean) / std
        z = z.replace([np.inf, -np.inf], np.nan)
        z[std == 0] = np.nan

        df[prefix + col] = z

    return df

# Läs fil
df1= pd.read_parquet("Data/Dataframes/merged_df_with_z_vb.parquet")

# Kolumner att standardisera
params = [
    "inflation_yoy",
    "rate_change",
    "term_spread",
    "credit_spread",
    "ip_growth_yoy",
    "unemployment_change",
    "VIX",
    "VVIX",
]

# Z-standardisering över tid
z_cols = [c for c in params if c in df1.columns]
df1 = z_standardize_time_vb(df1, z_cols, prefix="z_")

# # Ta bort originalkolumnerna så att endast z-variablerna finns kvar i output (obs inte använda denna rad längre))
# df1 = df1.drop(columns=z_cols)

# Spara 
df1.to_parquet("Data/Dataframes/merged_df_with_z_vb.parquet", index=False)

# #snabb kontroll 
# print(df1.head(50))
# print(df1.shape)
print(df1.columns)


# # statistisk kontroll 
df = pd.read_parquet("Data/Dataframes/merged_df_with_z_vb.parquet")
print("Factor coverage:")
print(factor_coverage(df, ["z_" + c for c in z_cols]).to_string(index=False))








