# Z-standardisera features i merged_df_with_variables och spara som merged_df_with_z_variables.parquet  
# Ersätter varje feature med dess z-standardiserade version (z = (x - mean) / std.) per månad


from pathlib import Path
import numpy as np
import pandas as pd

# Z-standardisera kontinuerliga features
features_to_zscore = [
        "BM", "LOG_MCAP", "ROA", "ROE", "OP", "GP",
        "ASSET_GROWTH", "SALES_GROWTH_YOY", "SOLIDITY", "LEVERAGE",
        "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER", "EP", "CFP",
        "inflation_yoy", "rate_change", "term_spread", "credit_spread",
        "ip_growth_yoy", "unemployment_change",
]


def z_standardized_vb(merged_df_with_variables, features=features_to_zscore):
        # Skapa en kopia av merged_df_with_variables för att undvika att ändra originalet
        merged_df_z = merged_df_with_variables.copy()

        # Standardisera tvärsnitt per månad: z = (x - mean) / std.
        for f in features:
            mu = merged_df_z.groupby("date")[f].transform("mean")
            sigma = merged_df_z.groupby("date")[f].transform("std").replace(0, np.nan)
            merged_df_z[f] = (merged_df_z[f] - mu) / sigma

        return merged_df_z


if __name__ == "__main__":
        project_root = Path.cwd().resolve()
        dataframes_dir = (
                project_root / "Dataframes"
                if (project_root / "Dataframes").exists()
                else project_root / "Data" / "Dataframes"
        )

        input_path = dataframes_dir / "merged_df_with_variables.parquet"
        output_path = dataframes_dir / "merged_df_with_z_vb_v2.parquet"

        df = pd.read_parquet(input_path)
        df_z = z_standardized_vb(df)
        df_z.to_parquet(output_path, index=False)

        # print(df.shape)
        # print(df_z.head())
        # print(df_z.shape)
        # print(df_z.columns)
        # print(f"Saved: {output_path}")


# df1 = pd.read_parquet("Data/Dataframes/merged_df_with_z_variables.parquet")
# rows_1 = df1.loc[df1["PERMNO"].astype(str).str.strip() == "10104", ["date", "BM"]]
# print(rows_1.to_string(index=False))

# df2 = pd.read_parquet("Data/Dataframes/merged_df_with_variables.parquet")
# rows_2 = df2.loc[df2["PERMNO"].astype(str).str.strip() == "10104", ["date", "BM"]]
# print(rows_2.to_string(index=False))