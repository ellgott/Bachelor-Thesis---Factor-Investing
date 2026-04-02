# Z-standardisera features i merged_df_with_variables och spara som merged_df_with_z_variables.parquet  
# Lägga till varje feature med dess z-standardiserade version (z = (x - mean) / std.) per månad

from pathlib import Path
import numpy as np
import pandas as pd

# Z-standardisera kontinuerliga features
features_to_zscore = [
        "BM", "LOG_MCAP", "ROA", "ROE", "OP", "GP",
        "ASSET_GROWTH", "SALES_GROWTH_YOY", "SOLIDITY", "LEVERAGE",
        "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER", "EP", "CFP"]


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
        df_z.to_parquet(output_path, index=False)

        # Jämför coverage före (input) och efter (sparad z-fil)
        df_after = pd.read_parquet(output_path)

        all_factors_list = [
            # Aktie/företagsfaktorer
            "BM", "LOG_MCAP", "ROA", "ROE", "OP", "GP",
            "ASSET_GROWTH", "SALES_GROWTH_YOY", "SOLIDITY", "LEVERAGE",
            "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER", "EP", "CFP",

            # Makrofaktorer (rå)
            "inflation_yoy", "rate_change", "term_spread",
            "credit_spread", "ip_growth_yoy", "unemployment_change",
        ]

        coverage_before = pd.DataFrame({
            "Factor": all_factors_list,
            "Obs_before": [df[f].notna().sum() if f in df.columns else 0 for f in all_factors_list],
            "Coverage_before": [
                f"{df[f].notna().mean()*100:.1f}%" if f in df.columns else "0.0%"
                for f in all_factors_list
            ],
        })

        coverage_after = pd.DataFrame({
            "Factor": all_factors_list,
            "Obs_after": [
                df_after[f"z_{f}"].notna().sum() if f"z_{f}" in df_after.columns else 0
                for f in all_factors_list
            ],
            "Coverage_after": [
                f"{df_after[f'z_{f}'].notna().mean()*100:.1f}%"
                if f"z_{f}" in df_after.columns else "0.0%"
                for f in all_factors_list
            ],
        })

        coverage_compare = coverage_before.merge(coverage_after, on="Factor", how="left")
        print(coverage_compare.to_string(index=False))

#         print(df.shape)
#         print(df_z.head())
#         print(df_z.shape)
        print(df_z.columns)

# df3 = pd.read_parquet("Data/Dataframes/merged_df_with_z_vb.parquet")
# rows_3 = df3.loc[df3["PERMNO"].astype(str).str.strip() == "10104", ["date", "BM"]]
# print(rows_3.to_string(index=False))

# df4 = pd.read_parquet("Data/Dataframes/merged_df_with_z_vb.parquet")
# rows_4 = df4.loc[df4["PERMNO"].astype(str).str.strip() == "10104", ["date", "z_BM"]]
# print(rows_4.to_string(index=False))


