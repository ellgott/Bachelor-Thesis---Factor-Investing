import pandas as pd
from pathlib import Path

#file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"
file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_variables.parquet"

print(file)
print(file.exists())

df = pd.read_parquet(file)
print(df.shape)
print(df.columns.tolist())
print(df.head())