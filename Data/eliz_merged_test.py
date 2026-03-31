import pandas as pd 
from pathlib import Path 

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATAFRAMES_DIR = PROJECT_ROOT / "Data" / "Dataframes"

compustat_df = pd.read_parquet(DATAFRAMES_DIR / "compustat_matrix.parquet")
crsp_df = pd.read_parquet(DATAFRAMES_DIR / "crsp_matrix.parquet")
merged_df = pd.read_parquet(DATAFRAMES_DIR / "merged_df.parquet")

print(compustat_df.head())
print(compustat_df.shape)

print(crsp_df.head())
print(crsp_df.shape)

print(merged_df.head())
print(merged_df.shape)
