import pandas as pd 
from pathlib import Path 

compustat_df = pd.read_parquet("compustat_matrix.parquet")
crsp_df = pd.read_parquet("crsp_matrix.parquet")            
merged_df = pd.read_parquet("merged_df.parquet")

print(compustat_df.head())
print(compustat_df.shape)

print(crsp_df.head())
print(crsp_df.shape)

print(merged_df.head())
print(merged_df.shape)
