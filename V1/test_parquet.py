import pandas as pd
from pathlib import Path

file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df.parquet"

df = pd.read_parquet(file)

print(df.columns)
