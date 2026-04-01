import pandas as pd
from pathlib import Path

file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb_v1.parquet"

df = pd.read_parquet(file).copy() # Kopierar df för att inte ändra originalet

print(df.columns)

first_company = df['PERMNO'].iloc[0]

company_df = df[df['PERMNO'] == first_company]

print("First company:", first_company)
print(company_df.head())

# Spara till Excel
company_df.to_excel("first_company2.xlsx", index=False)