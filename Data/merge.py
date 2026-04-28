from pathlib import Path
import pandas as pd

# Hämta data ur mappen Data/ och sätter home-directory till föregående mapp

BASE_DIR = Path(__file__).resolve().parent.parent 

compustat_file = BASE_DIR / "Data" / "Dataframes" / "compustat_matrix.parquet"
crsp_file = BASE_DIR / "Data" / "Dataframes" / "crsp_matrix.parquet"

df_compustat = pd.read_parquet(compustat_file)
df_crsp = pd.read_parquet(crsp_file)

# Lagga compustat-data
df_compustat = df_compustat.drop_duplicates(subset=['datadate', 'cusip'], keep='first')

df_compustat["datadate"] = pd.to_datetime(df_compustat["datadate"])

# Gör om till "YYYY-MM"
df_compustat["datadate"] = df_compustat["datadate"].dt.to_period("M")

df_compustat["datadate"] = df_compustat["datadate"] + 3 # Förskjuter med tre månader

# Upprepa för tomma månader
df_expanded = df_compustat.loc[df_compustat.index.repeat(3)].copy()
df_expanded["offset"] = df_expanded.groupby(level=0).cumcount()

df_expanded["datadate"] = df_expanded["datadate"] + df_expanded["offset"] # Lägg till månader

df_compustat = df_expanded.drop(columns="offset") # Ta bort hjälpkolumn


# Ändra crsp-date till datumobjekt, enbart månader

df_crsp.drop_duplicates(subset=['date', 'NCUSIP'], keep='first', inplace=True)

df_crsp["date"] = pd.to_datetime(df_crsp["date"])
df_crsp["date"] = df_crsp["date"].dt.to_period('M')


# Matcha på cusip och NCUSIP

df_compustat['cusip'] = df_compustat['cusip'].str[:-1]
df_crsp['CUSIP'] = df_crsp['CUSIP'].str[::]

df_merged = df_crsp.merge(
    df_compustat,
    left_on=["date", "NCUSIP"],
    right_on=["datadate", "cusip"],
    how="inner"
)



print(df_compustat.head())
print(df_compustat.shape)

print(df_crsp.head())
print(df_crsp.shape)

print(df_merged.head())
print(df_merged.shape)


# Sparar som dataframe
#df_merged.to_parquet("merged_df.parquet", engine="pyarrow", compression="snappy")
