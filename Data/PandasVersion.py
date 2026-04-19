import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
output_file = BASE_DIR / "Data" / "Dataframes" / "crsp_matrix.parquet"
input_file = BASE_DIR / "Data" / "csvFiles"/ "crsp_2.csv"
input_file_2 = BASE_DIR / "Data" / "csvFiles"/ "crsp_1.csv"


key = "PERMNO"


# Kolumner du vill ha
cols = ["PERMNO", "date",'RET', 'PRC', 'VOL',
        'CFACSHR', 'EXCHCD', 'SICCD', 'NCUSIP', 'TICKER', 'CUSIP']

# Definiera vilka som ska vara float
float_cols = ['PRC', 'VOL', 'CFACSHR', 'EXCHCD']

# Resten blir str
string_cols = [c for c in cols if c not in float_cols + ["date"]]

# Skapa dtype-dict
dtype_map = {c: "float32" for c in float_cols}
dtype_map.update({c: "string" for c in string_cols})

# Läs CSV
df = pd.read_csv(
    input_file,
    usecols=cols+['SHROUT'],
    dtype=dtype_map,
    parse_dates=["date"]
)
df_2 = pd.read_csv(
    input_file_2,
    usecols=cols,
    dtype=dtype_map,
    parse_dates=["date"]
)

df = pd.concat([df,df_2], ignore_index=True)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["PERMNO", "date"])

df["year_month"] = df["date"].dt.to_period("M")

df["RET"] = pd.to_numeric(df["RET"], errors="coerce")

df["ret_monthly"] = (
    df
    .groupby(["PERMNO", "year_month"])["RET"]
    .transform(lambda x: (1 + x).prod() - 1)
)

max_dates = df.groupby(df["date"].dt.to_period("M"))["date"].transform("max")

# Behåll alla rader som matchar detta datum
df = df[df["date"] == max_dates]

print(df[:15])
print(df.shape)
# Spara som Parquet
#df.to_parquet(output_file, engine="pyarrow", compression="snappy")

print(output_file.exists()) 

#BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
#output_file = BASE_DIR / "Data" / "compustat_matrix.parquet"
#input_file = BASE_DIR / "Data" / "csvFiles"/ "compustatallatickers.csv"
#input_file_2 = BASE_DIR / "Data" / "csvFiles"/ "compustat_1.csv"
#
#
#key = "gvkey"
#
## Kolumner du vill ha
#cols = ['cusip', 'atq', 'seqq', 'mkvaltq', 'revtq', 'cogsq', 'xsgaq', 'oiadpq', 'dlcq', 'dlttq', 'saleq', 'piq', 'oancfy', 'ltq', 'lseq', 'ceqq', 'cheq', 'ppentq', 'capxy', 'oibdpq', 'costat', 'datadate', 'datafqtr']
#
## Definiera vilka som ska vara float
#float_cols = ['atq', 'seqq', 'mkvaltq', 'revtq', 'cogsq', 'xsgaq', 'oiadpq', 'dlcq', 'dlttq', 'saleq', 'piq', 'oancfy', 'ltq', 'lseq', 'ceqq', 'cheq', 'ppentq', 'capxy', 'oibdpq']
#
## Resten blir str
#string_cols = [c for c in cols if c not in float_cols + ["datadate"]]
#
## Skapa dtype-dict
#dtype_map = {c: "float32" for c in float_cols}
#dtype_map.update({c: "string" for c in string_cols})
#
## Läs CSV
#df = pd.read_csv(
#    input_file,
#    usecols=cols,
#    dtype=dtype_map,
#    parse_dates=["datadate"]
#)
#
#df_2 = pd.read_csv(
#    input_file_2,
#    usecols=cols,
#    dtype=dtype_map,
#    parse_dates=["datadate"]
#)
#
#df = pd.concat([df,df_2], ignore_index=True)


#print(df.head())
# Spara som Parquet
#df.to_parquet(output_file, engine="pyarrow", compression="snappy")

#print(output_file.exists()) 