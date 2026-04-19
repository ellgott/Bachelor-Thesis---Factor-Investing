from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
VIX_PATH = BASE_DIR / "vix.csv"
VVIX_PATH = BASE_DIR / "vvix.csv"
OUTPUT_PATH = BASE_DIR /"vix_vvix_monthly.csv"

if __name__ == "__main__":
	# Läs filer
	vix = pd.read_csv(VIX_PATH)
	vvix = pd.read_csv(VVIX_PATH, skiprows=3, header=None)
	vvix.columns = ['Date', 'Adj Close','Close','High', 'Low', 'Open', 'Volume']
	
	# Month-end close för VIX
	vix["ym"] = pd.to_datetime(vix["Date"]).dt.to_period("M")
	vix_m = vix.groupby("ym")["Close"].last().reset_index().rename(columns={"Close": "VIX", "ym": "year_month"})
	
	# Month-end close för VVIX
	vvix["ym"] = pd.to_datetime(vvix["Date"]).dt.to_period("M")
	vvix_m = vvix.groupby("ym")["Close"].last().reset_index().rename(columns={"Close": "VVIX", "ym": "year_month"})
	
	# Sammanfoga och spara
	monthly = vix_m.merge(vvix_m, on="year_month", how="outer").sort_values("year_month")
	
	OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
	monthly.to_csv(OUTPUT_PATH, index=False)
	
    # #kontroll 
	# print(monthly.head(50))
	# print(monthly.shape)
	# print(monthly.columns)
	# print(f"Saved: {OUTPUT_PATH}")
	
