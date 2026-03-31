"""
add_sentiment_to_merged.py
──────────────────────────
Lägger till VIX, VVIX, FG (Fear & Greed) och VVIX/VIX-ratio
i merged_dic_v1.js så att de alignas med de 241 månadsdatumen.

Kör EN gång:
    python add_sentiment_to_merged.py

Input:
    - merged_dic_v1.js   (gruppens JSON)
    - vix.json            (daglig VIX)
    - vvix.json           (daglig VVIX)
    - fear-greed-index.json (daglig Fear & Greed)

Output:
    - merged_dic_v1.js    (uppdaterad med VIX, VVIX, FG, VVIX_VIX)

Logik:
    1. Läser alla 241 datum ur merged_dic
    2. Tar month-end close (sista handelsdagen per månad) från varje serie
    3. Matchar mot de 241 datumen (year+month)
    4. Varje bolag får SAMMA sentiment-array (makrodata, inte bolagsspecifikt)
    5. NaN om datumet saknar data (VVIX börjar 2007, FG börjar 2011)
"""

import json
import pandas as pd
from pathlib import Path

# ── Sökvägar — ändra om filerna ligger annorlunda ──
BASE = Path(__file__).resolve().parent
MERGED_PATH = BASE / "Data" / "merged_dic_v1.js"
VIX_PATH    = BASE / "Data" / "vix.json"
VVIX_PATH   = BASE / "Data" / "vvix.json"
FG_PATH     = BASE / "Data" / "fear-greed-index.json"


def load_vix(path):
    """Laddar VIX → DataFrame med date, VIX (Close)."""
    with open(path, "r") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["Date"])
    df["VIX"] = pd.to_numeric(df["Close"], errors="coerce")
    return df[["date", "VIX"]].dropna()


def load_vvix(path):
    """Laddar VVIX (har header-rader att skippa)."""
    with open(path, "r") as f:
        data = json.load(f)
    # Skippa header-rader där 'Price' är 'Ticker', 'Date', etc.
    rows = []
    for r in data:
        try:
            d = pd.to_datetime(r["Price"])
            v = float(r["Close"])
            rows.append({"date": d, "VVIX": v})
        except (ValueError, TypeError, KeyError):
            continue
    return pd.DataFrame(rows).dropna()


def load_fg(path):
    """Laddar Fear & Greed Index."""
    with open(path, "r") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["FG"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["date", "FG"]].dropna()


def to_monthly_last(df, value_col):
    """
    Aggregerar daglig data till månatlig: tar sista handelsdagens värde.
    Returnerar DataFrame med 'ym' (period) och value_col.
    """
    df = df.sort_values("date").copy()
    df["ym"] = df["date"].dt.to_period("M")
    monthly = df.groupby("ym").last().reset_index()
    return monthly[["ym", value_col]]


def main():
    # ── Läs merged_dic ──
    print(f"Läser {MERGED_PATH}...")
    with open(MERGED_PATH, "r", encoding="utf-8") as f:
        merged = json.load(f)

    # Hämta de 241 datumen (samma för alla bolag)
    first_key = list(merged.keys())[0]
    dates_str = merged[first_key]["date"]
    dates = pd.to_datetime(dates_str)
    periods = dates.to_period("M")
    n_dates = len(dates)
    print(f"  {n_dates} månadsdatum: {dates_str[0]} → {dates_str[-1]}")

    # ── Ladda sentiment-data ──
    print("Laddar VIX...")
    vix_daily = load_vix(VIX_PATH)
    vix_monthly = to_monthly_last(vix_daily, "VIX")
    print(f"  VIX monthly: {len(vix_monthly)} obs")

    print("Laddar VVIX...")
    vvix_daily = load_vvix(VVIX_PATH)
    vvix_monthly = to_monthly_last(vvix_daily, "VVIX")
    print(f"  VVIX monthly: {len(vvix_monthly)} obs")

    print("Laddar Fear & Greed...")
    fg_daily = load_fg(FG_PATH)
    fg_monthly = to_monthly_last(fg_daily, "FG")
    print(f"  FG monthly: {len(fg_monthly)} obs")

    # ── Bygg lookup-dicts: period → value ──
    vix_lookup  = dict(zip(vix_monthly["ym"],  vix_monthly["VIX"]))
    vvix_lookup = dict(zip(vvix_monthly["ym"], vvix_monthly["VVIX"]))
    fg_lookup   = dict(zip(fg_monthly["ym"],   fg_monthly["FG"]))

    # ── Bygg 241-långa arrayer alignade med date ──
    vix_arr = []
    vvix_arr = []
    fg_arr = []
    ratio_arr = []

    matched = {"VIX": 0, "VVIX": 0, "FG": 0}

    for p in periods:
        v_vix  = vix_lookup.get(p)
        v_vvix = vvix_lookup.get(p)
        v_fg   = fg_lookup.get(p)

        vix_arr.append(round(float(v_vix), 4) if v_vix is not None else "NaN")
        vvix_arr.append(round(float(v_vvix), 4) if v_vvix is not None else "NaN")
        fg_arr.append(round(float(v_fg), 4) if v_fg is not None else "NaN")

        if v_vix is not None and v_vvix is not None and v_vix > 0:
            ratio_arr.append(round(float(v_vvix) / float(v_vix), 4))
        else:
            ratio_arr.append("NaN")

        if v_vix is not None:  matched["VIX"] += 1
        if v_vvix is not None: matched["VVIX"] += 1
        if v_fg is not None:   matched["FG"] += 1

    print(f"\nTäckning mot {n_dates} månader:")
    print(f"  VIX:      {matched['VIX']}/{n_dates} ({matched['VIX']/n_dates*100:.0f}%)")
    print(f"  VVIX:     {matched['VVIX']}/{n_dates} ({matched['VVIX']/n_dates*100:.0f}%)")
    print(f"  FG:       {matched['FG']}/{n_dates} ({matched['FG']/n_dates*100:.0f}%)")

    # ── Lägg till i varje bolag ──
    for key in merged:
        merged[key]["VIX"]      = vix_arr
        merged[key]["VVIX"]     = vvix_arr
        merged[key]["FG"]       = fg_arr
        merged[key]["VVIX_VIX"] = ratio_arr

    # ── Spara ──
    print(f"\nSparar {MERGED_PATH}...")
    with open(MERGED_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)

    print("✓ Klart! VIX, VVIX, FG och VVIX_VIX tillagda i merged_dic_v1.js")

    # ── Verifiering ──
    print("\nVerifiering (första bolaget):")
    first = merged[first_key]
    for col in ["VIX", "VVIX", "FG", "VVIX_VIX"]:
        vals = first[col]
        n_valid = sum(1 for v in vals if v != "NaN")
        non_nan = [v for v in vals if v != "NaN"]
        if non_nan:
            print(f"  {col:10s}: {n_valid}/{len(vals)} giltiga, "
                  f"första={non_nan[0]}, sista={non_nan[-1]}")
        else:
            print(f"  {col:10s}: inga giltiga värden!")


if __name__ == "__main__":
    main()
