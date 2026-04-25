import pandas as pd
import numpy as np
from pathlib import Path


def create_equal_weighted_universe_index(
    panel,
    out_path="Data/equal_weighted_crsp_compustat_universe.csv",
    date_col="date",
    stock_id_col="permno",
    ret_col="ret",
    base_level=100.0,
):
    """
    Skapar ett månadsvis lika viktat index från det faktiska CRSP/Compustat-universumet.

    Indexet används som marknadsproxy i stället för officiellt S&P 500-index,
    eftersom portföljerna byggs från det filtrerade CRSP/Compustat-universumet
    och inte från ett strikt punkt-i-tid S&P 500-universum.

    För varje månad beräknas:
        ew_ret = genomsnittlig avkastning för alla aktier i universumet

    Därefter skapas ett indexvärde:
        index_level_t = 100 * prod(1 + ew_ret)

    Output sparas som CSV med:
        date
        universe_ew_ret
        universe_ew_index
        n_stocks
    """

    df = panel.copy()

    # Säkerställ datumformat
    df[date_col] = pd.to_datetime(df[date_col])

    # Säkerställ numerisk avkastning
    df[ret_col] = pd.to_numeric(df[ret_col], errors="coerce")

    # Ta bort observationer utan avkastning eller aktie-id
    df = df.dropna(subset=[date_col, stock_id_col, ret_col])

    # Om CRSP-avkastning ibland ligger i procent, konvertera till decimal
    # Exempel: 5 betyder 5%, medan 0.05 betyder 5%.
    if df[ret_col].abs().median() > 1:
        print("Return column appears to be in percent. Dividing by 100.")
        df[ret_col] = df[ret_col] / 100.0

    # Winsorisera extremvärden lite försiktigt för att undvika att felaktiga ret-värden dominerar indexet
    lo, hi = df[ret_col].quantile([0.001, 0.999])
    df[ret_col] = df[ret_col].clip(lo, hi)

    # Lika viktad månadsavkastning
    ew = (
        df.groupby(date_col)
        .agg(
            universe_ew_ret=(ret_col, "mean"),
            n_stocks=(stock_id_col, "nunique"),
        )
        .reset_index()
        .sort_values(date_col)
    )

    # Skapa indexnivå, ungefär som ett prisindex
    ew["universe_ew_index"] = base_level * (1.0 + ew["universe_ew_ret"]).cumprod()

    # Lägg kolumner i tydlig ordning
    ew = ew[[date_col, "universe_ew_ret", "universe_ew_index", "n_stocks"]]

    # Spara CSV
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ew.to_csv(out_path, index=False)

    print(f"Saved equal-weighted universe index to: {out_path}")
    print(ew["n_stocks"].describe())

    return ew
