"""
Den här filen samlar hela slutmodellen som används i arbetet. Tidigare låg
delar av koden utspridda i flera filer, men här finns datainläsning,
faktorkonstruktion, modellskattning, portföljtest, alfatest och slutliga
resultat i en sammanhängande kodfil. Syftet är att göra körningen lättare
att följa, reproducera och försvara i uppsatsen.

Datan byggs som en aktie-månad-panel från CRSP och Compustat, med
kompletterande makrodata, sentimentdata och en officiell S&P 500-serie.
CRSP används för aktieavkastningar, priser, börsvärde, volym och
likviditetsmått. Compustat används för fundamentala variabler som
bokfört eget kapital, lönsamhet, tillväxt, skuldsättning och kassaflöde.
Compustat-data fördröjs med tre månader för att minska risken att modellen
använder information som inte hade varit tillgänglig vid prediktionstillfället.

En viktig ändring är att det empiriska aktieuniversumet inte behandlas som
ett strikt punkt-i-tid S&P 500-universum. Eftersom portföljerna i praktiken
byggs från ett filtrerat CRSP/Compustat-universum konstrueras därför en egen
marknadsproxy. Denna marknadsproxy beräknas som en lika viktad månadsavkastning
för de aktier som finns i det aktuella universumet. Den används vid beräkning
av MARKNADSRISK och FORETAGSRISK, det vill säga beta och idiosynkratisk risk.
Det gör riskmåtten mer konsekventa med det faktiska investeringsuniversumet.
Den officiella S&P 500-serien behålls däremot som extern benchmark och används
för jämförelse i slutplottarna, inte som marknadsavkastning i själva
faktorkonstruktionen.

Koden sparar även den egna marknadsproxyn som en CSV-fil:
Data/equal_weighted_crsp_compustat_universe.csv. Den filen innehåller bland
annat månadsavkastningen för det lika viktade universumet, ett indexvärde som
startar på 100 och antalet aktier i universumet varje månad. Detta gör det
möjligt att kontrollera att marknadsproxyn faktiskt motsvarar det universum
som används i portföljtestet.

Huvudtestet använder endast dt=1. Det betyder att modellen predikterar
nästa månads aktieavkastning. Detta är en viktig metodändring eftersom
prediktionshorisonten då matchar portföljutvärderingen. Tidigare längre
horisonter, som dt=3, dt=6 och dt=12, kräver egentligen ett separat
holding-period-backtest för att avkastningarna ska kunna tolkas korrekt.
Därför används dt=1 som huvudspecifikation i denna version.

Modellen tränas med ett expanderande out-of-sample-upplägg. För varje
testfönster används bara historisk information som ligger före live-perioden.
Live-perioden används sedan för att skapa prediktioner och portföljer.
Detta gör att testet bättre efterliknar en verklig investeringssituation,
där framtida data inte är känd när modellen skattas.

Modellens refit-frekvens och portföljens ombalanseringsfrekvens är separerade.
Modellen skattas om var tredje månad, medan portföljerna ombalanseras varje
månad. Detta gör att portföljerna bättre matchar dt=1, eftersom prediktionen
gäller nästa månads avkastning, samtidigt som koden inte behöver skatta om
alla regressionsmodeller varje månad. Det minskar beräkningstiden jämfört med
att göra full modellrefit varje månad.

Fyra regressionsmodeller används. OLS används som huvudmodell eftersom den är
transparent, snabb och direkt motsvarar en linjär faktormodell. 
Ridge, Lasso och ElasticNet används som tre olika former av regulariserad
linjär regression. Syftet är inte att hitta en enda optimalt trimmad
maskininlärningsmodell, utan att jämföra hur olika typer av regularisering
påverkar prediktioner och portföljresultat i en faktorinvesteringsmodell.
OLS används som oregulariserad jämförelsemodell. Ridge använder L2-
regularisering, Lasso använder L1-regularisering och ElasticNet används som
en transparent 50/50-blandning av L1- och L2-regularisering med
l1_ratio=0.5.

De regulariserade modellerna använder en månadsbaserad variant av
TimeSeriesSplit i stället för vanlig KFold, eftersom observationerna har en
tidsordning och hyperparametrarna bör väljas utan att tidsstrukturen bryts.
CV-delningen görs på hela kalendermånader i stället för enskilda panelrader. Ridge skattas över ett logaritmiskt alpha-grid från 10^-3 till 10^3.
Lasso och ElasticNet skattas över samma logaritmiska alpha-grid från
10^-7 till 10^-3. ElasticNet använder fast l1_ratio=0.5.

Dessa gridar är avsiktligt anpassade till att målvariabeln är månatlig
aktieavkastning i decimalform och att signal-brus-kvoten i sådan data är låg.

Makro- och sentimentinteraktioner hanteras försiktigare än i den tidigare
versionen. Aktiefaktorer standardiseras tvärsnittligt per månad, medan
makro- och sentimentvariabler standardiseras över tid med hjälp av
träningsperioden. Detta är viktigt eftersom variabler som VIX, VVIX,
kreditspreadar och räntespreadar är gemensamma för alla aktier under samma
månad. Om de standardiseras tvärsnittligt inom månaden försvinner deras
variation. Den här versionen undviker det problemet.

Interaktionsmodellerna har förenklats. Interaction-only-modellerna har tagits
bort från huvudanalysen. Det beror på att interaktionstermer normalt är mest
tolkningsbara tillsammans med sina huvudeffekter. I denna version testas därför
fyra konfigurationer: raw_22, raw_plus_interactions, grouped_8 och
grouped_plus_interactions. raw_22 använder de enskilda faktorerna, grouped_8
använder faktorgrupper, och plus_interactions-varianterna lägger till
makro- och sentimentinteraktioner ovanpå huvudfaktorerna. Detta följer en mer
naturlig hierarkisk modellstruktur där huvudfaktorer fångar genomsnittliga
faktoreffekter och interaktioner fångar hur effekterna varierar med
marknadsregimer.

Portföljerna byggs som procentandelar av det aktuella aktieuniversumet i varje
månad. Huvudvarianterna är 20% och 10%, både som long-only och long/short.
5%-portföljer används inte eftersom de blir mer koncentrerade och lättare kan
drivas av enskilda aktier. Long-only-portföljerna väljer aktier med högst
predikterad avkastning. Long/short-portföljerna går lång de högst rankade
aktierna och kort de lägst rankade aktierna.

Transaktionskostnader inkluderas vid varje ombalansering. Resultaten sparas
både brutto och netto. Nettoresultaten är viktigast för slutsatserna eftersom
de visar hur mycket av avkastningen som finns kvar efter kostnader. Detta är
särskilt viktigt eftersom modeller med interaktioner ofta kan skapa högre
omsättning i portföljen, vilket gör att de kan se bättre ut brutto men svagare
ut netto.

Alfatesterna görs med en officiell Fama-French-fil. Koden kontrollerar om
Fama-French-faktorerna är angivna i procent eller decimalform och konverterar
vid behov. Long-only-portföljer utvärderas som excess return genom att dra av
riskfri ränta, medan long/short-portföljer behandlas som självfinansierande
strategier där riskfri ränta inte dras av på samma sätt. Det huvudsakliga
alfamåttet i huvudresultatfilen hämtas från FF5 plus momentum. Alfa för
CAPM, FF3, Carhart, FF5 och FF5 plus momentum sparas dessutom i en separat
CSV-fil för robusthetskontroll.

I slutet sparas huvudresultaten i Results/final_results.csv. En separat fil,
Results/alpha_tests_all_models.csv, sparar alla alfatester för CAPM, FF3,
Carhart, FF5 och FF5 plus momentum. Varje rad i den
filen motsvarar en strategi-version, alltså en viss kombination av fönster,
konfiguration, regression, portföljtyp och dt. Resultatfilen innehåller bland
annat brutto- och nettoavkastning, Sharpekvot, volatilitet, drawdown,
hit rate, informationskoefficient, alfa, t-statistik, p-värden, omsättning
och de viktigaste faktorerna enligt modellens koefficienter.

Koden producerar också två jämförelseplottar mot officiell S&P 500. Den första
visar genomsnittlig nettoavkastning för long-only-portföljer per konfiguration
jämfört med S&P 500. Den andra visar motsvarande jämförelse för long/short.
S&P 500 används här bara som extern benchmark. Long/short-jämförelsen ska
tolkas försiktigt eftersom en long/short-portfölj inte är direkt jämförbar
med ett long-only-index, men grafen ger ändå en tydlig referenspunkt.

Sammanfattningsvis är denna version av koden mer försiktig och lättare att
försvara än tidigare versioner. Den använder en marknadsproxy som matchar
det faktiska aktieuniversumet, fokuserar på dt=1, skiljer mellan modellrefit
och portföljombalansering, tar hänsyn till transaktionskostnader, använder
tydligare regressionsmodeller och tar bort interaction-only-specifikationer.
Målet är därför inte att maximera en enskild toppstrategi, utan att jämföra
fördefinierade faktormodeller på ett mer robust och transparent sätt.
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False


# Jag vill inte dölja alla varningar, eftersom vissa kan visa riktiga problem.
# Därför filtreras bara sådant som är väntat och inte viktigt för analysen.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except ImportError:
    pass

warnings.filterwarnings("ignore", message=".*invalid value encountered.*")
warnings.filterwarnings("ignore", message=".*divide by zero.*")
warnings.filterwarnings("ignore", message=".*Mean of empty slice.*")
warnings.filterwarnings("ignore", message=".*Could not infer format.*")


# ═══════════════════════════════════════════════════════════════════════════
# 1. REGRESSIONSMODELLER
# ═══════════════════════════════════════════════════════════════════════════

N_TSCV_SPLITS = 3


def _month_time_series_cv(dates, n_splits=N_TSCV_SPLITS):
    """
    Skapar TimeSeriesSplit på unika månader i stället för på panelrader.

    sklearns vanliga TimeSeriesSplit delar efter radposition. I en aktie-månad-
    panel kan det innebära att samma månad hamnar delvis i träning och delvis i
    validering. Den här hjälpfunktionen låter varje valideringsfold bestå av
    hela månader som ligger efter träningsmånaderna.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    unique_months = np.array(sorted(dates.dropna().unique()))

    if len(unique_months) <= n_splits + 1:
        fallback_splits = min(n_splits, max(len(unique_months) - 1, 2))
        return TimeSeriesSplit(n_splits=fallback_splits)

    month_cv = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_month_idx, val_month_idx in month_cv.split(unique_months):
        train_months = set(unique_months[train_month_idx])
        val_months = set(unique_months[val_month_idx])
        train_idx = np.flatnonzero(dates.isin(train_months).values)
        val_idx = np.flatnonzero(dates.isin(val_months).values)
        if len(train_idx) > 0 and len(val_idx) > 0:
            splits.append((train_idx, val_idx))

    return splits if splits else TimeSeriesSplit(n_splits=n_splits)


def _cv_from_dates(train_dates):
    """Returnerar månadsbaserad CV om datum finns, annars vanlig TimeSeriesSplit."""
    if train_dates is None:
        return TimeSeriesSplit(n_splits=N_TSCV_SPLITS)
    return _month_time_series_cv(train_dates, n_splits=N_TSCV_SPLITS)


def _fit_ols(X, y, train_dates=None):
    """OLS används som huvudmodell."""
    m = LinearRegression(fit_intercept=True)
    m.fit(X, y)

    coef = m.coef_

    return (
        np.concatenate([[m.intercept_], coef]),
        {
            "alpha": np.nan,
            "l1_ratio": np.nan,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-8)),
        },
    )


def _fit_ridge(X, y, train_dates=None):
    m = RidgeCV(
        alphas=np.logspace(-3, 3, 25),
        cv=_cv_from_dates(train_dates),
        fit_intercept=True,
    )
    m.fit(X, y)

    coef = m.coef_

    return (
        np.concatenate([[m.intercept_], coef]),
        {
            "alpha": float(m.alpha_),
            "l1_ratio": 0.0,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-8)),
        },
    )


def _fit_lasso(X, y, train_dates=None):
    m = LassoCV(
        alphas=np.logspace(-7, -3, 30),
        fit_intercept=True,
        cv=_cv_from_dates(train_dates),
        max_iter=30000,
        tol=1e-5,
        random_state=42,
        n_jobs=-1,
    )
    m.fit(X, y)

    coef = m.coef_
    n_nonzero = int(np.sum(np.abs(coef) > 1e-8))

    if n_nonzero == 0:
        print("      WARNING: Lasso selected zero coefficients.")

    return (
        np.concatenate([[m.intercept_], coef]),
        {
            "alpha": float(m.alpha_),
            "l1_ratio": 1.0,
            "n_nonzero": n_nonzero,
        },
    )


def _fit_elasticnet(X, y, train_dates=None):
    m = ElasticNetCV(
        l1_ratio=[0.50],
        alphas=np.logspace(-7, -3, 30),
        fit_intercept=True,
        cv=_cv_from_dates(train_dates),
        max_iter=30000,
        tol=1e-5,
        random_state=42,
        n_jobs=-1,
    )
    m.fit(X, y)

    coef = m.coef_
    n_nonzero = int(np.sum(np.abs(coef) > 1e-8))

    if n_nonzero == 0:
        print("      WARNING: ElasticNet selected zero coefficients.")

    return (
        np.concatenate([[m.intercept_], coef]),
        {
            "alpha": float(m.alpha_),
            "l1_ratio": float(m.l1_ratio_),
            "n_nonzero": n_nonzero,
        },
    )
    
REGRESSORS = {
    "ols": _fit_ols,
    "ridge": _fit_ridge,
    "lasso": _fit_lasso,
    "elasticnet": _fit_elasticnet,
}


# ═══════════════════════════════════════════════════════════════════════════
# SIC-SEKTORER
# ═══════════════════════════════════════════════════════════════════════════

def _map_sic2_to_sector(sic2):
    """Mappar tvåsiffrig SIC-kod till bred sektor enligt teammate-logiken."""
    if pd.isna(sic2):
        return None
    try:
        sic2 = int(sic2)
    except (ValueError, TypeError):
        return None

    if sic2 in [13, 29]:
        return "Energy"
    if sic2 in [10, 12, 14]:
        return "Materials"
    if 20 <= sic2 <= 23 or sic2 == 27 or 50 <= sic2 <= 59 or 70 <= sic2 <= 72:
        return "Consumer"
    if sic2 in [28, 38, 80]:
        return "Pharma_Healthcare"
    if sic2 in [35, 36, 37, 73]:
        return "Tech"
    if 24 <= sic2 <= 39 or 40 <= sic2 <= 47:
        return "Industrials"
    if sic2 == 49:
        return "Utilities"
    if 60 <= sic2 <= 69:
        return "Financials"
    return "Other"


def _add_sic_sector(df, sic_col="SICCD"):
    """Lägger till SIC2 och sic_sector om SIC-kolumn finns i panelen."""
    df = df.copy()
    if sic_col not in df.columns:
        print(f"  SIC sector: {sic_col} not found; sector filter unavailable")
        df["SIC2"] = np.nan
        df["sic_sector"] = None
        return df

    sic_numeric = pd.to_numeric(df[sic_col], errors="coerce")
    df["SIC2"] = np.floor(sic_numeric / 100).astype("float")
    df["sic_sector"] = df["SIC2"].apply(_map_sic2_to_sector)
    print(
        "  SIC sector mapping added: "
        f"{df['sic_sector'].nunique(dropna=True)} sectors, "
        f"{df['sic_sector'].isna().mean():.1%} missing rows"
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. PANELDATA OCH FAKTORER
# ═══════════════════════════════════════════════════════════════════════════

def _read_sentiment(path, date_col, value_col, name):
    """Läser in daglig sentimentdata och gör om den till månadsdata."""
    if path is None:
        return None

    print(f"  Reading {name}...")

    if str(path).endswith(".json"):
        import json
        with open(path) as f:
            df = pd.DataFrame(json.load(f))
    else:
        df = pd.read_csv(path)

    dcol = next((c for c in [date_col, "Date", "date", "Price"] if c in df.columns), None)
    vcol = next((c for c in [value_col, "Close", "Adj Close", "value"] if c in df.columns), None)

    if dcol is None or vcol is None:
        print(f"    {name}: missing columns, skipping")
        return None

    df["_d"] = pd.to_datetime(df[dcol], errors="coerce")
    df["_v"] = pd.to_numeric(df[vcol], errors="coerce")
    df = df.dropna(subset=["_d", "_v"])

    df["ym"] = df["_d"].dt.to_period("M")
    monthly = df.sort_values("_d").groupby("ym").last().reset_index()
    monthly["date"] = monthly["ym"].dt.to_timestamp("M")
    monthly = monthly.rename(columns={"_v": name})

    print(f"    {name}: {len(monthly)} monthly observations")
    return monthly[["date", name]]


def _load_sp500_monthly(sp500_path):
    """
    Läser in officiell S&P 500-data och gör om den till månadsavkastning.
    Den används bara som benchmark, inte som marknadsavkastning i beta/ivol.
    """
    if sp500_path is None:
        return None

    try:
        sp = pd.read_csv(sp500_path)
        date_col = next((c for c in ["Date", "date", "DATE"] if c in sp.columns), None)
        price_col = next(
            (c for c in ["Adj Close", "Close", "close", "adj_close"] if c in sp.columns),
            None,
        )

        if date_col is None or price_col is None:
            raise ValueError(f"Missing date/price columns in {sp500_path}")

        sp[date_col] = pd.to_datetime(sp[date_col], errors="coerce")
        sp[price_col] = pd.to_numeric(sp[price_col], errors="coerce")
        sp = sp.dropna(subset=[date_col, price_col]).sort_values(date_col)
        sp["ym"] = sp[date_col].dt.to_period("M")

        sp_m = (
            sp.groupby("ym")[price_col]
            .last()
            .reset_index()
            .rename(columns={price_col: "sp500_index"})
        )
        sp_m["date"] = sp_m["ym"].dt.to_timestamp("M")
        sp_m["sp500_ret"] = sp_m["sp500_index"].pct_change()
        sp_m = sp_m[["date", "sp500_ret", "sp500_index"]].dropna()

        print(
            f"  Benchmark: S&P 500 from {sp_m['date'].min():%Y-%m} "
            f"to {sp_m['date'].max():%Y-%m}"
        )
        return sp_m

    except Exception as e:
        print(f"  WARNING: could not load S&P 500 benchmark ({e})")
        return None


def _attach_sp500(monthly, sp500_path):
    """
    Lägger till marknadsproxy och benchmark.

    mkt_ret används till MARKNADSRISK och FORETAGSRISK. Eftersom universumet
    inte är strikt S&P 500 sätts mkt_ret till lika viktad månadsavkastning för
    det egna CRSP/Compustat-universumet. Officiell S&P 500 behålls bara som
    benchmark för jämförelser och plottar.
    """
    monthly = monthly.copy()

    universe = (
        monthly.dropna(subset=["date", "stock_id", "ret"])
        .groupby("date")
        .agg(
            universe_ew_ret=("ret", "mean"),
            n_universe_market=("stock_id", "nunique"),
        )
        .reset_index()
        .sort_values("date")
    )

    universe["universe_ew_index"] = 100.0 * (1.0 + universe["universe_ew_ret"]).cumprod()

    out_path = Path("Data/equal_weighted_crsp_compustat_universe.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(out_path, index=False)

    print(f"  Market: equal-weighted own universe saved to {out_path}")
    print(
        f"  Market: universe from {universe['date'].min():%Y-%m} "
        f"to {universe['date'].max():%Y-%m}, "
        f"avg stocks = {universe['n_universe_market'].mean():.0f}"
    )

    monthly = monthly.merge(universe, on="date", how="left")
    monthly["mkt_ret"] = monthly["universe_ew_ret"]

    sp_m = _load_sp500_monthly(sp500_path)
    if sp_m is not None:
        monthly = monthly.merge(sp_m, on="date", how="left")

    return monthly


def build_panel(crsp_path, compustat_path,
                macro_path=None, vix_path=None, vvix_path=None, fg_path=None,
                sp500_path=None):
    """Bygger en aktie-månad-panel med aktiedata, fundamentala faktorer och makrodata."""
    t0 = time.time()

    print("Step 1/5: Reading CRSP (daily → monthly)...")
    crsp = pd.read_csv(crsp_path, low_memory=False)
    crsp["date"] = pd.to_datetime(crsp["date"])

    # CRSP RET kompletteras med DLRET när delisting-avkastning finns.
    # Om både RET och DLRET finns används (1+RET)*(1+DLRET)-1.
    # Om endast en av dem finns används den tillgängliga avkastningen.
    ret_raw = pd.to_numeric(crsp["RET"], errors="coerce")
    if "DLRET" in crsp.columns:
        dlret = pd.to_numeric(crsp["DLRET"], errors="coerce")
        ret_combined = (1.0 + ret_raw.fillna(0.0)) * (1.0 + dlret.fillna(0.0)) - 1.0
        ret_combined[ret_raw.isna() & dlret.isna()] = np.nan
        crsp["ret"] = ret_combined
        print(f"  CRSP: included DLRET in monthly return construction ({dlret.notna().sum():,} non-missing DLRET rows)")
    else:
        crsp["ret"] = ret_raw
        print("  CRSP: DLRET column not found; using RET only")

    crsp["prc_abs"] = pd.to_numeric(crsp["PRC"], errors="coerce").abs()
    crsp["market_cap"] = crsp["SHROUT"] * crsp["prc_abs"]

    if "VOL" in crsp.columns:
        crsp["VOL"] = pd.to_numeric(crsp["VOL"], errors="coerce")
        crsp["dollar_vol"] = crsp["prc_abs"] * crsp["VOL"]
    else:
        crsp["dollar_vol"] = np.nan

    crsp["ym"] = crsp["date"].dt.to_period("M")

    print(
        f"  {len(crsp):,} daily rows, {crsp['PERMNO'].nunique():,} stocks "
        f"({time.time() - t0:.0f}s)"
    )

    cum_ret = (
        crsp.dropna(subset=["ret"])
        .groupby(["PERMNO", "ym"])["ret"]
        .apply(lambda x: (1 + x).prod() - 1)
        .rename("ret")
        .reset_index()
    )

    daily_vol = (
        crsp.dropna(subset=["ret"])
        .groupby(["PERMNO", "ym"])["ret"]
        .std()
        .rename("daily_vol")
        .reset_index()
    )

    dollar_vol = (
        crsp.dropna(subset=["dollar_vol"])
        .groupby(["PERMNO", "ym"])["dollar_vol"]
        .sum()
        .rename("monthly_dollar_vol")
        .reset_index()
    )

    id_cols = ["PERMNO", "ym", "market_cap", "SHROUT", "prc_abs"]
    for c in ["TICKER", "COMNAM", "NCUSIP", "SICCD"]:
        if c in crsp.columns:
            id_cols.append(c)

    last_day = (
        crsp.sort_values(["PERMNO", "date"])
        .groupby(["PERMNO", "ym"])
        .last()
        .reset_index()
    )
    last_day = last_day[[c for c in id_cols if c in last_day.columns]]

    del crsp
    gc.collect()

    monthly = (
        cum_ret.merge(last_day, on=["PERMNO", "ym"], how="inner")
        .merge(daily_vol, on=["PERMNO", "ym"], how="left")
        .merge(dollar_vol, on=["PERMNO", "ym"], how="left")
    )

    del cum_ret, last_day, daily_vol, dollar_vol
    gc.collect()

    monthly["date"] = monthly["ym"].dt.to_timestamp("M")
    monthly = (
        monthly.rename(columns={"PERMNO": "stock_id"})
        .sort_values(["stock_id", "date"])
        .reset_index(drop=True)
    )

    monthly = _attach_sp500(monthly, sp500_path)
    monthly = _add_sic_sector(monthly, sic_col="SICCD")

    print(
        f"  Monthly panel: {len(monthly):,} rows, "
        f"{monthly['stock_id'].nunique():,} stocks, "
        f"{monthly['date'].nunique()} months ({time.time() - t0:.0f}s)"
    )

    print("Step 2/5: Reading Compustat (quarterly → monthly merge)...")
    comp = pd.read_csv(compustat_path, low_memory=False)
    comp["datadate"] = pd.to_datetime(comp["datadate"])
    comp["cusip8"] = comp["cusip"].astype(str).str[:8]

    FIELDS = {
        "ceqq": "book_equity",
        "atq": "total_assets",
        "oiadpq": "ebit",
        "piq": "pretax_income",
        "revtq": "revenue",
        "dlcq": "debt_short",
        "dlttq": "debt_long",
        "cogsq": "cogs",
        "ltq": "total_liabilities",
        "saleq": "sales",
        "oancfy": "oper_cashflow",
    }

    available = {k: v for k, v in FIELDS.items() if k in comp.columns}

    # fyearq/fqtr används bara för att göra om oancfy från year-to-date
    # till kvartalsvis kassaflöde. Om de inte finns används kalenderår som reserv.
    meta_cols = [c for c in ["fyearq", "fqtr"] if c in comp.columns]
    comp = comp[["cusip8", "datadate"] + meta_cols + list(available.keys())].rename(columns=available)

    for c in comp.columns[2:]:
        comp[c] = pd.to_numeric(comp[c], errors="coerce")

    if "oper_cashflow" in comp.columns and "oancfy" in available:
        # oancfy i Compustat är normalt year-to-date. För CFP vill vi ha ett
        # kvartalsvis kassaflöde, annars blir Q4 automatiskt större än Q1-Q3.
        comp = comp.sort_values(["cusip8", "datadate"]).copy()
        comp["oper_cashflow_ytd"] = comp["oper_cashflow"]

        if {"fyearq", "fqtr"}.issubset(comp.columns):
            prev_ytd = comp.groupby(["cusip8", "fyearq"])["oper_cashflow_ytd"].shift(1)
            first_quarter = comp["fqtr"].fillna(1).round().eq(1)
            comp["oper_cashflow"] = np.where(
                first_quarter,
                comp["oper_cashflow_ytd"],
                comp["oper_cashflow_ytd"] - prev_ytd,
            )
        else:
            comp["_cashflow_year"] = comp["datadate"].dt.year
            prev_ytd = comp.groupby(["cusip8", "_cashflow_year"])["oper_cashflow_ytd"].shift(1)
            first_obs_in_year = comp.groupby(["cusip8", "_cashflow_year"]).cumcount().eq(0)
            comp["oper_cashflow"] = np.where(
                first_obs_in_year,
                comp["oper_cashflow_ytd"],
                comp["oper_cashflow_ytd"] - prev_ytd,
            )
            comp.drop(columns=["_cashflow_year"], inplace=True)

        comp["oper_cashflow"] = pd.to_numeric(comp["oper_cashflow"], errors="coerce")
        comp.loc[~np.isfinite(comp["oper_cashflow"]), "oper_cashflow"] = np.nan
        print("  Converted oancfy from year-to-date to quarterly operating cash flow")

    # Jag antar att rapporterad kvartalsdata blir tillgänglig efter ungefär tre månader.
    comp["avail_date"] = comp["datadate"] + pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
    comp = comp.sort_values(["cusip8", "avail_date"])

    print(
        f"  {len(comp):,} rows, {comp['cusip8'].nunique()} firms "
        f"({time.time() - t0:.0f}s)"
    )

    if "NCUSIP" in monthly.columns:
        monthly["cusip8"] = monthly["NCUSIP"].astype(str).str[:8]
    else:
        monthly["cusip8"] = ""

    merge_cols = [c for c in comp.columns if c != "cusip8"]
    parts = []

    for cid, group in monthly.groupby("cusip8"):
        fund = comp.loc[comp["cusip8"] == cid, merge_cols].copy()

        if fund.empty:
            g = group.copy()
            for fc in available.values():
                if fc not in g.columns:
                    g[fc] = np.nan
            parts.append(g)
            continue

        parts.append(pd.merge_asof(
            group.sort_values("date"),
            fund.sort_values("avail_date"),
            left_on="date",
            right_on="avail_date",
            direction="backward",
        ))

    df = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["stock_id", "date"])
        .reset_index(drop=True)
    )

    del parts, comp
    gc.collect()

    print(f"  Merged panel: {len(df):,} rows ({time.time() - t0:.0f}s)")

    MACRO_COLS = [
        "inflation_yoy",
        "rate_change",
        "term_spread",
        "credit_spread",
        "ip_growth_yoy",
        "unemployment_change",
    ]

    if macro_path:
        print("Step 3/5: Macro data...")
        macro = pd.read_csv(macro_path)
        if "observation_date" in macro.columns:
            macro["date"] = pd.to_datetime(macro["observation_date"]) + pd.offsets.MonthEnd(0)
        else:
            macro["date"] = pd.to_datetime(macro["date"])

        avail_macro = [m for m in MACRO_COLS if m in macro.columns]
        df = df.merge(macro[["date"] + avail_macro].sort_values("date"), on="date", how="left")
        print(f"  Merged: {avail_macro}")
    else:
        print("Step 3/5: No macro data")

    print("Step 4/5: Sentiment data...")
    for path, dcol, vcol, name in [
        (vix_path, "Date", "Close", "VIX"),
        (vvix_path, "Price", "Close", "VVIX"),
        (fg_path, "date", "value", "FG"),
    ]:
        result = _read_sentiment(path, dcol, vcol, name)
        if result is not None:
            df = df.merge(result, on="date", how="left")

    if "VIX" in df.columns and "VVIX" in df.columns:
        df["VVIX_VIX"] = df["VVIX"] / df["VIX"].replace(0, np.nan)

    print("Step 5/5: Computing factors...")

    def _momentum(g, window):
        g = g.sort_values("date")
        log_ret = np.log1p(g["ret"])
        col = f"MOM{window}_1"
        g[col] = np.exp(log_ret.rolling(window - 1, min_periods=window - 1).sum().shift(1)) - 1
        return g[[col]]

    df["MOM12_1"] = (
        df.groupby("stock_id", group_keys=False)
        .apply(lambda g: _momentum(g, 12))["MOM12_1"]
        .values
    )
    df["MOM6_1"] = (
        df.groupby("stock_id", group_keys=False)
        .apply(lambda g: _momentum(g, 6))["MOM6_1"]
        .values
    )

    df["REV1"] = df.groupby("stock_id")["ret"].shift(1)

    df["BM"] = df["book_equity"] / df["market_cap"]
    df.loc[df["BM"] < 0, "BM"] = np.nan
    df["EP"] = df["pretax_income"] / df["market_cap"]
    df["ROA"] = df["ebit"] / df["total_assets"]
    df["OP"] = df["ebit"] / df["book_equity"]
    df.loc[df["book_equity"].abs() < 1e-6, "OP"] = np.nan
    df["ROE"] = df["pretax_income"] / df["book_equity"]
    df.loc[df["book_equity"].abs() < 1e-6, "ROE"] = np.nan
    df["GP"] = (df["revenue"] - df["cogs"].fillna(0)) / df["total_assets"]

    if "oper_cashflow" in df.columns:
        df["CFP"] = df["oper_cashflow"] / df["market_cap"]

    df["MARGIN"] = df["ebit"] / df["revenue"]
    df.loc[df["revenue"].abs() < 1e-6, "MARGIN"] = np.nan

    total_debt = df["debt_short"].fillna(0) + df["debt_long"].fillna(0)
    df["LEVERAGE"] = total_debt / df["book_equity"]
    df.loc[df["book_equity"].abs() < 1e-6, "LEVERAGE"] = np.nan
    df["SOLIDITY"] = df["book_equity"] / df["total_assets"]
    df["LOG_MCAP"] = np.log(df["market_cap"].clip(lower=1e-8))

    df["VOL12"] = df.groupby("stock_id")["ret"].transform(
        lambda x: x.rolling(12, min_periods=12).std()
    )
    df["TURNOVER"] = np.log(df["monthly_dollar_vol"].clip(lower=1))

    BETA_WINDOW = 24
    MIN_OBS = 18
    print(f"  Computing BETA/IVOL ({BETA_WINDOW}-month rolling)...")

    def _beta_ivol(g):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        beta_arr = np.full(n, np.nan)
        ivol_arr = np.full(n, np.nan)
        ret_v = g["ret"].values
        mkt_v = g["mkt_ret"].values

        for i in range(BETA_WINDOW, n):
            y = ret_v[i - BETA_WINDOW:i]
            x = mkt_v[i - BETA_WINDOW:i]
            mask = np.isfinite(y) & np.isfinite(x)
            if mask.sum() < MIN_OBS:
                continue
            yc, xc = y[mask], x[mask]
            cov_mat = np.cov(xc, yc, ddof=1)
            var_x = cov_mat[0, 0]
            if var_x > 1e-12:
                b = cov_mat[0, 1] / var_x
                a = yc.mean() - b * xc.mean()
                resid = yc - a - b * xc
                beta_arr[i] = b
                ivol_arr[i] = np.std(resid, ddof=1)

        g["MARKNADSRISK"] = beta_arr
        g["FORETAGSRISK"] = ivol_arr
        return g[["MARKNADSRISK", "FORETAGSRISK"]]

    beta_res = df.groupby("stock_id", group_keys=False).apply(_beta_ivol)
    df["MARKNADSRISK"] = beta_res["MARKNADSRISK"].values
    df["FORETAGSRISK"] = beta_res["FORETAGSRISK"].values

    for src, dst in [
        ("ebit", "GROWTH"),
        ("SHROUT", "CAPALLOC"),
        ("total_assets", "ASSET_GROWTH"),
    ]:
        if src not in df.columns:
            continue
        lag = df.groupby("stock_id")[src].shift(12)
        df[dst] = ((df[src] - lag) / lag.abs().replace(0, np.nan)).clip(-5, 5)

    if "sales" in df.columns:
        lag = df.groupby("stock_id")["sales"].shift(12)
        df["SALES_GROWTH_YOY"] = ((df["sales"] - lag) / lag.abs().replace(0, np.nan)).clip(-5, 5)

    winsorize_cols = [
        "BM", "EP", "ROA", "ROE", "LEVERAGE", "GP", "OP", "CFP",
        "SOLIDITY", "ASSET_GROWTH", "SALES_GROWTH_YOY",
        "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER",
        "MARGIN", "GROWTH", "MARKNADSRISK", "FORETAGSRISK", "CAPALLOC",
    ]

    for col in winsorize_cols:
        if col not in df.columns:
            continue
        lo = df.groupby("date")[col].transform(lambda x: x.quantile(0.01))
        hi = df.groupby("date")[col].transform(lambda x: x.quantile(0.99))
        df[col] = df[col].clip(lower=lo, upper=hi)

    df["fwd_ret"] = df.groupby("stock_id")["ret"].shift(-1)

    print(
        f"  Done: {len(df):,} rows, {df['stock_id'].nunique()} stocks "
        f"({time.time() - t0:.0f}s)"
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. FAKTORGRUPPER
# ═══════════════════════════════════════════════════════════════════════════

FACTOR_GROUPS = {
    "VALUE": ["BM", "EP", "CFP"],
    "MOMENTUM": ["MOM12_1", "MOM6_1"],
    "QUALITY": ["ROA", "ROE", "OP", "GP", "MARGIN"],
    "SIZE": ["LOG_MCAP"],
    "GROWTH": ["ASSET_GROWTH", "SALES_GROWTH_YOY", "GROWTH", "CAPALLOC"],
    "REVERSAL": ["REV1"],
    "LIQUIDITY": ["TURNOVER"],
    "RISK": ["LEVERAGE", "SOLIDITY", "VOL12", "MARKNADSRISK", "FORETAGSRISK"],
}

SIGN_FLIP = {
    "LEVERAGE": -1,
    "VOL12": -1,
    "LOG_MCAP": -1,
    "CAPALLOC": -1,
    "MARKNADSRISK": -1,
    "FORETAGSRISK": -1,
}


def build_grouped_factors(df):
    """Bygger faktorgrupper som genomsnitt av standardiserade faktorer."""
    grouped_cols = []
    for group_name, components in FACTOR_GROUPS.items():
        available = [c for c in components if c in df.columns]
        if not available:
            continue
        z_components = []
        for comp in available:
            zc = f"_z_{comp}"
            grouped = df.groupby("date")[comp]
            df[zc] = (df[comp] - grouped.transform("mean")) / grouped.transform("std")
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan)
            if comp in SIGN_FLIP:
                df[zc] = df[zc] * SIGN_FLIP[comp]
            z_components.append(zc)
        col_name = f"GRP_{group_name}"
        df[col_name] = df[z_components].mean(axis=1)
        grouped_cols.append(col_name)
        df.drop(columns=z_components, inplace=True)
        print(f"  {col_name:<20s} = avg({', '.join(available)})")
    return df, grouped_cols


def build_interactions_on_window(panel, base_factors, signals, train_end_date):
    """Bygger interaktioner mellan makro-/sentimentsignaler och aktiefaktorer."""
    interaction_cols = []
    fac_z_data = {}

    for fac in base_factors:
        if fac not in panel.columns:
            continue
        grouped = panel.groupby("date")[fac]
        zc = (panel[fac] - grouped.transform("mean")) / grouped.transform("std")
        zc = zc.replace([np.inf, -np.inf], np.nan).fillna(0)
        fac_z_data[fac] = zc.values

    train_mask = panel["date"] < train_end_date
    new_cols = {}

    for signal in signals:
        if signal not in panel.columns:
            continue
        train_monthly = panel[train_mask].groupby("date")[signal].first()
        ts_mean = train_monthly.mean()
        ts_std = train_monthly.std()
        if ts_std < 1e-10 or pd.isna(ts_std):
            continue
        sig_std = ((panel[signal] - ts_mean) / ts_std).fillna(0).values
        for fac, fac_z_arr in fac_z_data.items():
            name = f"{signal}_x_{fac}"
            new_cols[name] = sig_std * fac_z_arr
            interaction_cols.append(name)

    if new_cols:
        new_df = pd.DataFrame(new_cols, index=panel.index)
        panel = pd.concat([panel, new_df], axis=1)

    return panel, interaction_cols


# ═══════════════════════════════════════════════════════════════════════════
# 4. OUT-OF-SAMPLE-MODELL
# ═══════════════════════════════════════════════════════════════════════════

class FactorModel:
    """Expanderande out-of-sample-modell."""

    STOCK_FACTORS = [
        "BM", "EP", "CFP", "ROA", "ROE", "OP", "GP", "MARGIN", "GROWTH",
        "LEVERAGE", "SOLIDITY", "LOG_MCAP", "ASSET_GROWTH", "SALES_GROWTH_YOY",
        "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER",
        "MARKNADSRISK", "FORETAGSRISK", "CAPALLOC",
    ]

    MACRO_FACTORS = [
        "inflation_yoy", "rate_change", "term_spread",
        "credit_spread", "ip_growth_yoy", "unemployment_change",
    ]

    SENTIMENT_FACTORS = ["VIX", "VVIX", "FG", "VVIX_VIX"]

    def __init__(self):
        self._panel = None
        self._oos_results = {}
        self._portfolios = {}
        self._coef_history = []
        self._features = []
        self._reg_type = None
        self.parametres = []
        self.dt = 1

    def load_data(self, crsp_path, compustat_path,
                  macro_path=None, vix_path=None, vvix_path=None,
                  fg_path=None, sp500_path=None):
        self._panel = build_panel(
            crsp_path,
            compustat_path,
            macro_path,
            vix_path,
            vvix_path,
            fg_path,
            sp500_path=sp500_path,
        )
        all_factors = self.STOCK_FACTORS + self.MACRO_FACTORS + self.SENTIMENT_FACTORS
        self.parametres = [f for f in all_factors if f in self._panel.columns]
        self.dt = 1
        print(f"\nData loaded: {self._panel['stock_id'].nunique()} stocks, {len(self.parametres)} factors")

    def _zscore(self, df, factors):
        """Standardiserar faktorer tvärsnittligt per månad."""
        z_cols = []
        for f in factors:
            if f not in df.columns:
                continue
            zc = f"z_{f}"
            grouped = df.groupby("date")[f]
            df[zc] = (df[f] - grouped.transform("mean")) / grouped.transform("std")
            df[zc] = df[zc].replace([np.inf, -np.inf], np.nan).fillna(0)
            z_cols.append(zc)
        return df, z_cols

    def run_oos(self, reg_type="ridge", live_months=42, rebal_months=3):
        """Tränar på historisk data och gör prediktioner i live-perioden."""
        if reg_type not in REGRESSORS:
            raise ValueError(f"reg_type must be one of: {list(REGRESSORS.keys())}")
        if self._panel is None:
            raise ValueError("Call load_data() first.")

        self._reg_type = reg_type
        fit_fn = REGRESSORS[reg_type]
        print(f"\nRegression: {reg_type.upper()}")

        df = self._panel.copy()
        prebuilt = [p for p in self.parametres if p in df.columns and (p.startswith("GRP_") or "_x_" in p)]
        raw = [p for p in self.parametres if p not in prebuilt]
        df, z_cols = self._zscore(df, raw)
        features = z_cols + prebuilt

        months = sorted(df["date"].unique())
        n = len(months)
        live_idx = max(n - live_months, 0)
        train_end = months[live_idx - 1] if live_idx > 0 else months[0]

        train_df = df[df["date"] <= train_end]
        coverage = train_df[features].notna().mean()
        features = [f for f in features if coverage[f] >= 0.30]

        print(f"  Features (≥30% coverage): {len(features)}")
        print(f"  TRAIN:  → {pd.Timestamp(train_end):%Y-%m}  ({live_idx} months)")
        print(f"  LIVE:   → {pd.Timestamp(months[-1]):%Y-%m}  ({n - live_idx} months)")

        live_months_list = [m for m in months if m > train_end]
        live_preds = self._predict_period(df, features, live_months_list, rebal_months, fit_fn)

        if live_preds:
            self._oos_results["live"] = pd.concat(live_preds, ignore_index=True)
            print(
                f"  LIVE: {len(self._oos_results['live']):,} predictions, "
                f"{self._oos_results['live']['date'].nunique()} months"
            )

        self._features = features
        return self._oos_results

    def _predict_period(self, df, features, pred_months, rebal_months, fit_fn):
        results = []
        current_params = None
        t0 = time.time()

        for i, T in enumerate(pred_months):
            if (i % rebal_months == 0) or current_params is None:
                train = (
                    df.loc[df["date"] < T, features + ["fwd_ret", "date"]]
                    .dropna()
                    .sort_values("date")
                )
                if len(train) < 50:
                    continue

                try:
                    params, info = fit_fn(
                        train[features].values,
                        train["fwd_ret"].values,
                        train_dates=train["date"].values,
                    )
                    current_params = params

                    coef_rec = {"date": T}
                    for fname, cval in zip(features, params[1:]):
                        coef_rec[fname] = cval
                    self._coef_history.append(coef_rec)

                    if i % 6 == 0:
                        nz = info.get("n_nonzero", len(features))
                        extra = ""
                        if "alpha" in info:
                            extra += f", α={info['alpha']:.2e}"
                        if "l1_ratio" in info:
                            extra += f", l1={info['l1_ratio']:.2f}"
                        print(
                            f"    {pd.Timestamp(T):%Y-%m}: "
                            f"nonzero={nz}/{len(features)}{extra}, "
                            f"n={len(train):,} ({time.time() - t0:.0f}s)"
                        )
                except Exception as e:
                    print(f"    Failed at {pd.Timestamp(T):%Y-%m}: {e}")
                    continue

            test = df.loc[df["date"] == T].dropna(subset=features + ["fwd_ret"]).copy()
            if len(test) < 5 or current_params is None:
                continue

            test["pred_ret"] = current_params[0] + test[features].values @ current_params[1:]
            test["actual_ret"] = test["fwd_ret"]
            results.append(test[["stock_id", "date", "pred_ret", "actual_ret"]].copy())

        return results

    def build_portfolios(self, long_pct=20.0, short_pct=10.0,
                         rebal_months=3, tcost_bps=50.0):
        """Bygger long-only- och long/short-portföljer från prediktionerna."""
        if "live" not in self._oos_results:
            raise ValueError("Call run_oos() first.")

        oos = self._oos_results["live"]
        dates = sorted(oos["date"].unique())
        rebal_dates = set(dates[::rebal_months])

        records = []
        prev_longs = set()
        prev_shorts = set()
        longs = shorts = None

        tcost_rate = tcost_bps / 10000.0
        long_frac = long_pct / 100.0
        short_frac = short_pct / 100.0

        for d in dates:
            month_data = oos[oos["date"] == d].dropna(subset=["pred_ret", "actual_ret"])
            n_avail = len(month_data)

            n_long_today = max(int(round(n_avail * long_frac)), 5)
            n_short_today = max(int(round(n_avail * short_frac)), 5) if short_frac > 0 else 0

            if n_avail < n_long_today:
                continue

            rebalanced = False
            long_turnover = 0.0
            short_turnover = 0.0

            if d in rebal_dates or longs is None:
                ranked = month_data.sort_values("pred_ret", ascending=False)
                longs = set(ranked.head(n_long_today)["stock_id"])

                if n_short_today > 0 and n_avail >= n_long_today + n_short_today:
                    shorts = set(ranked.tail(n_short_today)["stock_id"])
                else:
                    shorts = set()

                if prev_longs:
                    n_for_norm = max(len(longs), len(prev_longs))
                    long_turnover = len(longs.symmetric_difference(prev_longs)) / (2 * n_for_norm)
                else:
                    # Första live-portföljen måste köpas upp från noll.
                    long_turnover = 1.0

                if n_short_today > 0:
                    if prev_shorts:
                        n_for_norm = max(len(shorts), len(prev_shorts))
                        short_turnover = len(shorts.symmetric_difference(prev_shorts)) / (2 * n_for_norm)
                    else:
                        # Första short-benet öppnas också från noll.
                        short_turnover = 1.0 if shorts else 0.0

                prev_longs = longs.copy()
                prev_shorts = shorts.copy()
                rebalanced = True

            long_ret_gross = month_data[month_data["stock_id"].isin(longs)]["actual_ret"].mean()
            long_cost = long_turnover * tcost_rate if rebalanced else 0.0
            long_ret_net = long_ret_gross - long_cost

            if shorts:
                short_ret_gross = month_data[month_data["stock_id"].isin(shorts)]["actual_ret"].mean()
                short_cost = short_turnover * tcost_rate if rebalanced else 0.0
                ls_ret_gross = long_ret_gross - short_ret_gross
                ls_ret_net = ls_ret_gross - (long_cost + short_cost)
            else:
                short_ret_gross = np.nan
                ls_ret_gross = np.nan
                ls_ret_net = np.nan

            records.append({
                "date": d,
                "long_ret": long_ret_gross,
                "long_ret_net": long_ret_net,
                "short_ret": short_ret_gross,
                "ls_ret": ls_ret_gross,
                "ls_ret_net": ls_ret_net,
                "long_turnover": long_turnover,
                "short_turnover": short_turnover,
                "rebalanced": rebalanced,
                "n_universe": n_avail,
                "n_long_actual": len(longs),
                "n_short_actual": len(shorts) if shorts else 0,
            })

        if records:
            self._portfolios["live"] = pd.DataFrame(records)
            avg_long = float(np.mean([r["n_long_actual"] for r in records]))
            avg_short = float(np.mean([r["n_short_actual"] for r in records]))
            print(
                f"  LIVE: {len(records)} portfolio months "
                f"(long={long_pct:.0f}%≈{avg_long:.0f} stocks, "
                f"short={short_pct:.0f}%≈{avg_short:.0f} stocks, "
                f"tcost = {tcost_bps:.0f} bps round-trip)"
            )

    def compute_metrics(self, use_ls=False, net=False, rf_series=None):
        """Beräknar prestationsmått för live-portföljen."""
        m = {}

        if "live" not in self._oos_results:
            return m

        oos = self._oos_results["live"].dropna(subset=["pred_ret", "actual_ret"])
        if len(oos) < 20:
            return m

        pred = oos["pred_ret"].values
        actual = oos["actual_ret"].values
        resid = actual - pred
        n = len(actual)
        k = len(self._features) if self._features else 1

        mse = float(np.mean(resid ** 2))
        m["MSE"] = mse
        m["RMSE"] = float(np.sqrt(mse))
        m["MAE"] = float(np.mean(np.abs(resid)))

        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        m["R2"] = float(r2)
        m["Adj_R2"] = float(1 - (1 - r2) * (n - 1) / (n - k - 1)) if n > k + 1 else 0.0

        if "live" in self._portfolios:
            p = self._portfolios["live"]
            base = "ls_ret" if use_ls else "long_ret"
            ret_col = f"{base}_net" if net else base
            sub = p[["date", ret_col]].dropna()
            rets = sub[ret_col].values

            if len(rets) > 0:
                cum_ret = float(np.prod(1 + rets))
                n_months = len(rets)
                m["Ann_Return"] = cum_ret ** (12 / n_months) - 1
                m["Volatility"] = float(np.std(rets, ddof=1) * np.sqrt(12))

                if rf_series is not None and not use_ls:
                    rf_aligned = _align_series_exact_month(
                        rf_series,
                        pd.to_datetime(sub["date"].values),
                        fill_value=0.0,
                    )
                    excess = rets - rf_aligned
                    m["Mean_RF"] = float(rf_aligned.mean())

                    # Aritmetisk Sharpe: standarddefinitionen använder
                    # medelvärdet av periodisk excess return dividerat med
                    # standardavvikelsen i excess return, annualiserat med sqrt(12).
                    # Detta undviker att blanda aritmetisk excess return med
                    # geometrisk sammanräkning via prod(1 + excess).
                    mean_excess_monthly = float(np.mean(excess))
                    std_excess_monthly = float(np.std(excess, ddof=1))
                    m["Excess_Ann_Return"] = mean_excess_monthly * 12.0
                    m["Excess_Volatility"] = std_excess_monthly * np.sqrt(12)
                    m["Sharpe"] = (
                        (mean_excess_monthly / std_excess_monthly) * np.sqrt(12)
                        if std_excess_monthly > 0 else 0.0
                    )
                else:
                    # För long/short behandlas strategin som self-financing, så RF
                    # dras inte av. Sharpe beräknas därför på portföljens månadsretur.
                    mean_monthly = float(np.mean(rets))
                    std_monthly = float(np.std(rets, ddof=1))
                    m["Sharpe"] = (
                        (mean_monthly / std_monthly) * np.sqrt(12)
                        if std_monthly > 0 else 0.0
                    )

                cum = np.cumprod(1 + rets)
                peak = np.maximum.accumulate(cum)
                m["Max_Drawdown"] = float(((cum - peak) / peak).min())
                m["Hit_Rate"] = float(np.mean(rets > 0))
                m["Months"] = float(n_months)
                m["Turnover"] = float(p["rebalanced"].sum() / len(p))

                rebal_rows = p[p["rebalanced"]]
                if len(rebal_rows) > 0:
                    m["Avg_Rebal_Turnover"] = float(rebal_rows["long_turnover"].mean())

                if "n_long_actual" in p.columns:
                    m["Avg_N_Long"] = float(p["n_long_actual"].mean())
                if "n_short_actual" in p.columns and use_ls:
                    m["Avg_N_Short"] = float(p["n_short_actual"].mean())

        ics = []
        for _, g in oos.groupby("date"):
            if len(g) < 5:
                continue
            ic = g["pred_ret"].corr(g["actual_ret"])
            if np.isfinite(ic):
                ics.append(ic)

        if ics:
            m["Mean_IC"] = float(np.mean(ics))
            m["IC_Std"] = float(np.std(ics))
            m["IC_IR"] = float(np.mean(ics) / np.std(ics)) if np.std(ics) > 0 else 0.0
            m["Pct_Positive_IC"] = float(np.mean(np.array(ics) > 0))
            m["IC_Months"] = float(len(ics))

        return m

    def feature_importance(self, top_n=50):
        """Rangordnar faktorer efter genomsnittlig absolut koefficient."""
        if not self._coef_history:
            return pd.DataFrame()

        coef_df = pd.DataFrame(self._coef_history)
        feature_cols = [c for c in coef_df.columns if c != "date"]
        records = []

        for f in feature_cols:
            vals = coef_df[f].values
            nonzero = vals[vals != 0]
            records.append({
                "factor": f.replace("z_", ""),
                "mean_abs_coef": float(np.mean(np.abs(vals))),
                "mean_coef": float(np.mean(vals)),
                "survival_rate": float(np.mean(vals != 0) * 100),
                "sign_consistency": float(np.abs(np.mean(np.sign(nonzero))) * 100) if len(nonzero) > 0 else 0.0,
            })

        return (
            pd.DataFrame(records)
            .sort_values("mean_abs_coef", ascending=False)
            .reset_index(drop=True)
            .head(top_n)
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5. FAMA-FRENCH-ALFA
# ═══════════════════════════════════════════════════════════════════════════

def _month_key(values):
    """Gör datum till månadskod för exakt månadsmerge."""
    dt = pd.to_datetime(values)
    if isinstance(dt, pd.Series):
        return dt.dt.to_period("M")
    return pd.PeriodIndex(dt, freq="M")


def _align_series_exact_month(series, dates, fill_value=0.0):
    """Alignar en månadsserie exakt på Period(M), inte med nearest."""
    if series is None:
        return np.full(len(dates), fill_value, dtype=float)

    s = pd.Series(series).copy()
    s.index = _month_key(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    target = _month_key(dates)
    out = s.reindex(target).astype(float)
    if fill_value is not None:
        out = out.fillna(fill_value)
    return out.values


def _merge_portfolio_with_ff_exact_month(port_excess, ff):
    """Returnerar y och FF-data matchade exakt på kalendermånad."""
    left = pd.DataFrame({"date": pd.to_datetime(port_excess.index), "port_excess": port_excess.values})
    left["ym"] = left["date"].dt.to_period("M")

    right = ff.copy().reset_index().rename(columns={"index": "date"})
    right["date"] = pd.to_datetime(right["date"])
    right["ym"] = right["date"].dt.to_period("M")
    right = right.drop(columns=["date"]).drop_duplicates("ym", keep="last")

    merged = left.merge(right, on="ym", how="inner").sort_values("ym")
    y = merged["port_excess"].values
    ff_a = merged.drop(columns=["port_excess", "ym"], errors="ignore")
    return y, ff_a


def _newey_west_se(X, resid, n_lags=None):
    """Beräknar Newey-West-standardfel."""
    n, k = X.shape
    if n_lags is None:
        n_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    n_lags = max(n_lags, 1)

    e = resid.reshape(-1, 1)
    Xe = X * e
    S = Xe.T @ Xe / n

    for j in range(1, n_lags + 1):
        w = 1 - j / (n_lags + 1)
        gamma_j = Xe[j:].T @ Xe[:-j] / n
        S += w * (gamma_j + gamma_j.T)

    try:
        XtX_inv = np.linalg.inv(X.T @ X / n)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)

    V = XtX_inv @ S @ XtX_inv / n
    return np.sqrt(np.diag(V))


def _load_ff_factors(ff_path):
    """Läser in Fama-French-faktorer och hanterar procent/decimal."""
    ff = pd.read_csv(ff_path, parse_dates=["date"])
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").sort_index()

    if "MKT_RF" in ff.columns:
        sample = ff["MKT_RF"].abs().median()
        if sample > 1.0:
            print(
                f"  FF file appears to be in PERCENT units "
                f"(MKT_RF median |val| = {sample:.2f}); converting to decimal."
            )
            num_cols = ff.select_dtypes(include=[np.number]).columns
            ff[num_cols] = ff[num_cols] / 100.0

    ff = ff.rename(columns={"MKT_RF": "MKT"})
    return ff


def run_alpha_test(model, ff_path, use_ls=True, net=False):
    """Kör alfa-test mot CAPM, FF3, Carhart, FF5 och FF5+MOM."""
    if "live" not in model._portfolios:
        return None

    port = model._portfolios["live"]
    base = "ls_ret" if use_ls else "long_ret"
    ret_col = f"{base}_net" if net else base
    if ret_col not in port.columns:
        return None

    port_ret = port.set_index("date")[ret_col]
    port_ret.index = pd.to_datetime(port_ret.index)

    ff = _load_ff_factors(ff_path)

    # För long/short dras inte RF bort, eftersom den strategin är mer self-financing.
    # För long-only matchas RF exakt på kalendermånad i stället för nearest.
    if use_ls:
        port_excess = port_ret
    else:
        rf_aligned = _align_series_exact_month(ff["RF"], port_ret.index, fill_value=0.0)
        port_excess = pd.Series(port_ret.values - rf_aligned, index=port_ret.index)

    y, ff_a = _merge_portfolio_with_ff_exact_month(port_excess, ff)
    if len(y) < 12:
        return None

    has_ff3 = "SMB_FF3" in ff_a.columns and "HML_FF3" in ff_a.columns
    has_ff5 = "SMB_FF5" in ff_a.columns and "HML_FF5" in ff_a.columns
    has_plain = "SMB" in ff_a.columns and "HML" in ff_a.columns

    smb_3, hml_3 = (
        ("SMB_FF3", "HML_FF3") if has_ff3 else ("SMB", "HML") if has_plain else (None, None)
    )
    smb_5, hml_5 = (
        ("SMB_FF5", "HML_FF5") if has_ff5 else ("SMB", "HML") if has_plain else (None, None)
    )

    models = {}

    # CAPM använder endast marknadens excess return. Kolumnen MKT är MKT_RF
    # från Fama-French-filen, alltså marknadsavkastning minus riskfri ränta.
    if "MKT" in ff_a.columns:
        models["CAPM"] = ["MKT"]

    if smb_3 and all(c in ff_a.columns for c in ["MKT", smb_3, hml_3]):
        models["FF3"] = ["MKT", smb_3, hml_3]
    if smb_3 and all(c in ff_a.columns for c in ["MKT", smb_3, hml_3, "WML"]):
        models["Carhart"] = ["MKT", smb_3, hml_3, "WML"]
    if smb_5 and all(c in ff_a.columns for c in ["MKT", smb_5, hml_5, "RMW", "CMA"]):
        models["FF5"] = ["MKT", smb_5, hml_5, "RMW", "CMA"]
    if smb_5 and all(c in ff_a.columns for c in ["MKT", smb_5, hml_5, "WML", "RMW", "CMA"]):
        models["FF5_MOM"] = ["MKT", smb_5, hml_5, "WML", "RMW", "CMA"]

    if not models:
        return None

    results = {}
    for name, factor_names in models.items():
        X = ff_a[factor_names].values
        Xc = np.column_stack([np.ones(len(X)), X])
        try:
            beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        except np.linalg.LinAlgError:
            continue

        resid = y - Xc @ beta
        n, k = Xc.shape
        se = _newey_west_se(Xc, resid)
        t_stats = beta / se
        p_values = [2 * (1 - scipy_stats.t.cdf(abs(t), df=n - k)) for t in t_stats]
        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # Alfa är ett regressionsintercept, inte en investerbar avkastningsserie.
        # Därför rapporteras annualiserad alfa aritmetiskt som månadsalfa * 12.
        # Detta är mer transparent och gör alfa mindre mekaniskt uppblåst än
        # geometrisk annualisering av interceptet.
        alpha_monthly = float(beta[0])
        alpha_annual = alpha_monthly * 12.0
        alpha_annual_geo = (1.0 + alpha_monthly) ** 12 - 1.0

        # Diagnostik: visar varför alfa kan vara högre/lägre än portföljens
        # faktiska medelavkastning. I regressionen gäller ungefär:
        # mean_excess = alpha + beta * mean(factors).
        mean_excess_monthly = float(np.mean(y))
        mean_excess_annual = mean_excess_monthly * 12.0
        factor_means = np.mean(X, axis=0)
        factor_contrib_monthly = float(np.dot(beta[1:], factor_means))
        factor_contrib_annual = factor_contrib_monthly * 12.0
        reconstructed_mean_annual = alpha_annual + factor_contrib_annual

        results[name] = {
            "alpha_monthly": alpha_monthly,
            "alpha_annual": alpha_annual,
            "alpha_annual_geo": alpha_annual_geo,
            "mean_excess_annual": mean_excess_annual,
            "factor_contrib_annual": factor_contrib_annual,
            "reconstructed_mean_annual": reconstructed_mean_annual,
            "alpha_tstat": float(t_stats[0]),
            "alpha_pvalue": float(p_values[0]),
            "R2": float(r2),
            "n_months": int(n),
        }

    return pd.DataFrame(results).T if results else None


# ═══════════════════════════════════════════════════════════════════════════
# 6. ROBUSTHETSTEST OCH PLOTTAR
# ═══════════════════════════════════════════════════════════════════════════

DATA_START_DEFAULT = "2005-01-01"

# Modellskattningen och portföljombalanseringen hålls isär.
# Modellen skattas om kvartalsvis för att hålla körtiden rimlig.
# Portföljen ombalanseras månadsvis eftersom dt=1 predikterar nästa månads avkastning.
MODEL_REFIT_MONTHS = 3
PORTFOLIO_REBAL_MONTHS = 1

# Behålls som alias för äldre funktionsargument där rebal avser modell-refit.
REBAL_DEFAULT = MODEL_REFIT_MONTHS

MIN_COVERAGE = 0.30
TCOST_BPS_DEFAULT = 50.0

RAW_FACTORS = [
    "BM", "EP", "CFP", "MOM12_1", "MOM6_1",
    "ROA", "ROE", "OP", "GP", "MARGIN",
    "LOG_MCAP", "ASSET_GROWTH", "SALES_GROWTH_YOY", "GROWTH", "CAPALLOC",
    "REV1", "TURNOVER", "LEVERAGE", "SOLIDITY", "VOL12",
    "MARKNADSRISK", "FORETAGSRISK",
]

INTERACT_SIGNALS = [
    "VIX", "VVIX", "VVIX_VIX",
    "credit_spread", "term_spread", "inflation_yoy",
    "rate_change", "ip_growth_yoy", "unemployment_change",
]

PORTFOLIO_VARIANTS = [
    (20.0, 0.0, False, "LO20pct"),
    (10.0, 0.0, False, "LO10pct"),
    (20.0, 20.0, True, "LS20pct"),
    (10.0, 10.0, True, "LS10pct"),
]


def generate_windows(total_months, step_months=12, data_start=DATA_START_DEFAULT):
    """Skapar rullande fönster med 60/40 train/live-delning."""
    windows = []
    start_ts = pd.Timestamp(data_start)

    for span_years in [5, 10, 15, 20]:
        span_months = span_years * 12
        n_windows = (total_months - span_months) // step_months + 1
        for i in range(n_windows):
            offset_months = i * step_months
            w_start = start_ts + pd.DateOffset(months=offset_months)
            w_end = w_start + pd.DateOffset(months=span_months)
            train_months = int(round(span_months * 0.60))
            live_months = span_months - train_months
            end_label = w_end - pd.DateOffset(months=1)
            windows.append({
                "window_years": span_years,
                "window_idx": i + 1,
                "start_date": w_start,
                "end_date": w_end,
                "train_months": train_months,
                "live_months": live_months,
                "label": f"{span_years}yr_w{i+1}_{w_start.strftime('%Y%m')}-{end_label.strftime('%Y%m')}",
            })
    return windows


def load_rf_series(ff_path):
    """Läser in riskfri ränta från Fama-French-filen."""
    if ff_path is None:
        return None
    try:
        ff = _load_ff_factors(ff_path)
        if "RF" not in ff.columns:
            return None
        return ff["RF"]
    except Exception as e:
        print(f"  WARNING: could not load RF from {ff_path}: {e}")
        return None


def _set_fwd_ret(panel, dt):
    """Sätter målvariabeln. I huvudtestet används dt=1."""
    panel = panel.copy()
    if dt == 1:
        panel["fwd_ret"] = panel.groupby("stock_id")["ret"].shift(-1)
    else:
        rolled = (
            panel.groupby("stock_id", group_keys=False)["ret"]
            .apply(lambda x: np.log1p(x).rolling(dt, min_periods=dt).sum().shift(-dt))
        )
        panel["fwd_ret"] = np.exp(rolled.values) - 1
    return panel


def _run_single_fit(panel, features, dt, reg_type, train_months, live_months,
                    rebal=MODEL_REFIT_MONTHS):
    """Kör en modellpassning för ett fönster.

    rebal styr hur ofta regressionen skattas om, inte hur ofta portföljen
    ombalanseras.
    """
    panel = _set_fwd_ret(panel, dt)
    model = FactorModel()
    model._panel = panel
    model.dt = dt

    all_dates = sorted(panel["date"].unique())
    if len(all_dates) <= train_months:
        return None, None

    train_end_idx = min(train_months, len(all_dates) - 1)
    train_end_date = all_dates[train_end_idx]
    train_data = panel[panel["date"] < train_end_date]

    valid = [f for f in features if f in train_data.columns and train_data[f].notna().mean() >= MIN_COVERAGE]
    if len(valid) < 2:
        return None, None

    model.parametres = valid
    try:
        model.run_oos(reg_type=reg_type, live_months=live_months, rebal_months=rebal)
    except Exception as e:
        print(f"      run_oos FAIL: {e}")
        return None, None

    return model, valid


def _evaluate_portfolio(model, long_pct, short_pct, use_ls, ff_path,
                        tcost_bps=TCOST_BPS_DEFAULT, rf_series=None,
                        portfolio_rebal_months=PORTFOLIO_REBAL_MONTHS,
                        alpha_records=None, alpha_meta=None):
    """Bygger portfölj och räknar ut brutto- och nettomått.

    portfolio_rebal_months styr hur ofta innehaven byts ut. Detta är separat
    från hur ofta regressionsmodellen skattas om.
    """
    try:
        model.build_portfolios(
            long_pct=long_pct,
            short_pct=short_pct,
            rebal_months=portfolio_rebal_months,
            tcost_bps=tcost_bps,
        )
    except Exception:
        return None

    gross = model.compute_metrics(use_ls=use_ls, net=False, rf_series=rf_series)
    net = model.compute_metrics(use_ls=use_ls, net=True, rf_series=rf_series)

    if not gross or gross.get("Months", 0) < 6:
        return None

    p = model._portfolios["live"]
    base = "ls_ret" if use_ls else "long_ret"
    rets_gross = pd.to_numeric(p[base], errors="coerce").dropna()
    rets_net = pd.to_numeric(p[f"{base}_net"], errors="coerce").dropna()

    out = {
        "sharpe": gross.get("Sharpe"),
        "ann_return": gross.get("Ann_Return"),
        "excess_ann_return": gross.get("Excess_Ann_Return"),
        "mean_monthly_return": float(rets_gross.mean()) if len(rets_gross) else None,
        "median_monthly_return": float(rets_gross.median()) if len(rets_gross) else None,
        "volatility": gross.get("Volatility"),
        "max_drawdown": gross.get("Max_Drawdown"),
        "hit_rate": gross.get("Hit_Rate"),
        "mean_ic": gross.get("Mean_IC"),
        "months": gross.get("Months"),
        "r2": gross.get("R2"),
        "rmse": gross.get("RMSE"),
        "avg_rebal_turnover": gross.get("Avg_Rebal_Turnover"),
        "avg_n_long": gross.get("Avg_N_Long"),
        "avg_n_short": gross.get("Avg_N_Short"),
        "mean_rf": gross.get("Mean_RF"),
        "sharpe_net": net.get("Sharpe"),
        "ann_return_net": net.get("Ann_Return"),
        "excess_ann_return_net": net.get("Excess_Ann_Return"),
        "mean_monthly_return_net": float(rets_net.mean()) if len(rets_net) else None,
        "volatility_net": net.get("Volatility"),
        "max_drawdown_net": net.get("Max_Drawdown"),
    }

    if model._oos_results.get("live") is not None:
        oos = model._oos_results["live"].dropna(subset=["pred_ret", "actual_ret"])
        if len(oos) >= 2:
            out["covariance"] = float(np.cov(oos["pred_ret"], oos["actual_ret"], ddof=1)[0, 1])

    for label, net_flag in [("", False), ("_net", True)]:
        try:
            adf = run_alpha_test(model, ff_path=ff_path, use_ls=use_ls, net=net_flag)

            # Spara alla alfatester i separat lång CSV om en lista skickas in.
            # final_results.csv behåller fortfarande FF5_MOM som huvudmått.
            if adf is not None and alpha_records is not None:
                base_meta = dict(alpha_meta or {})
                base_meta.update({
                    "ret_type": "net" if net_flag else "gross",
                    "net": bool(net_flag),
                    "side": "LS" if use_ls else "LO",
                    "use_ls": bool(use_ls),
                })

                for alpha_model_name, row in adf.iterrows():
                    rec = dict(base_meta)
                    rec["alpha_model"] = alpha_model_name
                    rec["alpha_monthly"] = row.get("alpha_monthly")
                    rec["alpha_ann"] = row.get("alpha_annual")
                    rec["alpha_ann_geo"] = row.get("alpha_annual_geo")
                    rec["alpha_t"] = row.get("alpha_tstat")
                    rec["alpha_p"] = row.get("alpha_pvalue")
                    rec["alpha_significant_5pct"] = (
                        bool(row.get("alpha_pvalue") < 0.05)
                        if pd.notna(row.get("alpha_pvalue")) else False
                    )
                    rec["alpha_R2"] = row.get("R2")
                    rec["alpha_n_months"] = row.get("n_months")
                    rec["mean_excess_ann"] = row.get("mean_excess_annual")
                    rec["factor_contrib_ann"] = row.get("factor_contrib_annual")
                    rec["reconstructed_mean_ann"] = row.get("reconstructed_mean_annual")
                    alpha_records.append(rec)

            if adf is not None and "FF5_MOM" in adf.index:
                ff5 = adf.loc["FF5_MOM"]
                out[f"alpha_ann{label}"] = ff5.get("alpha_annual")
                out[f"alpha_ann_geo{label}"] = ff5.get("alpha_annual_geo")
                out[f"mean_excess_ann{label}"] = ff5.get("mean_excess_annual")
                out[f"factor_contrib_ann{label}"] = ff5.get("factor_contrib_annual")
                out[f"reconstructed_mean_ann{label}"] = ff5.get("reconstructed_mean_annual")
                out[f"alpha_t{label}"] = ff5.get("alpha_tstat")
                out[f"alpha_p{label}"] = ff5.get("alpha_pvalue")
            else:
                out[f"alpha_ann{label}"] = None
                out[f"alpha_ann_geo{label}"] = None
                out[f"mean_excess_ann{label}"] = None
                out[f"factor_contrib_ann{label}"] = None
                out[f"reconstructed_mean_ann{label}"] = None
                out[f"alpha_t{label}"] = None
                out[f"alpha_p{label}"] = None
        except Exception as e:
            print(f"      alpha test failed ({'net' if net_flag else 'gross'}): {e}")
            out[f"alpha_ann{label}"] = None
            out[f"alpha_ann_geo{label}"] = None
            out[f"mean_excess_ann{label}"] = None
            out[f"factor_contrib_ann{label}"] = None
            out[f"reconstructed_mean_ann{label}"] = None
            out[f"alpha_t{label}"] = None
            out[f"alpha_p{label}"] = None

    return out


def _get_top_features(model, top_n=10):
    """Tar fram de viktigaste faktorerna enligt koefficienterna."""
    feat = {}
    if not model._coef_history:
        return feat

    coef_df = pd.DataFrame(model._coef_history).drop(columns=["date"], errors="ignore")
    if len(coef_df) == 0:
        return feat

    abs_mean = coef_df.abs().mean().sort_values(ascending=False)
    for rank, (fname, val) in enumerate(abs_mean.head(top_n).items(), 1):
        survival = float((coef_df[fname].abs() > 1e-8).mean())
        feat[f"feat_{rank}_name"] = fname
        feat[f"feat_{rank}_abscoef"] = float(val)
        feat[f"feat_{rank}_survival"] = survival

    return feat


def _sp500_ann_return(sp500_path, start_date=None, end_date=None):
    """Beräknar annualiserad S&P 500-avkastning från benchmarkfilen."""
    sp_m = _load_sp500_monthly(sp500_path)
    if sp_m is None or len(sp_m) == 0:
        return np.nan

    sp_m = sp_m.copy()
    sp_m["date"] = pd.to_datetime(sp_m["date"])

    if start_date is not None:
        sp_m = sp_m[sp_m["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sp_m = sp_m[sp_m["date"] <= pd.Timestamp(end_date)]

    sp_m = sp_m.dropna(subset=["sp500_ret"])
    if len(sp_m) == 0:
        return np.nan

    cum = float(np.prod(1.0 + sp_m["sp500_ret"].values))
    n_months = len(sp_m)
    return cum ** (12.0 / n_months) - 1.0


def _plot_average_net_return_by_config_vs_sp500(results_df, sp500_path, out_dir,
                                                data_start=None, data_end=None):
    """
    Skapar två slutplottar:
    1. Genomsnittlig nettoavkastning för long-only per config jämfört med S&P 500.
    2. Genomsnittlig nettoavkastning för long/short per config jämfört med S&P 500.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if results_df is None or len(results_df) == 0:
        print("  No results available for plots.")
        return

    df = results_df.copy()
    required = {"ann_return_net", "portfolio", "config"}
    if not required.issubset(df.columns):
        print(f"  Cannot create plots: missing columns {required - set(df.columns)}")
        return

    sp500_ann = _sp500_ann_return(sp500_path, start_date=data_start, end_date=data_end)

    plot_specs = [
        (
            "LO",
            df[df["portfolio"].astype(str).str.startswith("LO")],
            "Average net annual return: long-only by config vs S&P 500",
            out_dir / "avg_net_return_long_only_by_config_vs_sp500.png",
            out_dir / "avg_net_return_long_only_by_config_vs_sp500.csv",
        ),
        (
            "LS",
            df[df["portfolio"].astype(str).str.startswith("LS")],
            "Average net annual return: long/short by config vs S&P 500",
            out_dir / "avg_net_return_long_short_by_config_vs_sp500.png",
            out_dir / "avg_net_return_long_short_by_config_vs_sp500.csv",
        ),
    ]

    for side, sub, title, fig_path, csv_path in plot_specs:
        if len(sub) == 0:
            print(f"  No {side} rows found for plot.")
            continue

        agg = (
            sub.groupby("config", as_index=False)
            .agg(
                avg_ann_return_net=("ann_return_net", "mean"),
                n_versions=("ann_return_net", "size"),
            )
            .sort_values("avg_ann_return_net", ascending=False)
        )
        agg["sp500_ann_return"] = sp500_ann
        agg.to_csv(csv_path, index=False)

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar(agg["config"], 100.0 * agg["avg_ann_return_net"])

        if np.isfinite(sp500_ann):
            ax.axhline(
                100.0 * sp500_ann,
                linestyle="--",
                linewidth=1.5,
                label=f"S&P 500: {100.0 * sp500_ann:.1f}%",
            )
            ax.legend()

        ax.axhline(0, linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Average net annual return (%)")
        ax.set_xlabel("Config")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=200)
        plt.close(fig)

        print(f"  Saved plot: {fig_path}")
        print(f"  Saved plot data: {csv_path}")


def _print_summary(results_df):
    """Skriver ut fem huvudtabeller som används för analysen."""
    if results_df is None or len(results_df) == 0:
        return

    def _safe_mean(g, col):
        return g[col].mean() if col in g.columns else np.nan

    print(f"\n{'=' * 80}")
    print("  BY CONFIG (gross, all portfolios)")
    print(f"{'=' * 80}")

    for cfg, g in results_df.groupby("config"):
        sig = g["alpha_p"].lt(0.05).sum() if "alpha_p" in g.columns else 0
        n = len(g)
        print(f"\n  {cfg}  (n={n})")
        print(f"    Significant α: {sig}/{n} ({sig / n:.0%})")
        print(
            f"    Avg Sharpe (gross): {_safe_mean(g, 'sharpe'):.3f}  "
            f"AR (gross): {_safe_mean(g, 'ann_return'):+.1%}  "
            f"α (gross): {_safe_mean(g, 'alpha_ann'):+.1%}  "
            f"t: {_safe_mean(g, 'alpha_t'):+.2f}"
        )
        print(
            f"    Avg Sharpe (net):   {_safe_mean(g, 'sharpe_net'):.3f}  "
            f"AR (net):   {_safe_mean(g, 'ann_return_net'):+.1%}  "
            f"α (net):   {_safe_mean(g, 'alpha_ann_net'):+.1%}"
        )

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × SIDE (gross / net)")
    print(f"{'=' * 80}")

    side_df = results_df.copy()
    side_df["side"] = np.where(side_df["portfolio"].astype(str).str.startswith("LS"), "LS", "LO")

    side_agg = (
        side_df.groupby(["config", "side"], as_index=False)
        .agg(
            n=("sharpe", "size"),
            sig=("alpha_p", lambda x: int(np.sum(x < 0.05))),
            sharpe=("sharpe", "mean"),
            ann_return=("ann_return", "mean"),
            alpha_ann=("alpha_ann", "mean"),
            sharpe_net=("sharpe_net", "mean"),
            ann_return_net=("ann_return_net", "mean"),
            alpha_ann_net=("alpha_ann_net", "mean"),
            avg_turnover=("avg_rebal_turnover", "mean"),
        )
        .sort_values(["config", "side"])
    )

    for _, r in side_agg.iterrows():
        print(
            f"  {r['config']:<26s} {r['side']:<2s}  n={int(r['n']):4d}  "
            f"Sig={int(r['sig'])}/{int(r['n'])}  "
            f"S={r['sharpe']:.3f}  AR={r['ann_return']:+.1%}  α={r['alpha_ann']:+.1%}  "
            f"S_net={r['sharpe_net']:.3f}  AR_net={r['ann_return_net']:+.1%}  "
            f"α_net={r['alpha_ann_net']:+.1%}  Turn={r['avg_turnover']:.3f}"
        )

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × REGRESSION (gross / net)")
    print(f"{'=' * 80}")

    reg_agg = (
        results_df.groupby(["config", "regression"], as_index=False)
        .agg(
            n=("sharpe", "size"),
            sig=("alpha_p", lambda x: int(np.sum(x < 0.05))),
            sharpe=("sharpe", "mean"),
            ann_return=("ann_return", "mean"),
            alpha_ann=("alpha_ann", "mean"),
            sharpe_net=("sharpe_net", "mean"),
            ann_return_net=("ann_return_net", "mean"),
            alpha_ann_net=("alpha_ann_net", "mean"),
        )
        .sort_values(["config", "regression"])
    )

    for _, r in reg_agg.iterrows():
        print(
            f"  {r['config']:<26s} {r['regression']:<12s} n={int(r['n']):4d}  "
            f"Sig={int(r['sig'])}/{int(r['n'])}  "
            f"S={r['sharpe']:.3f}  AR={r['ann_return']:+.1%}  α={r['alpha_ann']:+.1%}  "
            f"S_net={r['sharpe_net']:.3f}  AR_net={r['ann_return_net']:+.1%}  "
            f"α_net={r['alpha_ann_net']:+.1%}"
        )

    print(f"\n{'=' * 80}")
    print("  BY CONFIG × WINDOW SIZE (gross / net)")
    print(f"{'=' * 80}")

    win_agg = (
        results_df.groupby(["config", "window_years"], as_index=False)
        .agg(
            n=("sharpe", "size"),
            sharpe=("sharpe", "mean"),
            ann_return=("ann_return", "mean"),
            alpha_ann=("alpha_ann", "mean"),
            alpha_t=("alpha_t", "mean"),
            sharpe_net=("sharpe_net", "mean"),
            ann_return_net=("ann_return_net", "mean"),
            alpha_ann_net=("alpha_ann_net", "mean"),
        )
        .sort_values(["config", "window_years"])
    )

    for _, r in win_agg.iterrows():
        print(
            f"  {r['config']:<26s} {int(r['window_years']):>2d}yr  n={int(r['n']):4d}  "
            f"S={r['sharpe']:.3f}  AR={r['ann_return']:+.1%}  "
            f"α={r['alpha_ann']:+.1%}  t={r['alpha_t']:+.2f}  "
            f"S_net={r['sharpe_net']:.3f}  AR_net={r['ann_return_net']:+.1%}  "
            f"α_net={r['alpha_ann_net']:+.1%}"
        )

    print(f"\n{'=' * 80}")
    print("  TOP 20 BY AVERAGE SHARPE  (gross / net side-by-side)")
    print(f"{'=' * 80}\n")

    agg = (
        results_df.groupby(["config", "regression", "dt", "portfolio"], as_index=False)
        .agg(
            sharpe=("sharpe", "mean"),
            sharpe_net=("sharpe_net", "mean"),
            ann_return=("ann_return", "mean"),
            ann_return_net=("ann_return_net", "mean"),
            alpha_ann=("alpha_ann", "mean"),
            alpha_ann_net=("alpha_ann_net", "mean"),
            alpha_p=("alpha_p", lambda x: np.mean(x < 0.05) if len(x) else np.nan),
        )
        .sort_values("sharpe", ascending=False)
    )

    print(
        f"  {'Config':<26s} {'Reg':<12s} {'dt':>3s} {'Port':<7s} "
        f"{'Sgross':>7s} {'Snet':>7s} {'ARgross':>8s} {'ARnet':>8s} "
        f"{'αgross':>8s} {'αnet':>8s} {'%Sig':>6s}"
    )
    print("  " + "─" * 112)

    for _, r in agg.head(20).iterrows():
        print(
            f"  {r['config']:<26s} {r['regression']:<12s} {int(r['dt']):>3d} "
            f"{r['portfolio']:<7s} "
            f"{r['sharpe']:>7.3f} {r['sharpe_net']:>7.3f} "
            f"{100 * r['ann_return']:>+7.1f}% {100 * r['ann_return_net']:>+7.1f}% "
            f"{100 * r['alpha_ann']:>+7.1f}% {100 * r['alpha_ann_net']:>+7.1f}% "
            f"{100 * r['alpha_p']:>5.0f}%"
        )
def _safe_mlflow_log_metric(name, value):
    """Loggar MLflow-mått utan att krascha körningen om värdet saknas."""
    if not MLFLOW_AVAILABLE or value is None:
        return
    try:
        if np.isfinite(value):
            mlflow.log_metric(name, float(value))
    except Exception:
        pass


def _log_mlflow_artifacts(out_dir):
    """Loggar relevanta resultatfiler till MLflow om MLflow finns installerat."""
    if not MLFLOW_AVAILABLE:
        return
    out_dir = Path(out_dir)
    for fname in [
        "final_results.csv",
        "alpha_tests_all_models.csv",
        "elasticnet_feat_importance.csv",
        "avg_net_return_long_only_by_config_vs_sp500.png",
        "avg_net_return_long_only_by_config_vs_sp500.csv",
        "avg_net_return_long_short_by_config_vs_sp500.png",
        "avg_net_return_long_short_by_config_vs_sp500.csv",
    ]:
        fpath = out_dir / fname
        if fpath.exists():
            try:
                mlflow.log_artifact(str(fpath))
            except Exception:
                pass


def run_robustness_grid(crsp_path, compustat_path, ff_path,
                        macro_path=None, vix_path=None, vvix_path=None,
                        fg_path=None, sp500_path=None,
                        dt_list=(1,),
                        reg_list=("ols", "elasticnet"),
                        data_start=DATA_START_DEFAULT,
                        tcost_bps=TCOST_BPS_DEFAULT,
                        out_dir="Results",
                        sector_filter=None):
    """Kör robusthetstestet och sparar resultaten som CSV-filer."""
    mlflow_started = False
    if MLFLOW_AVAILABLE:
        try:
            mlflow.set_experiment("factor_investing_backtest")
            mlflow.start_run(run_name=f"robustness_{pd.Timestamp.now():%Y%m%d_%H%M%S}")
            mlflow_started = True
            mlflow.log_params({
                "data_start": data_start,
                "dt_list": str(list(dt_list)),
                "reg_list": str(list(reg_list)),
                "tcost_bps": float(tcost_bps),
                "model_refit_months": MODEL_REFIT_MONTHS,
                "portfolio_rebal_months": PORTFOLIO_REBAL_MONTHS,
                "min_coverage": MIN_COVERAGE,
                "ridge_alpha_grid": "logspace(-3, 3, 25)",
                "lasso_alpha_grid": "logspace(-7, -3, 30)",
                "elasticnet_alpha_grid": "logspace(-7, -3, 30)",
                "elasticnet_l1_ratio": 0.50,
                "cv_type": "month_based_time_series_split",
                "dlret_included": True,
                "initial_transaction_cost": True,
                "ff_rf_month_merge": "exact_period_M",
                "alpha_models_logged": "CAPM,FF3,Carhart,FF5,FF5_MOM",
                "alpha_all_models_csv": True,
                "sector_filter": sector_filter if sector_filter is not None else "ALL",
            })
        except Exception as e:
            print(f"  MLflow not active ({e})")
            mlflow_started = False

    print("=" * 70)
    print("  LOADING DATA")
    print("=" * 70)

    base_model = FactorModel()
    base_model.load_data(
        crsp_path,
        compustat_path,
        macro_path=macro_path,
        vix_path=vix_path,
        vvix_path=vvix_path,
        fg_path=fg_path,
        sp500_path=sp500_path,
    )

    full_panel = base_model._panel.copy()
    full_panel = full_panel[full_panel["date"] >= pd.Timestamp(data_start)].copy()

    if "sic_sector" in full_panel.columns:
        sector_counts = (
            full_panel.groupby("sic_sector")
            .agg(rows=("stock_id", "size"), stocks=("stock_id", "nunique"))
            .sort_values("stocks", ascending=False)
        )
        print("\n  SIC sector universe before filter:")
        print(sector_counts.to_string())

    if sector_filter is not None:
        if "sic_sector" not in full_panel.columns:
            raise ValueError("sector_filter was requested, but sic_sector is missing from the panel.")
        before_rows = len(full_panel)
        before_stocks = full_panel["stock_id"].nunique()
        full_panel = full_panel[full_panel["sic_sector"] == sector_filter].copy()
        if len(full_panel) == 0:
            raise ValueError(f"No observations left after sector_filter={sector_filter!r}.")
        print(
            f"\n  Sector filter active: {sector_filter}  "
            f"rows {before_rows:,} → {len(full_panel):,}, "
            f"stocks {before_stocks:,} → {full_panel['stock_id'].nunique():,}"
        )

    all_dates = sorted(full_panel["date"].unique())

    print(f"\n  Panel: {all_dates[0]:%Y-%m} to {all_dates[-1]:%Y-%m} ({len(all_dates)} months)")

    raw_available = [f for f in RAW_FACTORS if f in full_panel.columns]
    print(f"  Raw factors available: {len(raw_available)} / {len(RAW_FACTORS)}")

    grp_panel_base = full_panel.copy()
    grp_panel_base, grp_cols = build_grouped_factors(grp_panel_base)
    print(f"  Grouped factors: {len(grp_cols)}")

    rf_series = load_rf_series(ff_path)
    if rf_series is not None:
        print(f"  RF series: {len(rf_series)} months, mean = {rf_series.mean() * 12:.2%}/yr (annualised)")
    else:
        print("  RF series: not available — Sharpe will use raw return / vol")

    # Fyra huvudspecifikationer används.
    # Interaction-only tas bort eftersom interaktioner normalt bör tolkas
    # tillsammans med sina huvudfaktorer.
    configs = {
        "raw_22": raw_available,
        "raw_plus_interactions": None,
        "grouped_8": grp_cols,
        "grouped_plus_interactions": None,
    }

    windows = generate_windows(total_months=len(all_dates), step_months=12, data_start=data_start)

    total_fits = len(windows) * len(configs) * len(reg_list) * len(dt_list)
    total_versions = total_fits * len(PORTFOLIO_VARIANTS)

    print(f"\n  Windows: {len(windows)}")
    for span in [5, 10, 15, 20]:
        n_span = len([w for w in windows if w["window_years"] == span])
        print(f"    {span}yr: {n_span} windows")
    print(f"  Configs: {list(configs.keys())}")
    print(f"  Regressions: {list(reg_list)}")
    print(f"  Sector filter: {sector_filter if sector_filter is not None else 'ALL'}")
    print(f"  DT values: {list(dt_list)}")
    print(f"  Portfolio variants: {[v[3] for v in PORTFOLIO_VARIANTS]}")
    print(f"  Model refit frequency: every {MODEL_REFIT_MONTHS} months")
    print(f"  Portfolio rebalance frequency: every {PORTFOLIO_REBAL_MONTHS} month")
    print(f"  Transaction cost: {tcost_bps:.0f} bps round-trip")
    print(f"  Model fits: {total_fits}")
    print(f"  Total versions: {total_versions}")

    print(f"\n{'█' * 70}")
    print(f"  RUNNING {total_fits} FITS → {total_versions} VERSIONS")
    print(f"{'█' * 70}")

    all_results = []
    alpha_test_records = []
    elasticnet_feat = []
    fit_num = 0
    t_total = time.time()

    for w in windows:
        windowed_raw = full_panel[(full_panel["date"] >= w["start_date"]) & (full_panel["date"] < w["end_date"])].copy()
        windowed_grp = grp_panel_base[(grp_panel_base["date"] >= w["start_date"]) & (grp_panel_base["date"] < w["end_date"])].copy()

        if len(windowed_raw) == 0:
            continue

        w_dates = sorted(windowed_raw["date"].unique())
        train_end_idx = min(w["train_months"], len(w_dates) - 1)
        train_end_date = w_dates[train_end_idx]

        windowed_raw_int, raw_int_cols = build_interactions_on_window(
            windowed_raw.copy(), raw_available, INTERACT_SIGNALS, train_end_date
        )
        windowed_grp_int, grp_int_cols = build_interactions_on_window(
            windowed_grp.copy(), grp_cols, INTERACT_SIGNALS, train_end_date
        )

        window_configs = {
            "raw_22": (windowed_raw, raw_available),
            "raw_plus_interactions": (windowed_raw_int, raw_available + raw_int_cols),
            "grouped_8": (windowed_grp, grp_cols),
            "grouped_plus_interactions": (windowed_grp_int, grp_cols + grp_int_cols),
        }

        for dt in dt_list:
            for config_name, (panel, features) in window_configs.items():
                for reg in reg_list:
                    fit_num += 1
                    fit_name = f"{config_name}_{reg}_dt{dt}_{w['label']}"

                    if fit_num % 100 == 1 or fit_num <= 3:
                        print(f"\n  [{fit_num}/{total_fits}] {fit_name}")

                    t0 = time.time()
                    model, valid = _run_single_fit(panel, features, dt, reg, w["train_months"], w["live_months"])
                    if model is None:
                        continue

                    elapsed_fit = time.time() - t0
                    top_feats = _get_top_features(model)

                    if reg == "elasticnet":
                        ranking = model.feature_importance(top_n=max(len(valid), 1))
                        if isinstance(ranking, pd.DataFrame) and len(ranking) > 0:
                            ranking = ranking.copy()
                            ranking["config"] = config_name
                            ranking["dt"] = dt
                            ranking["window_label"] = w["label"]
                            ranking["window_years"] = w["window_years"]
                            ranking["window_idx"] = w["window_idx"]
                            elasticnet_feat.append(ranking)

                    for long_pct, short_pct, use_ls, port_label in PORTFOLIO_VARIANTS:
                        alpha_meta = {
                            "test_name": f"{fit_name}_{port_label}",
                            "config": config_name,
                            "regression": reg,
                            "dt": dt,
                            "window_years": w["window_years"],
                            "window_idx": w["window_idx"],
                            "window_label": w["label"],
                            "train_months": w["train_months"],
                            "live_months": w["live_months"],
                            "model_refit_months": MODEL_REFIT_MONTHS,
                            "portfolio_rebal_months": PORTFOLIO_REBAL_MONTHS,
                            "portfolio": port_label,
                            "long_pct": long_pct,
                            "short_pct": short_pct,
                            "sector_filter": sector_filter if sector_filter is not None else "ALL",
                        }

                        port_metrics = _evaluate_portfolio(
                            model,
                            long_pct,
                            short_pct,
                            use_ls,
                            ff_path=ff_path,
                            tcost_bps=tcost_bps,
                            rf_series=rf_series,
                            alpha_records=alpha_test_records,
                            alpha_meta=alpha_meta,
                        )
                        if port_metrics is None:
                            continue

                        result = {
                            "test_name": f"{fit_name}_{port_label}",
                            "config": config_name,
                            "regression": reg,
                            "dt": dt,
                            "window_years": w["window_years"],
                            "window_idx": w["window_idx"],
                            "window_label": w["label"],
                            "train_months": w["train_months"],
                            "live_months": w["live_months"],
                            "model_refit_months": MODEL_REFIT_MONTHS,
                            "portfolio_rebal_months": PORTFOLIO_REBAL_MONTHS,
                            "portfolio": port_label,
                            "long_pct": long_pct,
                            "short_pct": short_pct,
                            "use_ls": use_ls,
                            "sector_filter": sector_filter if sector_filter is not None else "ALL",
                            "n_features": len(valid),
                            "elapsed_sec": elapsed_fit,
                        }
                        result.update(port_metrics)
                        result.update(top_feats)
                        all_results.append(result)

        gc.collect()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)
    results_path = out_dir / "final_results.csv"
    results_df.to_csv(results_path, index=False)

    alpha_tests_df = pd.DataFrame(alpha_test_records)
    alpha_tests_path = out_dir / "alpha_tests_all_models.csv"
    alpha_tests_df.to_csv(alpha_tests_path, index=False)

    total_time = time.time() - t_total
    print(f"\n{'█' * 70}")
    print(f"  COMPLETED: {len(results_df)} versions in {total_time / 3600:.1f} hours")
    print(f"{'█' * 70}")
    print(f"\nResults saved to {results_path}")
    print(f"Alpha tests saved to {alpha_tests_path}")

    _plot_average_net_return_by_config_vs_sp500(
        results_df=results_df,
        sp500_path=sp500_path,
        out_dir=out_dir,
        data_start=data_start,
        data_end=all_dates[-1],
    )

    _print_summary(results_df)

    if elasticnet_feat:
        feat_df = pd.concat(elasticnet_feat, ignore_index=True)
        feat_path = out_dir / "elasticnet_feat_importance.csv"
        feat_df.to_csv(feat_path, index=False)
        print(f"ElasticNet feature importance saved to {feat_path}")

    print(f"Total time: {total_time / 3600:.1f} hours")
    print(f"Fits: {total_fits}")
    print(f"Versions: {len(results_df)}")

    if MLFLOW_AVAILABLE and mlflow_started:
        try:
            _safe_mlflow_log_metric("total_time_hours", total_time / 3600)
            _safe_mlflow_log_metric("total_fits", total_fits)
            _safe_mlflow_log_metric("n_versions", len(results_df))
            _safe_mlflow_log_metric("n_alpha_tests", len(alpha_tests_df))
            if len(results_df) > 0:
                _safe_mlflow_log_metric(
                    "avg_sharpe_net",
                    pd.to_numeric(results_df.get("sharpe_net"), errors="coerce").mean(),
                )
                _safe_mlflow_log_metric(
                    "avg_ann_return_net",
                    pd.to_numeric(results_df.get("ann_return_net"), errors="coerce").mean(),
                )
                _safe_mlflow_log_metric(
                    "avg_alpha_ann_net",
                    pd.to_numeric(results_df.get("alpha_ann_net"), errors="coerce").mean(),
                )
                sharpe_net = pd.to_numeric(results_df.get("sharpe_net"), errors="coerce")
                if sharpe_net.notna().any():
                    best_idx = sharpe_net.idxmax()
                    best = results_df.loc[best_idx]
                    _safe_mlflow_log_metric("best_sharpe_net", best.get("sharpe_net"))
                    _safe_mlflow_log_metric("best_ann_return_net", best.get("ann_return_net"))
                    try:
                        mlflow.log_param("best_strategy", str(best.get("test_name")))
                    except Exception:
                        pass
            _log_mlflow_artifacts(out_dir)
        finally:
            try:
                mlflow.end_run()
            except Exception:
                pass

    return results_df


# ═══════════════════════════════════════════════════════════════════════════
# 7. KÖRNING
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    CRSP = "Data/crspv1.csv"
    COMP = "Data/compustatv1.csv"
    MACRO = "Data/macro_features.csv"
    VIX = "Data/vix.csv"
    VVIX = "Data/vvix.csv"
    FG = "Data/fear-greed-index.csv"
    SP500 = "Data/sp500_prices_2004_2024.csv"
    FF_PATH = "Data/ff_factors_official_2004_2024.csv"

    run_robustness_grid(
        crsp_path=CRSP,
        compustat_path=COMP,
        ff_path=FF_PATH,
        macro_path=MACRO,
        vix_path=VIX,
        vvix_path=VVIX,
        fg_path=FG,
        sp500_path=SP500,
        dt_list=[1],
        reg_list=["ols", "lasso", "elasticnet", "ridge"],
        data_start="2005-01-01",
        tcost_bps=50.0,
        out_dir="Results_Tech",
        sector_filter="Tech",
    )

