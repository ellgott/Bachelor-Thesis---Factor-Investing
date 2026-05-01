from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path.cwd().resolve()
DATA_DIR = PROJECT_ROOT if (PROJECT_ROOT / "macro_features.csv").exists() else PROJECT_ROOT / "Data"
DATAFRAMES_DIR = PROJECT_ROOT / "Dataframes" if (PROJECT_ROOT / "Dataframes").exists() else PROJECT_ROOT / "Data" / "Dataframes"

input_path = DATAFRAMES_DIR / "merged_df.parquet"  # original merged_df utan nya variabler
output_path = DATAFRAMES_DIR / "merged_df_with_variables.parquet"  # ny fil med nya variabler

merged_df = pd.read_parquet(input_path)

def mergeWithVariables(merged_df):

    '''Skapar nya variabler med hjälp av mergeade dictionaries och makrodata'''

    # hämta makrodata
    macro = pd.read_csv(DATA_DIR / "macro_features.csv", parse_dates=["observation_date"])
    macro['year_month'] = macro['observation_date'].dt.to_period('M')

    # marknadsreturn = tvärsnittsgenomsnitt av RET per månad.
    date_series = merged_df["date"]
    if isinstance(date_series.dtype, pd.PeriodDtype):
        year_month_series = date_series
    else:
        year_month_series = pd.to_datetime(date_series, errors="coerce").dt.to_period("M")

    market_ret_by_month = (
        pd.DataFrame(
            {
                "year_month": year_month_series,
                "ret": pd.to_numeric(merged_df["RET"], errors="coerce"),
            }
        )
        .dropna(subset=["year_month", "ret"])
        .groupby("year_month", sort=False)["ret"]
        .mean()
    )

    beta_window = 24
    
    new_features = {}
    
    def pad_list(lst, n):
        if lst is None:
            return [np.nan]*n
        if len(lst) < n:
            return lst + [np.nan]*(n-len(lst))
        return lst[:n]

    def safe_float(x):
        try:
            return float(x)
        except (ValueError, TypeError):
            return np.nan

    def tryFloat(p):
        try:
            return float(p)
        except (ValueError, TypeError):
            return np.nan

    for permno, group in merged_df.groupby("PERMNO", sort=False):
        group_idx = group.index
        data = {col: group[col].tolist() for col in group.columns}
        n = len(data['date'])


        # Arrays för features
        BM = np.full(n, np.nan)
        LOG_MCAP = np.full(n, np.nan)
        ROA = np.full(n, np.nan)
        ROE = np.full(n, np.nan)
        OP = np.full(n, np.nan)
        GP = np.full(n, np.nan)
        ASSET_GROWTH = np.full(n, np.nan)
        SALES_GROWTH_YOY = np.full(n, np.nan)
        SOLIDITY = np.full(n, np.nan)
        LEVERAGE = np.full(n, np.nan)
        MOM12_1 = np.full(n, np.nan)
        MOM6_1 = np.full(n, np.nan)
        REV1 = np.full(n, np.nan)
        VOL12 = np.full(n, np.nan)
        TURNOVER = np.full(n, np.nan)
        EP = np.full(n, np.nan)
        CFP = np.full(n, np.nan)
        MARGIN = np.full(n, np.nan)
        GROWTH = np.full(n, np.nan)
        CAPALLOC = np.full(n, np.nan)
        MARKNADSRISK = np.full(n, np.nan)
        FORETAGSRISK = np.full(n, np.nan)
        SIC2 = np.full(n, np.nan)


        #Makrovariabler
        inflation_yoy = np.full(n, np.nan)
        rate_change = np.full(n, np.nan)
        term_spread = np.full(n, np.nan)
        credit_spread = np.full(n, np.nan)
        ip_growth_yoy = np.full(n, np.nan)
        unemployment_change = np.full(n, np.nan)


        #Hjälpvariabler: pris och volym
        prices = np.array([safe_float(p) for p in pad_list(data.get('PRC'), n)])
        volume = np.array([safe_float(v) for v in pad_list(data.get('VOL'), n)])


        #Företagsvariabler.   #Bm=seqq/market cap.  Market cap = pris * antal aktier

        try:
            seqq = np.array([safe_float(v) for v in pad_list(data.get('seqq'), n)])
            shares = np.array([safe_float(v) for v in pad_list(data.get('SHROUT'), n)])
            market_cap = np.abs(prices) * shares

            BM = np.full(n, np.nan)
            valid_mcap = np.isfinite(market_cap) & (market_cap >= 1e-8)
            np.divide(seqq, market_cap, out=BM, where=valid_mcap)
            BM[BM < 0] = np.nan

            LOG_MCAP = np.log(np.clip(market_cap, 1e-8, None))
        except Exception:
            BM = np.full(n, np.nan)
            LOG_MCAP = np.full(n, np.nan)
        data['BM'] = BM.tolist()
        data['LOG_MCAP'] = LOG_MCAP.tolist()

        


        # ROA = oiadpq / atq  (operating income / total assets)
        try:
            oiadp_roa = np.array([safe_float(v) for v in pad_list(data.get('oiadpq'), n)])
            total_assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
            ROA = oiadp_roa / total_assets
        except Exception:
            ROA = np.full(n, np.nan)
        data['ROA'] = ROA.tolist()

        # ROE = piq / seqq  (pretax income / stockholders equity)
        try:
            piq_roe = np.array([safe_float(v) for v in pad_list(data.get('piq'), n)])
            seq_roe = np.array([safe_float(v) for v in pad_list(data.get('seqq'), n)])
            ROE = piq_roe / seq_roe
        except Exception:
            ROE = np.full(n, np.nan)
        data['ROE'] = ROE.tolist()


        # OP = (revtq - cogsq - xsgaq) / ceqq, (revenue - cost of goods sold - selling expenses) / book equity
        try:
            revt = np.array([safe_float(r) for r in pad_list(data.get('revtq'), n)])
            cogs = np.array([safe_float(c) for c in pad_list(data.get('cogsq'), n)])
            xsga = np.array([safe_float(x) for x in pad_list(data.get('xsgaq'), n)])
            book_equity = np.array([safe_float(e) for e in pad_list(data.get('ceqq'), n)])
            OP = (revt - cogs - xsga) / book_equity
            OP[np.abs(book_equity) < 1e-6] = np.nan
        except Exception:
            OP = np.full(n, np.nan)
        data['OP'] = OP.tolist()


        # GP = (revtq - cogsq) / atq, gross profitability  = (revenue - cost of goods sold) / total assets
        try:
            revt = np.array([safe_float(r) for r in pad_list(data.get('revtq'), n)])
            cogs = np.array([safe_float(c) for c in pad_list(data.get('cogsq'), n)])
            total_assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
            GP = (revt - cogs) / total_assets
            GP[np.abs(total_assets) < 1e-6] = np.nan
        except Exception:
            GP = np.full(n, np.nan)
        data['GP'] = GP.tolist()

        # MARGIN = oiadpq / revtq, operating margin = operating income / revenue
        try:
            oiadp_margin = np.array([safe_float(v) for v in pad_list(data.get('oiadpq'), n)])
            revt_margin = np.array([safe_float(r) for r in pad_list(data.get('revtq'), n)])
            MARGIN = np.full(n, np.nan)
            valid_margin = np.abs(revt_margin) >= 1e-6
            np.divide(oiadp_margin, revt_margin, out=MARGIN, where=valid_margin)
        except Exception:
            MARGIN = np.full(n, np.nan)
        data['MARGIN'] = MARGIN.tolist()
        

        # GROWTH = YoY-förändring i oiadpq (12 månader)
        try:
            oiadp_growth = np.array([safe_float(v) for v in pad_list(data.get('oiadpq'), n)])
            for i in range(12, n):
                if not np.isnan(oiadp_growth[i]) and not np.isnan(oiadp_growth[i-12]) and abs(oiadp_growth[i-12]) > 1e-6:
                    GROWTH[i] = (oiadp_growth[i] - oiadp_growth[i-12]) / abs(oiadp_growth[i-12])
            GROWTH = np.clip(GROWTH, -5, 5)
        except Exception:
            GROWTH = np.full(n, np.nan)
        data['GROWTH'] = GROWTH.tolist()


        # Asset Growth (YoY = 12 månader tillbaka)
        assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
        for i in range(12, n):
            if not np.isnan(assets[i]) and not np.isnan(assets[i-12]) and abs(assets[i-12]) > 1e-6:
                ASSET_GROWTH[i] = (assets[i] - assets[i-12]) / abs(assets[i-12])
        ASSET_GROWTH = np.clip(ASSET_GROWTH, -5, 5)
        data['ASSET_GROWTH'] = ASSET_GROWTH.tolist()

        # Sales Growth YoY (YoY = 12 månader tillbaka)
        sales = np.array([safe_float(s) for s in pad_list(data.get('saleq'), n)])
        for i in range(12, n):
            if not np.isnan(sales[i]) and not np.isnan(sales[i-12]) and abs(sales[i-12]) > 1e-6:
                SALES_GROWTH_YOY[i] = (sales[i] - sales[i-12]) / abs(sales[i-12])
        SALES_GROWTH_YOY = np.clip(SALES_GROWTH_YOY, -5, 5)
        data['SALES_GROWTH_YOY'] = SALES_GROWTH_YOY.tolist()


        # Soliditet och leverage = (dlcq + dlttq) / atq
        try:
            equity = np.array([safe_float(e) for e in pad_list(data.get('seqq'), n)])
            assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
            dlc = np.array([safe_float(v) for v in pad_list(data.get('dlcq'), n)])
            dltt = np.array([safe_float(v) for v in pad_list(data.get('dlttq'), n)])
            SOLIDITY = equity / assets 
            LEVERAGE = (dlc + dltt) / equity #! Fel i den tidigare versionen, delade med assets istället
        except Exception:
            SOLIDITY = np.full(n, np.nan)
            LEVERAGE = np.full(n, np.nan)
        data['SOLIDITY'] = SOLIDITY.tolist()
        data['LEVERAGE'] = LEVERAGE.tolist()


        # Momentum med avkastning
        ret = np.array([safe_float(r) for r in pad_list(data.get('RET'), n)])
        # Momentum 12-1: kompounderad avkastning t-12 till t-2 (11 månader, exkluderar t-1)
        for i in range(12, n):
            window = ret[i-12:i-1]  # 11 observationer: t-12 till t-2
            if not np.isnan(window).any():
                MOM12_1[i] = np.prod(1 + window) - 1
        data['MOM12_1'] = MOM12_1.tolist()
        

        # Momentum 6-1: kompounderad avkastning t-6 till t-2 (5 månader, exkluderar t-1)
        for i in range(6, n):
            window = ret[i-6:i-1]  
            if not np.isnan(window).any():
                MOM6_1[i] = np.prod(1 + window) - 1
        data['MOM6_1'] = MOM6_1.tolist()

        # REV1: förra månadens avkastning (t-1)
        for i in range(1, n):
            if not np.isnan(ret[i-1]):
                REV1[i] = ret[i-1]
        data['REV1'] = REV1.tolist()


        # Volatilitet (12 månader, baserat på RET)
        for i in range(12, n):
            window = ret[i-12:i]
            if not np.isnan(window).any():
                VOL12[i] = np.std(window, ddof=1)
        data['VOL12'] = VOL12.tolist()


        # Turnover = handlad volym / antal utestående aktier (!)
        try:
            shares= np.array([safe_float(s) for s in pad_list(data.get('SHROUT'), n)])
            TURNOVER = np.full(n, np.nan)
            valid_turnover = (~np.isnan(volume)) & (~np.isnan(shares)) & (shares > 0)
            TURNOVER[valid_turnover] = volume[valid_turnover] / shares[valid_turnover]
        except Exception:
            TURNOVER = np.full(n, np.nan)
        data['TURNOVER'] = TURNOVER.tolist()
        

        # CAPALLOC = YoY-förändring i shares outstanding 
        try:
            shares = np.array([safe_float(s) for s in pad_list(data.get('SHROUT'), n)])
            for i in range(12, n):
                if not np.isnan(shares[i]) and not np.isnan(shares[i-12]) and abs(shares[i-12]) > 1e-6:
                    CAPALLOC[i] = (shares[i] - shares[i-12]) / shares[i-12]
        except Exception:
            CAPALLOC = np.full(n, np.nan)
        data['CAPALLOC'] = CAPALLOC.tolist()


        # Earnings yield = piq / market cap
        try:
            piq = np.array([safe_float(v) for v in pad_list(data.get('piq'), n)])
            EP = piq / market_cap
        except Exception:
            EP = np.full(n, np.nan)
        data['EP'] = EP.tolist()


        # CFP: operating cash flow / market cap
        try:
            if 'oancfy' in data:
                cashflow_arr = np.array([safe_float(c) for c in pad_list(data.get('oancfy'), n)])
                CFP = cashflow_arr / market_cap
                CFP[np.abs(market_cap) < 1e-6] = np.nan
            else:
                CFP = np.full(n, np.nan)
        except Exception:
            CFP = np.full(n, np.nan)
        data['CFP'] = CFP.tolist()

        dates_ym = pd.Series(data['date']).map(
            lambda x: x if isinstance(x, pd.Period) else pd.to_datetime(x).to_period('M')
        )


    
        # MARKNADSRISK och FORETAGSRISK från 24m rullande beta-regression
        mkt_ret = dates_ym.map(market_ret_by_month).to_numpy(dtype=float)
        for i in range(beta_window, n):
            y = ret[i-beta_window:i]
            x = mkt_ret[i-beta_window:i]
            mask = np.isfinite(y) & np.isfinite(x)
            if mask.sum() < 18:
                continue
            yc = y[mask]
            xc = x[mask]
            cov_xy = np.cov(xc, yc, ddof=1)
            var_x = cov_xy[0, 0]
            if var_x > 1e-12:
                b = cov_xy[0, 1] / var_x
                a = yc.mean() - b * xc.mean()
                resid = yc - a - b * xc
                MARKNADSRISK[i] = b
                FORETAGSRISK[i] = np.std(resid, ddof=1)

        data['MARKNADSRISK'] = MARKNADSRISK.tolist()
        data['FORETAGSRISK'] = FORETAGSRISK.tolist()


        # Makrovariabler
        for i, d in enumerate(dates_ym):
            row = macro[macro['year_month'] == d]
            if not row.empty:
                inflation_yoy[i] = row['inflation_yoy'].values[0]
                rate_change[i] = row['rate_change'].values[0]
                term_spread[i] = row['term_spread'].values[0]
                credit_spread[i] = row['credit_spread'].values[0]
                ip_growth_yoy[i] = row['ip_growth_yoy'].values[0]
                unemployment_change[i] = row['unemployment_change'].values[0]


        data['inflation_yoy'] = inflation_yoy.tolist()
        data['rate_change'] = rate_change.tolist()
        data['term_spread'] = term_spread.tolist()
        data['credit_spread'] = credit_spread.tolist()
        data['ip_growth_yoy'] = ip_growth_yoy.tolist()
        data['unemployment_change'] = unemployment_change.tolist()
        


        # SIC2 = tvåsiffrig branschkod
        SIC2 = np.array([tryFloat(str(x)[:2]) if x not in ['NaN', None] else np.nan for x in pad_list(data.get('SICCD'), n)])
        data['SIC2'] = SIC2.tolist()

        new_features[permno] = {
            'BM': BM, 'LOG_MCAP': LOG_MCAP, 'ROA': ROA, 'ROE': ROE, 'OP': OP, 'GP': GP,
            'ASSET_GROWTH': ASSET_GROWTH, 'SALES_GROWTH_YOY': SALES_GROWTH_YOY,
            'SOLIDITY': SOLIDITY, 'LEVERAGE': LEVERAGE, 'MOM12_1': MOM12_1, 'MOM6_1': MOM6_1,
            'REV1': REV1, 'VOL12': VOL12, 'TURNOVER': TURNOVER, 'EP': EP, 'CFP': CFP,
            'MARGIN': MARGIN, 'GROWTH': GROWTH, 'CAPALLOC': CAPALLOC,
            'MARKNADSRISK': MARKNADSRISK, 'FORETAGSRISK': FORETAGSRISK,
            'inflation_yoy': inflation_yoy, 'rate_change': rate_change, 'term_spread': term_spread,
            'credit_spread': credit_spread, 'ip_growth_yoy': ip_growth_yoy, 'unemployment_change': unemployment_change,
            'EXCHCD': np.array([safe_float(x) for x in pad_list(data.get('EXCHCD'), n)]),
            'SIC2': SIC2    
        }

        for col, values in new_features[permno].items():
            merged_df.loc[group_idx, col] = np.asarray(values)


    return merged_df

merged_df = mergeWithVariables(merged_df)

# Lägg till VIX och VVIX från månadsdata
vix_vvix = pd.read_csv(DATA_DIR / "vix_vvix_monthly.csv")
vix_vvix["year_month"] = pd.PeriodIndex(vix_vvix["year_month"], freq="M")
merged_df = merged_df.merge(vix_vvix, on="year_month", how="left")

# Välj ut kolumner att behålla i den slutliga filen
keep_columns = [
    "PERMNO", "date", "PRC", "ret_monthly",

    "BM", "EP", "CFP",
    "MOM12_1", "MOM6_1",
    "ROA", "ROE", "OP", "GP","MARGIN",
    "LOG_MCAP",
    "ASSET_GROWTH", "SALES_GROWTH_YOY", "GROWTH", "CAPALLOC",
    "REV1",
    "TURNOVER",
    "LEVERAGE", "SOLIDITY", "VOL12", "MARKNADSRISK", "FORETAGSRISK",
    "SIC2",
    "inflation_yoy", "rate_change", "term_spread", "credit_spread", "ip_growth_yoy", "unemployment_change",
    "VIX", "VVIX"
]

merged_df = merged_df[keep_columns]

# Winsorisering
winsorize_params = [
    # Aktiefaktorer/Företagsfaktorer 
    "BM", "EP", "CFP",
    "MOM12_1", "MOM6_1",
    "ROA", "ROE", "OP", "GP", "MARGIN",
    "LOG_MCAP",
    "ASSET_GROWTH", "SALES_GROWTH_YOY", "GROWTH", "CAPALLOC",
    "REV1", "TURNOVER", "LEVERAGE", "SOLIDITY", "VOL12",
    "MARKNADSRISK", "FORETAGSRISK",
    # Makrofaktorer
    "inflation_yoy", "rate_change", "term_spread", "credit_spread", "ip_growth_yoy", "unemployment_change",
    # Volatilitetsindex
    "VIX", "VVIX"
]

for col in winsorize_params:
    if col not in merged_df.columns:
        continue
    merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce")
    lower = merged_df.groupby("date")[col].transform(lambda x: x.quantile(0.01))
    upper = merged_df.groupby("date")[col].transform(lambda x: x.quantile(0.99))
    merged_df[col] = merged_df[col].clip(lower=lower, upper=upper)

# Kontrollera coverage för viktiga faktorer
# print("\nCoverage per parameter:")
# for param in winsorize_params:
#     if param in merged_df.columns and len(merged_df) > 0:
#         n_obs = merged_df[param].notna().sum()
#         pct = 100 * n_obs / len(merged_df)
#     else:
#         n_obs = 0
#         pct = 0
#     print(f"{param:20s}: {n_obs:>8,} ({pct:.1f}%)")


# Spara den nya filen med de nya variablerna
merged_df.to_parquet(output_path, index=False)
# print(merged_df.head(50))
# print(merged_df.shape)
print(merged_df.columns)

# df5 = pd.read_parquet("Data/Dataframes/merged_df_with_variables.parquet")
# rows_5 = df5.loc[df5["PERMNO"].astype(str).str.strip() == "10104", ["date", "BM", "LOG_MCAP"]]
# print(rows_5.to_string(index=False))      

