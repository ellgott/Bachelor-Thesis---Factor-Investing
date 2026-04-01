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
    macro = pd.read_csv(DATA_DIR / "z_macro_features.csv", parse_dates=["observation_date"])
    macro['year_month'] = macro['observation_date'].dt.to_period('M')
    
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
        SIC2 = np.full(n, np.nan)


        #Makrovariabler
        inflation_yoy = np.full(n, np.nan)
        rate_change = np.full(n, np.nan)
        term_spread = np.full(n, np.nan)
        credit_spread = np.full(n, np.nan)
        ip_growth_yoy = np.full(n, np.nan)
        unemployment_change = np.full(n, np.nan)
        z_inflation_yoy = np.full(n, np.nan)
        z_rate_change = np.full(n, np.nan)
        z_term_spread = np.full(n, np.nan)
        z_credit_spread = np.full(n, np.nan)
        z_ip_growth_yoy = np.full(n, np.nan)
        z_unemployment_change = np.full(n, np.nan)


        #Hjälpvariabler: pris och volym
        prices = np.array([safe_float(p) for p in pad_list(data.get('PRC'), n)])
        volume = np.array([safe_float(v) for v in pad_list(data.get('VOL'), n)])


        #Företagsvariabler.   #Bm=seqq/mkvaltq.  Market cap=mkvaltq
        try:
            seq = np.array([safe_float(v) for v in pad_list(data.get('seqq'), n)])
            market_cap = np.array([safe_float(v) for v in pad_list(data.get('mkvaltq'), n)])
            BM = seq / market_cap
            LOG_MCAP = np.where(market_cap > 0, np.log(np.where(market_cap > 0, market_cap, np.nan)), np.nan)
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

        # OP = (revtq - cogsq - xsgaq) / atq  (Novy-Marx operating profitability)
        try:
            revt_op = np.array([safe_float(r) for r in pad_list(data.get('revtq'), n)])
            cogs_op = np.array([safe_float(c) for c in pad_list(data.get('cogsq'), n)])
            xsga = np.array([safe_float(x) for x in pad_list(data.get('xsgaq'), n)])
            assets_op = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
            OP = (revt_op - cogs_op - xsga) / assets_op
        except Exception:
            OP = np.full(n, np.nan)
        data['OP'] = OP.tolist()

        # GP = revtq - cogsq
        try:
            revt = np.array([safe_float(r) for r in pad_list(data.get('revtq'), n)])
            cogs = np.array([safe_float(c) for c in pad_list(data.get('cogsq'), n)])
            GP = revt - cogs
        except Exception:
            GP = np.full(n, np.nan)
        data['GP'] = GP.tolist()


        # Asset Growth (kvartalsvis, YoY = 4  tillbaka)
        assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
        for i in range(4, n):
            if not np.isnan(assets[i]) and not np.isnan(assets[i-4]) and assets[i-4] != 0:
                ASSET_GROWTH[i] = (assets[i] - assets[i-4]) / assets[i-4]
        data['ASSET_GROWTH'] = ASSET_GROWTH.tolist()

        # Sales Growth YoY (kvartalsvis, YoY = 4 kvartal tillbaka)
        sales = np.array([safe_float(s) for s in pad_list(data.get('saleq'), n)])
        for i in range(4, n):
            if not np.isnan(sales[i]) and not np.isnan(sales[i-4]) and sales[i-4] != 0:
                SALES_GROWTH_YOY[i] = (sales[i] - sales[i-4]) / sales[i-4]
        data['SALES_GROWTH_YOY'] = SALES_GROWTH_YOY.tolist()


        # Soliditet och leverage = (dlcq + dlttq) / atq
        try:
            equity = np.array([safe_float(e) for e in pad_list(data.get('seqq'), n)])
            assets = np.array([safe_float(a) for a in pad_list(data.get('atq'), n)])
            dlc = np.array([safe_float(v) for v in pad_list(data.get('dlcq'), n)])
            dltt = np.array([safe_float(v) for v in pad_list(data.get('dlttq'), n)])
            SOLIDITY = equity / assets
            LEVERAGE = (dlc + dltt) / assets
        except Exception:
            SOLIDITY = np.full(n, np.nan)
            LEVERAGE = np.full(n, np.nan)
        data['SOLIDITY'] = SOLIDITY.tolist()
        data['LEVERAGE'] = LEVERAGE.tolist()


        # Momentum med avkastning
        ret = np.array([safe_float(r) for r in pad_list(data.get('RET'), n)])
        # Momentum 12-1: summera månadsavkastningar t-12 till t-2 (11 månader, exkluderar t-1)
        for i in range(12, n):
            window = ret[i-12:i-1]  # 11 observationer: t-12 till t-2
            if not np.isnan(window).any():
                MOM12_1[i] = np.sum(window)
        data['MOM12_1'] = MOM12_1.tolist()

        # Momentum 6-1: summera månadsavkastningar t-6 till t-2 (5 månader, exkluderar t-1)
        for i in range(6, n):
            window = ret[i-6:i-1]  
            if not np.isnan(window).any():
                MOM6_1[i] = np.sum(window)
        data['MOM6_1'] = MOM6_1.tolist()

        # Reversal: negativ avkastning förra månaden (t-1)
        for i in range(1, n):
            if not np.isnan(ret[i-1]):
                REV1[i] = -ret[i-1]
        data['REV1'] = REV1.tolist()


        # Volatilitet (12 månader, baserat på RET)
        for i in range(12, n):
            window = ret[i-12:i]
            if not np.isnan(window).any():
                VOL12[i] = np.std(window)
        data['VOL12'] = VOL12.tolist()

        #Turnover skit i den så länge
        #TURNOVER = volume / shares
        #data['TURNOVER'] = TURNOVER.tolist()¨

        #Turnover 
        try:
            TURNOVER = np.where(market_cap > 0, volume / market_cap, np.nan)
        except Exception:
            TURNOVER = np.full(n, np.nan)
        data['TURNOVER'] = TURNOVER.tolist()


        # Earnings yield = piq / mkvaltq
        try:
            piq = np.array([safe_float(v) for v in pad_list(data.get('piq'), n)])
            EP = piq / market_cap
        except Exception:
            EP = np.full(n, np.nan)
        data['EP'] = EP.tolist()


        # Cash flow yield = (oancfy[t] - oancfy[t-4]) / mkvaltq  (årsflöde / market cap)
        try:
            oancfy_arr = np.array([safe_float(c) for c in pad_list(data.get('oancfy'), n)])
            CFP = np.full(n, np.nan)
            for i in range(4, n):
                if not np.isnan(oancfy_arr[i]) and not np.isnan(oancfy_arr[i-4]) and not np.isnan(market_cap[i]) and market_cap[i] > 0:
                    CFP[i] = (oancfy_arr[i] - oancfy_arr[i-4]) / market_cap[i]
        except Exception:
            CFP = np.full(n, np.nan)
        data['CFP'] = CFP.tolist()


        # Makrovariabler
        dates_ym = pd.Series(data['date']).map(lambda x: x if isinstance(x, pd.Period) else pd.to_datetime(x).to_period('M'))

        for i, d in enumerate(dates_ym):
            row = macro[macro['year_month'] == d]
            if not row.empty:
                inflation_yoy[i] = row['inflation_yoy'].values[0]
                rate_change[i] = row['rate_change'].values[0]
                term_spread[i] = row['term_spread'].values[0]
                credit_spread[i] = row['credit_spread'].values[0]
                ip_growth_yoy[i] = row['ip_growth_yoy'].values[0]
                unemployment_change[i] = row['unemployment_change'].values[0]
                z_inflation_yoy[i] = row['z_inflation_yoy'].values[0]
                z_rate_change[i] = row['z_rate_change'].values[0]
                z_term_spread[i] = row['z_term_spread'].values[0]
                z_credit_spread[i] = row['z_credit_spread'].values[0]
                z_ip_growth_yoy[i] = row['z_ip_growth_yoy'].values[0]
                z_unemployment_change[i] = row['z_unemployment_change'].values[0]


        data['inflation_yoy'] = inflation_yoy.tolist()
        data['rate_change'] = rate_change.tolist()
        data['term_spread'] = term_spread.tolist()
        data['credit_spread'] = credit_spread.tolist()
        data['ip_growth_yoy'] = ip_growth_yoy.tolist()
        data['unemployment_change'] = unemployment_change.tolist()
        data['z_inflation_yoy'] = z_inflation_yoy.tolist()
        data['z_rate_change'] = z_rate_change.tolist()
        data['z_term_spread'] = z_term_spread.tolist()
        data['z_credit_spread'] = z_credit_spread.tolist()
        data['z_ip_growth_yoy'] = z_ip_growth_yoy.tolist()
        data['z_unemployment_change'] = z_unemployment_change.tolist()
        


        # SIC2 = tvåsiffrig branschkod
        SIC2 = np.array([tryFloat(str(x)[:2]) if x not in ['NaN', None] else np.nan for x in pad_list(data.get('SICCD'), n)])
        data['SIC2'] = SIC2.tolist()

        new_features[permno] = {
            'BM': BM, 'LOG_MCAP': LOG_MCAP, 'ROA': ROA, 'ROE': ROE, 'OP': OP, 'GP': GP,
            'ASSET_GROWTH': ASSET_GROWTH, 'SALES_GROWTH_YOY': SALES_GROWTH_YOY,
            'SOLIDITY': SOLIDITY, 'LEVERAGE': LEVERAGE, 'MOM12_1': MOM12_1, 'MOM6_1': MOM6_1,
            'REV1': REV1, 'VOL12': VOL12, 'TURNOVER': TURNOVER, 'EP': EP, 'CFP': CFP,
            'inflation_yoy': inflation_yoy, 'rate_change': rate_change, 'term_spread': term_spread,
            'credit_spread': credit_spread, 'ip_growth_yoy': ip_growth_yoy, 'unemployment_change': unemployment_change,
            'z_inflation_yoy': z_inflation_yoy, 'z_rate_change': z_rate_change, 'z_term_spread': z_term_spread,
            'z_credit_spread': z_credit_spread, 'z_ip_growth_yoy': z_ip_growth_yoy, 'z_unemployment_change': z_unemployment_change,
            'EXCHCD': np.array([safe_float(x) for x in pad_list(data.get('EXCHCD'), n)]),
            'SIC2': SIC2    
        }

        for col, values in new_features[permno].items():
            merged_df.loc[group_idx, col] = np.asarray(values)


    return merged_df

merged_df = mergeWithVariables(merged_df)
merged_df.to_parquet(output_path, index=False)

print(merged_df.head(20))
print(merged_df.shape)
print(merged_df.columns)

df5 = pd.read_parquet("Data/Dataframes/merged_df_with_variables.parquet")
rows_5 = df5.loc[df5["PERMNO"].astype(str).str.strip() == "10104", ["date", "rate_change"]]
print(rows_5.to_string(index=False))      

