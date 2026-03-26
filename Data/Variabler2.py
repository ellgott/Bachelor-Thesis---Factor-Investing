import numpy as np
import pandas as pd
import json
from pathlib import Path
from merged_dic import mergeDatasets

# combined_dictionary kommer från merged_dic.py
# macro_features.csv innehåller: observation_date,inflation_yoy,rate_change,term_spread,credit_spread,ip_growth_yoy,unemployment_change

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"

def mergeWithVariables(merged_dic):

    '''Skapar nya variabler med hjälp av mergeade dictionaries och makrodata'''

    # hämta makrodata
    macro = pd.read_csv(DATA_DIR / "macro_features.csv", parse_dates=["observation_date"])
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

    for permno, data in merged_dic.items():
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
        dates = pd.to_datetime(data['date'])
        dates_ym = dates.to_period('M')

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
            'inflation_yoy': inflation_yoy, 'rate_change': rate_change, 'term_spread': term_spread,
            'credit_spread': credit_spread, 'ip_growth_yoy': ip_growth_yoy, 'unemployment_change': unemployment_change,
            'EXCHCD': np.array([safe_float(x) for x in pad_list(data.get('EXCHCD'), n)]),
            'SIC2': np.array([tryFloat(str(x)[:2]) if x not in ['NaN', None] else np.nan for x in pad_list(data.get('SICCD'), n)]),
        }


    return merged_dic


def z_standardize_cross_sectional(merged_dic, feature_names, date_key="date", suffix="_z"):
    """
    Tvärsnittsvis z-standardisering per månad.
    För varje månad beräknas mean/std över alla bolag för respektive feature.
    Resultatet sparas som nya variabler med suffix, t.ex. BM_z.
    """
    if not merged_dic:
        return merged_dic

    month_values = {feature: {} for feature in feature_names}

    # 1) Samla värden per månad och feature över alla bolag
    for permno, data in merged_dic.items():
        dates = data.get(date_key, [])
        for feature in feature_names:
            vals = data.get(feature, [])
            n = min(len(dates), len(vals))
            for i in range(n):
                date_val = dates[i]
                if date_val is None:
                    continue
                month = str(date_val)[:7]
                try:
                    val = float(vals[i])
                except (TypeError, ValueError):
                    continue
                if np.isnan(val):
                    continue
                month_values[feature].setdefault(month, []).append(val)

    # 2) Beräkna mean/std per månad och feature
    month_stats = {feature: {} for feature in feature_names}
    for feature in feature_names:
        for month, arr in month_values[feature].items():
            if len(arr) < 2:
                month_stats[feature][month] = (np.nan, np.nan)
                continue
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=0))
            month_stats[feature][month] = (mean, std)

    # 3) Applicera z-score i varje bolagsserie
    for permno, data in merged_dic.items():
        dates = data.get(date_key, [])
        for feature in feature_names:
            vals = data.get(feature, [])
            n = min(len(dates), len(vals))
            z_vals = [np.nan] * len(vals)
            for i in range(n):
                date_val = dates[i]
                if date_val is None:
                    continue
                month = str(date_val)[:7]
                try:
                    val = float(vals[i])
                except (TypeError, ValueError):
                    continue
                if np.isnan(val):
                    continue
                mean, std = month_stats[feature].get(month, (np.nan, np.nan))
                if np.isnan(mean) or np.isnan(std) or std == 0:
                    continue
                z_vals[i] = (val - mean) / std
            data[f"{feature}{suffix}"] = z_vals

    return merged_dic

if __name__ == "__main__":
    import json
    
    # 1) Bygg bas-dictionaryn från CRSP + Compustat
    merged_dic = mergeDatasets("CRSP_1.js")

    # 2) Lägg till nya variabler i merged_dic
    merged_dic = mergeWithVariables(merged_dic)

    # 3) Z-standardisera kontinuerliga features tvärsnittsvis per månad
    features_to_zscore = [
        "BM", "LOG_MCAP", "ROA", "ROE", "OP", "GP",
        "ASSET_GROWTH", "SALES_GROWTH_YOY", "SOLIDITY", "LEVERAGE",
        "MOM12_1", "MOM6_1", "REV1", "VOL12", "TURNOVER", "EP", "CFP",
        "inflation_yoy", "rate_change", "term_spread", "credit_spread",
        "ip_growth_yoy", "unemployment_change",
    ]
    merged_dic = z_standardize_cross_sectional(merged_dic, features_to_zscore)

    # 4) Spara uppdaterad dictionary till fil
    # with open(DATA_DIR / "merged_dic_with_variables.js", "w", encoding="utf-8") as f:
    #     json.dump(merged_dic, f, ensure_ascii=False, indent=2)

    # print(merged_dic["60628"].keys()) 
    # print(len(merged_dic["60628"].keys()))


    print("\n=== GLOBAL VERIFIERING AV VARIABLER ===")

    variabler_att_kolla = [
        'LOG_MCAP', 'BM', 'ROA', 'ROE', 'OP', 'GP',
        'SOLIDITY', 'LEVERAGE', 'TURNOVER', 'EP', 'CFP',
        'MOM12_1', 'MOM6_1', 'REV1', 'VOL12', 'SIC2'
    ]

    # Initiera statistik
    stats = {var: {"ok": 0, "total": 0} for var in variabler_att_kolla}

    # Loop över alla bolag
    for permno, data in merged_dic.items():
        for var in variabler_att_kolla:
            if var in data:
                vals = np.array(data[var])
                stats[var]["total"] += len(vals)
                stats[var]["ok"] += np.sum(~np.isnan(vals))

    # Skriv ut global statistik
    for var in variabler_att_kolla:
        total = stats[var]["total"]
        ok = stats[var]["ok"]
        pct = (ok / total) * 100 if total > 0 else 0
        print(f"{var:20s}: {ok:8d}/{total:8d} värden OK ({pct:.2f}%)")

