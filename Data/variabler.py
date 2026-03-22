import numpy as np
import pandas as pd
import json
from pathlib import Path

# combined_dictionary kommer från merged_dic.py
# macro_features.csv innehåller: observation_date,inflation_yoy,rate_change,term_spread,credit_spread,ip_growth_yoy,unemployment_change

BASE_DIR = Path(__file__).resolve().parent.parent

def mergeWithVariables(merged_dic):

    '''Skapar nya variabler med hjälp av mergeade dictionaries och makrodata'''

    # hämta makrodata
    macro = pd.read_csv(BASE_DIR / "Data" / "macro_features.csv", parse_dates=["observation_date"])
    macro['year_month'] = macro['observation_date'].dt.to_period('M')
    
    new_features = {}
    
    def pad_list(lst, n):
        if lst is None:
            return [np.nan]*n
        if len(lst) < n:
            return lst + [np.nan]*(n-len(lst))
        return lst[:n]
    
    for permno, data in merged_dic.items():
        n = len(data['date'])
        # Arrays för features
        BM = np.full(n, np.nan)
        LOG_MCAP = np.full(n, np.nan)
        ROA = np.full(n, np.nan)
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
    
    
        #Makrovariabler
        inflation_yoy = np.full(n, np.nan)
        rate_change = np.full(n, np.nan)
        term_spread = np.full(n, np.nan)
        credit_spread = np.full(n, np.nan)
        ip_growth_yoy = np.full(n, np.nan)
        unemployment_change = np.full(n, np.nan)
    
    
        #Hjälpvariabler: pris och volym
        prices = np.array([float(p) if p not in ['NaN', None] else np.nan for p in pad_list(data.get('PRC'), n)])
        volume = np.array([float(v) if v not in ['NaN', None] else np.nan for v in pad_list(data.get('VOL'), n)])
        shares = np.array([float(sh) if sh not in ['NaN', None] else np.nan for sh in pad_list(data.get('CFACSHR'), n)])
    
    
        #Företagsvariabler
        try:
            book_equity = np.array([float(be) if be not in ['NaN', None] else np.nan for be in pad_list(data.get('ceqq'), n)])
            market_cap = prices * shares
            BM = book_equity / market_cap
            if market_cap >0:
                LOG_MCAP = np.log(market_cap)
            else:
                LOG_MCAP = np.nan
        except Exception:
            BM = np.full(n, np.nan)
            LOG_MCAP = np.full(n, np.nan)   
        data['BM'] = BM.tolist()
        data['LOG_MCAP'] = LOG_MCAP.tolist()
            
    
    
        try:
            net_income = np.array([float(ni) if ni not in ['NaN', None] else np.nan for ni in pad_list(data.get('oiadpq'), n)])
            total_assets = np.array([float(a) if a not in ['NaN', None] else np.nan for a in pad_list(data.get('atq'), n)])
            ROA = net_income / total_assets
        except Exception:
            ROA = np.full(n, np.nan)
        data['ROA'] = ROA.tolist()
    
    
        try:
            oiadp = np.array([float(o) if o not in ['NaN', None] else np.nan for o in pad_list(data.get('oiadpq'), n)])
            assets = np.array([float(a) if a not in ['NaN', None] else np.nan for a in pad_list(data.get('atq'), n)])
            OP = oiadp / assets
        except Exception:
            OP = np.full(n, np.nan)
        data['OP'] = OP.tolist()
    
        try:
            sales = np.array([float(s) if s not in ['NaN', None] else np.nan for s in pad_list(data.get('saleq'), n)])
            cogs = np.array([float(c) if c not in ['NaN', None] else np.nan for c in pad_list(data.get('cogsq'), n)])
            GP = (sales - cogs) / assets
        except Exception:
            GP = np.full(n, np.nan)
        data['GP'] = GP.tolist()
    
    
        #Asset Growth
        for i in range(12, n):
            if not np.isnan(assets[i-12]):
                ASSET_GROWTH[i] = (assets[i] - assets[i-12])/assets[i-12]
        data['ASSET_GROWTH'] = ASSET_GROWTH.tolist()
    
        #Sales Growth YoY
        for i in range(12, n):
            if not np.isnan(sales[i-12]):
                SALES_GROWTH_YOY[i] = (sales[i] - sales[i-12])/sales[i-12]
        data['SALES_GROWTH_YOY'] = SALES_GROWTH_YOY.tolist()
    
    
        #Soliditet och leverage
        try:
            equity = np.array([float(e) if e not in ['NaN', None] else np.nan for e in pad_list(data.get('ceqq'), n)])
            SOLIDITY = equity / assets
            LEVERAGE = 1 - SOLIDITY
        except Exception:
            SOLIDITY = np.full(n, np.nan)
            LEVERAGE = np.full(n, np.nan)
        data['SOLIDITY'] = SOLIDITY.tolist()
        data['LEVERAGE'] = LEVERAGE.tolist()
    
    
        #Momentum & reversal
        for i in range(12, n):
            if not np.isnan(prices[i-12:i-1]).any():
                MOM12_1[i] = prices[i-1]/prices[i-12] - 1
        data['MOM12_1'] = MOM12_1.tolist()
    
        for i in range(6, n):
            if not np.isnan(prices[i-6:i-1]).any():
                MOM6_1[i] = prices[i-1]/prices[i-6] - 1
        data['MOM6_1'] = MOM6_1.tolist()
    
        for i in range(1, n):
            if not np.isnan(prices[i-1]):
                REV1[i] = prices[i]/prices[i-1] - 1
        data['REV1'] = REV1.tolist()
    
    
        # Volatilitet
        for i in range(12, n):
            if not np.isnan(prices[i-12:i]).any():
                ret = prices[i-11:i]/prices[i-12:i-1]-1
                VOL12[i] = np.std(ret)
        data['VOL12'] = VOL12.tolist()
    
        #Turnover
        TURNOVER = volume / shares
        data['TURNOVER'] = TURNOVER.tolist()
    
        #Earnings yield
        try:
            EP = net_income / prices
        except:
            EP = np.full(n, np.nan)
        data['EP'] = EP.tolist()
    
    
        #Cash flow yield
        try:
            ocf = np.array([float(c) if c not in ['NaN', None] else np.nan for c in pad_list(data.get('oancfy'), n)])
            CFP = ocf / market_cap
        except:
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

        def tryFloat(p):
            try:
                result = float(p)
            except ValueError:
                result = np.nan
            return result

        
    
        #Dummies
        new_features[permno] = {
            'BM': BM, 'LOG_MCAP': LOG_MCAP, 'ROA': ROA, 'OP': OP, 'GP': GP,
            'ASSET_GROWTH': ASSET_GROWTH, 'SALES_GROWTH_YOY': SALES_GROWTH_YOY,
            'SOLIDITY': SOLIDITY, 'LEVERAGE': LEVERAGE, 'MOM12_1': MOM12_1, 'MOM6_1': MOM6_1,
            'REV1': REV1, 'VOL12': VOL12, 'TURNOVER': TURNOVER, 'EP': EP, 'CFP': CFP,
            'inflation_yoy': inflation_yoy, 'rate_change': rate_change, 'term_spread': term_spread,
            'credit_spread': credit_spread, 'ip_growth_yoy': ip_growth_yoy, 'unemployment_change': unemployment_change,
            'EXCHCD': np.array([float(x) if x not in ['NaN', None] else np.nan for x in pad_list(data.get('EXCHCD'), n)]),
            'SIC2': np.array([tryFloat(str(x)[:2]) if x not in ['NaN', None] else np.nan for x in pad_list(data.get('SICCD'), n)]),
            
        }
    
    
    return merged_dic


#with open(f"MergedVariables/merged_dic_v{num}.js", "w", encoding="utf-8") as f:
#    json.dump(merged_dic, f, indent=2)

#print(merged_dic["60628"].keys()) 
#print(len(merged_dic["60628"].keys()))


