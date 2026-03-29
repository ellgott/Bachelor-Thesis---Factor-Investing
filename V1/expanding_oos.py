"""
expanding_oos.py
────────────────
Expanding-window OOS for the V1 project.

TWO MODES:
  A) CSV mode:  Reads crspv1.csv + compustatv1.csv directly → full S&P 500 (~700 stocks)
  B) JSON mode: Reads merged_dic_v1.js (group's existing 46 stocks)

Inherits FactorInvestingModel without changing it.
Supports ALL regression types: OLS, Ridge, Lasso, ElasticNet.

Place in: V1/expanding_oos.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import (
    LinearRegression, RidgeCV, Ridge, LassoCV, Lasso, ElasticNetCV, ElasticNet
)
from typing import List, Dict, Optional
import warnings, time, gc

from V1.test_v1_class import FactorInvestingModel
from V1.Parametrar_enum import Alla_parametrar, Factors, Macro, Sentiment, regressionType

warnings.filterwarnings("ignore")

# ── Regression runners ──

def _fit_ols(X, y):
    m = LinearRegression(fit_intercept=True); m.fit(X, y)
    return np.concatenate([[m.intercept_], m.coef_]), {'n_nonzero': int(np.sum(m.coef_ != 0))}

def _fit_ridge(X, y):
    m = RidgeCV(alphas=np.logspace(-6, 6, 50), fit_intercept=True, cv=5); m.fit(X, y)
    return np.concatenate([[m.intercept_], m.coef_]), {'alpha': m.alpha_, 'n_nonzero': int(np.sum(m.coef_ != 0))}

def _fit_lasso(X, y):
    m = LassoCV(fit_intercept=True, cv=5, max_iter=10000, random_state=42); m.fit(X, y)
    return np.concatenate([[m.intercept_], m.coef_]), {'alpha': m.alpha_, 'n_nonzero': int(np.sum(m.coef_ != 0))}

def _fit_elasticnet(X, y):
    m = ElasticNetCV(l1_ratio=[.1,.3,.5,.7,.9], alphas=np.logspace(-4,1,30), fit_intercept=True, cv=5, max_iter=5000, random_state=42); m.fit(X, y)
    return np.concatenate([[m.intercept_], m.coef_]), {'alpha': m.alpha_, 'l1_ratio': m.l1_ratio_, 'n_nonzero': int(np.sum(m.coef_ != 0))}

REGRESSION_DISPATCH = {'ols': _fit_ols, 'ridge': _fit_ridge, 'lasso': _fit_lasso, 'elasticnet': _fit_elasticnet}


def build_panel_from_csv(crsp_path, compustat_path, macro_path=None, vix_path=None, vvix_path=None, fg_path=None):
    """Build a complete panel DataFrame from raw CRSP + Compustat CSVs."""
    t0 = time.time()

    # ── 1. CRSP daily → monthly ──
    print("Reading CRSP...")
    crsp = pd.read_csv(crsp_path, low_memory=False)
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp["ret"] = pd.to_numeric(crsp["RET"], errors="coerce")
    crsp["prc_abs"] = pd.to_numeric(crsp["PRC"], errors="coerce").abs()
    crsp["market_cap"] = crsp["SHROUT"] * crsp["prc_abs"]
    if "VOL" in crsp.columns:
        crsp["VOL"] = pd.to_numeric(crsp["VOL"], errors="coerce")
        crsp["dollar_vol"] = crsp["prc_abs"] * crsp["VOL"]
    else:
        crsp["dollar_vol"] = np.nan
    crsp["ym"] = crsp["date"].dt.to_period("M")
    print(f"  CRSP: {len(crsp):,} rows, {crsp['PERMNO'].nunique():,} stocks ({time.time()-t0:.0f}s)")

    cum_ret = crsp.dropna(subset=["ret"]).groupby(["PERMNO","ym"])["ret"].apply(lambda x:(1+x).prod()-1).rename("ret").reset_index()
    daily_vol = crsp.dropna(subset=["ret"]).groupby(["PERMNO","ym"])["ret"].std().rename("daily_vol").reset_index()
    monthly_dvol = crsp.dropna(subset=["dollar_vol"]).groupby(["PERMNO","ym"])["dollar_vol"].sum().rename("monthly_dollar_vol").reset_index()
    crsp_sorted = crsp.sort_values(["PERMNO","date"])
    last_day_cols = ["PERMNO","ym","market_cap","SHROUT","prc_abs"] + [c for c in ["TICKER","COMNAM","NCUSIP"] if c in crsp.columns]
    last_day = crsp_sorted.groupby(["PERMNO","ym"]).last().reset_index()
    last_day = last_day[[c for c in last_day_cols if c in last_day.columns]]
    del crsp, crsp_sorted; gc.collect()
    print(f"  CRSP freed ({time.time()-t0:.0f}s)")

    monthly = cum_ret.merge(last_day, on=["PERMNO","ym"], how="inner")
    monthly = monthly.merge(daily_vol, on=["PERMNO","ym"], how="left")
    monthly = monthly.merge(monthly_dvol, on=["PERMNO","ym"], how="left")
    del cum_ret, last_day, daily_vol, monthly_dvol; gc.collect()
    monthly["date"] = monthly["ym"].dt.to_timestamp("M")
    monthly = monthly.rename(columns={"PERMNO":"stock_id"}).sort_values(["stock_id","date"]).reset_index(drop=True)
    mkt_ret = monthly.groupby("date")["ret"].mean().rename("mkt_ret").reset_index()
    monthly = monthly.merge(mkt_ret, on="date", how="left")
    print(f"  Monthly: {len(monthly):,} rows, {monthly['stock_id'].nunique():,} stocks, {monthly['date'].nunique()} months ({time.time()-t0:.0f}s)")

    # ── 2. Compustat as-of merge (3-month lag) ──
    print("Reading Compustat...")
    comp = pd.read_csv(compustat_path, low_memory=False)
    comp["datadate"] = pd.to_datetime(comp["datadate"])
    comp["cusip8"] = comp["cusip"].astype(str).str[:8]
    COMP_FIELDS = {"ceqq":"book_equity","atq":"total_assets","oiadpq":"ebit","piq":"pretax_income",
                   "revtq":"revenue","dlcq":"debt_short","dlttq":"debt_long","cogsq":"cogs",
                   "ltq":"total_liabilities","saleq":"sales","oancfy":"oper_cashflow"}
    rename_cols = {k:v for k,v in COMP_FIELDS.items() if k in comp.columns}
    comp = comp[["cusip8","datadate"]+list(rename_cols.keys())].rename(columns=rename_cols)
    for c in comp.columns[2:]: comp[c] = pd.to_numeric(comp[c], errors="coerce")
    comp["avail_date"] = comp["datadate"] + pd.DateOffset(months=3) + pd.offsets.MonthEnd(0)
    comp = comp.sort_values(["cusip8","avail_date"])
    print(f"  Compustat: {len(comp):,} rows, {comp['cusip8'].nunique()} firms ({time.time()-t0:.0f}s)")

    if "NCUSIP" in monthly.columns:
        monthly["cusip8"] = monthly["NCUSIP"].astype(str).str[:8]
    else:
        monthly["cusip8"] = ""
    comp_merge_cols = [c for c in comp.columns if c not in ["cusip8","datadate"]]
    parts = []
    for cid, cg in monthly.groupby("cusip8"):
        fg = comp.loc[comp["cusip8"]==cid, ["avail_date"]+[c for c in comp_merge_cols if c!="avail_date"]].copy()
        if fg.empty:
            cg = cg.copy()
            for fc in rename_cols.values():
                if fc not in cg.columns: cg[fc] = np.nan
            parts.append(cg); continue
        parts.append(pd.merge_asof(cg.sort_values("date"), fg.sort_values("avail_date"),
                                    left_on="date", right_on="avail_date", direction="backward"))
    df = pd.concat(parts, ignore_index=True).sort_values(["stock_id","date"]).reset_index(drop=True)
    del parts, comp; gc.collect()
    print(f"  Merged panel: {len(df):,} rows ({time.time()-t0:.0f}s)")

    # ── 3. Macro (optional) ──
    MACRO_FEATURES = ["inflation_yoy","rate_change","term_spread","credit_spread","ip_growth_yoy","unemployment_change"]
    if macro_path:
        print("Reading macro...")
        macro = pd.read_csv(macro_path)
        if "observation_date" in macro.columns:
            macro["date"] = pd.to_datetime(macro["observation_date"]) + pd.offsets.MonthEnd(0)
        elif "date" in macro.columns:
            macro["date"] = pd.to_datetime(macro["date"])
        macro = macro.sort_values("date")
        avail = [m for m in MACRO_FEATURES if m in macro.columns]
        df = df.merge(macro[["date"]+avail], on="date", how="left")
        print(f"  Macro merged: {avail}")

    # ── 4. Sentiment data: VIX, VVIX, Fear & Greed (optional) ──
    def _load_daily_sentiment(path, date_col, value_col, name):
        """Load a daily sentiment CSV or JSON, return month-end values."""
        if path is None: return None
        print(f"Reading {name}...")
        if str(path).endswith('.json'):
            import json
            with open(path) as f: raw = json.load(f)
            d = pd.DataFrame(raw)
        else:
            d = pd.read_csv(path)
        # Find the date column (try common names)
        dcol = None
        for candidate in [date_col, 'Date', 'date', 'Price']:
            if candidate in d.columns:
                dcol = candidate; break
        if dcol is None: print(f"  {name}: no date column found, skipping"); return None
        d["_date"] = pd.to_datetime(d[dcol], errors="coerce")
        # Find the value column
        vcol = None
        for candidate in [value_col, 'Close', 'Adj Close', 'value']:
            if candidate in d.columns:
                vcol = candidate; break
        if vcol is None: print(f"  {name}: no value column found, skipping"); return None
        d["_val"] = pd.to_numeric(d[vcol], errors="coerce")
        d = d.dropna(subset=["_date","_val"])
        d["ym"] = d["_date"].dt.to_period("M")
        monthly = d.sort_values("_date").groupby("ym").last().reset_index()
        monthly["date"] = monthly["ym"].dt.to_timestamp("M")
        monthly = monthly.rename(columns={"_val": name})
        print(f"  {name}: {len(monthly)} monthly obs")
        return monthly[["date", name]]

    for path, dcol, vcol, name in [
        (vix_path,  "Date",  "Close", "VIX"),
        (vvix_path, "Price", "Close", "VVIX"),
        (fg_path,   "date",  "value", "FG"),
    ]:
        result = _load_daily_sentiment(path, dcol, vcol, name)
        if result is not None:
            df = df.merge(result, on="date", how="left")
            print(f"  {name} merged: {df[name].notna().sum():,} rows")

    # VVIX/VIX ratio
    if "VIX" in df.columns and "VVIX" in df.columns:
        df["VVIX_VIX"] = df["VVIX"] / df["VIX"]
        df.loc[df["VIX"] <= 0, "VVIX_VIX"] = np.nan
        print(f"  VVIX_VIX ratio computed")

    # ── 5. Factor construction ──
    print("Computing factors...")
    def _mom(g, window):
        g=g.sort_values("date"); log1r=np.log1p(g["ret"])
        g[f"MOM{window}_1"]=np.exp(log1r.rolling(window-1,min_periods=window-1).sum().shift(1))-1
        return g[[f"MOM{window}_1"]]
    df["MOM12_1"]=df.groupby("stock_id",group_keys=False).apply(lambda g:_mom(g,12))["MOM12_1"].values
    df["MOM6_1"]=df.groupby("stock_id",group_keys=False).apply(lambda g:_mom(g,6))["MOM6_1"].values
    df["REV1"]=df.groupby("stock_id")["ret"].shift(1)
    df["BM"]=df["book_equity"]/df["market_cap"]; df.loc[df["BM"]<0,"BM"]=np.nan
    df["EP"]=df["pretax_income"]/df["market_cap"]
    df["ROA"]=df["ebit"]/df["total_assets"]
    td=df["debt_short"].fillna(0)+df["debt_long"].fillna(0)
    df["LEVERAGE"]=td/df["book_equity"]; df.loc[df["book_equity"].abs()<1e-6,"LEVERAGE"]=np.nan
    df["GP"]=(df["revenue"]-df["cogs"].fillna(0))/df["total_assets"]
    df["OP"]=df["ebit"]/df["book_equity"]; df.loc[df["book_equity"].abs()<1e-6,"OP"]=np.nan
    if "oper_cashflow" in df.columns: df["CFP"]=df["oper_cashflow"]/df["market_cap"]
    df["SOLIDITY"]=df["book_equity"]/df["total_assets"]
    df["LOG_MCAP"]=np.log(df["market_cap"].clip(lower=1e-8))
    df["VOL12"]=df.groupby("stock_id")["ret"].transform(lambda x:x.rolling(12,min_periods=12).std())
    df["TURNOVER"]=np.log(df["monthly_dollar_vol"].clip(lower=1))
    df["atq_lag12"]=df.groupby("stock_id")["total_assets"].shift(12)
    df["ASSET_GROWTH"]=(df["total_assets"]-df["atq_lag12"])/df["atq_lag12"].abs()
    df.loc[df["atq_lag12"].abs()<1e-6,"ASSET_GROWTH"]=np.nan; df["ASSET_GROWTH"]=df["ASSET_GROWTH"].clip(-5,5)
    df.drop(columns=["atq_lag12"],inplace=True)
    if "sales" in df.columns:
        df["sales_lag12"]=df.groupby("stock_id")["sales"].shift(12)
        df["SALES_GROWTH_YOY"]=(df["sales"]-df["sales_lag12"])/df["sales_lag12"].abs()
        df.loc[df["sales_lag12"].abs()<1e-6,"SALES_GROWTH_YOY"]=np.nan; df["SALES_GROWTH_YOY"]=df["SALES_GROWTH_YOY"].clip(-5,5)
        df.drop(columns=["sales_lag12"],inplace=True)
    df["fwd_ret"]=df.groupby("stock_id")["ret"].shift(-1)
    for col in ["BM","EP","ROA","LEVERAGE","GP","OP","CFP","SOLIDITY"]:
        if col in df.columns: df[col]=df[col].clip(-10,10)
    print(f"  Factors done: {len(df):,} rows, {df['stock_id'].nunique()} stocks ({time.time()-t0:.0f}s)")
    return df


class ExpandingOOSModel(FactorInvestingModel):
    VIX_INTERACT_FACTORS = ["REV1","VOL12","LEVERAGE","MOM12_1","MOM6_1"]
    FRED_INTERACT_PAIRS = [("credit_spread","LEVERAGE"),("term_spread","MOM12_1"),("inflation_yoy","EP"),("ip_growth_yoy","ROA")]

    def __init__(self):
        super().__init__()
        self._panel=None; self._oos_results=None; self._portfolios={}
        self._train_stats=[]; self._features=[]; self._reg_type=None; self._csv_mode=False

    # ── CSV MODE ──
    def load_csv(self, crsp_path, compustat_path, macro_path=None, vix_path=None, vvix_path=None, fg_path=None):
        self._csv_mode = True
        self._panel = build_panel_from_csv(crsp_path, compustat_path, macro_path, vix_path, vvix_path, fg_path)
        all_f = ["BM","EP","CFP","ROA","OP","GP","LEVERAGE","SOLIDITY","LOG_MCAP","ASSET_GROWTH",
                 "SALES_GROWTH_YOY","MOM12_1","MOM6_1","REV1","VOL12","TURNOVER"]
        macro_f = ["inflation_yoy","rate_change","term_spread","credit_spread","ip_growth_yoy","unemployment_change"]
        sent_f = ["VIX", "VVIX", "FG", "VVIX_VIX"]
        self.parametres = [f for f in all_f+macro_f+sent_f if f in self._panel.columns]
        self.dt = 1
        print(f"\nCSV mode: {len(self.parametres)} factors, {self._panel['stock_id'].nunique()} stocks")

    def set_dt(self, dt):
        self.dt = dt
        if self._panel is not None:
            self._panel["fwd_ret"] = self._panel.groupby("stock_id")["ret"].shift(-dt)
            print(f"dt set to {dt} months")

    # ── JSON MODE ──
    def chooseParametres(self, parameters, time_span, dt=3):
        sample = self.file[list(self.file.keys())[0]]
        available = set(sample.keys())
        valid = [p for p in parameters if p in available]
        skipped = [p for p in parameters if p not in available]
        if skipped: print(f"OBS: Missing in JSON, skipped: {skipped}")
        self.parametres = valid; self.dt = dt
        dates = sample['date']; parsed = pd.to_datetime(dates)
        st = pd.to_datetime(time_span[0]); en = pd.to_datetime(time_span[1])
        sm = next((d for d in parsed if d >= st.replace(day=1)), parsed[0])
        em = next((d for d in reversed(parsed) if d <= en + pd.offsets.MonthEnd(0)), parsed[-1])
        self.time_span = [str(sm.date()), str(em.date())]
        print(f"Parameters: {len(valid)} (of {len(parameters)}), period: {self.time_span[0]} -> {self.time_span[1]}")

    def _get_aligned_index(self, company, param, date_idx):
        nd = len(company.get('date',[])); np_ = len(company.get(param,[]))
        return date_idx*2 if nd>0 and np_==nd*2 else date_idx

    def _buildMatrice(self):
        columns,y,meta = [],[],[]
        sd,ed = pd.to_datetime(self.time_span[0]), pd.to_datetime(self.time_span[1])
        for key in self.file:
            co = self.file[key]; dates=co['date']; pd_=pd.to_datetime(dates); nd=len(dates)
            vi = [i for i,d in enumerate(pd_) if sd<=d<=ed]
            if not vi: continue
            for i in vi:
                j=i+self.dt
                if j>=nd or pd.to_datetime(dates[j])>ed: continue
                pi,pj = self._get_aligned_index(co,'PRC',i), self._get_aligned_index(co,'PRC',j)
                if pi>=len(co['PRC']) or pj>=len(co['PRC']): continue
                pt,pf = self._safe_float(co['PRC'][pi]), self._safe_float(co['PRC'][pj])
                if pt is None or pf is None: continue
                row,add = [],True
                for p in self.parametres:
                    idx=self._get_aligned_index(co,p,i)
                    if idx>=len(co.get(p,[])): add=False; break
                    v=self._safe_float(co[p][idx])
                    if v is None: add=False; break
                    row.append(v)
                if add:
                    columns.append(row); y.append(pf/pt-1.0)
                    meta.append({'company':key,'date_t':dates[i],'date_f':dates[j],'i':i,'j':j,'prc_t':pt,'prc_f':pf})
        self.X = np.asarray(columns,dtype=float) if columns else np.empty((0,len(self.parametres)))
        self.y = np.asarray(y,dtype=float); self.meta = meta

    def build_panel(self):
        if not hasattr(self,'float_X'): self.buildFloatMatrice()
        recs = []
        for row,yv,m in zip(self.float_X,self.float_y,self.float_meta):
            rec = {'stock_id':m['company'],'date':m['date_t']}
            for pn,val in zip(self.parametres,row): rec[pn]=val
            rec['fwd_ret']=yv; rec['prc_t']=m['prc_t']; recs.append(rec)
        df = pd.DataFrame(recs); df['date']=pd.to_datetime(df['date'])
        df = df.sort_values(['stock_id','date']).reset_index(drop=True)
        self._panel = df
        print(f"Panel: {len(df):,} rows, {df['stock_id'].nunique()} stocks, "
              f"{df['date'].nunique()} months ({df['date'].min():%Y-%m} -> {df['date'].max():%Y-%m})")
        return df

    # ── Z-SCORING & INTERACTIONS ──
    def _zscore(self, df, factors):
        z = []
        for f in factors:
            if f not in df.columns: continue
            zc = f"z_{f}"; g=df.groupby('date')[f]
            df[zc]=(df[f]-g.transform('mean'))/g.transform('std')
            df[zc]=df[zc].replace([np.inf,-np.inf],np.nan).fillna(0); z.append(zc)
        return df, z

    def _interactions(self, df, zf):
        ints = []
        vc = next((c for c in ['z_VIX','VIX'] if c in df.columns), None)
        if vc:
            for fac in self.VIX_INTERACT_FACTORS:
                zfac=f"z_{fac}"
                if zfac in zf: n=f"VIX_x_{fac}"; df[n]=df[vc]*df[zfac]; ints.append(n)
        for mv,sf in self.FRED_INTERACT_PAIRS:
            zm,zs = f"z_{mv}",f"z_{sf}"
            if zm in zf and zs in zf: n=f"FRED_{mv}_x_{sf}"; df[n]=df[zm]*df[zs]; ints.append(n)
        if ints: print(f"Interactions: {len(ints)}")
        return df, ints

    # ── EXPANDING-WINDOW OOS ──
    def run_expanding_oos(self, reg_type='elasticnet', val_months=42, live_months=42, rebal_months=3, add_interactions=True):
        if reg_type not in REGRESSION_DISPATCH: raise ValueError(f"reg_type must be: {list(REGRESSION_DISPATCH.keys())}")
        self._reg_type = reg_type; fit_fn = REGRESSION_DISPATCH[reg_type]
        print(f"Regression: {reg_type.upper()}")
        if self._panel is None: self.build_panel()
        df = self._panel.copy()
        sf = [p for p in self.parametres if p in df.columns]
        df, zn = self._zscore(df, sf)
        intn = []
        if add_interactions: df, intn = self._interactions(df, zn)
        features = zn + intn
        cov = df[features].notna().mean()
        features = [f for f in features if cov[f]>=0.30]
        print(f"Features (>=30% coverage): {len(features)}")

        months = sorted(df['date'].unique()); nt = len(months)
        li = max(nt-live_months,0); vi = max(li-val_months,24)
        if vi>=li: li=min(vi+val_months,nt)
        te = months[vi-1]; ve = months[li-1] if li>0 else months[-1]
        print(f"\n{'='*60}\nTRAIN:      -> {pd.Timestamp(te):%Y-%m}  ({vi} months)")
        print(f"VALIDATION: -> {pd.Timestamp(ve):%Y-%m}  ({li-vi} months)")
        print(f"LIVE:       -> {pd.Timestamp(months[-1]):%Y-%m}  ({nt-li} months)\n{'='*60}")

        results = {'val':[],'live':[]}; self._train_stats = []; self._coef_history = []
        print(f"\n-- VALIDATION ({reg_type.upper()}) --")
        results['val'] = self._pred(df,features,[m for m in months if te<m<=ve],rebal_months,fit_fn,"val")
        print(f"\n-- LIVE ({reg_type.upper()}) --")
        results['live'] = self._pred(df,features,[m for m in months if m>ve],rebal_months,fit_fn,"live")

        compiled = {}
        for p in ['val','live']:
            if results[p]:
                compiled[p]=pd.concat(results[p],ignore_index=True)
                print(f"{p.upper()}: {len(compiled[p]):,} predictions, {compiled[p]['date'].nunique()} months")
        self._oos_results=compiled; self._features=features; self._oos_df=df; return compiled

    def _pred(self, df, features, pred_months, rebal_months, fit_fn, label):
        results=[]; cp=None; t0=time.time()
        for i,T in enumerate(pred_months):
            if (i%rebal_months==0) or cp is None:
                tr = df.loc[df['date']<T, features+['fwd_ret']].dropna()
                if len(tr)<50: continue
                try:
                    params,info = fit_fn(tr[features].values, tr['fwd_ret'].values)
                    cp = params; yh=params[0]+tr[features].values@params[1:]; yt=tr['fwd_ret'].values
                    sr=np.sum((yt-yh)**2); st_=np.sum((yt-yt.mean())**2); r2=1-sr/st_ if st_>0 else np.nan
                    stat={'date':T,'period':label,'R2':r2,'n_train':len(tr),'n_features':len(features)}
                    stat.update(info); self._train_stats.append(stat)
                    coef_rec = {'date': T, 'period': label}
                    for fname, cval in zip(features, params[1:]):
                        coef_rec[fname] = cval
                    self._coef_history.append(coef_rec)
                    if i%6==0:
                        nz=info.get('n_nonzero',len(features)); ex=""
                        if 'alpha' in info: ex+=f", a={info['alpha']:.4e}"
                        if 'l1_ratio' in info: ex+=f", l1={info['l1_ratio']:.2f}"
                        print(f"  {pd.Timestamp(T):%Y-%m}: R2={r2:.4f}, nonzero={nz}/{len(features)}{ex}, n={len(tr):,} ({time.time()-t0:.0f}s)")
                except Exception as e: print(f"  Failed at {pd.Timestamp(T):%Y-%m}: {e}"); continue
            te = df.loc[df['date']==T].dropna(subset=features+['fwd_ret']).copy()
            if len(te)<5 or cp is None: continue
            te['pred_ret']=cp[0]+te[features].values@cp[1:]; te['actual_ret']=te['fwd_ret']
            results.append(te[['stock_id','date','pred_ret','actual_ret']].copy())
        return results

    # ── PORTFOLIOS ──
    def build_portfolios(self, n_long=20, n_short=10, rebal_months=3):
        if self._oos_results is None: raise ValueError("Run run_expanding_oos() first.")
        for period in ['val','live']:
            if period not in self._oos_results: continue
            oos=self._oos_results[period]; pd_=sorted(oos['date'].unique()); rd=set(pd_[::rebal_months])
            recs=[]; cl=cs=None
            for d in pd_:
                md=oos[oos['date']==d].dropna(subset=['pred_ret','actual_ret'])
                if len(md)<n_long+n_short: continue
                if d in rd or cl is None:
                    rk=md.sort_values('pred_ret',ascending=False); cl=set(rk.head(n_long)['stock_id']); cs=set(rk.tail(n_short)['stock_id']); rb=True
                else: rb=False
                lr=md[md['stock_id'].isin(cl)]['actual_ret'].mean(); sr_=md[md['stock_id'].isin(cs)]['actual_ret'].mean()
                recs.append({'date':d,'long_ret':lr,'short_ret':sr_,'ls_ret':.5*lr-.5*sr_,
                            'n_long':len(md[md['stock_id'].isin(cl)]),'n_short':len(md[md['stock_id'].isin(cs)]),'rebalanced':rb})
            if recs: self._portfolios[period]=pd.DataFrame(recs); print(f"{period.upper()}: {len(recs)} portfolio months")

    # ── METRICS (18 MLflow-compatible) ──
    def compute_all_metrics(self, period='live'):
        m={}
        if self._oos_results is None or period not in self._oos_results: return m
        oos=self._oos_results[period].dropna(subset=['pred_ret','actual_ret'])
        if len(oos)<20: return m
        pr,ac = oos['pred_ret'].values, oos['actual_ret'].values; res=ac-pr; n=len(ac); k=len(self._features) or 1
        mse=np.mean(res**2); m['MSE']=mse; m['RMSE']=np.sqrt(mse); m['MAE']=np.mean(np.abs(res))
        ssr,sst=np.sum(res**2),np.sum((ac-ac.mean())**2); r2=1-ssr/sst if sst>0 else 0.
        m['R2']=r2; m['Adj_R2']=(1-(1-r2)*(n-1)/(n-k-1)) if n>k+1 and sst>0 else 0.
        if period in self._portfolios:
            p=self._portfolios[period]; r=p['long_ret'].values; rc=r[~np.isnan(r)]
            if len(rc)>0:
                av=np.mean(rc); m['Ann_Return']=(1+av)**12-1; m['Volatility']=np.std(rc,ddof=1)*np.sqrt(12)
                m['Sharpe']=m['Ann_Return']/m['Volatility'] if m['Volatility']>0 else 0.
                cu=np.cumprod(1+rc); pk=np.maximum.accumulate(cu); m['Max_Drawdown']=float(((cu-pk)/pk).min())
                m['Hit_Rate']=float(np.mean(rc>0)); m['Months']=float(len(rc))
                m['Turnover']=float(p['rebalanced'].sum()/len(p)) if len(p)>0 else 0.
        ics=[]
        for _,g in oos.groupby('date'):
            if len(g)<5: continue
            ic=g['pred_ret'].corr(g['actual_ret'])
            if np.isfinite(ic): ics.append(ic)
        if ics:
            m['Mean_IC']=float(np.mean(ics)); m['IC_Std']=float(np.std(ics))
            m['IC_IR']=float(np.mean(ics)/np.std(ics)) if np.std(ics)>0 else 0.
            m['Pct_Positive_IC']=float(np.mean(np.array(ics)>0)); m['IC_Months']=float(len(ics))
        m['Mean over/undershoot']=float(np.mean(ac-pr)); return m

    # ── FACTOR ANALYSIS ──

    def feature_importance(self, top_n=15):
        """
        Analyserar vilka faktorer som har starkast prediktiv kraft baserat på
        regressionskoefficienterna över tid.

        Visar:
          - Genomsnittlig |koefficient| per faktor (rankad)
          - Hur ofta faktorn överlevde (koeff != 0) i % av alla refits
          - Koefficient-tidsserie för topp-faktorerna

        Returns:
            DataFrame med faktor-rankings
        """
        if not self._coef_history:
            print("Ingen koefficient-historik. Kör run_expanding_oos() först.")
            return pd.DataFrame()

        coef_df = pd.DataFrame(self._coef_history)
        feature_cols = [c for c in coef_df.columns if c not in ['date', 'period']]

        # Beräkna rankings
        records = []
        for f in feature_cols:
            vals = coef_df[f].values
            records.append({
                'factor': f.replace('z_', ''),
                'mean_abs_coef': np.mean(np.abs(vals)),
                'mean_coef': np.mean(vals),
                'std_coef': np.std(vals),
                'survival_rate': np.mean(vals != 0) * 100,
                'sign_consistency': np.abs(np.mean(np.sign(vals[vals != 0]))) * 100 if np.any(vals != 0) else 0,
            })

        ranking = pd.DataFrame(records).sort_values('mean_abs_coef', ascending=False)
        ranking = ranking.reset_index(drop=True)
        ranking.index = ranking.index + 1
        ranking.index.name = 'rank'

        print(f"\n{'='*70}")
        print(f"  FEATURE IMPORTANCE — {(self._reg_type or '').upper()}")
        print(f"  (baserat på {len(coef_df)} refits)")
        print(f"{'='*70}")
        print(f"{'Factor':<28s} {'|Coef|':>8s} {'Survival':>10s} {'Sign%':>7s} {'Mean':>9s}")
        print(f"{'-'*70}")
        for _, row in ranking.head(top_n).iterrows():
            print(f"  {row['factor']:<26s} {row['mean_abs_coef']:>8.5f} {row['survival_rate']:>9.0f}% {row['sign_consistency']:>6.0f}% {row['mean_coef']:>+9.5f}")

        # Plot: koefficienter över tid för topp-faktorer
        top_factors = ranking.head(min(top_n, 8))['factor'].values
        top_cols = []
        for f in top_factors:
            for c in feature_cols:
                if c.replace('z_', '') == f:
                    top_cols.append(c)
                    break

        if top_cols:
            fig, ax = plt.subplots(figsize=(14, 6))
            for col in top_cols:
                label = col.replace('z_', '')
                ax.plot(coef_df['date'], coef_df[col], label=label, lw=1.2, alpha=0.8)
            ax.axhline(0, color='black', lw=0.5)
            ax.set_title(f'{(self._reg_type or "").upper()} — Koefficienter över tid (topp {len(top_cols)} faktorer)', fontsize=13)
            ax.set_ylabel('Koefficient')
            ax.legend(fontsize=8, ncol=2, loc='best')
            ax.grid(alpha=0.3)
            fig.tight_layout()
            plt.show()

            # Plot: survival rate bar chart
            fig, ax = plt.subplots(figsize=(12, 5))
            plot_data = ranking.head(top_n)
            colors = ['#1d9e75' if s > 50 else '#d85a30' if s > 0 else '#888780'
                       for s in plot_data['survival_rate']]
            ax.barh(range(len(plot_data)), plot_data['mean_abs_coef'].values, color=colors, alpha=0.8)
            ax.set_yticks(range(len(plot_data)))
            ax.set_yticklabels(plot_data['factor'].values, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel('Genomsnittlig |koefficient|')
            ax.set_title(f'{(self._reg_type or "").upper()} — Feature importance (grön = >50% survival)', fontsize=13)
            ax.grid(alpha=0.3, axis='x')
            fig.tight_layout()
            plt.show()

        return ranking

    def univariate_ic(self, top_n=15):
        """
        Beräknar univariat IC (korrelation faktor → framtida avkastning) per månad
        för varje faktor, helt oberoende av regressionsmodellen.

        Visar vilka faktorer som har rå prediktiv kraft innan modellen blandas in.

        Returns:
            DataFrame med mean IC, IC std, IC IR per faktor
        """
        if not hasattr(self, '_oos_df') or self._oos_df is None:
            print("Ingen OOS-data. Kör run_expanding_oos() först.")
            return pd.DataFrame()

        df = self._oos_df.copy()
        features = self._features
        if not features:
            print("Inga features.")
            return pd.DataFrame()

        print(f"\n{'='*70}")
        print(f"  UNIVARIAT IC PER FAKTOR")
        print(f"{'='*70}")

        records = []
        for f in features:
            if f not in df.columns:
                continue
            monthly_ics = []
            for _, g in df.dropna(subset=[f, 'fwd_ret']).groupby('date'):
                if len(g) < 10:
                    continue
                ic = g[f].corr(g['fwd_ret'])
                if np.isfinite(ic):
                    monthly_ics.append(ic)

            if not monthly_ics:
                continue

            mean_ic = np.mean(monthly_ics)
            std_ic = np.std(monthly_ics)
            records.append({
                'factor': f.replace('z_', ''),
                'mean_IC': mean_ic,
                'IC_std': std_ic,
                'IC_IR': mean_ic / std_ic if std_ic > 0 else 0,
                'pct_positive': np.mean(np.array(monthly_ics) > 0) * 100,
                'n_months': len(monthly_ics),
            })

        if not records:
            print("Inga giltiga IC-beräkningar.")
            return pd.DataFrame()

        ic_df = pd.DataFrame(records).sort_values('IC_IR', ascending=False).reset_index(drop=True)
        ic_df.index = ic_df.index + 1
        ic_df.index.name = 'rank'

        print(f"{'Factor':<28s} {'Mean IC':>9s} {'IC Std':>8s} {'IC IR':>7s} {'Pos%':>6s} {'Months':>7s}")
        print(f"{'-'*70}")
        for _, row in ic_df.head(top_n).iterrows():
            print(f"  {row['factor']:<26s} {row['mean_IC']:>+9.4f} {row['IC_std']:>8.4f} {row['IC_IR']:>+7.3f} {row['pct_positive']:>5.0f}% {row['n_months']:>6.0f}")

        # Plot: IC bar chart
        plot_data = ic_df.head(top_n)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Mean IC
        colors = ['#1d9e75' if v > 0 else '#d85a30' for v in plot_data['mean_IC']]
        axes[0].barh(range(len(plot_data)), plot_data['mean_IC'].values, color=colors, alpha=0.8)
        axes[0].set_yticks(range(len(plot_data)))
        axes[0].set_yticklabels(plot_data['factor'].values, fontsize=9)
        axes[0].invert_yaxis()
        axes[0].axvline(0, color='black', lw=0.5)
        axes[0].set_xlabel('Mean IC')
        axes[0].set_title('Univariat IC per faktor (grön = positiv)', fontsize=12)
        axes[0].grid(alpha=0.3, axis='x')

        # IC IR
        colors2 = ['#1d9e75' if v > 0 else '#d85a30' for v in plot_data['IC_IR']]
        axes[1].barh(range(len(plot_data)), plot_data['IC_IR'].values, color=colors2, alpha=0.8)
        axes[1].set_yticks(range(len(plot_data)))
        axes[1].set_yticklabels(plot_data['factor'].values, fontsize=9)
        axes[1].invert_yaxis()
        axes[1].axvline(0, color='black', lw=0.5)
        axes[1].set_xlabel('IC IR (mean IC / std IC)')
        axes[1].set_title('IC Information Ratio per faktor', fontsize=12)
        axes[1].grid(alpha=0.3, axis='x')

        fig.tight_layout()
        plt.show()

        return ic_df

    # ── MLFLOW ──
    def log_to_mlflow(self, experiment_name="V1 Evaluation", run_name=None, period='live', extra_tags=None):
        try: import mlflow
        except ImportError: print("pip install mlflow"); return
        metrics=self.compute_all_metrics(period)
        if not metrics: print("No metrics."); return
        rn=self._reg_type or 'unknown'
        if run_name is None: run_name=f"{rn} Evaluation"
        specs={'Training dates':str(getattr(self,'time_span','CSV-mode')),'Months predicted ahead':str(self.dt),
               'Regression type':rn,'Test dates':f"{period} period - expanding window",
               'Training parametres':str(self.parametres[:20])}
        if self._features: specs['N_features_z_and_interactions']=str(len(self._features))
        if self._csv_mode:
            specs['Data source']='CSV - full SP500'
            specs['N_stocks']=str(self._panel['stock_id'].nunique()) if self._panel is not None else '?'
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            for k,v in specs.items(): mlflow.log_param(k,v)
            mlflow.set_tag(rn,str(self.dt)); mlflow.set_tag('method','expanding_window')
            mlflow.set_tag('period',period); mlflow.set_tag('data_source','csv' if self._csv_mode else 'json')
            if extra_tags:
                for k,v in extra_tags.items(): mlflow.set_tag(k,str(v))
            for k,v in metrics.items():
                if isinstance(v,(int,float)) and np.isfinite(v): mlflow.log_metric(k,v)
        print(f"MLflow: experiment='{experiment_name}', run='{run_name}' ({rn}, {period})")

    # ── PLOTS ──
    def plot_cumulative(self):
        np_=sum(1 for p in ['val','live'] if p in self._portfolios)
        if np_==0: print("No portfolios."); return
        fig,axes=plt.subplots(1,np_,figsize=(8*np_,5))
        if np_==1: axes=[axes]
        idx=0; rl=(self._reg_type or '').upper()
        for period,title in [('val','VALIDATION'),('live','LIVE (True OOS)')]:
            if period not in self._portfolios: continue
            p=self._portfolios[period]
            axes[idx].plot(p['date'],(1+p['long_ret']).cumprod(),label='Long',lw=2)
            axes[idx].plot(p['date'],(1+p['ls_ret']).cumprod(),label='Long/Short',lw=1.5,ls='--')
            axes[idx].set_title(f'{rl} — {title}'); axes[idx].set_ylabel('Growth (1 kr)'); axes[idx].legend(); axes[idx].grid(alpha=.3); idx+=1
        fig.tight_layout(); plt.show()

    def plot_monthly_ic(self):
        if not self._oos_results: return
        n=sum(1 for p in ['val','live'] if p in self._oos_results)
        fig,axes=plt.subplots(n,1,figsize=(14,4*n))
        if n==1: axes=[axes]
        idx=0; rl=(self._reg_type or '').upper()
        for period,title in [('val','VALIDATION IC'),('live','LIVE IC')]:
            if period not in self._oos_results: continue
            oos=self._oos_results[period]; ic=oos.groupby('date').apply(lambda g:g['pred_ret'].corr(g['actual_ret']))
            colors=['green' if v>0 else 'red' for v in ic.values]
            axes[idx].bar(ic.index,ic.values,width=25,alpha=.6,color=colors)
            axes[idx].axhline(ic.mean(),color='blue',ls='--',lw=1.5,label=f'Mean IC = {ic.mean():.4f}')
            axes[idx].axhline(0,color='black',lw=.5); axes[idx].set_title(f'{rl} — {title}'); axes[idx].legend(); axes[idx].grid(alpha=.3); idx+=1
        fig.tight_layout(); plt.show()

    def plot_diagnostics(self):
        if not self._train_stats: print("No diagnostics."); return
        stats=pd.DataFrame(self._train_stats)
        ha='alpha' in stats.columns and stats['alpha'].notna().any()
        hl='l1_ratio' in stats.columns and stats['l1_ratio'].notna().any()
        np_=1+int(ha)+int(hl); fig,axes=plt.subplots(1,np_,figsize=(6*np_,4))
        if np_==1: axes=[axes]
        rl=(self._reg_type or '').upper(); pi=0
        if ha: axes[pi].semilogy(stats['date'],stats['alpha'],marker='.',ms=3); axes[pi].set_title(f'{rl}: alpha'); axes[pi].grid(alpha=.3,which='both'); pi+=1
        if hl: axes[pi].plot(stats['date'],stats['l1_ratio'],marker='.',ms=3); axes[pi].set_title(f'{rl}: L1 ratio'); axes[pi].set_ylim(-.05,1.05); axes[pi].grid(alpha=.3); pi+=1
        axes[pi].plot(stats['date'],stats['n_nonzero'],marker='.',ms=3)
        axes[pi].axhline(stats['n_features'].iloc[0],color='red',ls='--',label=f"Total: {stats['n_features'].iloc[0]}")
        axes[pi].set_title(f'{rl}: non-zero coefs'); axes[pi].legend(); axes[pi].grid(alpha=.3)
        fig.tight_layout(); plt.show()

    # ── PIPELINE RUNNERS ──
    def run_full_pipeline(self, parameters=None, time_span=None, dt=1, reg_type='elasticnet',
                          val_months=42, live_months=42, rebal_months=3, n_long=20, n_short=10,
                          log_mlflow=False, experiment_name="V1 Evaluation"):
        """JSON mode pipeline."""
        if parameters is None: parameters=[p.value for p in Factors]
        if time_span is None: time_span=['2005-01-31','2024-12-31']
        print(f"{'='*60}\n  {reg_type.upper()} EXPANDING-WINDOW OOS (JSON)\n{'='*60}")
        self.chooseParametres(parameters,time_span,dt=dt); self.buildFloatMatrice(); self.build_panel()
        self._run_and_report(reg_type,val_months,live_months,rebal_months,n_long,n_short,log_mlflow,experiment_name)

    def run_csv_pipeline(self, crsp_path, compustat_path, macro_path=None, vix_path=None,
                         vvix_path=None, fg_path=None,
                         dt=1, reg_type='elasticnet', val_months=42, live_months=42,
                         rebal_months=3, n_long=100, n_short=50,
                         log_mlflow=False, experiment_name="V1 Evaluation"):
        """CSV mode pipeline (S&P 500)."""
        print(f"{'='*60}\n  {reg_type.upper()} EXPANDING-WINDOW OOS (CSV — S&P 500)\n{'='*60}")
        self.load_csv(crsp_path,compustat_path,macro_path,vix_path,vvix_path,fg_path)
        if dt!=1: self.set_dt(dt)
        self._run_and_report(reg_type,val_months,live_months,rebal_months,n_long,n_short,log_mlflow,experiment_name)

    def _run_and_report(self, reg_type, val_months, live_months, rebal_months, n_long, n_short, log_mlflow, experiment_name):
        self.run_expanding_oos(reg_type=reg_type,val_months=val_months,live_months=live_months,rebal_months=rebal_months)
        self.build_portfolios(n_long=n_long,n_short=n_short,rebal_months=rebal_months)
        for period in ['val','live']:
            m=self.compute_all_metrics(period)
            if m:
                label='VALIDATION' if period=='val' else 'LIVE'
                print(f"\n{'='*50}\n  {reg_type.upper()} — {label} METRICS\n{'='*50}")
                for k,v in m.items(): print(f"  {k:25s}: {v:.6f}" if isinstance(v,float) else f"  {k:25s}: {v}")
        if log_mlflow:
            for period in ['val','live']:
                if period in self._oos_results: self.log_to_mlflow(experiment_name=experiment_name,period=period)
        self.plot_cumulative(); self.plot_monthly_ic(); self.plot_diagnostics()
        self.feature_importance()
        self.univariate_ic()

    def compare_all_regressions(self, parameters=None, time_span=None, dt=1, val_months=42, live_months=42,
                                 rebal_months=3, n_long=20, n_short=10, log_mlflow=False, experiment_name="V1 Evaluation",
                                 crsp_path=None, compustat_path=None, macro_path=None, vix_path=None, vvix_path=None, fg_path=None):
        all_m = {}
        for rt in ['ols','ridge','lasso','elasticnet']:
            print(f"\n{'X'*60}\n  {rt.upper()}\n{'X'*60}\n")
            mdl = ExpandingOOSModel()
            if crsp_path and compustat_path:
                mdl.load_csv(crsp_path,compustat_path,macro_path,vix_path,vvix_path,fg_path)
                if dt!=1: mdl.set_dt(dt)
            else:
                if parameters is None: parameters=[p.value for p in Factors]
                if time_span is None: time_span=['2005-01-31','2024-12-31']
                mdl.chooseParametres(parameters,time_span,dt=dt); mdl.buildFloatMatrice(); mdl.build_panel()
            mdl.run_expanding_oos(reg_type=rt,val_months=val_months,live_months=live_months,rebal_months=rebal_months)
            mdl.build_portfolios(n_long=n_long,n_short=n_short,rebal_months=rebal_months)
            for period in ['val','live']:
                m=mdl.compute_all_metrics(period)
                if m: all_m[f"{rt}_{period}"]=m
                if log_mlflow and m: mdl.log_to_mlflow(experiment_name=experiment_name,period=period)
        if all_m:
            comp=pd.DataFrame(all_m).T
            print(f"\n{'='*70}\n  COMPARISON — ALL REGRESSIONS\n{'='*70}")
            kc=[c for c in ['R2','Sharpe','Ann_Return','Max_Drawdown','Mean_IC','IC_IR','Hit_Rate'] if c in comp.columns]
            print(comp[kc].round(4).to_string()); return comp
        return pd.DataFrame()
