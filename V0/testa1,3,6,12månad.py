#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 20:40:00 2026

@author: vilgotparsmo
"""

##testa 1månad hold vs 3 vs 6 vs 12

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor


# LOAD DATA

compp = pd.read_csv("f82rijiwafpanw3z.csv")
crspp = pd.read_csv("izqa0jrm6f5k4clx.csv")

compp["datadate"] = pd.to_datetime(compp["datadate"])
crspp["date"] = pd.to_datetime(crspp["date"])

# FUNDAMENTALS

compp = compp[[
    "gvkey","tic","cusip","datadate",
    "atq","saleq","revtq","oibdpq","ltq","cheq"
]]

compp["roa"] = compp["oibdpq"] / compp["atq"]
compp["leverage"] = compp["ltq"] / compp["atq"]
compp["liquidity"] = compp["cheq"] / compp["atq"]
compp["margin"] = compp["oibdpq"] / compp["saleq"]

compp["cusip6"] = compp["cusip"].str[:6]

# CRSP

crspp = crspp[[
    "PERMNO","date","TICKER","NCUSIP","PRC","RET","VOL","CFACSHR"
]]

crspp["cusip6"] = crspp["NCUSIP"].str[:6]

crspp["RET"] = pd.to_numeric(crspp["RET"], errors="coerce")

crspp["mktcap"] = abs(crspp["PRC"]) * crspp["VOL"]

# MERGE

merged = pd.merge(crspp, compp, on="cusip6", how="left")

merged = merged.sort_values(["PERMNO","date","datadate"])

merged = merged[merged["datadate"] <= merged["date"]]

merged = merged.groupby(["PERMNO","date"]).tail(1)

merged = merged.sort_values(["PERMNO","date"])


# LAGS 

merged["leverage_lag"] = merged.groupby("PERMNO")["leverage"].shift(3)
merged["liquidity_lag"] = merged.groupby("PERMNO")["liquidity"].shift(3)
merged["margin_lag"] = merged.groupby("PERMNO")["margin"].shift(3)


# MOMENTUM

merged["mom_12m"] = (
    merged.groupby("PERMNO")["RET"]
    .shift(1)
    .rolling(12)
    .mean()
)

merged["vol_6m"] = (
    merged.groupby("PERMNO")["RET"]
    .shift(1)
    .rolling(6)
    .std()
)


# TARGET


merged["target"] = merged.groupby("PERMNO")["RET"].shift(-1)


# CLEAN DATA


df = merged[[
    "PERMNO",
    "date",
    "target",
    "leverage_lag",
    "liquidity_lag",
    "margin_lag",
    "mom_12m",
    "vol_6m",
    "mktcap"
]].dropna()

df = df.sort_values(["date","PERMNO"])



feature_sets = [
    ("leverage_lag", "liquidity_lag", "mom_12m", "vol_6m", "mktcap"),
    ("liquidity_lag", "mom_12m", "vol_6m", "mktcap"),
    ("liquidity_lag", "margin_lag", "mom_12m", "vol_6m"),
    ("leverage_lag", "liquidity_lag", "margin_lag", "mom_12m", "vol_6m", "mktcap"),
    ("liquidity_lag", "margin_lag", "mom_12m", "vol_6m", "mktcap"),
    ("vol_6m", "mktcap")
]

holding_periods = [1,3,6,12]

#Model

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=50,
    n_jobs=-1,
    random_state=42
)


#Metrics

def metrics(r):

    r = pd.Series(r).dropna()

    sharpe = r.mean()/r.std()*np.sqrt(12)

    annual_return = r.mean()*12

    annual_vol = r.std()*np.sqrt(12)

    cum = (1+r).cumprod()

    drawdown = cum / cum.cummax() - 1

    max_dd = drawdown.min()

    return sharpe, annual_return, annual_vol, max_dd


#Backtest


def backtest(features, holding):

    dates = sorted(df["date"].unique())

    active = []

    portfolio_returns = []

    for i in range(24, len(dates)-holding):

        train = df[df["date"] < dates[i]]

        test = df[df["date"] == dates[i]]

        rf.fit(train[list(features)], train["target"])

        test = test.copy()

        test["pred"] = rf.predict(test[list(features)])

        test["decile"] = pd.qcut(
            test["pred"],
            10,
            labels=False,
            duplicates="drop"
        )

        longs = test[test["decile"] == test["decile"].max()]

        active.append({
            "stocks": longs["PERMNO"].values,
            "months": holding
        })

        monthly = []

        for p in active:

            current = df[
                (df["date"] == dates[i]) &
                (df["PERMNO"].isin(p["stocks"]))
            ]

            if len(current)>0:
                monthly.append(current["target"].mean())

            p["months"] -= 1

        active[:] = [p for p in active if p["months"]>0]

        if len(monthly)>0:
            portfolio_returns.append(np.mean(monthly))

    return metrics(portfolio_returns)

#Run 


for features in feature_sets:

    print("\nFEATURES:", features)

    for hp in holding_periods:

        sharpe, ret, vol, dd = backtest(features, hp)

        print("\nHolding:", hp, "months")
        print("Sharpe:", round(sharpe,3))
        print("Annual return:", round(ret,3))
        print("Annual vol:", round(vol,3))
        print("Max drawdown:", round(dd,3))
