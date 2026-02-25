#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 00:26:42 2026

@author: vilgotparsmo
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

#settings 
TOP_K = 10
TRAIN_WINDOW = 144  #månader 
TCOST = 0.001


compp = pd.read_csv("f82rijiwafpanw3z.csv") 
crspp = pd.read_csv("izqa0jrm6f5k4clx.csv")
compp.columns = compp.columns.str.lower()
crspp.columns = crspp.columns.str.lower()
compp["datadate"] = pd.to_datetime(compp["datadate"])
crspp["date"] = pd.to_datetime(crspp["date"])

#Features
compp["cusip6"] = compp["cusip"].str[:6]
compp["roa"] = compp["oibdpq"]/compp["atq"]
compp["margin"] = compp["oibdpq"]/compp["saleq"]
compp["asset_turnover"] = compp["saleq"]/compp["atq"]
compp["debt"] = compp["dlcq"] + compp["dlttq"]
compp["leverage"] = compp["debt"]/compp["atq"]
compp["liquidity"] = compp["cheq"]/compp["atq"]
compp = compp[["cusip6","datadate","roa","margin","asset_turnover","leverage","liquidity"]] 


crspp["cusip6"] = crspp["ncusip"].str[:6]
crspp["ret"] = pd.to_numeric(crspp["ret"], errors="coerce")
crspp["prc"] = abs(crspp["prc"])
crspp["mktcap"] = crspp["prc"]*crspp["vol"]
crspp = crspp[["permno","date","cusip6","ret","mktcap"]]


#Merge
merged = pd.merge(crspp, compp, on="cusip6", how="left")
merged = merged.sort_values(["permno","date","datadate"])
merged = merged[merged["datadate"] <= merged["date"]]
merged = merged.groupby(["permno","date"]).tail(1)
merged = merged.sort_values(["permno","date"])


#Features
merged["mom_12m"] = merged.groupby("permno")["ret"].shift(1).rolling(12).mean()  # 12-1 momentum
merged["vol_6m"] = merged.groupby("permno")["ret"].shift(1).rolling(6).std()
merged["meanrev"] = -merged.groupby("permno")["ret"].shift(1).rolling(1).mean()
merged["roa_lag"] = merged.groupby("permno")["roa"].shift(3)
merged["margin_lag"] = merged.groupby("permno")["margin"].shift(3)
merged["turnover_lag"] = merged.groupby("permno")["asset_turnover"].shift(3)
merged["leverage_lag"] = merged.groupby("permno")["leverage"].shift(3)
merged["liquidity_lag"] = merged.groupby("permno")["liquidity"].shift(3)
merged["target"] = merged.groupby("permno")["ret"].shift(-1)

features = ["mom_12m","vol_6m","meanrev","roa_lag","margin_lag","turnover_lag","leverage_lag","liquidity_lag","mktcap"]
df = merged[["permno","date","target"] + features].dropna()
df = df.sort_values(["date","permno"])
dates = sorted(df["date"].unique())

#Model
rf = RandomForestRegressor(n_estimators=500, max_depth=6, min_samples_leaf=30, n_jobs=-1, random_state=42)
scaler = StandardScaler()


#Backtest
portfolio_returns = []
prev_weights = {}

for i in range(TRAIN_WINDOW, len(dates)-1):
    train = df[df["date"] < dates[i]]
    test = df[df["date"] == dates[i]].copy()
    X_train = train[features]
    y_train = train["target"]
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    rf.fit(X_train_scaled, y_train)
    X_test_scaled = scaler.transform(test[features])
    test["pred"] = rf.predict(X_test_scaled)
    test.loc[test["pred"]<0, "pred"] = 0  #remove negatives
    #z-score standardization
    test[features] = scaler.transform(test[features])
    #proportional weighting and volatility scaling
    test["weight"] = test["pred"]/test["vol_6m"]
    test["weight"] = test["weight"].replace([np.inf,-np.inf],0).fillna(0)
    if test["weight"].sum()>0:
        test["weight"] = test["weight"]/test["weight"].sum()
    test = test.sort_values("weight", ascending=False).head(TOP_K)
    current_weights = dict(zip(test["permno"], test["weight"]))
    next_month = df[df["date"]==dates[i+1]]
    ret = 0
    for permno,w in current_weights.items():
        r = next_month.loc[next_month["permno"]==permno,"target"]
        if len(r)>0:
            ret += w*r.values[0]
    #transaction cost
    turnover = 0
    for p in set(prev_weights)|set(current_weights):
        turnover += abs(current_weights.get(p,0)-prev_weights.get(p,0))
    ret -= turnover*TCOST
    portfolio_returns.append(ret)
    prev_weights = current_weights

#Metrics
port = pd.Series(portfolio_returns)
cum = (1+port).cumprod()
ann_return = port.mean()*12
ann_vol = port.std()*np.sqrt(12)
sharpe = ann_return/ann_vol
drawdown = cum/cum.cummax()-1

#Results
print("Weighted and risk scaled")
print("Sharpe:", round(sharpe,3))
print("Annual return:", round(ann_return,3))
print("Annual vol:", round(ann_vol,3))
print("Max drawdown:", round(drawdown.min(),3))
plt.plot(cum)
plt.title("Hedge Fund Equity Curve")
plt.show()