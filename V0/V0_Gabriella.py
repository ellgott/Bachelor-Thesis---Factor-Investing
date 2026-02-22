import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------------------------------------------------
# Läs in data
# -----------------------------------------------------------------------------
df = pd.read_csv("monthly_with_quarterly.csv", sep=",")

# Städa kolumnnamn
df.columns = df.columns.str.strip().str.lower()

# Kontrollera kolumner
required = {"permno", "date", "prc", "cfacpr", "ret", "ceqq", "txdbq", "mkvaltq", "piq"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Saknar kolumner i CSV: {sorted(missing)}")

# Datum + sortering
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).sort_values(["permno", "date"]).reset_index(drop=True)

# -----------------------------------------------------------------------------
# Konvertera till numeriskt (coerce fixar 'C' etc -> NaN)
# -----------------------------------------------------------------------------
num_cols = ["prc", "cfacpr", "ret", "ceqq", "txdbq", "mkvaltq", "piq"]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------------------------------------------------------
# Pris (CRSP prc kan vara negativt, så använd abs)
# -----------------------------------------------------------------------------
df["price"] = df["prc"].abs()
df["price_adj"] = df["price"] / df["cfacpr"]

# -----------------------------------------------------------------------------
# 12-1 momentum (t-12..t-2)
# -----------------------------------------------------------------------------
logret = np.log1p(df["ret"])
mom_logsum = (
    logret.groupby(df["permno"])
          .apply(lambda s: s.shift(1).rolling(11, min_periods=11).sum())
          .reset_index(level=0, drop=True)
)
df["mom_12_1"] = np.expm1(mom_logsum)

# -----------------------------------------------------------------------------
# Volatilitet 6m (t-6..t-1)
# -----------------------------------------------------------------------------
df["vol_6m"] = (
    df.groupby("permno")["ret"]
      .apply(lambda s: s.shift(1).rolling(12, min_periods=12).std())
      .reset_index(level=0, drop=True)
)

# -----------------------------------------------------------------------------
# Book-to-market (be/me) + robust log
# -----------------------------------------------------------------------------
df["be"] = df["ceqq"] + df["txdbq"].fillna(0)
df["me"] = df["mkvaltq"]

df["bm"] = df["be"] / df["me"]
df.loc[(df["be"] <= 0) | (df["me"] <= 0), "bm"] = np.nan

# Winsorize bm (1%/99%) och logga
bm_lo, bm_hi = df["bm"].quantile([0.01, 0.99])
df["bm_w"] = df["bm"].clip(lower=bm_lo, upper=bm_hi)
df["log_bm"] = np.log(df["bm_w"])

# -----------------------------------------------------------------------------
# Market cap (log)
# -----------------------------------------------------------------------------
df["market_cap_log"] = np.log(df["mkvaltq"].where(df["mkvaltq"] > 0))

# -----------------------------------------------------------------------------
# P/E: bygg EPS från piq och shares.
# piq är kvartalsvinst => detta blir "quarterly EPS" (ok för feature, men brusigt).
# -----------------------------------------------------------------------------
df["shares"] = df["mkvaltq"] / df["price"]  # <-- viktig fix
df.loc[df["shares"] <= 0, "shares"] = np.nan

df["eps_q"] = df["piq"] / df["shares"]

# P/E blir meningslöst vid eps<=0. Sätt NaN då (alternativt: använd E/P)
df["pe"] = df["price"] / df["eps_q"]
df.loc[df["eps_q"] <= 0, "pe"] = np.nan
df.loc[df["pe"] <= 0, "pe"] = np.nan

# Winsorize P/E och logga (ger stabil feature)
pe_lo, pe_hi = df["pe"].quantile([0.01, 0.99])
df["pe_w"] = df["pe"].clip(lower=pe_lo, upper=pe_hi)
df["log_pe"] = np.log(df["pe_w"])

# -----------------------------------------------------------------------------
# Debt Ratio Quarterly
# -----------------------------------------------------------------------------
for col in ["dlttq", "dlcq", "atq"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["debt_ratio"] = (df["dlttq"].fillna(0) + df["dlcq"].fillna(0)) / df["atq"]

df.loc[df["atq"] <= 0, "debt_ratio"] = np.nan


# -----------------------------------------------------------------------------
# Target: nästa månads avkastning
# -----------------------------------------------------------------------------
df["ret_next"] = df.groupby("permno")["ret"].shift(-1)

# -----------------------------------------------------------------------------
# Rensa infinities/NaN för features + target
# -----------------------------------------------------------------------------
features = ["mom_12_1", "vol_6m", "log_bm", "market_cap_log", "log_pe", "debt_ratio"]

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + ["ret_next"]).copy()

# -----------------------------------------------------------------------------
# Train / Test split (tidsbaserad)
# -----------------------------------------------------------------------------
split_date = pd.Timestamp("2018-01-01")
train = df[df["date"] < split_date].copy()
test  = df[df["date"] >= split_date].copy()

X_train = train[features]
y_train = train["ret_next"]

X_test = test[features]
y_test = test["ret_next"]

# -----------------------------------------------------------------------------
# Modell: StandardScaler + Ridge (stabilare än OLS)
# -----------------------------------------------------------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10.0, random_state=0))
])

model.fit(X_train, y_train)

# -----------------------------------------------------------------------------
# Prediktion & utvärdering (på avkastning)
# -----------------------------------------------------------------------------
y_pred = model.predict(X_test)

print("N train:", len(train), " | N test:", len(test))
print("\nTest R2:", r2_score(y_test, y_pred))
print("Test MSE:", mean_squared_error(y_test, y_pred))

# Visa koefficienter (efter skalning ligger de på jämförbar skala)
ridge = model.named_steps["ridge"]
print("\nIntercept:", float(ridge.intercept_))
print("Coefficients:")
for name, coef in zip(features, ridge.coef_):
    print(f"  {name}: {float(coef)}")

# -----------------------------------------------------------------------------
# Prediktion för en specifik aktie på en månad (robust)
# -----------------------------------------------------------------------------
permno = 52476
target_month = pd.Timestamp("2019-03-15")

df["month"] = df["date"].dt.to_period("M")
target_m = target_month.to_period("M")

# Hitta senaste rad före target_m => detta är t
row_t = df.loc[(df["permno"] == permno) & (df["month"] < target_m)].tail(1)

if row_t.empty:
    print(f"\nIngen historik hittades för PERMNO {permno} före månaden {target_m}.")
else:
    X_new = row_t[features]
    if X_new.isna().any(axis=None):
        print(f"\nFeatures saknas (NaN) för PERMNO {permno} precis före {target_m}.")
    else:
        ret_pred = float(model.predict(X_new)[0])

        price_t = float(row_t["price_adj"].values[0])
        price_pred = price_t * (1 + ret_pred)

        print(f"\nPERMNO {permno}")
        print("Månad som används som t:", row_t["month"].values[0])
        print("Datum som används (t):", row_t["date"].values[0])
        print("Pris vid t (price_adj):", price_t)
        print("Predikterad ret_next (t+1):", ret_pred)
        print("Predikterat pris i target-månaden (t+1):", price_pred)

        true_row = df.loc[(df["permno"] == permno) & (df["month"] == target_m)].head(1)
        if true_row.empty:
            print(f"Ingen faktisk observation hittades i target-månaden {target_m}.")
        else:
            true_price = float(true_row["price_adj"].values[0])
            print("\nVerkligt pris i target-månaden:", true_price)
            print("Datum för verkligt pris:", true_row["date"].values[0])
            print("Fel (pred - true):", price_pred - true_price)
