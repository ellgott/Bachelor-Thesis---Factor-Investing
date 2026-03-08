# ── Imports ──────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Dict
import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV, Ridge


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CONFIG – Ändra sökvägar här om filerna ligger någon annanstans          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

CRSP_PATH      = "V0/random50sp500crsp-1.csv"
COMPUSTAT_PATH = "V0/random50sp500compustat-2.csv"

MIN_OOS_MONTHS = 24        # Minsta antal månader innan OOS börjar
TOP_PCT        = 0.20      # Topp-20 % portfölj
DECIMALS       = 5         # Avrundning i slutresultat

# Ridge-regularisering: candidat-alfas för cross-validation
# Sätts till None → automatisk CV varje månad via RidgeCV
# Sätts till ett tal (t.ex. 1.0) → fast alfa utan CV
RIDGE_ALPHA    = None      # None = auto-CV, eller float för fast alfa
RIDGE_CV_ALPHAS = np.logspace(-3, 3, 50)  # sökrymd om CV används


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  RIDGE REGRESSION HELPER                                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def run_ridge(X_df: pd.DataFrame, y: pd.Series,
              alpha: float = None) -> Dict:
    """
    Ridge-regression med intercept.

    Om alpha=None → använd RidgeCV med leave-one-out (effektiv GCV)
    för att automatiskt välja bästa regulariseringsstyrka.
    Returnerar params (intercept först), pseudo-tvalues, R², etc.
    """
    X = X_df.values
    y_arr = y.values
    n, k = X.shape

    if alpha is None:
        model = RidgeCV(alphas=RIDGE_CV_ALPHAS, fit_intercept=True,
                        scoring="r2", store_cv_results=True)
        model.fit(X, y_arr)
        chosen_alpha = model.alpha_
    else:
        model = Ridge(alpha=alpha, fit_intercept=True)
        model.fit(X, y_arr)
        chosen_alpha = alpha

    intercept = model.intercept_
    coefs     = model.coef_
    params    = np.concatenate([[intercept], coefs])

    y_hat  = model.predict(X)
    resid  = y_arr - y_hat
    ss_res = resid @ resid
    ss_tot = (y_arr - y_arr.mean()) @ (y_arr - y_arr.mean())
    r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Pseudo-t-värden: Ridge har ingen exakt t-fördelning, men vi
    # beräknar approximativa SE via hat-matrisen H = X(X'X + αI)^{-1}X'
    # och σ² = RSS / (n - trace(H))  ("effective degrees of freedom")
    XtX    = X.T @ X
    ridge_mat = XtX + chosen_alpha * np.eye(k)
    try:
        inv_ridge = np.linalg.inv(ridge_mat)
        H     = X @ inv_ridge @ X.T
        df_eff = np.trace(H)
        dof    = n - df_eff
        if dof > 0:
            s2 = ss_res / dof
            # Covariance of ridge estimator: σ² (X'X+αI)^{-1} X'X (X'X+αI)^{-1}
            cov_beta = s2 * inv_ridge @ XtX @ inv_ridge
            se_beta  = np.sqrt(np.diag(cov_beta).clip(0))
            # For intercept: use standard formula
            X_aug = np.column_stack([np.ones(n), X])
            se_int = np.sqrt(s2 / n)  # approximate
            se = np.concatenate([[se_int], se_beta])
        else:
            se = np.full(k + 1, np.nan)
            df_eff = np.nan
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
        df_eff = np.nan

    t_vals = np.where(se > 0, params / se, np.nan)

    return {
        "params":   params,
        "tvalues":  t_vals,
        "rsquared": r2,
        "nobs":     n,
        "y_hat":    y_hat,
        "names":    ["const"] + list(X_df.columns),
        "alpha":    chosen_alpha,
        "df_eff":   df_eff if isinstance(df_eff, float) else float(df_eff),
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  1. DATA LOADING & MERGING                                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def load_and_merge(crsp_path: str, compustat_path: str) -> pd.DataFrame:
    """Ladda CRSP + Compustat, länka på CUSIP, lagga fundamentaldata 3 mån."""

    # ── CRSP ──
    crsp = pd.read_csv(crsp_path)
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp["ret"]  = pd.to_numeric(crsp["RET"], errors="coerce")

    bid = pd.to_numeric(crsp["BID"], errors="coerce")
    ask = pd.to_numeric(crsp["ASK"], errors="coerce")
    crsp["market_cap"] = crsp["SHROUT"] * (bid + ask) / 2   # tusentals dollar

    crsp["cusip8"]  = crsp["NCUSIP"].astype(str).str[:8]
    crsp["sp500_ret"] = crsp["sprtrn"]                       # S&P 500 benchmark

    crsp = (crsp[["PERMNO", "date", "cusip8", "TICKER", "COMNAM",
                   "ret", "market_cap", "sp500_ret"]]
            .rename(columns={"PERMNO": "stock_id"})
            .sort_values(["stock_id", "date"])
            .reset_index(drop=True))

    # ── Compustat ──
    comp = pd.read_csv(compustat_path)
    comp["datadate"] = pd.to_datetime(comp["datadate"])
    comp["cusip8"]   = comp["cusip"].astype(str).str[:8]
    comp = (comp[["cusip8", "datadate", "ceqq", "atq", "oiadpq"]]
            .rename(columns={"ceqq": "book_equity",
                              "atq": "total_assets",
                              "oiadpq": "ebit"}))

    # Konservativ lagg: +3 mån → snappar till månadsslut
    comp["avail_date"] = (comp["datadate"]
                          + pd.DateOffset(months=3)
                          + pd.offsets.MonthEnd(0))
    comp = comp.sort_values(["cusip8", "avail_date"])

    # ── As-of merge per aktie ──
    parts = []
    for cid, cg in crsp.groupby("cusip8"):
        fg = comp.loc[comp["cusip8"] == cid,
                      ["avail_date", "book_equity", "total_assets", "ebit"]]
        if fg.empty:
            cg = cg.copy()
            cg[["book_equity", "total_assets", "ebit"]] = np.nan
            parts.append(cg)
            continue
        parts.append(pd.merge_asof(
            cg.sort_values("date"),
            fg.sort_values("avail_date"),
            left_on="date", right_on="avail_date", direction="backward"))

    df = (pd.concat(parts, ignore_index=True)
          .sort_values(["stock_id", "date"])
          .reset_index(drop=True))

    print(f"Panel: {len(df):,} rader | {df['stock_id'].nunique()} aktier | "
          f"{df['date'].nunique()} månader")
    print(f"Period: {df['date'].min():%Y-%m} – {df['date'].max():%Y-%m}")
    return df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  2. FAKTORKONSTRUKTION                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FACTORS    = ["MOM", "BM", "ROA", "SIZE"]
Z_FACTORS  = [f"z_{f}" for f in FACTORS]


def compute_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Beräkna MOM (12-2), BM, ROA, SIZE och z-standardisera tvärsnittvis."""
    df = df.sort_values(["stock_id", "date"]).copy()

    # ── Momentum: kumulativ avkastning T-12 → T-2 ──
    def _mom(g):
        g = g.sort_values("date")
        log1r = np.log1p(g["ret"])
        # rolling(11) = 11 månaders summa; shift(1) hoppar över T-1
        g["MOM"] = np.exp(log1r.rolling(11, min_periods=11).sum().shift(1)) - 1
        return g[["MOM"]]

    df["MOM"] = (df.groupby("stock_id", group_keys=False)
                   .apply(_mom)["MOM"].values)

    # ── Book-to-Market ──
    df["BM"] = df["book_equity"] / df["market_cap"]
    df.loc[df["BM"] < 0, "BM"] = np.nan

    # ── ROA ──
    df["ROA"] = df["ebit"] / df["total_assets"]

    # ── Size ──
    df["SIZE"] = np.log(df["market_cap"].clip(lower=1e-8))

    # ── Z-score tvärsnitt per månad ──
    for f in FACTORS:
        mu    = df.groupby("date")[f].transform("mean")
        sigma = df.groupby("date")[f].transform("std")
        df[f"z_{f}"] = (df[f] - mu) / sigma
        df.loc[sigma == 0, f"z_{f}"] = np.nan

    return df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  3. MÅNADSVIS TVÄRSNITTS-RIDGE                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def monthly_cross_sectional_ridge(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Varje månad T:  r_{i,T+1} = α + β·z_factors_{i,T} + ε   (Ridge)
    Returnerar koefficient-DF + uppdaterad df med fwd_ret.
    """
    df = df.sort_values(["stock_id", "date"]).copy()
    df["fwd_ret"] = df.groupby("stock_id")["ret"].shift(-1)

    records = []
    for t, sub in df.groupby("date"):
        sub = sub[Z_FACTORS + ["fwd_ret"]].dropna()
        if len(sub) < 10:
            continue
        res = run_ridge(sub[Z_FACTORS], sub["fwd_ret"], alpha=RIDGE_ALPHA)
        rec = {"date": t, "n_obs": res["nobs"], "R2": res["rsquared"],
               "ridge_alpha": res["alpha"]}
        for i, name in enumerate(res["names"]):
            label = "alpha" if name == "const" else f"beta_{name[2:]}"
            rec[label]        = res["params"][i]
            rec[f"t_{label}"] = res["tvalues"][i]
        records.append(rec)

    coef_df = pd.DataFrame(records)
    return coef_df, df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  4. EXPANDING-WINDOW OUT-OF-SAMPLE                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def expanding_window_oos(df: pd.DataFrame,
                         min_months: int = MIN_OOS_MONTHS) -> pd.DataFrame:
    """
    Vid månad T:
      1) Estimera Ridge på all data med date < T  (RidgeCV väljer α)
      2) Prediktera r_{i,T+1} med faktorer vid T
    """
    df = df.sort_values(["stock_id", "date"]).copy()
    months = sorted(df["date"].unique())
    oos = []

    for idx in range(min_months, len(months) - 1):
        T = months[idx]
        train = df.loc[df["date"] < T, Z_FACTORS + ["fwd_ret"]].dropna()
        if len(train) < 30:
            continue

        res = run_ridge(train[Z_FACTORS], train["fwd_ret"], alpha=RIDGE_ALPHA)

        test = (df.loc[df["date"] == T,
                       ["stock_id", "date", "TICKER", "COMNAM"]
                       + Z_FACTORS + ["fwd_ret"]]
                .dropna(subset=Z_FACTORS).copy())
        if len(test) < 5:
            continue

        # Predict: intercept + X @ coefs
        X_test = test[Z_FACTORS].values
        test["pred_ret"]   = res["params"][0] + X_test @ res["params"][1:]
        test["actual_ret"] = test["fwd_ret"]
        oos.append(test[["stock_id", "date", "TICKER", "COMNAM",
                         "pred_ret", "actual_ret"]])

    oos_df = pd.concat(oos, ignore_index=True)
    oos_df["pred_date"] = oos_df["date"] + pd.offsets.MonthEnd(1)
    return oos_df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  5. PORTFÖLJKONSTRUKTION                                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def construct_portfolio(oos_df: pd.DataFrame,
                        top_pct: float = TOP_PCT
                        ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Varje månad: rangordna efter pred_ret, välj topp-20 %, equal-weight.
    Returnerar (portfölj-DF, holdings-DF med aktienamn per månad).
    """
    port_records  = []
    hold_records  = []

    for pred_date, g in oos_df.groupby("pred_date"):
        g = g.dropna(subset=["pred_ret", "actual_ret"])
        if len(g) < 5:
            continue

        threshold = g["pred_ret"].quantile(1 - top_pct)
        top = g[g["pred_ret"] >= threshold].copy()
        if top.empty:
            continue

        top["rank"] = top["pred_ret"].rank(ascending=False).astype(int)

        port_records.append({
            "date":     pred_date,
            "port_ret": top["actual_ret"].mean(),
            "n_stocks": len(top),
        })

        for _, row in top.iterrows():
            hold_records.append({
                "date":       pred_date,
                "stock_id":   row["stock_id"],
                "ticker":     row["TICKER"],
                "company":    row["COMNAM"],
                "pred_ret":   round(row["pred_ret"], DECIMALS),
                "actual_ret": round(row["actual_ret"], DECIMALS),
                "rank":       row["rank"],
            })

    port_df = pd.DataFrame(port_records).sort_values("date").reset_index(drop=True)
    hold_df = (pd.DataFrame(hold_records)
               .sort_values(["date", "rank"])
               .reset_index(drop=True))
    return port_df, hold_df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  6. BENCHMARK (S&P 500)                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_benchmark(df: pd.DataFrame, port_df: pd.DataFrame) -> pd.DataFrame:
    """Hämta S&P 500-avkastning (sprtrn) för samma månader som portföljen."""
    bench = (df.groupby("date")["sp500_ret"]
             .first()
             .reset_index()
             .rename(columns={"date": "date", "sp500_ret": "bench_ret"}))

    # Shifta benchmark 1 månad framåt så att datumet matchar pred_date
    # (port_df date = pred_date = den månad avkastningen realiseras)
    bench["date"] = bench["date"] + pd.offsets.MonthEnd(1)

    port_df = port_df.merge(bench, on="date", how="left")
    return port_df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  7. PERFORMANCE-MÅTT                                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def calc_metrics(returns: np.ndarray, label: str = "") -> Dict:
    r = returns[~np.isnan(returns)]
    n = len(r)
    if n == 0:
        return {}
    avg  = np.mean(r)
    ann  = (1 + avg) ** 12 - 1
    vol  = np.std(r, ddof=1) * np.sqrt(12)
    sr   = ann / vol if vol > 0 else np.nan
    cum  = np.cumprod(1 + r)
    peak = np.maximum.accumulate(cum)
    mdd  = ((cum - peak) / peak).min()

    return {
        f"{label}avg_monthly":   round(avg, DECIMALS),
        f"{label}ann_return":    round(ann, DECIMALS),
        f"{label}ann_vol":       round(vol, DECIMALS),
        f"{label}sharpe":        round(sr, DECIMALS),
        f"{label}cum_return":    round(cum[-1] - 1, DECIMALS),
        f"{label}hit_ratio":     round(np.mean(r > 0), DECIMALS),
        f"{label}max_drawdown":  round(mdd, DECIMALS),
        f"{label}n_months":      n,
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  8. MODELLUTVÄRDERING                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def model_evaluation(coef_df: pd.DataFrame, oos_df: pd.DataFrame) -> Dict:
    avg_r2 = round(coef_df["R2"].mean(), DECIMALS)

    oc = oos_df.dropna(subset=["pred_ret", "actual_ret"])
    ss_res = ((oc["actual_ret"] - oc["pred_ret"]) ** 2).sum()
    ss_tot = ((oc["actual_ret"] - oc["actual_ret"].mean()) ** 2).sum()
    oos_r2 = round(1 - ss_res / ss_tot, DECIMALS) if ss_tot > 0 else np.nan

    mr2 = []
    for _, g in oos_df.groupby("pred_date"):
        g = g.dropna(subset=["pred_ret", "actual_ret"])
        if len(g) < 5:
            continue
        sr = ((g["actual_ret"] - g["pred_ret"]) ** 2).sum()
        st = ((g["actual_ret"] - g["actual_ret"].mean()) ** 2).sum()
        if st > 0:
            mr2.append(1 - sr / st)

    return {
        "avg_insample_R2":    avg_r2,
        "pooled_oos_R2":      oos_r2,
        "avg_monthly_oos_R2": round(np.mean(mr2), DECIMALS) if mr2 else np.nan,
    }


def fama_macbeth_summary(coef_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["alpha", "beta_MOM", "beta_BM", "beta_ROA", "beta_SIZE"]
    rows = []
    for c in cols:
        v  = coef_df[c].dropna()
        mu = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append({"factor": c,
                      "mean_coef": round(mu, DECIMALS),
                      "t_stat":    round(mu / se, DECIMALS) if se > 0 else np.nan,
                      "std":       round(v.std(ddof=1), DECIMALS)})
    return pd.DataFrame(rows)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  9. PLOTS                                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def plot_cumulative(port_df: pd.DataFrame):
    """Kumulativ avkastning: V0-portfölj vs S&P 500."""
    fig, ax = plt.subplots(figsize=(12, 5))

    cum_port  = (1 + port_df["port_ret"]).cumprod()
    ax.plot(port_df["date"], cum_port, label="V0 Top-20 % portfölj", linewidth=2)

    if "bench_ret" in port_df.columns:
        valid = port_df["bench_ret"].notna()
        cum_bench = (1 + port_df.loc[valid, "bench_ret"]).cumprod()
        ax.plot(port_df.loc[valid, "date"], cum_bench,
                label="S&P 500", linewidth=2, linestyle="--")

    ax.set_title("Kumulativ avkastning – V0 portfölj vs S&P 500", fontsize=14)
    ax.set_xlabel("Datum")
    ax.set_ylabel("Tillväxt (1 kr)")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_cumulative.png", dpi=150)
    plt.show()


def plot_drawdown(port_df: pd.DataFrame):
    """Drawdown-plot för portföljen och benchmark."""
    fig, ax = plt.subplots(figsize=(12, 4))

    cum = (1 + port_df["port_ret"]).cumprod()
    dd  = cum / cum.cummax() - 1
    ax.fill_between(port_df["date"], dd, 0, alpha=0.4, label="V0 portfölj")

    if "bench_ret" in port_df.columns:
        valid = port_df["bench_ret"].notna()
        cb = (1 + port_df.loc[valid, "bench_ret"]).cumprod()
        db = cb / cb.cummax() - 1
        ax.plot(port_df.loc[valid, "date"], db,
                color="orange", linewidth=1.2, label="S&P 500")

    ax.set_title("Drawdown", fontsize=14)
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_drawdown.png", dpi=150)
    plt.show()


def plot_monthly_returns(port_df: pd.DataFrame):
    """Stapeldiagram med månadsavkastning."""
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = ["green" if r > 0 else "red" for r in port_df["port_ret"]]
    ax.bar(port_df["date"], port_df["port_ret"], color=colors, width=25, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("Månadsavkastning – V0 portfölj", fontsize=14)
    ax.set_ylabel("Avkastning")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_monthly_returns.png", dpi=150)
    plt.show()


def plot_rolling_sharpe(port_df: pd.DataFrame, window: int = 12):
    """Rullande 12-månaders Sharpe ratio."""
    fig, ax = plt.subplots(figsize=(12, 4))
    roll_mean = port_df["port_ret"].rolling(window).mean() * 12
    roll_std  = port_df["port_ret"].rolling(window).std() * np.sqrt(12)
    roll_sr   = roll_mean / roll_std

    ax.plot(port_df["date"], roll_sr, linewidth=1.5, label="V0 portfölj")

    if "bench_ret" in port_df.columns:
        bm = port_df["bench_ret"].rolling(window).mean() * 12
        bs = port_df["bench_ret"].rolling(window).std() * np.sqrt(12)
        ax.plot(port_df["date"], bm / bs, linewidth=1.2,
                linestyle="--", label="S&P 500")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Rullande {window}-månaders Sharpe ratio", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_rolling_sharpe.png", dpi=150)
    plt.show()


def plot_coefficient_timeseries(coef_df: pd.DataFrame):
    """Tidsserier av estimerade koefficenter."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    betas = ["beta_MOM", "beta_BM", "beta_ROA", "beta_SIZE"]
    titles = ["Momentum (MOM)", "Book-to-Market (BM)",
              "Profitability (ROA)", "Size (SIZE)"]

    for ax, col, title in zip(axes.ravel(), betas, titles):
        ax.bar(coef_df["date"], coef_df[col], width=25, alpha=0.6)
        ax.axhline(coef_df[col].mean(), color="red", linestyle="--",
                    linewidth=1, label=f"medel = {coef_df[col].mean():.4f}")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle("Månadsvis tvärsnittskoefficenter – Ridge (Fama-MacBeth)", fontsize=14)
    fig.tight_layout()
    fig.savefig("plot_coefficients.png", dpi=150)
    plt.show()


def plot_ridge_alpha(coef_df: pd.DataFrame):
    """Tidsserie av vald Ridge-alpha (om CV används)."""
    if "ridge_alpha" not in coef_df.columns:
        return
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.semilogy(coef_df["date"], coef_df["ridge_alpha"],
                linewidth=1.2, marker=".", markersize=3)
    ax.set_title("RidgeCV: vald regulariseringsparameter (α) per månad", fontsize=14)
    ax.set_ylabel("α (log-skala)")
    ax.set_xlabel("Datum")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("plot_ridge_alpha.png", dpi=150)
    plt.show()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN PIPELINE                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print("  V0 FACTOR MODEL  (Ridge Regression)")
    print("=" * 70)

    # ── 1. Data ──
    print("\n[1/8] Laddar och mergear data...")
    df = load_and_merge(CRSP_PATH, COMPUSTAT_PATH)

    # ── 2. Faktorer ──
    print("\n[2/8] Beräknar faktorer + z-scores...")
    df = compute_factors(df)
    for f in FACTORS:
        nv = df[f"z_{f}"].notna().sum()
        print(f"  {f:>4s}: {nv:>6,} obs  ({nv/len(df)*100:.1f} %)")

    # ── 3. Månads-Ridge ──
    alpha_desc = f"fast α={RIDGE_ALPHA}" if RIDGE_ALPHA else "RidgeCV (auto)"
    print(f"\n[3/8] Kör månadsvis tvärsnitts-Ridge ({alpha_desc})...")
    coef_df, df = monthly_cross_sectional_ridge(df)
    print(f"  → {len(coef_df)} regressioner")
    if "ridge_alpha" in coef_df.columns:
        print(f"  → Median vald α: {coef_df['ridge_alpha'].median():.4f}")

    fm = fama_macbeth_summary(coef_df)
    print("\n  Fama-MacBeth (Ridge):")
    print(fm.to_string(index=False))
    print(f"\n  Medel in-sample R²: {coef_df['R2'].mean():.5f}")

    # ── 4. Expanding-window OOS ──
    print("\n[4/8] Expanding-window OOS-prediktion (Ridge)...")
    oos_df = expanding_window_oos(df)
    print(f"  → {len(oos_df):,} prediktioner, {oos_df['pred_date'].nunique()} månader")

    # ── 5. Portfölj ──
    print("\n[5/8] Bygger topp-20 % equal-weighted portfölj...")
    port_df, hold_df = construct_portfolio(oos_df)
    port_df = get_benchmark(df, port_df)
    print(f"  → {len(port_df)} månader, snitt {hold_df.groupby('date').size().mean():.1f} aktier/mån")

    # ── 6. Performance ──
    print("\n[6/8] Performance-mått:")
    pm = calc_metrics(port_df["port_ret"].values, "port_")
    print("  V0-portfölj (Ridge):")
    for k, v in pm.items():
        print(f"    {k:28s}: {v}")

    bm_vals = port_df["bench_ret"].dropna().values
    if len(bm_vals) > 0:
        bm = calc_metrics(bm_vals, "bench_")
        print("  S&P 500 (samma period):")
        for k, v in bm.items():
            print(f"    {k:28s}: {v}")

    # ── 7. Modellutvärdering ──
    print("\n[7/8] Modellutvärdering:")
    ev = model_evaluation(coef_df, oos_df)
    for k, v in ev.items():
        print(f"  {k:30s}: {v}")

    # ── 8. Spara + plotta ──
    print("\n[8/8] Sparar filer & plottar...")
    coef_df.round(DECIMALS).to_csv("monthly_coefficients.csv", index=False)
    oos_df.round(DECIMALS).to_csv("oos_predictions.csv", index=False)
    port_df.round(DECIMALS).to_csv("portfolio_returns.csv", index=False)
    hold_df.to_csv("portfolio_holdings.csv", index=False)
    print("  ✓ monthly_coefficients.csv  (inkl. ridge_alpha per månad)")
    print("  ✓ oos_predictions.csv")
    print("  ✓ portfolio_returns.csv")
    print("  ✓ portfolio_holdings.csv")

    plot_cumulative(port_df)
    plot_drawdown(port_df)
    plot_monthly_returns(port_df)
    plot_rolling_sharpe(port_df)
    plot_coefficient_timeseries(coef_df)
    plot_ridge_alpha(coef_df)

    print("\n" + "=" * 70)
    print("  Klart!")
    print("=" * 70)
    return df, coef_df, oos_df, port_df, hold_df


# ── Kör ──
if __name__ == "__main__":
    df, coef_df, oos_df, port_df, hold_df = main()