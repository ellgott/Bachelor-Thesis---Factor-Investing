"""
V0 Factor Model – Long/Short med kvartalsvis rebalansering
============================================================
Ändringar från originalversionen:
  - Kvartalsvis rebalansering (var 3:e månad)
  - Long topp 10 aktier, Short botten 5 aktier
  - 1x hävstång (long-sidan 100%, short-sidan viktas proportionellt)
  - Fokus på drawdown-analys

Dependencies: pandas, numpy, matplotlib, scikit-learn
"""

# ── Imports ──────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Dict

import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV, Ridge


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CONFIG                                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

CRSP_PATH      = "random50sp500crsp-1.csv"
COMPUSTAT_PATH = "random50sp500compustat-2.csv"

MIN_OOS_MONTHS = 24
DECIMALS       = 5

# Long/Short-konfiguration
N_LONG         = 10        # Antal aktier att gå long
N_SHORT        = 5         # Antal aktier att gå short
LEVERAGE       = 1.0       # 1x hävstång
REBAL_FREQ     = 3         # Rebalansera var 3:e månad (kvartalsvis)

# Ridge-regularisering
RIDGE_ALPHA    = None
RIDGE_CV_ALPHAS = np.logspace(-3, 3, 50)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  RIDGE REGRESSION HELPER                                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def run_ridge(X_df: pd.DataFrame, y: pd.Series,
              alpha: float = None) -> Dict:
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

    XtX    = X.T @ X
    ridge_mat = XtX + chosen_alpha * np.eye(k)
    try:
        inv_ridge = np.linalg.inv(ridge_mat)
        H     = X @ inv_ridge @ X.T
        df_eff = np.trace(H)
        dof    = n - df_eff
        if dof > 0:
            s2 = ss_res / dof
            cov_beta = s2 * inv_ridge @ XtX @ inv_ridge
            se_beta  = np.sqrt(np.diag(cov_beta).clip(0))
            se_int = np.sqrt(s2 / n)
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
    crsp = pd.read_csv(crsp_path)
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp["ret"]  = pd.to_numeric(crsp["RET"], errors="coerce")

    bid = pd.to_numeric(crsp["BID"], errors="coerce")
    ask = pd.to_numeric(crsp["ASK"], errors="coerce")
    crsp["market_cap"] = crsp["SHROUT"] * (bid + ask) / 2

    crsp["cusip8"]  = crsp["NCUSIP"].astype(str).str[:8]
    crsp["sp500_ret"] = crsp["sprtrn"]

    crsp = (crsp[["PERMNO", "date", "cusip8", "TICKER", "COMNAM",
                   "ret", "market_cap", "sp500_ret"]]
            .rename(columns={"PERMNO": "stock_id"})
            .sort_values(["stock_id", "date"])
            .reset_index(drop=True))

    comp = pd.read_csv(compustat_path)
    comp["datadate"] = pd.to_datetime(comp["datadate"])
    comp["cusip8"]   = comp["cusip"].astype(str).str[:8]
    comp = (comp[["cusip8", "datadate", "ceqq", "atq", "oiadpq"]]
            .rename(columns={"ceqq": "book_equity",
                              "atq": "total_assets",
                              "oiadpq": "ebit"}))

    comp["avail_date"] = (comp["datadate"]
                          + pd.DateOffset(months=3)
                          + pd.offsets.MonthEnd(0))
    comp = comp.sort_values(["cusip8", "avail_date"])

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
    df = df.sort_values(["stock_id", "date"]).copy()

    def _mom(g):
        g = g.sort_values("date")
        log1r = np.log1p(g["ret"])
        g["MOM"] = np.exp(log1r.rolling(11, min_periods=11).sum().shift(1)) - 1
        return g[["MOM"]]

    df["MOM"] = (df.groupby("stock_id", group_keys=False)
                   .apply(_mom)["MOM"].values)

    df["BM"] = df["book_equity"] / df["market_cap"]
    df.loc[df["BM"] < 0, "BM"] = np.nan

    df["ROA"] = df["ebit"] / df["total_assets"]
    df["SIZE"] = np.log(df["market_cap"].clip(lower=1e-8))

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

        X_test = test[Z_FACTORS].values
        test["pred_ret"]   = res["params"][0] + X_test @ res["params"][1:]
        test["actual_ret"] = test["fwd_ret"]
        oos.append(test[["stock_id", "date", "TICKER", "COMNAM",
                         "pred_ret", "actual_ret"]])

    oos_df = pd.concat(oos, ignore_index=True)
    oos_df["pred_date"] = oos_df["date"] + pd.offsets.MonthEnd(1)
    return oos_df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  5. LONG/SHORT PORTFÖLJ – KVARTALSVIS REBALANSERING                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def construct_longshort_portfolio(
    oos_df: pd.DataFrame,
    n_long: int = N_LONG,
    n_short: int = N_SHORT,
    leverage: float = LEVERAGE,
    rebal_freq: int = REBAL_FREQ,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Kvartalsvis rebalansering: Long/Short-portfölj.

    - Var {rebal_freq}:e månad: välj topp {n_long} (long) och botten {n_short} (short)
      baserat på pred_ret.
    - Equal-weight inom long- och short-benet.
    - 1x hävstång: long-vikter summerar till +1, short-vikter till -(n_short/n_long).
      Dvs nettoexponeringen = 1 - n_short/n_long.
    - Mellan rebalanseringsmånader: håll samma aktier, beräkna avkastning.

    Returnerar (port_df med månadsavkastning, hold_df med aktieinnehav).
    """
    pred_dates = sorted(oos_df["pred_date"].unique())

    # Identifiera rebalanseringsmånader (var 3:e månad)
    rebal_dates = pred_dates[::rebal_freq]

    port_records = []
    hold_records = []
    current_longs  = None  # stock_ids
    current_shorts = None

    for pred_date in pred_dates:
        g = oos_df.loc[oos_df["pred_date"] == pred_date].dropna(
            subset=["pred_ret", "actual_ret"]
        )
        if len(g) < (n_long + n_short):
            continue

        # ── Rebalansera om det är en rebalanseringsmånad ──
        if pred_date in rebal_dates or current_longs is None:
            g_sorted = g.sort_values("pred_ret", ascending=False)
            current_longs  = g_sorted.head(n_long)["stock_id"].tolist()
            current_shorts = g_sorted.tail(n_short)["stock_id"].tolist()

        # ── Hämta avkastningar för nuvarande innehav ──
        long_data  = g[g["stock_id"].isin(current_longs)].copy()
        short_data = g[g["stock_id"].isin(current_shorts)].copy()

        if long_data.empty:
            continue

        # Equal-weight
        # Long-sida: +1/n_long per aktie (summerar till +1.0)
        # Short-sida: -1/n_short per aktie, skalat med leverage * (n_short/n_long)
        #   → vid 1x leverage och n_long=10, n_short=5:
        #     long-vikt = +0.10 per aktie (total +1.0)
        #     short-vikt = -0.10 per aktie (total -0.5)
        #     nettoexponering = +0.5

        w_long  = leverage / len(long_data)
        w_short = leverage / len(long_data)  # samma absolut vikt per aktie

        long_ret  = (long_data["actual_ret"] * w_long).sum()
        short_ret = -(short_data["actual_ret"] * w_short).sum() if not short_data.empty else 0.0

        port_ret = long_ret + short_ret
        gross_long  = w_long * len(long_data)
        gross_short = w_short * len(short_data) if not short_data.empty else 0.0

        port_records.append({
            "date":        pred_date,
            "port_ret":    port_ret,
            "long_ret":    long_ret,
            "short_ret":   short_ret,
            "n_long":      len(long_data),
            "n_short":     len(short_data),
            "gross_long":  round(gross_long, 4),
            "gross_short": round(gross_short, 4),
            "is_rebal":    pred_date in rebal_dates or current_longs is not None,
        })

        # Holdings-logg
        for _, row in long_data.iterrows():
            hold_records.append({
                "date":       pred_date,
                "stock_id":   row["stock_id"],
                "ticker":     row["TICKER"],
                "company":    row["COMNAM"],
                "side":       "LONG",
                "weight":     round(w_long, 4),
                "pred_ret":   round(row["pred_ret"], DECIMALS),
                "actual_ret": round(row["actual_ret"], DECIMALS),
            })
        for _, row in short_data.iterrows():
            hold_records.append({
                "date":       pred_date,
                "stock_id":   row["stock_id"],
                "ticker":     row["TICKER"],
                "company":    row["COMNAM"],
                "side":       "SHORT",
                "weight":     round(-w_short, 4),
                "pred_ret":   round(row["pred_ret"], DECIMALS),
                "actual_ret": round(row["actual_ret"], DECIMALS),
            })

    port_df = pd.DataFrame(port_records).sort_values("date").reset_index(drop=True)
    hold_df = (pd.DataFrame(hold_records)
               .sort_values(["date", "side", "ticker"])
               .reset_index(drop=True))
    return port_df, hold_df


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  6. BENCHMARK (S&P 500)                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_benchmark(df: pd.DataFrame, port_df: pd.DataFrame) -> pd.DataFrame:
    bench = (df.groupby("date")["sp500_ret"]
             .first()
             .reset_index()
             .rename(columns={"date": "date", "sp500_ret": "bench_ret"}))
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
# ║  9. PLOTS – Anpassade för Long/Short + Drawdown-fokus                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def plot_cumulative(port_df: pd.DataFrame):
    """Kumulativ avkastning: L/S-portfölj, long-only, short-only, S&P 500."""
    fig, ax = plt.subplots(figsize=(13, 6))

    cum_port = (1 + port_df["port_ret"]).cumprod()
    ax.plot(port_df["date"], cum_port, label="Long/Short portfölj",
            linewidth=2.2, color="navy")

    cum_long = (1 + port_df["long_ret"]).cumprod()
    ax.plot(port_df["date"], cum_long, label="Long-benet (topp 10)",
            linewidth=1.5, color="green", alpha=0.7)

    cum_short_pnl = (1 + port_df["short_ret"]).cumprod()
    ax.plot(port_df["date"], cum_short_pnl, label="Short-benet (botten 5, PnL)",
            linewidth=1.5, color="red", alpha=0.7)

    if "bench_ret" in port_df.columns:
        valid = port_df["bench_ret"].notna()
        cum_bench = (1 + port_df.loc[valid, "bench_ret"]).cumprod()
        ax.plot(port_df.loc[valid, "date"], cum_bench,
                label="S&P 500", linewidth=1.8, linestyle="--", color="gray")

    # Markera rebalanseringsdatum
    rebal_mask = port_df.index % REBAL_FREQ == 0
    for rd in port_df.loc[rebal_mask, "date"]:
        ax.axvline(rd, color="blue", alpha=0.06, linewidth=0.8)

    ax.set_title(f"Kumulativ avkastning – Long/Short (L{N_LONG}/S{N_SHORT}, "
                 f"kvartalsvis rebal, {LEVERAGE}x hävstång)", fontsize=13)
    ax.set_xlabel("Datum")
    ax.set_ylabel("Tillväxt (1 kr)")
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_cumulative_ls.png", dpi=150)
    plt.show()


def plot_drawdown(port_df: pd.DataFrame):
    """Detaljerad drawdown-analys för L/S-portföljen."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [2, 1]})

    # ── Övre: Drawdown tidsserie ──
    ax = axes[0]
    cum = (1 + port_df["port_ret"]).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1

    ax.fill_between(port_df["date"], dd, 0, alpha=0.5, color="crimson",
                    label="Long/Short drawdown")

    if "bench_ret" in port_df.columns:
        valid = port_df["bench_ret"].notna()
        cb = (1 + port_df.loc[valid, "bench_ret"]).cumprod()
        db = cb / cb.cummax() - 1
        ax.plot(port_df.loc[valid, "date"], db,
                color="gray", linewidth=1.2, linestyle="--", label="S&P 500 drawdown")

    ax.set_title(f"Drawdown – Long/Short (L{N_LONG}/S{N_SHORT}, kvartalsvis rebal)",
                 fontsize=14)
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Annotera största drawdown
    worst_idx = dd.idxmin()
    worst_date = port_df.loc[worst_idx, "date"]
    worst_dd = dd.loc[worst_idx]
    ax.annotate(f"Max DD: {worst_dd:.1%}\n{worst_date:%Y-%m}",
                xy=(worst_date, worst_dd),
                xytext=(worst_date + pd.DateOffset(months=6), worst_dd * 0.6),
                arrowprops=dict(arrowstyle="->", color="darkred"),
                fontsize=10, color="darkred", fontweight="bold")

    # ── Nedre: Drawdown-duration ──
    ax2 = axes[1]
    in_dd = dd < 0
    dd_periods = []
    start = None
    for i, (is_dd, date) in enumerate(zip(in_dd, port_df["date"])):
        if is_dd and start is None:
            start = date
        elif not is_dd and start is not None:
            end = port_df["date"].iloc[i - 1]
            duration = (end - start).days
            dd_periods.append({"start": start, "end": end, "duration_months": duration / 30})
            start = None
    if start is not None:
        end = port_df["date"].iloc[-1]
        dd_periods.append({"start": start, "end": end, "duration_months": (end - start).days / 30})

    if dd_periods:
        dd_dur = pd.DataFrame(dd_periods)
        ax2.barh(range(len(dd_dur)), dd_dur["duration_months"], color="coral", alpha=0.7)
        ax2.set_yticks(range(len(dd_dur)))
        ax2.set_yticklabels([f"{r['start']:%Y-%m}" for _, r in dd_dur.iterrows()],
                            fontsize=8)
        ax2.set_xlabel("Duration (månader)")
        ax2.set_title("Drawdown-perioder (duration)", fontsize=11)
        ax2.grid(alpha=0.3, axis="x")
    else:
        ax2.text(0.5, 0.5, "Inga drawdown-perioder", ha="center", va="center")

    fig.tight_layout()
    fig.savefig("plot_drawdown_ls.png", dpi=150)
    plt.show()


def plot_drawdown_table(port_df: pd.DataFrame):
    """Tabell med de 5 värsta drawdown-perioderna."""
    cum = (1 + port_df["port_ret"]).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1

    # Hitta drawdown-perioder
    dd_episodes = []
    in_dd = False
    start_idx = 0

    for i in range(len(dd)):
        if dd.iloc[i] < 0 and not in_dd:
            in_dd = True
            start_idx = i
        elif dd.iloc[i] >= 0 and in_dd:
            in_dd = False
            trough_idx = dd.iloc[start_idx:i].idxmin()
            dd_episodes.append({
                "Start":         port_df.loc[start_idx, "date"].strftime("%Y-%m"),
                "Botten":        port_df.loc[trough_idx, "date"].strftime("%Y-%m"),
                "Återhämtning":  port_df.loc[i, "date"].strftime("%Y-%m"),
                "Max drawdown":  f"{dd.loc[trough_idx]:.2%}",
                "Duration (mån)": i - start_idx,
            })

    if in_dd:
        trough_idx = dd.iloc[start_idx:].idxmin()
        dd_episodes.append({
            "Start":         port_df.loc[start_idx, "date"].strftime("%Y-%m"),
            "Botten":        port_df.loc[trough_idx, "date"].strftime("%Y-%m"),
            "Återhämtning":  "Pågående",
            "Max drawdown":  f"{dd.loc[trough_idx]:.2%}",
            "Duration (mån)": len(dd) - start_idx,
        })

    if dd_episodes:
        top5 = sorted(dd_episodes,
                       key=lambda x: float(x["Max drawdown"].strip("%")) / 100)[:5]
        dd_table = pd.DataFrame(top5)
        print("\n  Topp 5 värsta drawdowns:")
        print(dd_table.to_string(index=False))
        return dd_table
    return None


def plot_monthly_returns(port_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 4))
    colors = ["green" if r > 0 else "red" for r in port_df["port_ret"]]
    ax.bar(port_df["date"], port_df["port_ret"], color=colors, width=25, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Månadsavkastning – Long/Short (L{N_LONG}/S{N_SHORT})", fontsize=14)
    ax.set_ylabel("Avkastning")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_monthly_returns_ls.png", dpi=150)
    plt.show()


def plot_rolling_sharpe(port_df: pd.DataFrame, window: int = 12):
    fig, ax = plt.subplots(figsize=(13, 4))
    roll_mean = port_df["port_ret"].rolling(window).mean() * 12
    roll_std  = port_df["port_ret"].rolling(window).std() * np.sqrt(12)
    roll_sr   = roll_mean / roll_std

    ax.plot(port_df["date"], roll_sr, linewidth=1.5, label="Long/Short", color="navy")

    if "bench_ret" in port_df.columns:
        bm = port_df["bench_ret"].rolling(window).mean() * 12
        bs = port_df["bench_ret"].rolling(window).std() * np.sqrt(12)
        ax.plot(port_df["date"], bm / bs, linewidth=1.2,
                linestyle="--", label="S&P 500", color="gray")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Rullande {window}-månaders Sharpe ratio", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_rolling_sharpe_ls.png", dpi=150)
    plt.show()


def plot_coefficient_timeseries(coef_df: pd.DataFrame):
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
    fig.savefig("plot_coefficients_ls.png", dpi=150)
    plt.show()


def plot_long_vs_short(port_df: pd.DataFrame):
    """Jämför long-benet vs short-benet kumulativt."""
    fig, ax = plt.subplots(figsize=(13, 5))

    cum_long  = (1 + port_df["long_ret"]).cumprod()
    cum_short = (1 + port_df["short_ret"]).cumprod()

    ax.plot(port_df["date"], cum_long, label="Long-ben (topp 10)",
            linewidth=2, color="green")
    ax.plot(port_df["date"], cum_short, label="Short-ben PnL (botten 5)",
            linewidth=2, color="red")
    ax.axhline(1, color="black", linewidth=0.5, linestyle=":")

    ax.set_title("Long-ben vs Short-ben (kumulativ)", fontsize=14)
    ax.set_ylabel("Tillväxt (1 kr)")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plot_long_vs_short.png", dpi=150)
    plt.show()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN PIPELINE                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print(f"  V0 FACTOR MODEL – Long/Short (L{N_LONG}/S{N_SHORT})")
    print(f"  Kvartalsvis rebalansering | {LEVERAGE}x hävstång")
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

    fm = fama_macbeth_summary(coef_df)
    print("\n  Fama-MacBeth (Ridge):")
    print(fm.to_string(index=False))
    print(f"\n  Medel in-sample R²: {coef_df['R2'].mean():.5f}")

    # ── 4. Expanding-window OOS ──
    print("\n[4/8] Expanding-window OOS-prediktion (Ridge)...")
    oos_df = expanding_window_oos(df)
    print(f"  → {len(oos_df):,} prediktioner, {oos_df['pred_date'].nunique()} månader")

    # ── 5. Long/Short Portfölj (kvartalsvis) ──
    print(f"\n[5/8] Bygger Long/Short-portfölj (L{N_LONG}/S{N_SHORT}, "
          f"kvartalsvis rebal, {LEVERAGE}x)...")
    port_df, hold_df = construct_longshort_portfolio(oos_df)
    port_df = get_benchmark(df, port_df)
    avg_long  = hold_df[hold_df["side"] == "LONG"].groupby("date").size().mean()
    avg_short = hold_df[hold_df["side"] == "SHORT"].groupby("date").size().mean()
    print(f"  → {len(port_df)} månader, snitt {avg_long:.1f} long / {avg_short:.1f} short per mån")

    # ── 6. Performance ──
    print("\n[6/8] Performance-mått:")

    print("  Long/Short-portfölj (kombinerat):")
    pm = calc_metrics(port_df["port_ret"].values, "ls_")
    for k, v in pm.items():
        print(f"    {k:28s}: {v}")

    print("\n  Long-benet:")
    lm = calc_metrics(port_df["long_ret"].values, "long_")
    for k, v in lm.items():
        print(f"    {k:28s}: {v}")

    print("\n  Short-benet (PnL):")
    sm = calc_metrics(port_df["short_ret"].values, "short_")
    for k, v in sm.items():
        print(f"    {k:28s}: {v}")

    bm_vals = port_df["bench_ret"].dropna().values
    if len(bm_vals) > 0:
        print("\n  S&P 500 (samma period):")
        bm = calc_metrics(bm_vals, "bench_")
        for k, v in bm.items():
            print(f"    {k:28s}: {v}")

    # ── 7. Modellutvärdering + Drawdown-tabell ──
    print("\n[7/8] Modellutvärdering:")
    ev = model_evaluation(coef_df, oos_df)
    for k, v in ev.items():
        print(f"  {k:30s}: {v}")

    dd_table = plot_drawdown_table(port_df)

    # ── 8. Spara + plotta ──
    print("\n[8/8] Sparar filer & plottar...")
    coef_df.round(DECIMALS).to_csv("monthly_coefficients.csv", index=False)
    oos_df.round(DECIMALS).to_csv("oos_predictions.csv", index=False)
    port_df.round(DECIMALS).to_csv("portfolio_returns_ls.csv", index=False)
    hold_df.to_csv("portfolio_holdings_ls.csv", index=False)
    if dd_table is not None:
        dd_table.to_csv("drawdown_episodes.csv", index=False)
    print("  ✓ monthly_coefficients.csv")
    print("  ✓ oos_predictions.csv")
    print("  ✓ portfolio_returns_ls.csv")
    print("  ✓ portfolio_holdings_ls.csv")
    print("  ✓ drawdown_episodes.csv")

    plot_cumulative(port_df)
    plot_drawdown(port_df)
    plot_monthly_returns(port_df)
    plot_rolling_sharpe(port_df)
    plot_coefficient_timeseries(coef_df)
    plot_long_vs_short(port_df)

    print("\n" + "=" * 70)
    print("  Klart!")
    print("=" * 70)
    return df, coef_df, oos_df, port_df, hold_df


# ── Kör ──
if __name__ == "__main__":
    df, coef_df, oos_df, port_df, hold_df = main()
