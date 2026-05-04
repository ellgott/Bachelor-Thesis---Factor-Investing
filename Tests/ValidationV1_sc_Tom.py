import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr

def build_eval_df(y_true_price, y_pred_price, y_true_return, y_pred_return, meta_val, y_portfolio_return=None):

    if isinstance(meta_val, list):
        meta_val = pd.DataFrame(meta_val)
    else:
        meta_val = meta_val.copy()

    eval_df = meta_val.copy()

    eval_df["y_true_price"] = np.asarray(y_true_price, dtype=float)
    eval_df["y_pred_price"] = np.asarray(y_pred_price, dtype=float)

    # ret_true/ret_pred används för regression och IC.
    # portfolio_ret_true används för faktisk portföljavkastning.
    eval_df["ret_true"] = np.asarray(y_true_return, dtype=float)
    eval_df["ret_pred"] = np.asarray(y_pred_return, dtype=float)
    if y_portfolio_return is None:
        eval_df["portfolio_ret_true"] = eval_df["ret_true"]
    else:
        eval_df["portfolio_ret_true"] = np.asarray(y_portfolio_return, dtype=float)

    eval_df["date_t"] = pd.to_datetime(eval_df["date_t"])

    return eval_df




def compute_regression_metrics(y_true, y_pred, k=None):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    n = len(y_true)
    median_rse = np.median([np.sqrt((t-p)**2) for t,p in zip(y_true,y_pred)])
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    if k is not None and n > k + 1:
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    else:
        adj_r2 = np.nan

    return {
        "Median_rse": median_rse,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Adj_R2": adj_r2
    }




def compute_monthly_ic(eval_df):
    """
    Beräknar Spearman IC månad för månad utifrån predikterad och faktisk avkastning.

    Args:
        eval_df: DataFrame från build_eval_df()

    Returns:
        pd.Series med IC per månad
    """
    df = eval_df.copy()

    if "date_t" not in df.columns:
        raise ValueError("eval_df must contain 'date_t'.")

    df["date_t"] = pd.to_datetime(df["date_t"])
    df["year_month"] = df["date_t"].dt.to_period("M")

    def _ic_for_month(group):
        group = group.dropna(subset=["ret_pred", "ret_true"])
        if len(group) < 2:
            return np.nan

        corr = group["ret_pred"].corr(group["ret_true"], method="spearman")
        return corr

    ic_by_month = df.groupby("year_month").apply(_ic_for_month)
    ic_by_month = ic_by_month.dropna()

    return ic_by_month




def compute_ic_metrics(eval_df):
    """
    Beräknar sammanfattande ranking metrics från eval_df.

    Args:
        eval_df: DataFrame från build_eval_df()

    Returns:
        dict
    """
    ic_by_month = compute_monthly_ic(eval_df)

    if len(ic_by_month) == 0:
        return {
            "Mean_IC": np.nan,
            "IC_Std": np.nan,
            "IC_IR": np.nan,
            "Pct_Positive_IC": np.nan,
            "IC_Months": 0
        }

    mean_ic = ic_by_month.mean()
    ic_std = ic_by_month.std(ddof=1)

    if pd.isna(ic_std) or ic_std == 0:
        ic_ir = np.nan
    else:
        ic_ir = mean_ic / ic_std

    pct_positive = (ic_by_month > 0).mean()

    return {
        "Mean_IC": mean_ic,
        "IC_Std": ic_std,
        "IC_IR": ic_ir,
        "Pct_Positive_IC": pct_positive,
        "IC_Months": len(ic_by_month)
    }



def build_portfolio_returns(
    eval_df,
    dt_months=1,
    quantile=0.10,
    min_universe_size=30,
    robust_universe_threshold=500,
    robust_n=10
):
    """
    Bygger portföljreturer baserat på predikterad avkastning.

    Primär portfölj:
        Long: topp 10 % av aktierna
        Short: botten 10 % av aktierna
        Return: long_ret - short_ret

    Kompletterande portfölj:
        Long-only: topp 10 %

    Robusthetsportfölj:
        Om universumet har fler än 500 aktier:
            Long: topp 10 aktier
            Short: botten 10 aktier

    Portföljen rekonstrueras endast var dt_months:e månad.

    Args:
        eval_df: DataFrame från build_eval_df()
        dt_months: prediktionshorisont och hållperiod i månader
        quantile: andel aktier per ben, default 10 %
        min_universe_size: minsta antal aktier för att portfölj ska konstrueras
        robust_universe_threshold: minsta universumstorlek för robust top/bottom 10-test
        robust_n: antal aktier per ben i robusthetstestet

    Returns:
        pd.DataFrame med portföljreturer per rekonstruktionstidpunkt
    """
    if dt_months <= 0:
        raise ValueError("dt_months must be > 0.")

    if not (0 < quantile < 0.5):
        raise ValueError("quantile must be between 0 and 0.5.")

    df = eval_df.copy()

    required_cols = ["date_t", "ret_pred", "ret_true", "portfolio_ret_true"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"eval_df must contain '{col}'.")

    df["date_t"] = pd.to_datetime(df["date_t"])
    df["year_month"] = df["date_t"].dt.to_period("M")

    all_months = sorted(df["year_month"].dropna().unique())
    rebalance_months = all_months[::dt_months]

    rows = []

    for ym in rebalance_months:
        group = df[df["year_month"] == ym].copy()
        group = group.dropna(subset=["ret_pred", "portfolio_ret_true"])

        n_universe = len(group)

        if n_universe < min_universe_size:
            continue

        group = group.sort_values("ret_pred", ascending=False)

        # Primär decilbaserad portfölj
        n_quantile = max(1, int(np.floor(quantile * n_universe)))

        long_10pct = group.head(n_quantile)
        short_10pct = group.tail(n_quantile)

        long_10pct_ret = long_10pct["portfolio_ret_true"].mean()
        short_10pct_ret = short_10pct["portfolio_ret_true"].mean()
        long_short_10pct_ret = long_10pct_ret - short_10pct_ret

        # Robusthetsportfölj: endast för stora universum
        if n_universe > robust_universe_threshold and n_universe >= 2 * robust_n:
            long_top10 = group.head(robust_n)
            short_bottom10 = group.tail(robust_n)

            long_top10_ret = long_top10["portfolio_ret_true"].mean()
            short_bottom10_ret = short_bottom10["portfolio_ret_true"].mean()
            long_short_top10_ret = long_top10_ret - short_bottom10_ret

            n_long_top10 = len(long_top10)
            n_short_bottom10 = len(short_bottom10)
        else:
            long_top10_ret = np.nan
            short_bottom10_ret = np.nan
            long_short_top10_ret = np.nan
            n_long_top10 = 0
            n_short_bottom10 = 0

        rows.append({
            "year_month": ym,
            "n_universe": n_universe,

            # Primärt mått: long-short topp/botten 10 %
            "long_10pct_ret": long_10pct_ret,
            "short_10pct_ret": short_10pct_ret,
            "long_short_10pct_ret": long_short_10pct_ret,
            "n_long_10pct": len(long_10pct),
            "n_short_10pct": len(short_10pct),

            # Kompletterande mått: long-only topp 10 %
            "long_only_10pct_ret": long_10pct_ret,

            # Robusthetsmått: top/bottom 10 för N > 500
            "long_top10_ret": long_top10_ret,
            "short_bottom10_ret": short_bottom10_ret,
            "long_short_top10_ret": long_short_top10_ret,
            "n_long_top10": n_long_top10,
            "n_short_bottom10": n_short_bottom10
        })

    portfolio_df = pd.DataFrame(rows)

    if len(portfolio_df) == 0:
        return portfolio_df

    portfolio_df["year_month"] = portfolio_df["year_month"].astype(str)

    return portfolio_df



def compute_turnover(
    eval_df,
    dt_months=1,
    quantile=0.10,
    min_universe_size=30,
    robust_universe_threshold=500,
    robust_n=10
):
    """
    Beräknar turnover mellan rekonstruktionstillfällen.

    Returnerar turnover för:
        - primär long-short topp/botten 10 %
        - kompletterande long-only topp 10 %
        - robust top/bottom 10 om N > 500

    Kräver en identifieringskolumn, t.ex. company, PERMNO, ticker eller gvkey.
    """
    if dt_months <= 0:
        raise ValueError("dt_months must be > 0.")

    if not (0 < quantile < 0.5):
        raise ValueError("quantile must be between 0 and 0.5.")

    df = eval_df.copy()

    id_candidates = ["company", "PERMNO", "permno", "ticker", "TICKER", "gvkey", "GVKEY"]
    id_col = next((col for col in id_candidates if col in df.columns), None)

    if id_col is None:
        return {
            "turnover_long_short_10pct": np.nan,
            "turnover_long_only_10pct": np.nan,
            "turnover_long_short_top10": np.nan
        }

    df["date_t"] = pd.to_datetime(df["date_t"])
    df["year_month"] = df["date_t"].dt.to_period("M")

    all_months = sorted(df["year_month"].dropna().unique())
    rebalance_months = all_months[::dt_months]

    positions_10pct = []
    positions_top10 = []

    for ym in rebalance_months:
        group = df[df["year_month"] == ym].copy()
        group = group.dropna(subset=["ret_pred"])

        n_universe = len(group)

        if n_universe < min_universe_size:
            continue

        group = group.sort_values("ret_pred", ascending=False)

        n_quantile = max(1, int(np.floor(quantile * n_universe)))

        long_10pct_set = set(group.head(n_quantile)[id_col])
        short_10pct_set = set(group.tail(n_quantile)[id_col])

        positions_10pct.append({
            "year_month": ym,
            "long_set": long_10pct_set,
            "short_set": short_10pct_set,
            "n_long": len(long_10pct_set),
            "n_short": len(short_10pct_set)
        })

        if n_universe > robust_universe_threshold and n_universe >= 2 * robust_n:
            long_top10_set = set(group.head(robust_n)[id_col])
            short_bottom10_set = set(group.tail(robust_n)[id_col])

            positions_top10.append({
                "year_month": ym,
                "long_set": long_top10_set,
                "short_set": short_bottom10_set,
                "n_long": len(long_top10_set),
                "n_short": len(short_bottom10_set)
            })

    def _avg_long_short_turnover(positions):
        if len(positions) < 2:
            return np.nan

        turnovers = []

        for prev, curr in zip(positions[:-1], positions[1:]):
            long_overlap = len(prev["long_set"].intersection(curr["long_set"]))
            short_overlap = len(prev["short_set"].intersection(curr["short_set"]))

            long_turn = 1 - long_overlap / prev["n_long"] if prev["n_long"] > 0 else np.nan
            short_turn = 1 - short_overlap / prev["n_short"] if prev["n_short"] > 0 else np.nan

            avg_turn = np.nanmean([long_turn, short_turn])
            turnovers.append(avg_turn)

        return float(np.nanmean(turnovers)) if len(turnovers) > 0 else np.nan

    def _avg_long_only_turnover(positions):
        if len(positions) < 2:
            return np.nan

        turnovers = []

        for prev, curr in zip(positions[:-1], positions[1:]):
            long_overlap = len(prev["long_set"].intersection(curr["long_set"]))
            long_turn = 1 - long_overlap / prev["n_long"] if prev["n_long"] > 0 else np.nan
            turnovers.append(long_turn)

        return float(np.nanmean(turnovers)) if len(turnovers) > 0 else np.nan

    return {
        "turnover_long_short_10pct": _avg_long_short_turnover(positions_10pct),
        "turnover_long_only_10pct": _avg_long_only_turnover(positions_10pct),
        "turnover_long_short_top10": _avg_long_short_turnover(positions_top10)
    }

def compute_portfolio_metrics(
    portfolio_df,
    return_col="long_short_ret",
    dt_months=1,
    turnover=np.nan
):
    """
    Beräknar portföljmått från en serie portföljreturer.

    Args:
        portfolio_df: DataFrame från build_portfolio_returns()
        return_col: vilken returkolumn som ska utvärderas
        dt_months: hur många månader varje return avser (prediktionshorisont)
        turnover: turnover-värde, om redan beräknat

    Returns:
        dict
    """
    if dt_months <= 0:
        raise ValueError("dt_months must be > 0.")

    if portfolio_df is None or len(portfolio_df) == 0:
        return {
            "Mean_Period_Return": np.nan,
            "Mean_Monthly_Equivalent_Return": np.nan,
            "Realized_Monthly_Compound_Return": np.nan,
            "Ann_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan,
            "Hit_Rate": np.nan,
            "Turnover": turnover,
            "Months": 0
        }
    
    if return_col not in portfolio_df.columns:
        raise ValueError(f"portfolio_df must contain '{return_col}'.")

    rets = portfolio_df[return_col].dropna().astype(float)

    if len(rets) == 0:
        return {
            "Mean_Period_Return": np.nan,
            "Mean_Monthly_Equivalent_Return": np.nan,
            "Realized_Monthly_Compound_Return": np.nan,
            "Ann_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan,
            "Hit_Rate": np.nan,
            "Turnover": turnover,
            "Months": 0
        }

    periods_per_year = 12 / dt_months

    mean_ret = rets.mean()
    vol = rets.std(ddof=1)

    # Ekvivalent månadsavkastning för varje periodreturn
    valid_monthly = (1 + rets) > 0
    monthly_equiv_rets = pd.Series(np.nan, index=rets.index, dtype=float)
    monthly_equiv_rets.loc[valid_monthly] = (1 + rets.loc[valid_monthly]) ** (1 / dt_months) - 1
    mean_monthly_equiv_ret = monthly_equiv_rets.mean()

    # Geometriskt annualiserad avkastning från faktisk realiserad portföljbana
    cumulative_return = (1 + rets).prod()
    n_periods = len(rets)
    total_months = n_periods * dt_months

    if n_periods == 0:
        ann_return = np.nan
        realized_monthly_compound_ret = np.nan
    elif cumulative_return <= 0:
        ann_return = -1
        realized_monthly_compound_ret = np.nan
    else:
        ann_return = cumulative_return ** (periods_per_year / n_periods) - 1
        realized_monthly_compound_ret = cumulative_return ** (1 / total_months) - 1
    
    ann_vol = vol * np.sqrt(periods_per_year)

    if pd.isna(vol) or vol == 0:
        sharpe = np.nan
    else:
        sharpe = mean_ret / vol * np.sqrt(periods_per_year)

    cumulative = (1 + rets).cumprod()
    running_max = cumulative.cummax()
    drawdowns = cumulative / running_max - 1
    max_dd = drawdowns.min()

    hit_rate = (rets > 0).mean()

    return {
        "Mean_Period_Return": mean_ret,
        "Mean_Monthly_Equivalent_Return": mean_monthly_equiv_ret,
        "Realized_Monthly_Compound_Return": realized_monthly_compound_ret,
        "Ann_Return": ann_return,
        "Volatility": ann_vol,
        "Sharpe": sharpe,
        "Max_Drawdown": max_dd,
        "Hit_Rate": hit_rate,
        "Turnover": turnover,
        "Months": len(rets)
    }


def compute_all_portfolio_metrics(portfolio_df, dt_months, turnover_values):
    """
    Beräknar portföljmått för samtliga nydefinierade portföljer.

    Returnerar en dictionary med:
        - primary_long_short_10pct
        - complementary_long_only_10pct
        - robust_long_short_top10
    """

    primary_ls_metrics = compute_portfolio_metrics(
        portfolio_df=portfolio_df,
        return_col="long_short_10pct_ret",
        dt_months=dt_months,
        turnover=turnover_values.get("turnover_long_short_10pct", np.nan)
    )

    long_only_metrics = compute_portfolio_metrics(
        portfolio_df=portfolio_df,
        return_col="long_only_10pct_ret",
        dt_months=dt_months,
        turnover=turnover_values.get("turnover_long_only_10pct", np.nan)
    )

    robust_top10_metrics = compute_portfolio_metrics(
        portfolio_df=portfolio_df,
        return_col="long_short_top10_ret",
        dt_months=dt_months,
        turnover=turnover_values.get("turnover_long_short_top10", np.nan)
    )

    return {
        "primary_long_short_10pct": primary_ls_metrics,
        "complementary_long_only_10pct": long_only_metrics,
        "robust_long_short_top10": robust_top10_metrics
    }

def make_validation_row(model_name, reg_metrics, ic_metrics, portfolio_metrics):
    """
    Slår ihop alla metrics till en rad för resultattabell.

    Huvudkolumnerna för portföljmått behålls som tidigare:
        Ann_Return, Volatility, Sharpe, Max_Drawdown, Hit_Rate, Turnover, Portfolio_Months

    Dessa avser nu den primära portföljen:
        long-short topp/botten 10 %

    Kompletterande mått läggs till med prefix:
        LongOnly_10pct_*
        Robust_LS_Top10_*
    """

    primary_metrics = portfolio_metrics.get("primary_long_short_10pct", {})
    long_only_metrics = portfolio_metrics.get("complementary_long_only_10pct", {})
    robust_metrics = portfolio_metrics.get("robust_long_short_top10", {})

    row = {
        "Model": model_name,

        # Regression metrics
        "MSE": reg_metrics.get("MSE", np.nan),
        "RMSE": reg_metrics.get("RMSE", np.nan),
        "MAE": reg_metrics.get("MAE", np.nan),
        "R2": reg_metrics.get("R2", np.nan),
        "Adj_R2": reg_metrics.get("Adj_R2", np.nan),

        # Ranking metrics
        "Mean_IC": ic_metrics.get("Mean_IC", np.nan),
        "IC_Std": ic_metrics.get("IC_Std", np.nan),
        "IC_IR": ic_metrics.get("IC_IR", np.nan),
        "Pct_Positive_IC": ic_metrics.get("Pct_Positive_IC", np.nan),
        "IC_Months": ic_metrics.get("IC_Months", np.nan),

        # Primärt portföljmått:
        # long-short topp/botten 10 %
        "Mean_Period_Return": primary_metrics.get("Mean_Period_Return", np.nan),
        "Mean_Monthly_Equivalent_Return": primary_metrics.get("Mean_Monthly_Equivalent_Return", np.nan),
        "Realized_Monthly_Compound_Return": primary_metrics.get("Realized_Monthly_Compound_Return", np.nan),
        "Ann_Return": primary_metrics.get("Ann_Return", np.nan),
        "Volatility": primary_metrics.get("Volatility", np.nan),
        "Sharpe": primary_metrics.get("Sharpe", np.nan),
        "Max_Drawdown": primary_metrics.get("Max_Drawdown", np.nan),
        "Hit_Rate": primary_metrics.get("Hit_Rate", np.nan),
        "Turnover": primary_metrics.get("Turnover", np.nan),
        "Portfolio_Months": primary_metrics.get("Months", np.nan),

        # Kompletterande portföljmått:
        # long-only topp 10 %
        "LongOnly_10pct_Mean_Period_Return": long_only_metrics.get("Mean_Period_Return", np.nan),
        "LongOnly_10pct_Mean_Monthly_Equivalent_Return": long_only_metrics.get("Mean_Monthly_Equivalent_Return", np.nan),
        "LongOnly_10pct_Realized_Monthly_Compound_Return": long_only_metrics.get("Realized_Monthly_Compound_Return", np.nan),
        "LongOnly_10pct_Ann_Return": long_only_metrics.get("Ann_Return", np.nan),
        "LongOnly_10pct_Volatility": long_only_metrics.get("Volatility", np.nan),
        "LongOnly_10pct_Sharpe": long_only_metrics.get("Sharpe", np.nan),
        "LongOnly_10pct_Max_Drawdown": long_only_metrics.get("Max_Drawdown", np.nan),
        "LongOnly_10pct_Hit_Rate": long_only_metrics.get("Hit_Rate", np.nan),
        "LongOnly_10pct_Turnover": long_only_metrics.get("Turnover", np.nan),
        "LongOnly_10pct_Portfolio_Months": long_only_metrics.get("Months", np.nan),

        # Robusthetsmått:
        # top/bottom 10 long-short endast om N > 500
        "Robust_LS_Top10_Mean_Period_Return": robust_metrics.get("Mean_Period_Return", np.nan),
        "Robust_LS_Top10_Mean_Monthly_Equivalent_Return": robust_metrics.get("Mean_Monthly_Equivalent_Return", np.nan),
        "Robust_LS_Top10_Realized_Monthly_Compound_Return": robust_metrics.get("Realized_Monthly_Compound_Return", np.nan),
        "Robust_LS_Top10_Ann_Return": robust_metrics.get("Ann_Return", np.nan),
        "Robust_LS_Top10_Volatility": robust_metrics.get("Volatility", np.nan),
        "Robust_LS_Top10_Sharpe": robust_metrics.get("Sharpe", np.nan),
        "Robust_LS_Top10_Max_Drawdown": robust_metrics.get("Max_Drawdown", np.nan),
        "Robust_LS_Top10_Hit_Rate": robust_metrics.get("Hit_Rate", np.nan),
        "Robust_LS_Top10_Turnover": robust_metrics.get("Turnover", np.nan),
        "Robust_LS_Top10_Portfolio_Months": robust_metrics.get("Months", np.nan),
    }

    return row

def validate_model(
    model,
    X_val,
    y_val_price,
    y_val_return,
    meta_val,
    dt_months,
    model_name="Model",
    k=None,
    top_n=10,
    bottom_n=10,
    y_portfolio_return=None
):
    """
    Kör full validering för en tränad modell.

    Förutsätter att meta_val innehåller prediktionsmetadata och att
    y_val_return är faktisk framtida avkastning i decimalform för samma horisont som dt_months.

    Returns:
        eval_df, portfolio_df, results_row
    """
    y_pred_price = model.predict(X_val)

    if "prc_t" not in meta_val.columns:
        raise ValueError("meta_val must contain 'prc_t' to derive predicted returns in validate_model().")

    prc_t = np.asarray(meta_val["prc_t"], dtype=float)
    y_pred_return = (np.asarray(y_pred_price, dtype=float) - prc_t) / prc_t

    eval_df = build_eval_df(
        y_true_price=y_val_price,
        y_pred_price=y_pred_price,
        y_true_return=y_val_return,
        y_pred_return=y_pred_return,
        meta_val=meta_val,
        y_portfolio_return=y_portfolio_return
    )

    reg_metrics = compute_regression_metrics(
        y_true=eval_df["ret_true"],
        y_pred=eval_df["ret_pred"],
        k=k
    )

    ic_metrics = compute_ic_metrics(eval_df)

    portfolio_df = build_portfolio_returns(
        eval_df,
        dt_months=dt_months,
        quantile=0.10,
        min_universe_size=30,
        robust_universe_threshold=500,
        robust_n=10
    )

    turnover_values = compute_turnover(
        eval_df,
        dt_months=dt_months,
        quantile=0.10,
        min_universe_size=30,
        robust_universe_threshold=500,
        robust_n=10
    )

    portfolio_metrics = compute_all_portfolio_metrics(
        portfolio_df=portfolio_df,
        dt_months=dt_months,
        turnover_values=turnover_values
    )

    results_row = make_validation_row(
        model_name=model_name,
        reg_metrics=reg_metrics,
        ic_metrics=ic_metrics,
        portfolio_metrics=portfolio_metrics
    )

    return eval_df, portfolio_df, results_row


def run_all_validation(
    y_true_price,
    y_pred_price,
    y_true_return,
    y_pred_return,
    meta_val,
    dt_months,
    k=None,
    top_n=10,
    bottom_n=10,
    model_name="Model",
    y_portfolio_return=None
):
    """
    Kör hela valideringspipen när true/pred redan finns framräknade.

    Args:
        y_true_price: faktiska framtida priser
        y_pred_price: predikterade framtida priser
        y_true_return: faktiska framtida returns i decimalform
        y_pred_return: predikterade framtida returns i decimalform
        meta_val: metadata per observation
        dt_months: prediktionshorisont i månader
    """
    if len(y_true_price) != len(y_pred_price) or len(y_true_price) != len(meta_val):
        raise ValueError("Input lengths must match.")

    if len(y_true_return) != len(y_pred_return) or len(y_true_return) != len(y_true_price):
        raise ValueError("Return lengths must match price lengths.")

    eval_df = build_eval_df(
        y_true_price=y_true_price,
        y_pred_price=y_pred_price,
        y_true_return=y_true_return,
        y_pred_return=y_pred_return,
        meta_val=meta_val,
        y_portfolio_return=y_portfolio_return
    )

    reg_metrics = compute_regression_metrics(
        y_true=eval_df["ret_true"],
        y_pred=eval_df["ret_pred"],
        k=k
    )

    ic_metrics = compute_ic_metrics(eval_df)

    portfolio_df = build_portfolio_returns(
        eval_df,
        dt_months=dt_months,
        quantile=0.10,
        min_universe_size=30,
        robust_universe_threshold=500,
        robust_n=10
    )

    turnover_values = compute_turnover(
        eval_df,
        dt_months=dt_months,
        quantile=0.10,
        min_universe_size=30,
        robust_universe_threshold=500,
        robust_n=10
    )

    portfolio_metrics = compute_all_portfolio_metrics(
        portfolio_df=portfolio_df,
        dt_months=dt_months,
        turnover_values=turnover_values
    )

    results_row = make_validation_row(
        model_name=model_name,
        reg_metrics=reg_metrics,
        ic_metrics=ic_metrics,
        portfolio_metrics=portfolio_metrics
    )

    return {
        "eval_df": eval_df,
        "portfolio_df": portfolio_df,
        "regression_metrics": reg_metrics,
        "ic_metrics": ic_metrics,
        "portfolio_metrics": portfolio_metrics,
        "turnover_values": turnover_values,
        "results_row": results_row
    }


def extract_regression_table(results_df):
    cols = ["Model", "MSE", "RMSE", "MAE", "R2", "Adj_R2"]
    return results_df[cols].copy()


def extract_ic_table(results_df):
    cols = ["Model", "Mean_IC", "IC_Std", "IC_IR", "Pct_Positive_IC", "IC_Months"]
    return results_df[cols].copy()


def extract_portfolio_table(results_df):
    cols = [
        "Model",

        # Huvudmått: primär long-short topp/botten 10 %
        "Mean_Period_Return",
        "Mean_Monthly_Equivalent_Return",
        "Realized_Monthly_Compound_Return",
        "Ann_Return",
        "Volatility",
        "Sharpe",
        "Max_Drawdown",
        "Hit_Rate",
        "Turnover",
        "Portfolio_Months",

        # Kompletterande mått: long-only topp 10 %
        "LongOnly_10pct_Mean_Period_Return",
        "LongOnly_10pct_Mean_Monthly_Equivalent_Return",
        "LongOnly_10pct_Realized_Monthly_Compound_Return",
        "LongOnly_10pct_Ann_Return",
        "LongOnly_10pct_Volatility",
        "LongOnly_10pct_Sharpe",
        "LongOnly_10pct_Max_Drawdown",
        "LongOnly_10pct_Hit_Rate",
        "LongOnly_10pct_Turnover",
        "LongOnly_10pct_Portfolio_Months",

        # Robusthetsmått: top/bottom 10 om N > 500
        "Robust_LS_Top10_Mean_Period_Return",
        "Robust_LS_Top10_Mean_Monthly_Equivalent_Return",
        "Robust_LS_Top10_Realized_Monthly_Compound_Return",
        "Robust_LS_Top10_Ann_Return",
        "Robust_LS_Top10_Volatility",
        "Robust_LS_Top10_Sharpe",
        "Robust_LS_Top10_Max_Drawdown",
        "Robust_LS_Top10_Hit_Rate",
        "Robust_LS_Top10_Turnover",
        "Robust_LS_Top10_Portfolio_Months"
    ]

    existing_cols = [col for col in cols if col in results_df.columns]
    return results_df[existing_cols].copy()
