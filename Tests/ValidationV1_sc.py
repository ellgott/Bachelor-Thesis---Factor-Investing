import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr

def build_eval_df(y_true_price, y_pred_price, y_true_return, y_pred_return, meta_val):

    if isinstance(meta_val, list):
        meta_val = pd.DataFrame(meta_val)
    else:
        meta_val = meta_val.copy()

    eval_df = meta_val.copy()

    eval_df["y_true_price"] = np.asarray(y_true_price, dtype=float)
    eval_df["y_pred_price"] = np.asarray(y_pred_price, dtype=float)

    eval_df["ret_true"] = y_true_return
    eval_df["ret_pred"] = y_pred_return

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



def build_portfolio_returns(eval_df, top_n=10, bottom_n=10, dt_months=1):
    """
    Bygger portföljreturer baserat på predikterad avkastning.

    Portföljen rekonstrueras endast var dt_months:e månad.
    Exempel:
        dt_months = 1  -> rekonstruktion varje månad
        dt_months = 3  -> rekonstruktion var tredje månad
        dt_months = 6  -> rekonstruktion var sjätte månad
        dt_months = 12 -> rekonstruktion en gång per år

    Long: top_n aktier med högst ret_pred
    Short: bottom_n aktier med lägst ret_pred

    Args:
        eval_df: DataFrame från build_eval_df()
        top_n: antal long-positioner
        bottom_n: antal short-positioner
        dt_months: prediktionshorisont och hållperiod i månader

    Returns:
        pd.DataFrame med portföljreturer för rekonstruktionsmånaderna
    """
    if dt_months <= 0:
        raise ValueError("dt_months must be > 0.")

    df = eval_df.copy()

    required_cols = ["date_t", "ret_pred", "ret_true"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"eval_df must contain '{col}'.")

    df["date_t"] = pd.to_datetime(df["date_t"])
    df["year_month"] = df["date_t"].dt.to_period("M")

    # Sortera månader kronologiskt
    all_months = sorted(df["year_month"].dropna().unique())

    # Välj endast var dt_months:e månad som rekonstruktionsmånad
    rebalance_months = all_months[::dt_months]

    rows = []

    for ym in rebalance_months:
        group = df[df["year_month"] == ym].copy()
        group = group.dropna(subset=["ret_pred", "ret_true"])

        if len(group) < max(top_n, bottom_n):
            continue

        group = group.sort_values("ret_pred", ascending=False)

        long_leg = group.head(top_n)
        short_leg = group.tail(bottom_n)

        long_ret = long_leg["ret_true"].mean()
        short_ret = short_leg["ret_true"].mean()
        long_short_ret = long_ret - short_ret

        rows.append({
            "year_month": ym,
            "long_ret": long_ret,
            "short_ret": short_ret,
            "long_short_ret": long_short_ret,
            "n_long": len(long_leg),
            "n_short": len(short_leg)
        })

    portfolio_df = pd.DataFrame(rows)

    if len(portfolio_df) == 0:
        return portfolio_df

    portfolio_df["year_month"] = portfolio_df["year_month"].astype(str)

    return portfolio_df




def compute_turnover(eval_df, top_n=10, bottom_n=10, dt_months=1):
    """
    Beräknar turnover mellan rekonstruktionstillfällen.

    Portföljen rekonstrueras endast var dt_months:e månad.
    Turnover jämför därför innehaven mellan t och t + dt_months,
    inte mellan varje kalendermånad.

    Args:
        eval_df: DataFrame från build_eval_df()
        top_n: antal long-positioner
        bottom_n: antal short-positioner
        dt_months: prediktionshorisont och hållperiod i månader

    Returns:
        float
    """
    if dt_months <= 0:
        raise ValueError("dt_months must be > 0.")

    df = eval_df.copy()

    if "company" not in df.columns:
        return np.nan

    df["date_t"] = pd.to_datetime(df["date_t"])
    df["year_month"] = df["date_t"].dt.to_period("M")

    all_months = sorted(df["year_month"].dropna().unique())
    rebalance_months = all_months[::dt_months]

    monthly_positions = []

    for ym in rebalance_months:
        group = df[df["year_month"] == ym].copy()
        group = group.dropna(subset=["ret_pred"])

        if len(group) < max(top_n, bottom_n):
            continue

        group = group.sort_values("ret_pred", ascending=False)

        long_names = set(group.head(top_n)["company"])
        short_names = set(group.tail(bottom_n)["company"])

        monthly_positions.append({
            "year_month": ym,
            "long_set": long_names,
            "short_set": short_names
        })

    if len(monthly_positions) < 2:
        return np.nan

    turnovers = []

    for prev, curr in zip(monthly_positions[:-1], monthly_positions[1:]):
        long_overlap = len(prev["long_set"].intersection(curr["long_set"]))
        short_overlap = len(prev["short_set"].intersection(curr["short_set"]))

        long_turn = 1 - (long_overlap / top_n if top_n > 0 else 0)
        short_turn = 1 - (short_overlap / bottom_n if bottom_n > 0 else 0)

        avg_turn = (long_turn + short_turn) / 2
        turnovers.append(avg_turn)

    return float(np.mean(turnovers)) if len(turnovers) > 0 else np.nan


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


def make_validation_row(model_name, reg_metrics, ic_metrics, portfolio_metrics):
    """
    Slår ihop alla metrics till en rad för resultattabell.
    """
    return {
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

        # Portfolio metrics
        "Mean_Period_Return": portfolio_metrics.get("Mean_Period_Return", np.nan),
        "Mean_Monthly_Equivalent_Return": portfolio_metrics.get("Mean_Monthly_Equivalent_Return", np.nan),
        "Realized_Monthly_Compound_Return": portfolio_metrics.get("Realized_Monthly_Compound_Return", np.nan),
        "Ann_Return": portfolio_metrics.get("Ann_Return", np.nan),
        "Volatility": portfolio_metrics.get("Volatility", np.nan),
        "Sharpe": portfolio_metrics.get("Sharpe", np.nan),
        "Max_Drawdown": portfolio_metrics.get("Max_Drawdown", np.nan),
        "Hit_Rate": portfolio_metrics.get("Hit_Rate", np.nan),
        "Turnover": portfolio_metrics.get("Turnover", np.nan),
        "Portfolio_Months": portfolio_metrics.get("Months", np.nan)
    }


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
    bottom_n=10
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
        meta_val=meta_val
    )

    reg_metrics = compute_regression_metrics(
        y_true=eval_df["y_true_price"],
        y_pred=eval_df["y_pred_price"],
        k=k
    )

    ic_metrics = compute_ic_metrics(eval_df)

    portfolio_df = build_portfolio_returns(
        eval_df,
        top_n=top_n,
        bottom_n=bottom_n,
        dt_months=dt_months
    )

    turnover_val = compute_turnover(
        eval_df,
        top_n=top_n,
        bottom_n=bottom_n,
        dt_months=dt_months
    )

    portfolio_metrics = compute_portfolio_metrics(
        portfolio_df,
        return_col="long_short_ret",
        dt_months=dt_months,
        turnover=turnover_val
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
    bottom_n=10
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
        meta_val=meta_val
    )

    reg_metrics = compute_regression_metrics(
        y_true=eval_df["ret_true"],
        y_pred=eval_df["ret_pred"],
        k=k
    )

    ic_metrics = compute_ic_metrics(eval_df)

    portfolio_df = build_portfolio_returns(
        eval_df,
        top_n=top_n,
        bottom_n=bottom_n,
        dt_months=dt_months
    )

    turnover_val = compute_turnover(
        eval_df,
        top_n=top_n,
        bottom_n=bottom_n,
        dt_months=dt_months
    )

    portfolio_metrics = compute_portfolio_metrics(
        portfolio_df,
        return_col="long_short_ret",
        dt_months=dt_months,
        turnover=turnover_val
    )

    return {
        "eval_df": eval_df,
        "portfolio_df": portfolio_df,
        "regression_metrics": reg_metrics,
        "ic_metrics": ic_metrics,
        "portfolio_metrics": portfolio_metrics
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
        "Mean_Period_Return",
        "Mean_Monthly_Equivalent_Return",
        "Realized_Monthly_Compound_Return",
        "Ann_Return",
        "Volatility",
        "Sharpe",
        "Max_Drawdown",
        "Hit_Rate",
        "Turnover",
        "Portfolio_Months"
    ]
    return results_df[cols].copy()

    
