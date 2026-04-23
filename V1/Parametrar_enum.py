from enum import Enum
import numpy as np
import pandas as pd


# ==========================================================
# Regression types
# ==========================================================
class regressionType(Enum):
    Ridge = "ridge"
    OLS = "ols"
    Lasso = "lasso"
    ElasticNet = "elasticnet"
    NeuralNetwork = "neuralnetwork"
    BayesianRidge = "bayesianridge"

    def run(self, model, layers=(10,)):
        if self == regressionType.Ridge:
            return model._runRidge()
        elif self == regressionType.OLS:
            return model._runOLS()
        elif self == regressionType.Lasso:
            return model._runLasso()
        elif self == regressionType.ElasticNet:
            return model._runElasticNet()
        elif self == regressionType.NeuralNetwork:
            return model._runNeuralNetwork(layers)
        elif self == regressionType.BayesianRidge:
            return model._runBayesianRidge()


# ==========================================================
# Raw parameters
# ==========================================================
class Parametrar(str, Enum):
    BM = 'BM'
    EP = 'EP'
    CFP = 'CFP'
    MOM12_1 = 'MOM12_1'
    MOM6_1 = 'MOM6_1'
    ROA = 'ROA'
    ROE = 'ROE'
    OP = 'OP'
    GP = 'GP'
    MARGIN = 'MARGIN'
    LOG_MCAP = 'LOG_MCAP'
    ASSET_GROWTH = 'ASSET_GROWTH'
    SALES_GROWTH_YOY = 'SALES_GROWTH_YOY'
    GROWTH = 'GROWTH'
    CAPALLOC = 'CAPALLOC'
    REV1 = 'REV1'
    TURNOVER = 'TURNOVER'
    LEVERAGE = 'LEVERAGE'
    SOLIDITY = 'SOLIDITY'
    VOL12 = 'VOL12'
    MARKNADSRISK = 'MARKNADSRISK'
    FORETAGSRISK = 'FORETAGSRISK'


    # SIC2 = 'SIC2'
    # inflation_yoy = 'inflation_yoy'
    # rate_change = 'rate_change'
    # term_spread = 'term_spread'
    # credit_spread = 'credit_spread'
    # ip_growth_yoy = 'ip_growth_yoy'
    # unemployment_change = 'unemployment_change'
    # VIX = 'VIX'
    # VVIX = 'VVIX'
    # VVIX_VIX = 'VVIX_VIX'

    @classmethod
    def all(cls):
        return list(cls)


# ==========================================================
# Z-parameters
# ==========================================================
class z_parametrar(str, Enum):
    z_BM = 'z_BM'
    z_EP = 'z_EP'
    z_CFP = 'z_CFP'
    z_MOM12_1 = 'z_MOM12_1'
    z_MOM6_1 = 'z_MOM6_1'
    z_ROA = 'z_ROA'
    z_ROE = 'z_ROE'
    z_OP = 'z_OP'
    z_GP = 'z_GP'
    z_MARGIN = 'z_MARGIN'
    z_LOG_MCAP = 'z_LOG_MCAP'
    z_ASSET_GROWTH = 'z_ASSET_GROWTH'
    z_SALES_GROWTH_YOY = 'z_SALES_GROWTH_YOY'
    z_GROWTH = 'z_GROWTH'
    z_CAPALLOC = 'z_CAPALLOC'
    z_REV1 = 'z_REV1'
    z_TURNOVER = 'z_TURNOVER'
    z_LEVERAGE = 'z_LEVERAGE'
    z_SOLIDITY = 'z_SOLIDITY'
    z_VOL12 = 'z_VOL12'
    z_MARKNADSRISK = 'z_MARKNADSRISK'
    z_FORETAGSRISK = 'z_FORETAGSRISK'

    # z_SIC2 = 'z_SIC2'
    # z_inflation_yoy = 'z_inflation_yoy'
    # z_rate_change = 'z_rate_change'
    # z_term_spread = 'z_term_spread'
    # z_credit_spread = 'z_credit_spread'
    # z_ip_growth_yoy = 'z_ip_growth_yoy'
    # z_unemployment_change = 'z_unemployment_change'
    # z_VIX = 'z_VIX'
    # z_VVIX = 'z_VVIX'
    # z_VVIX_VIX = 'z_VVIX_VIX'

    @classmethod
    def all(cls):
        return list(cls)


# Gruppens

class Groups(Enum):
    z_BM = ("z_BM", None)
    z_EP = ("z_EP", None)
    z_CFP = ("z_CFP", None)
    z_LOG_MCAP = ("z_LOG_MCAP", None)
    z_REV1 = ("z_REV1", None)
    z_VOL12 = ("z_VOL12", None)
    z_TURNOVER = ("z_TURNOVER", None)

    profitability = (
        ["z_ROA", "z_OP"],
        lambda df: (df["z_ROA"] + df["z_OP"]) / 2
    )
    momentum = (
        ["z_MOM12_1", "z_MOM6_1"],
        lambda df: (df["z_MOM12_1"] + df["z_MOM6_1"]) / 2
    )
    financial_health = (
        ["z_SOLIDITY", "z_LEVERAGE"],
        lambda df: (df["z_SOLIDITY"] - df["z_LEVERAGE"]) / 2
    )

    def __init__(self, cols, func):
        self.cols = cols if isinstance(cols, list) else [cols]
        self.func = func

    def compute(self, df):
        if self.func is None:
            return df[self.cols[0]]
        return self.func(df)

    @property
    def is_group(self):
        return self.func is not None

    @classmethod
    def all(cls):
        return list(cls)

    @classmethod
    def raw(cls):
        return [x for x in cls if not x.is_group]

    @classmethod
    def grouped(cls):
        return [x for x in cls if x.is_group]

    @classmethod
    def all_names(cls):
        return [g.name for g in cls]

# Tom

class Groups_Tom(Enum):
    LOG_MCAP = ("z_LOG_MCAP", None)
    REV1 = ("z_REV1", None)
    TURNOVER = ("z_TURNOVER", None)

    VALUE = (
        ["z_BM", "z_EP", "z_CFP"],
        lambda df: (df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3
    )

    MOMENTUM = (
        ["z_MOM12_1", "z_MOM6_1"],
        lambda df: (df["z_MOM12_1"] + df["z_MOM6_1"]) / 2
    )

    QUALITY = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN"],
        lambda df: (
            df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]
        ) / 5
    )

    GROWTH = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC"],
        lambda df: (
            df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]
        ) / 4
    )

    RISK = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK"],
        lambda df: (
            -df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
            - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]
        ) / 5
    )

    def __init__(self, cols, func):
        self.cols = cols if isinstance(cols, list) else [cols]
        self.func = func

    def compute(self, df):
        if self.func is None:
            return df[self.cols[0]]
        return self.func(df)

    @property
    def is_group(self):
        return self.func is not None

    @classmethod
    def all(cls):
        return list(cls)

    @classmethod
    def raw(cls):
        return [x for x in cls if not x.is_group]

    @classmethod
    def grouped(cls):
        return [x for x in cls if x.is_group]

    @classmethod
    def all_names(cls):
        return [g.name for g in cls]


# ==========================================================
# Replacement for Groups_Tom_with_VIX
# This keeps the same grouped structure as Groups_Tom,
# but interactions are built programmatically with ALL signals.
# ==========================================================
class Groups_Tom_AllSignals(Enum):
    LOG_MCAP = ("z_LOG_MCAP", None)
    REV1 = ("z_REV1", None)
    TURNOVER = ("z_TURNOVER", None)

    VALUE = (
        ["z_BM", "z_EP", "z_CFP"],
        lambda df: (df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3
    )

    MOMENTUM = (
        ["z_MOM12_1", "z_MOM6_1"],
        lambda df: (df["z_MOM12_1"] + df["z_MOM6_1"]) / 2
    )

    QUALITY = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN"],
        lambda df: (
            df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]
        ) / 5
    )

    GROWTH = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC"],
        lambda df: (
            df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]
        ) / 4
    )

    RISK = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK"],
        lambda df: (
            -df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
            - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]
        ) / 5
    )

    def __init__(self, cols, func):
        self.cols = cols if isinstance(cols, list) else [cols]
        self.func = func

    def compute(self, df):
        if self.func is None:
            return df[self.cols[0]]
        return self.func(df)

    @property
    def is_group(self):
        return self.func is not None

    @classmethod
    def all(cls):
        return list(cls)

    @classmethod
    def raw(cls):
        return [x for x in cls if not x.is_group]

    @classmethod
    def grouped(cls):
        return [x for x in cls if x.is_group]

    @classmethod
    def all_names(cls):
        return [g.name for g in cls]


# ==========================================================
# Signals to interact with grouped factors
# ==========================================================
INTERACT_SIGNALS = [
    "VIX",
    "VVIX",
    "VVIX_VIX",
    "credit_spread",
    "term_spread",
    "inflation_yoy",
    "rate_change",
    "ip_growth_yoy",
    "unemployment_change",
]


# ==========================================================
# Helper functions
# ==========================================================
def build_group_columns(df, group_enum=Groups_Tom_AllSignals):
    """
    Build grouped columns from the chosen enum.

    Returns
    -------
    df : DataFrame
        Copy of df with group columns added
    group_cols : list[str]
        List of created group/raw group-level columns
    """
    df = df.copy()
    group_cols = []

    for group in group_enum:
        col_name = group.name
        df[col_name] = group.compute(df)
        group_cols.append(col_name)

    return df, group_cols


def build_group_signal_interactions(
    df,
    group_cols,
    signals=INTERACT_SIGNALS,
    date_col="date",
    use_time_standardization=True,
    prefix_signal_first=True,
):
    """
    Build all interactions between grouped columns and all macro/sentiment signals.

    Parameters
    ----------
    df : pd.DataFrame
    group_cols : list[str]
        Example: ['LOG_MCAP', 'REV1', 'TURNOVER', 'VALUE', 'MOMENTUM', ...]
    signals : list[str]
        Example: ['VIX', 'VVIX', 'VVIX_VIX', 'credit_spread', ...]
    date_col : str
    use_time_standardization : bool
        If True, standardize each signal over time using one value per month.
        This is the safest option when the same macro signal is repeated for all
        stocks in a month.
    prefix_signal_first : bool
        If True, names become signal_x_group
        If False, names become group_x_signal

    Returns
    -------
    df : pd.DataFrame
    interaction_cols : list[str]
    """
    df = df.copy()
    interaction_cols = []

    for signal in signals:
        if signal not in df.columns:
            continue

        sig_z = f"_zsig_{signal}"

        if use_time_standardization:
            monthly_signal = df.groupby(date_col)[signal].first().sort_index()
            mu = monthly_signal.mean()
            sigma = monthly_signal.std()

            if sigma is None or pd.isna(sigma) or sigma < 1e-12:
                continue

            signal_map = ((monthly_signal - mu) / sigma).to_dict()
            df[sig_z] = df[date_col].map(signal_map)
        else:
            grouped = df.groupby(date_col)[signal]
            df[sig_z] = (df[signal] - grouped.transform("mean")) / grouped.transform("std")
            df[sig_z] = df[sig_z].replace([np.inf, -np.inf], np.nan).fillna(0)

        for grp in group_cols:
            if prefix_signal_first:
                new_col = f"{signal}_x_{grp}"
            else:
                new_col = f"{grp}_x_{signal}"

            df[new_col] = df[grp] * df[sig_z]
            interaction_cols.append(new_col)

        df.drop(columns=[sig_z], inplace=True, errors="ignore")

    return df, interaction_cols


def build_group_model_matrix(
    df,
    group_enum=Groups_Tom_AllSignals,
    signals=INTERACT_SIGNALS,
    date_col="date",
    include_interactions=True,
    prefix_signal_first=True,
):
    """
    Convenience wrapper:
      1. build grouped columns
      2. optionally build all signal interactions
      3. return df and final parameter list

    Returns
    -------
    df : pd.DataFrame
    param_cols : list[str]
        group columns + interaction columns
    """
    df, group_cols = build_group_columns(df, group_enum=group_enum)

    if not include_interactions:
        return df, group_cols

    df, interaction_cols = build_group_signal_interactions(
        df=df,
        group_cols=group_cols,
        signals=signals,
        date_col=date_col,
        prefix_signal_first=prefix_signal_first,
    )

    return df, group_cols + interaction_cols
