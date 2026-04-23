from enum import Enum

class regressionType(Enum):
    Ridge = "ridge"
    OLS = "ols"
    Lasso = "lasso"
    ElasticNet = "elasticnet"
    NeuralNetwork = "Neural Network"
    BayesianRidge = 'Bayesian Ridge'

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

# ------------------------------------------------------------------
# Parametrar utan z-variabler
# ------------------------------------------------------------------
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
    #SIC2 = 'SIC2'
    inflation_yoy = 'inflation_yoy'
    rate_change = 'rate_change'
    term_spread = 'term_spread'
    credit_spread = 'credit_spread'
    ip_grpwth_yoy = 'ip_growth_yoy'
    unemployment_change = 'unemployment_change'
    VIX = 'VIX'
    VVIX = 'VVIX'
    VVIX_VIX = 'VVIX_VIX'
    
    @classmethod
    def all(cls):
        return list(cls)
    

# ------------------------------------------------------------------
# Z-parametrar
# ------------------------------------------------------------------
class z_parametrar(str, Enum):
    #SIC2 = 'SIC2'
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
    z_inflation_yoy = 'z_inflation_yoy'
    z_rate_change = 'z_rate_change'
    z_term_spread = 'z_term_spread'
    z_credit_spread = 'z_credit_spread'
    z_ip_growth_yoy = 'z_ip_growth_yoy'
    z_unemployment_change = 'z_unemployment_change'
    z_VIX = 'z_VIX'
    z_VVIX = 'z_VVIX'
    z_VVIX_VIX = 'z_VVIX_VIX'

    @classmethod
    def all(cls):
        return list(cls)

# ------------------------------------------------------------------
# Grupper av parametrar
# ------------------------------------------------------------------
class Groups(Enum):
    z_BM = ("z_BM", None)
    z_EP = ("z_EP", None)
    z_CFP = ("z_CFP", None)
    z_LOG_MCAP = ("z_LOG_MCAP", None)
    z_REV1 = ("z_REV1", None)
    z_VOL12 = ("z_VOL12", None)
    z_TURNOVER = ("z_TURNOVER", None)
    z_credit_spread = ("z_credit_spread", None)
    z_rate_change = ("z_rate_change", None)
    z_inflation_yoy = ("z_inflation_yoy", None)
    z_term_spread = ("z_term_spread", None)
    SIC2 = ("SIC2", None)

    profitability = (["z_ROA", "z_OP"], lambda df: (df["z_ROA"] + df["z_OP"]) / 2 )
    momentum = (["z_MOM12_1", "z_MOM6_1"], lambda df: (df["z_MOM12_1"] + df["z_MOM6_1"]) / 2)
    financial_health = (["z_SOLIDITY", "z_LEVERAGE"], lambda df: (df["z_SOLIDITY"] - df["z_LEVERAGE"]) / 2)
    macro_growth = (["z_ip_growth_yoy", "z_unemployment_change"], lambda df: (df["z_ip_growth_yoy"] - df["z_unemployment_change"]) / 2)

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
        lambda df: (df["z_ROA"] + df["z_ROE"] + df["z_OP"]
                    + df["z_GP"] + df["z_MARGIN"]) / 5
    )

    GROWTH = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC"],
        lambda df: (df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"]
                    + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4
    )

    RISK = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK"],
        lambda df: (-df["z_LEVERAGE"] + df["z_SOLIDITY"]
                    - df["z_VOL12"] - df["z_MARKNADSRISK"]
                    - df["z_FORETAGSRISK"]) / 5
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


class Groups_Tom_with_AllSignals(Enum):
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
        lambda df: (df["z_ROA"] + df["z_ROE"] + df["z_OP"]
                    + df["z_GP"] + df["z_MARGIN"]) / 5
    )

    GROWTH = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC"],
        lambda df: (df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"]
                    + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4
    )

    RISK = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK"],
        lambda df: (-df["z_LEVERAGE"] + df["z_SOLIDITY"]
                    - df["z_VOL12"] - df["z_MARKNADSRISK"]
                    - df["z_FORETAGSRISK"]) / 5
    )

    # =========================
    # VALUE × signals
    # =========================
    VALUE_VIX = (
        ["z_BM", "z_EP", "z_CFP", "z_VIX"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_VIX"]
    )
    VALUE_VVIX = (
        ["z_BM", "z_EP", "z_CFP", "z_VVIX"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_VVIX"]
    )
    VALUE_VVIX_VIX = (
        ["z_BM", "z_EP", "z_CFP", "z_VVIX_VIX"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_VVIX_VIX"]
    )
    VALUE_credit_spread = (
        ["z_BM", "z_EP", "z_CFP", "z_credit_spread"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_credit_spread"]
    )
    VALUE_term_spread = (
        ["z_BM", "z_EP", "z_CFP", "z_term_spread"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_term_spread"]
    )
    VALUE_inflation_yoy = (
        ["z_BM", "z_EP", "z_CFP", "z_inflation_yoy"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_inflation_yoy"]
    )
    VALUE_rate_change = (
        ["z_BM", "z_EP", "z_CFP", "z_rate_change"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_rate_change"]
    )
    VALUE_ip_growth_yoy = (
        ["z_BM", "z_EP", "z_CFP", "z_ip_growth_yoy"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_ip_growth_yoy"]
    )
    VALUE_unemployment_change = (
        ["z_BM", "z_EP", "z_CFP", "z_unemployment_change"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3) * df["z_unemployment_change"]
    )

    # =========================
    # MOMENTUM × signals
    # =========================
    MOMENTUM_VIX = (
        ["z_MOM12_1", "z_MOM6_1", "z_VIX"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_VIX"]
    )
    MOMENTUM_VVIX = (
        ["z_MOM12_1", "z_MOM6_1", "z_VVIX"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_VVIX"]
    )
    MOMENTUM_VVIX_VIX = (
        ["z_MOM12_1", "z_MOM6_1", "z_VVIX_VIX"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_VVIX_VIX"]
    )
    MOMENTUM_credit_spread = (
        ["z_MOM12_1", "z_MOM6_1", "z_credit_spread"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_credit_spread"]
    )
    MOMENTUM_term_spread = (
        ["z_MOM12_1", "z_MOM6_1", "z_term_spread"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_term_spread"]
    )
    MOMENTUM_inflation_yoy = (
        ["z_MOM12_1", "z_MOM6_1", "z_inflation_yoy"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_inflation_yoy"]
    )
    MOMENTUM_rate_change = (
        ["z_MOM12_1", "z_MOM6_1", "z_rate_change"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_rate_change"]
    )
    MOMENTUM_ip_growth_yoy = (
        ["z_MOM12_1", "z_MOM6_1", "z_ip_growth_yoy"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_ip_growth_yoy"]
    )
    MOMENTUM_unemployment_change = (
        ["z_MOM12_1", "z_MOM6_1", "z_unemployment_change"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2) * df["z_unemployment_change"]
    )

    # =========================
    # QUALITY × signals
    # =========================
    QUALITY_VIX = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_VIX"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_VIX"]
    )
    QUALITY_VVIX = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_VVIX"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_VVIX"]
    )
    QUALITY_VVIX_VIX = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_VVIX_VIX"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_VVIX_VIX"]
    )
    QUALITY_credit_spread = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_credit_spread"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_credit_spread"]
    )
    QUALITY_term_spread = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_term_spread"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_term_spread"]
    )
    QUALITY_inflation_yoy = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_inflation_yoy"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_inflation_yoy"]
    )
    QUALITY_rate_change = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_rate_change"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_rate_change"]
    )
    QUALITY_ip_growth_yoy = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_ip_growth_yoy"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_ip_growth_yoy"]
    )
    QUALITY_unemployment_change = (
        ["z_ROA", "z_ROE", "z_OP", "z_GP", "z_MARGIN", "z_unemployment_change"],
        lambda df: ((df["z_ROA"] + df["z_ROE"] + df["z_OP"] + df["z_GP"] + df["z_MARGIN"]) / 5) * df["z_unemployment_change"]
    )

    # =========================
    # GROWTH × signals
    # =========================
    GROWTH_VIX = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_VIX"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_VIX"]
    )
    GROWTH_VVIX = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_VVIX"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_VVIX"]
    )
    GROWTH_VVIX_VIX = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_VVIX_VIX"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_VVIX_VIX"]
    )
    GROWTH_credit_spread = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_credit_spread"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_credit_spread"]
    )
    GROWTH_term_spread = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_term_spread"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_term_spread"]
    )
    GROWTH_inflation_yoy = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_inflation_yoy"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_inflation_yoy"]
    )
    GROWTH_rate_change = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_rate_change"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_rate_change"]
    )
    GROWTH_ip_growth_yoy = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_ip_growth_yoy"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_ip_growth_yoy"]
    )
    GROWTH_unemployment_change = (
        ["z_ASSET_GROWTH", "z_SALES_GROWTH_YOY", "z_GROWTH", "z_CAPALLOC", "z_unemployment_change"],
        lambda df: ((df["z_ASSET_GROWTH"] + df["z_SALES_GROWTH_YOY"] + df["z_GROWTH"] - df["z_CAPALLOC"]) / 4) * df["z_unemployment_change"]
    )

    # =========================
    # RISK × signals
    # =========================
    RISK_VIX = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_VIX"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_VIX"]
    )
    RISK_VVIX = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_VVIX"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_VVIX"]
    )
    RISK_VVIX_VIX = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_VVIX_VIX"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_VVIX_VIX"]
    )
    RISK_credit_spread = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_credit_spread"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_credit_spread"]
    )
    RISK_term_spread = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_term_spread"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_term_spread"]
    )
    RISK_inflation_yoy = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_inflation_yoy"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_inflation_yoy"]
    )
    RISK_rate_change = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_rate_change"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_rate_change"]
    )
    RISK_ip_growth_yoy = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_ip_growth_yoy"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_ip_growth_yoy"]
    )
    RISK_unemployment_change = (
        ["z_LEVERAGE", "z_SOLIDITY", "z_VOL12", "z_MARKNADSRISK", "z_FORETAGSRISK", "z_unemployment_change"],
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"] - df["z_VOL12"]
                     - df["z_MARKNADSRISK"] - df["z_FORETAGSRISK"]) / 5) * df["z_unemployment_change"]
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
    

class Identifiers(Enum):
    PERMNO = 'PERMNO'
    date = 'date'
    NCUSIP = 'NCUSIP'
    TICKER = 'TICKER'
    CUSIP = 'CUSIP'
    datadate = 'datadate'
    cusip = 'cusip'
    datafqtr = 'datafqtr'

# SENTIMENT
class Sentiment(Enum):
    VIX = 'VIX'                # Implied vol of S&P 500 options
    VVIX = 'VVIX'              # Volatility of VIX (vol-of-vol)
    FG = 'FG'                  # CNN Fear & Greed Index (0-100)
    VVIX_VIX = 'VVIX_VIX'     # VVIX/VIX ratio (regime instability)

# ------------------------------------------------------------------
# Testgrupper
# ------------------------------------------------------------------

