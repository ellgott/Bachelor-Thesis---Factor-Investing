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
    #inflation_yoy = 'inflation_yoy'
    #rate_change = 'rate_change'
    #term_spread = 'term_spread'
    #credit_spread = 'credit_spread'
    #ip_grpwth_yoy = 'ip_growth_yoy'
    #unemployment_change = 'unemployment_change'
    #VIX = 'VIX'
    #VVIX = 'VVIX'
    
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
    #z_inflation_yoy = 'z_inflation_yoy'
    #z_rate_change = 'z_rate_change'
    #z_term_spread = 'z_term_spread'
    #z_credit_spread = 'z_credit_spread'
    #z_ip_growth_yoy = 'z_ip_growth_yoy'
    #z_unemployment_change = 'z_unemployment_change'
    #z_VIX = 'z_VIX'
    #z_VVIX = 'z_VVIX'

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


class Groups_Tom_with_VIX(Enum):
    LOG_MCAP = ("z_LOG_MCAP", None)
    REV1 = ("z_REV1", None)
    TURNOVER = ("z_TURNOVER", None)

    VALUE_VIX = (
        ["z_BM", "z_EP", "z_CFP"],
        lambda df: ((df["z_BM"] + df["z_EP"] + df["z_CFP"]) / 3)
    )

    MOMENTUM_VIX = (
        ["z_MOM12_1", "z_MOM6_1"],
        lambda df: ((df["z_MOM12_1"] + df["z_MOM6_1"]) / 2)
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
        lambda df: ((-df["z_LEVERAGE"] + df["z_SOLIDITY"]
                    - df["z_VOL12"] - df["z_MARKNADSRISK"]
                    - df["z_FORETAGSRISK"]) / 5)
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
    

class Sentiment_factors(str, Enum):
    inflation_yoy = 'inflation_yoy'
    rate_change = 'rate_change'
    term_spread = 'term_spread'
    credit_spread = 'credit_spread'
    ip_growth_yoy = 'ip_growth_yoy'
    unemployment_change = 'unemployment_change'
    VIX = 'VIX'
    VVIX = 'VVIX'
    VVIX_VIX = 'VVIX_VIX'

    @classmethod
    def all(cls):
        return list(cls)
    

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

