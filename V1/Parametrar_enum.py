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
# Alla parametrar
# ------------------------------------------------------------------
class Parametrar(str, Enum):
    EXCHCD = 'EXCHCD'
    PRC = 'PRC'
    VOL = 'VOL'
    RET = 'RET'
    CFACSHR = 'CFACSHR'
    #costat = 'costat'
    atq = 'atq'
    ceqq = 'ceqq'
    cheq = 'cheq'
    cogsq = 'cogsq'
    dlcq = 'dlcq'
    dlttq = 'dlttq'
    lseq = 'lseq'
    ltq = 'ltq'
    oiadpq = 'oiadpq'
    oibdpq = 'oibdpq'
    piq = 'piq'
    ppentq = 'ppentq'
    revtq = 'revtq'
    saleq = 'saleq'
    seqq = 'seqq'
    xsgaq = 'xsgaq'
    capxy = 'capxy'
    oancfy = 'oancfy'
    mkvaltq = 'mkvaltq'
    BM = 'BM'
    LOG_MCAP = 'LOG_MCAP'
    ROA = 'ROA'
    ROE = 'ROE'
    OP = 'OP'
    GP = 'GP'
    ASSET_GROWTH = 'ASSET_GROWTH'
    SALES_GROWTH_YOY = 'SALES_GROWTH_YOY'
    SOLIDITY = 'SOLIDITY'
    LEVERAGE = 'LEVERAGE'
    MOM12_1 = 'MOM12_1'
    MOM6_1 = 'MOM6_1'
    REV1 = 'REV1'
    VOL12 = 'VOL12'
    TURNOVER = 'TURNOVER'
    EP = 'EP'
    CFP = 'CFP'
    inflation_yoy = 'inflation_yoy'
    rate_change = 'rate_change'
    term_spread = 'term_spread'
    credit_spread = 'credit_spread'
    ip_grpwth_yoy = 'ip_growth_yoy'
    unemployment_change = 'unemployment_change'
    SIC2 = 'SIC2'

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

