from enum import Enum

class regressionType(Enum):
    Ridge = "ridge"
    OLS = "ols"
    Lasso = "lasso"
    ElasticNet = "elasticnet"
    NeuralNetwork = "Neural Network"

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

class Parameter(Enum):
    EXCHCD = 'EXCHCD'
    SICCD = 'SICCD'
    NCUSIP = 'NCUSIP'
    TICKER = 'TICKER'
    VOLATILITET = 'VOL'
    RET = 'RET'
    BID = 'BID'
    ASK = 'ASK'
    CFACPR = 'CFACPR'

# ------------------------------------------------------------------
# Alla parametrar
# ------------------------------------------------------------------
class Alla_parametrar(Enum):
    ASK = 'ASK'
    ASKHI = 'ASKHI'
    ASSET_GROWTH = 'ASSET_GROWTH'
    BID = 'BID'
    BM = 'BM'
    CFACPR = 'CFACPR'
    CFACSHR = 'CFACSHR'
    CFP = 'CFP'
    COMNAM = 'COMNAM'
    CUSIP = 'CUSIP'
    DLAMT = 'DLAMT'
    DLPDT = 'DLPDT'
    DLPRC = 'DLPRC'
    DLRET = 'DLRET'
    DLSTCD = 'DLSTCD'
    EP = 'EP'
    EXCHCD = 'EXCHCD'
    GP = 'GP'
    LEVERAGE = 'LEVERAGE'
    LOG_MCAP = 'LOG_MCAP'
    MOM12_1 = 'MOM12_1'
    MOM6_1 = 'MOM6_1'
    NAICS = 'NAICS'
    NCUSIP = 'NCUSIP'
    OP = 'OP'
    PERMCO = 'PERMCO'
    PRC = 'PRC'
    RET = 'RET'
    RETX = 'RETX'
    REV1 = 'REV1'
    ROA = 'ROA'
    SALES_GROWTH_YOY = 'SALES_GROWTH_YOY'
    SHRCD = 'SHRCD'
    SICCD = 'SICCD'
    SOLIDITY = 'SOLIDITY'
    SPREAD = 'SPREAD'
    TICKER = 'TICKER'
    TURNOVER = 'TURNOVER'
    VOLATILITET = 'VOL'
    VOL12 = 'VOL12'
    atq = 'atq'
    capxy = 'capxy'
    ceqq = 'ceqq'
    cheq = 'cheq'
    cogsq = 'cogsq'
    conm = 'conm'
    consol = 'consol'
    costat = 'costat'
    credit_spread = 'credit_spread'
    curcdq = 'curcdq'
    datacqtr = 'datacqtr'
    datafmt = 'datafmt'
    datafqtr = 'datafqtr'
    date = 'date'
    dlcq = 'dlcq'
    dlttq = 'dlttq'
    indfmt = 'indfmt'
    inflation_yoy = 'inflation_yoy'
    ip_growth_yoy = 'ip_growth_yoy'
    ivaeqq = 'ivaeqq'
    lseq = 'lseq'
    ltq ='ltq'
    mkvaltq = 'mkvaltq'
    naics = 'naics' # blivit dubbel efter merge
    oancfy = 'oancfy'
    oiadpq = 'oiadpq'
    oibdpq = 'oibdpq'
    piq = 'piq'
    ppentq = 'ppentq'
    rate_change = 'rate_change'
    revtq = 'revtq'
    saleq = 'saleq'
    seqq = 'seqq'
    sic = 'sic'
    teqq = 'teqq'
    term_spread = 'term_spread'
    tiq = 'tiq'
    txdbq = 'txdbq'
    unemployment_change = 'unemployment_change'
    xsgaq = 'xsgaq'

# ------------------------------------------------------------------
# Variabelgrupper
# ------------------------------------------------------------------
# MARKNADSDATA
class MarketData(Enum):
    PRC = Alla_parametrar.PRC.value
    RET = Alla_parametrar.RET.value
    RETX = Alla_parametrar.RETX.value
    BID = Alla_parametrar.BID.value
    ASK = Alla_parametrar.ASK.value
    ASKHI = Alla_parametrar.ASKHI.value
    VOL = Alla_parametrar.VOLATILITET.value 
    VOL12 = Alla_parametrar.VOL12.value
    SPREAD = Alla_parametrar.SPREAD.value
    TURNOVER = Alla_parametrar.TURNOVER.value
    CFACPR = Alla_parametrar.CFACPR.value
    CFACSHR = Alla_parametrar.CFACSHR.value


# IDENTIFIERARE
class Identifiers(Enum):
    CUSIP = Alla_parametrar.CUSIP.value
    NCUSIP = Alla_parametrar.NCUSIP.value
    PERMCO = Alla_parametrar.PERMCO.value
    TICKER = Alla_parametrar.TICKER.value
    COMNAM = Alla_parametrar.COMNAM.value
    conm = Alla_parametrar.conm.value
    EXCHCD = Alla_parametrar.EXCHCD.value
    SHRCD = Alla_parametrar.SHRCD.value
    SICCD = Alla_parametrar.SICCD.value
    sic = Alla_parametrar.sic.value
    NAICS = Alla_parametrar.NAICS.value
    naics = Alla_parametrar.naics.value


# DELISTING
class Delisting(Enum):
    DLRET = Alla_parametrar.DLRET.value
    DLPRC = Alla_parametrar.DLPRC.value
    DLSTCD = Alla_parametrar.DLSTCD.value
    DLPDT = Alla_parametrar.DLPDT.value
    DLAMT = Alla_parametrar.DLAMT.value


# FUNDAMENTALS
class Fundamentals(Enum):
    atq = Alla_parametrar.atq.value
    saleq = Alla_parametrar.saleq.value
    revtq = Alla_parametrar.revtq.value
    ceqq = Alla_parametrar.ceqq.value
    seqq = Alla_parametrar.seqq.value
    teqq = Alla_parametrar.teqq.value
    cheq = Alla_parametrar.cheq.value
    ltq = Alla_parametrar.ltq.value
    dlttq = Alla_parametrar.dlttq.value
    dlcq = Alla_parametrar.dlcq.value
    ppentq = Alla_parametrar.ppentq.value
    capxy = Alla_parametrar.capxy.value
    cogsq = Alla_parametrar.cogsq.value
    xsgaq = Alla_parametrar.xsgaq.value
    oibdpq = Alla_parametrar.oibdpq.value
    oiadpq = Alla_parametrar.oiadpq.value
    oancfy = Alla_parametrar.oancfy.value
    piq = Alla_parametrar.piq.value
    txdbq = Alla_parametrar.txdbq.value
    mkvaltq = Alla_parametrar.mkvaltq.value
    lseq = Alla_parametrar.lseq.value
    ivaeqq = Alla_parametrar.ivaeqq.value


# FAKTORER
class Factors(Enum):
    BM = Alla_parametrar.BM.value
    EP = Alla_parametrar.EP.value
    CFP = Alla_parametrar.CFP.value
    ROA = Alla_parametrar.ROA.value
    OP = Alla_parametrar.OP.value
    GP = Alla_parametrar.GP.value
    LEVERAGE = Alla_parametrar.LEVERAGE.value
    SOLIDITY = Alla_parametrar.SOLIDITY.value
    LOG_MCAP = Alla_parametrar.LOG_MCAP.value
    ASSET_GROWTH = Alla_parametrar.ASSET_GROWTH.value
    SALES_GROWTH_YOY = Alla_parametrar.SALES_GROWTH_YOY.value
    MOM12_1 = Alla_parametrar.MOM12_1.value
    MOM6_1 = Alla_parametrar.MOM6_1.value
    REV1 = Alla_parametrar.REV1.value
    VOL12 = Alla_parametrar.VOL12.value
    TURNOVER = Alla_parametrar.TURNOVER.value


# MAKRO
class Macro(Enum):
    inflation_yoy = Alla_parametrar.inflation_yoy.value
    rate_change = Alla_parametrar.rate_change.value
    term_spread = Alla_parametrar.term_spread.value
    credit_spread = Alla_parametrar.credit_spread.value
    ip_growth_yoy = Alla_parametrar.ip_growth_yoy.value
    unemployment_change = Alla_parametrar.unemployment_change.value


# TID / META
class TimeMeta(Enum):
    date = Alla_parametrar.date.value
    datacqtr = Alla_parametrar.datacqtr.value
    datafqtr = Alla_parametrar.datafqtr.value
    datafmt = Alla_parametrar.datafmt.value
    indfmt = Alla_parametrar.indfmt.value
    consol = Alla_parametrar.consol.value
    costat = Alla_parametrar.costat.value
    curcdq = Alla_parametrar.curcdq.value

# SENTIMENT
class Sentiment(Enum):
    VIX = 'VIX'                # Implied vol of S&P 500 options
    VVIX = 'VVIX'              # Volatility of VIX (vol-of-vol)
    FG = 'FG'                  # CNN Fear & Greed Index (0-100)
    VVIX_VIX = 'VVIX_VIX'     # VVIX/VIX ratio (regime instability)

# ------------------------------------------------------------------
# Testgrupper
# ------------------------------------------------------------------

