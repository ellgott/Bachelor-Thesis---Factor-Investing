from enum import Enum

class regressionType(Enum):
    Ridge = "ridge"
    OLS = "ols"
    Lasso = "lasso"

    def run(self, model):
        if self == regressionType.Ridge:
            return model._runRidge()
        elif self == regressionType.OLS:
            return model._runOLS()
        elif self == regressionType.Lasso:
            return model._runLasso()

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
