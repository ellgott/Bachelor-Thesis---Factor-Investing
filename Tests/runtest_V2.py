import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Parametrar, regressionType
from Tests.ValidationV1_sc import *
from V2.class_V2 import FactorInvestingModel
from define_test import runModelTesting

experiment_name = 'V2 Test'

parameters = [ # Välj paramterary
    Parametrar.BM,
    Parametrar.LOG_MCAP,    
    Parametrar.ROA,
    Parametrar.ROE,
    Parametrar.OP,
    Parametrar.GP,
    Parametrar.ASSET_GROWTH,
    Parametrar.SALES_GROWTH_YOY,
    Parametrar.SOLIDITY,
    Parametrar.LEVERAGE,
    Parametrar.MOM12_1,
    Parametrar.MOM6_1,
    Parametrar.REV1,
    Parametrar.VOL12,
    Parametrar.TURNOVER,
    Parametrar.EP,
    Parametrar.CFP,
    Parametrar.inflation_yoy,
    Parametrar.rate_change,
    Parametrar.term_spread,
    Parametrar.credit_spread,
    Parametrar.ip_grpwth_yoy,
    Parametrar.unemployment_change,
    
]
                  
reg = regressionType.NeuralNetwork # Välj regressionsmetod

train_span = ['2008-01', '2012-01']
dt = 3

layers = (64, 32, 16) # Välj lager om kör Neural Networks, annars layers = None


# Bygg matriser
Model = FactorInvestingModel()
Model.chooseParameters(parameters, train_span, dt)
Model.buildFloatMatrice() 

test_span = ['2012-02', '2014-02']

runModelTesting(Model, parameters, reg, train_span, dt, test_span, experiment_name, layers)






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv







