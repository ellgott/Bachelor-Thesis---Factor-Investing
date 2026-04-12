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

parameters = [ # Välj paramterar
    Parametrar.MOM12_1.value,
    Parametrar.VOL12.value,
    Parametrar.ROA.value, 
    Parametrar.EP.value,
    Parametrar.BM.value,
    Parametrar.MOM6_1.value
]
                  
reg = regressionType.Ridge # Välj regressionsmetod

train_span = ['2008-01', '2012-01']
dt = 3

layers = None # Välj lager om kör Neural Networks, annars layers = None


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







