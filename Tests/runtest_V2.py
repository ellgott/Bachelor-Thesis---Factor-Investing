import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Parametrar, regressionType
from Tests.ValidationV1_sc import *
from V2.class_V2 import FactorInvestingModel
from define_test import runModelTesting

experiment_name = 'Neural Networks Tests 2'

parameters_list = [[
    Parametrar.MOM12_1.value, Parametrar.VOL12.value, Parametrar.ROA.value, Parametrar.LOG_MCAP, Parametrar.PRC],
    [Parametrar.ROA.value, Parametrar.LOG_MCAP, Parametrar.PRC],
    [Parametrar.BM, Parametrar.ROE, Parametrar.SALES_GROWTH_YOY, Parametrar.VOL12.value, Parametrar.LOG_MCAP, Parametrar.PRC]
    ]
                  
reg = regressionType.NeuralNetwork # Välj regressionsmetod

train_spans = [['2005-01', '2007-12'], ['2008-01', '2011-12'], ['2012-01', '2015-12'], ['2016-01', '2019-12'], ['2020-01', '2022-12']]
test_spans = [['2008-01', '2010-12'], ['2012-01', '2014-12'], ['2016-01', '2018-12'], ['2020-01', '2021-12'], ['2023-01', '2025-12']]
dt = 12

layers_list = [(10,10), (20,20), (30,30)]# Välj lager om kör Neural Networks, annars layers = None

for parameters in parameters_list:
        for train_span, test_span in zip(train_spans, test_spans):
            for layers in layers_list:                

                # Bygg matriser
                Model = FactorInvestingModel()
                Model.chooseParameters(parameters, train_span, dt)
                Model.buildFloatMatrice() 

                runModelTesting(Model, parameters, reg, train_span, dt, test_span, experiment_name, layers)






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv







