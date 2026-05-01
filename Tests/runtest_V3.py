import mlflow
mlflow.set_tracking_uri("sqlite:///C:/Users/eliza/Desktop/Kandidatarbetet/Tests/mlflow.db")
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import *
from Tests.ValidationV1_sc import *
from V3.class_V3 import FactorInvestingModel
from define_test import runModelTesting


#experiment_name = 'Filtered outliers + dt in training - Short Span'
<<<<<<< HEAD
experiment_name = "Test long span"

# parameter_list = {'Z_parametrar': z_parametrar.all(),  
#                   "VIX": Groups_Tom_with_VIX.all(),
#                   "Groups Tom": Groups_Tom.all()}

parameter_list = {"Test_grupp": Groups.all()}
=======
experiment_name = "Korrelation och avkastning - fin"

parameter_list = {"Groups individual sentiment": Groups.all(),
                  'Z_parametrar': z_parametrar.all(),  
                  "VIX": Groups_Tom_with_VIX.all(),
                  "Groups Tom": Groups_Tom.all()}
>>>>>>> 20536207b09eeb1033ad4043eb9127737c1a8d87

# Short spans
train_short = [['2006-01', '2008-01'], ['2008-01', '2010-01'], ['2010-01', '2012-01'], 
               ['2012-01', '2014-01'], ['2014-01', '2016-01'], ['2016-01', '2018-01'], 
               ['2018-01', '2020-01'],['2020-01', '2022-01'], ['2022-01', '2023-01']]
test_short = [['2008-02', '2009-02'], ['2010-02', '2011-02'], ['2012-02', '2013-02'], 
              ['2014-02', '2015-02'], ['2016-02', '2017-02'], ['2018-02', '2019-02'],
               ['2020-02', '2021-02'], ['2022-02', '2023-02'], ['2023-02', '2024-02']]
# Medium spans
train_med = [['2005-01', '2010-01'], ['2008-01', '2013-01'], ['2011-01', '2016-01'], ['2014-01', '2019-01'], 
             ['2017-01', '2022-01'], ['2018-01', '2023-01']]
test_med = [['2010-02', '2012-02'], ['2013-02', '2015-02'], ['2016-02', '2018-02'], ['2019-02', '2021-02'], 
            ['2022-02', '2024-01'], ['2023-02','2025-02']]

# Long spans
train_long = [['2005-01', '2015-01'], ['2006-01', '2016-01'], ['2007-01', '2017-01'], ['2008-01', '2018-01'],
              ['2009-01', '2019-01'], ['2010-01', '2020-01'], ['2011-01', '2021-01'],['2012-01', '2022-01']]
test_long = [['2015-02', '2019-02'], ['2016-02', '2020-02'], ['2017-02', '2021-02'], ['2018-02', '2022-02'], 
             ['2019-02', '2023-12'], ['2020-02', '2024-02'],['2021-02', '2024-02'], ['2022-02', '2026-02'],]

reg_list = [regressionType.ElasticNet, regressionType.OLS, regressionType.ElasticNet, regressionType.Lasso, regressionType.BayesianRidge]

dt_list = [1,3,9,12]


# Iterera över testförutsättningarna

for test_span, train_span in zip(test_long, train_long): # Long/medium/short span
<<<<<<< HEAD
    for reg in reg_list:
        for parameter_name, parameters in parameter_list.items():
            for dt in dt_list:
                Model = FactorInvestingModel()
                Model.chooseParameters(parameters, train_span, dt)
                Model.buildFloatMatrice()
=======
    for parameter_name, parameters in parameter_list.items():
            for reg in reg_list:
                for dt in dt_list:
                    Model = FactorInvestingModel()
                    Model.chooseParameters(parameters, train_span, dt)
                    Model.buildFloatMatrice()
>>>>>>> 20536207b09eeb1033ad4043eb9127737c1a8d87

                    runModelTesting(Model, parameter_name, parameters, reg, train_span, dt, test_span, experiment_name)






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv










