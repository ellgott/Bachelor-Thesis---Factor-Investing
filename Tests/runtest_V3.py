import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Parametrar, regressionType, z_parametrar, Groups_Tom_with_VIX, Groups_Tom
from Tests.ValidationV1_sc import *
from V3.class_V3 import FactorInvestingModel
from define_test import runModelTesting


experiment_name = 'VIX test'
"""
parameter_list = {'All': Groups.all(), 'Z_parametrar': z_parametrar.all(), 
                  'Grupper': [Groups.financial_health, Groups.macro_growth, Groups.momentum, Groups.profitability],
                 'Predictive': [Parametrar.EP, Parametrar.LOG_MCAP, Parametrar.CFP, Parametrar.MOM6_1, Parametrar.MOM12_1,
                  Parametrar.VOL12, Parametrar.REV1, Parametrar.GP, Parametrar.SOLIDITY, Parametrar.ROA,
                  Parametrar.LEVERAGE, Parametrar.BM, Parametrar.ASSET_GROWTH, Parametrar.SALES_GROWTH_YOY, Parametrar.OP]}
"""

parameter_list = {"VIX": Groups_Tom_with_VIX.all()}
#parameter_list = {"Parametrar": Parametrar.all()}
#parameter_list = {"Groups": Groups_Tom.all()}

# Short spans
train_short = [['2005-01', '2006-01'], ['2006-01', '2008-01'], ['2007-01', '2008-01'], ['2008-01', '2009-01'], ['2009-01', '2010-01'], 
               ['2010-01', '2011-01'], ['2011-01', '2012-01'], ['2012-01', '2013-01'], ['2013-01', '2014-01'], ['2014-01', '2015-01'],
               ['2015-01', '2016-01'], ['2016-01', '2017-01'], ['2017-01', '2018-01'], ['2018-01', '2019-01'], ['2019-01', '2020-01'],
               ['2020-01', '2021-01'], ['2021-01', '2022-01'], ['2022-01', '2023-01'], ['2023-01', '2024-01']]
test_short = [['2006-02', '2008-02'], ['2007-02', '2008-02'], ['2008-02', '2009-02'], ['2009-02', '2010-02'], 
               ['2010-02', '2011-02'], ['2011-02', '2012-02'], ['2012-02', '2013-02'], ['2013-02', '2014-02'], ['2014-02', '2015-02'],
               ['2015-02', '2016-02'], ['2016-02', '2017-02'], ['2017-02', '2018-02'], ['2018-02', '2019-02'], ['2019-02', '2020-02'],
               ['2020-02', '2021-02'], ['2021-02', '2022-02'], ['2022-02', '2023-02'], ['2023-02', '2024-02'], ['2024-02', '2025-02']]

# Medium spans
train_med = [['2005-01', '2008-01'], ['2008-01', '2011-01'], ['2011-01', '2014-01'], ['2014-01', '2017-01'], ['2017-01', '2020-01'], 
               ['2020-01', '2023-01']]
test_med = [['2008-02', '2010-02'], ['2011-02', '2013-02'], ['2014-02', '2016-02'], ['2017-02', '2019-02'], 
               ['2020-02', '2022-01'], ['2023-02','2025-02']]

# Long spans
train_long = [['2005-01', '2015-01'], ['2006-01', '2016-01'], ['2007-01', '2017-01'], ['2008-01', '2018-01'],
              ['2009-01', '2019-01'], ['2010-01', '2020-01'], ['2011-01', '2021-01'],['2012-01', '2022-01']]
test_long = [['2015-02', '2019-02'], ['2016-02', '2020-02'], ['2017-02', '2021-02'], ['2018-02', '2022-02'], 
             ['2019-02', '2023-12'], ['2020-02', '2024-02'],['2021-02', '2024-02'], ['2022-02', '2026-02'],]

reg_list = [regressionType.Ridge, regressionType.OLS, regressionType.ElasticNet, regressionType.Lasso, regressionType.BayesianRidge]

dt_list = [1,3,6,9,12]


# Iterera över testförutsättningarna

for test_span, train_span in zip(test_short, train_short): # Long/medium/short span
    for dt in dt_list:
        for parameter_name, parameters in parameter_list.items():
            for reg in reg_list:
                Model = FactorInvestingModel()
                Model.chooseParameters(parameters, train_span, dt)
                Model.buildFloatMatrice()
                try:
                    runModelTesting(Model, parameter_name, parameters, reg, train_span, dt, test_span, experiment_name)
                except Exception:
                    continue






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv







