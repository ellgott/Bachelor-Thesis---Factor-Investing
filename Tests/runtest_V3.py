import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.Parametrar_enum import Parametrar, regressionType, Groups, z_parametrar
from Tests.ValidationV1_sc import *
from V3.class_V3 import FactorInvestingModel
from define_test import runModelTesting


experiment_name = 'Test'

#parameters = Parametrar.all()
#parameter_list = [Parametrar.all(), [Parametrar.EP, Parametrar.LOG_MCAP, Parametrar.CFP, Parametrar.MOM6_1, Parametrar.MOM12_1,
   #            Parametrar.VOL12, Parametrar.REV1, Parametrar.GP, Parametrar.SOLIDITY, Parametrar.ROA,
  #             Parametrar.LEVERAGE, Parametrar.BM, Parametrar.ASSET_GROWTH, Parametrar.SALES_GROWTH_YOY, Parametrar.OP]] 
                  
parameter_list = [Groups.all()]
#reg_list = [regressionType.Ridge, regressionType.OLS, regressionType.ElasticNet, regressionType.Lasso, regressionType.BayesianRidge]


#train_spans = [['2005-01', '2006-01'], ['2006-01', '2008-01'], ['2007-01', '2008-01'], ['2008-01', '2009-01'], ['2009-01', '2010-01'], 
#               ['2010-01', '2011-01'], ['2011-01', '2012-01'], ['2012-01', '2013-01'], ['2013-01', '2014-01'], ['2014-01', '2015-01'],
#               ['2015-01', '2016-01'], ['2016-01', '2017-01'], ['2017-01', '2018-01'], ['2018-01', '2019-01'], ['2019-01', '2020-01'],
#               ['2020-01', '2021-01'], ['2021-01', '2022-01'], ['2022-01', '2023-01'], ['2023-01', '2024-01']]
#test_spans = [['2006-02', '2008-02'], ['2007-02', '2008-02'], ['2008-02', '2009-02'], ['2009-02', '2010-02'], 
#               ['2010-02', '2011-02'], ['2011-02', '2012-02'], ['2012-02', '2013-02'], ['2013-02', '2014-02'], ['2014-02', '2015-02'],
#               ['2015-02', '2016-02'], ['2016-02', '2017-02'], ['2017-02', '2018-02'], ['2018-02', '2019-02'], ['2019-02', '2020-02'],
#               ['2020-02', '2021-02'], ['2021-02', '2022-02'], ['2022-02', '2023-02'], ['2023-02', '2024-02'], ['2024-02', '2025-02']]
# Medium spans
train_spans = [['2005-01', '2008-01'], ['2008-01', '2011-01'], ['2011-01', '2014-01'], ['2014-01', '2017-01'], ['2017-01', '2020-01'], 
               ['2020-01', '2023-01']]
test_spans = [['2008-02', '2010-02'], ['2011-02', '2013-02'], ['2014-02', '2016-02'], ['2017-02', '2019-02'], 
               ['2020-02', '2022-01'], ['2023-02','2025-02']]
# Long spans
#train_spans = [['2005-01', '2015-01'], ['2012-01', '2022-01']]
#test_spans = [['2015-02', '2019-02'], ['2022-02', '2025-12']]

#parameters = Parametrar.all()
parameter_list = [Parametrar.all(), [Parametrar.EP, Parametrar.LOG_MCAP, Parametrar.CFP, Parametrar.MOM6_1, Parametrar.MOM12_1,
               Parametrar.VOL12, Parametrar.REV1, Parametrar.GP, Parametrar.SOLIDITY, Parametrar.ROA,
               Parametrar.LEVERAGE, Parametrar.BM, Parametrar.ASSET_GROWTH, Parametrar.SALES_GROWTH_YOY, Parametrar.OP]] 
                  

reg_list = [regressionType.Ridge, regressionType.OLS, regressionType.ElasticNet, regressionType.Lasso, regressionType.BayesianRidge]

dt_list = [3,6,9,12]


# Bygg matriser
Model = FactorInvestingModel()

for test_span, train_span in zip(test_spans, train_spans):
    for dt in dt_list:
        for parameters in parameter_list:

            Model.chooseParameters(parameters, train_span, dt)
            Model.buildFloatMatrice()

            for reg in reg_list:
                try:
                    runModelTesting(Model, parameters, reg, train_span, dt, test_span, experiment_name)
                except Exception:
                    continue






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv







