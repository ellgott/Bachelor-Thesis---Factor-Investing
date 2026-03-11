import mlflow
from pathlib import Path
import pandas as pd
import import_ipynb
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.V1_class_main import FactorInvestingModel
from V1.Parametrar_enum import Parameter, regressionType
from Tests.ValidationV1_sc import *

# TODO: Importera ValidationV1 så att den integreras

parametres = [ # Välj paramterar
    Parameter.EXCHCD.value,
    Parameter.SICCD.value, 
    Parameter.VOLATILITET.value
]

reg_name = 'Lasso' # Ändra denna inför varje körning
reg = regressionType.Lasso # Välj regressionsmetod

train_span = ['2008-01', '2020-02']
dt = 6

test_span = ['2021-01', '2024-01']


# Träna modellen
Model = FactorInvestingModel()
Model.chooseParametres(parametres, train_span, dt)
Model.buildFloatMatrice() 
reg.run(Model)



# Vill plocka ut företag vi har data på, och iterera över vårt testspann

months = pd.date_range(start=test_span[0], end=test_span[1], freq='MS')

predicted_return = []
predicted_price = []
correct_return = []
correct_price = []


for comp in Model.companies:

    for m in months:
        date = m.strftime(('%Y-%m'))
    
        p_return, p_price, corr_return, corr_price = Model.makePred(comp, date)

        if all([p_return, p_price, corr_return, corr_price]):
            predicted_return.append(p_return)
            predicted_price.append(p_price)
            correct_return.append(corr_return)
            correct_price.append(corr_price)



# Kör tester - börjar med Olles

reg_errors = compute_regression_metrics(correct_return, predicted_return)




test_results = {key: val for key, val in reg_errors.items()}

test_results['Mean over/undershoot'] = np.sum([c-p for c,p in zip(correct_return,predicted_return)])/len(correct_price)




training_specifications = {'Training dates': train_span, 
              'Months predicted ahead': dt,
              'Regression type': 'Ridge',
              'Test dates': test_span,
              'Training parametres': parametres
}



mlflow.set_experiment("V1 Evaluation") # Skapar ett experiment med rubrik


with mlflow.start_run(run_name=f'{reg_name} Evaluation'): # Starta logging

    for key, param in training_specifications.items(): # Lägger till alla parametrar i experimentet
        mlflow.log_param(key, param)

    mlflow.set_tag(reg_name, dt) # Lägger till egna tags om man vill

    for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
        mlflow.log_metric(test, result)








# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv





