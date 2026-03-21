import mlflow
from pathlib import Path
import pandas as pd
import import_ipynb
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
#from V1.V1_class_main import FactorInvestingModel
from V1.Parametrar_enum import Parameter, regressionType, Alla_parametrar
from Tests.ValidationV1_sc import *

from V1.test_v1_class import FactorInvestingModel

#mlflow.set_tracking_uri("http://127.0.0.1:5000") # NYTT
#mlflow.set_experiment("V1 Evaluation") # NYTT

parametres = [ # Välj paramterar
    Alla_parametrar.VOLATILITET.value,
    Alla_parametrar.LOG_MCAP.value,
    Alla_parametrar.MOM12_1.value,
    Alla_parametrar.PRC.value,
]
                  
reg = regressionType.Ridge # Välj regressionsmetod
reg_name = reg.value

train_span = ['2008-01', '2020-02']
dt = 3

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

meta_vals = []

for comp in Model.companies:

    for m in months:
        date = m.strftime(('%Y-%m'))
    
        p_return, p_price, corr_return, corr_price = Model.makePred(comp, date)

        print(p_return, p_price, corr_return, corr_price)
        if all(x is not None for x in [p_return, p_price, corr_return, corr_price]):

            predicted_return.append(p_return)
            predicted_price.append(p_price)
            correct_return.append(corr_return)
            correct_price.append(corr_price)
            temp_dic = {'company': comp, 'date_t': date}
            meta_vals.append(temp_dic)



# Kör tester - börjar med Olles

all_results = run_all_validation(correct_price, predicted_price, correct_return, predicted_return, meta_vals, k=None, top_n=10, bottom_n=10)

portfolio_metrics = all_results['portfolio_metrics']
ic_metrics = all_results['ic_metrics']
reg_metrics = all_results['regression_metrics']

test_results = portfolio_metrics | ic_metrics | reg_metrics

test_results['Mean over/undershoot'] = np.sum([c-p for c,p in zip(correct_return,predicted_return)])/len(correct_price)


# Logga parametrar och resultat

training_specifications = {'Training dates': train_span, 
              'Months predicted ahead': dt,
              'Regression type': reg_name,
              'Test dates': test_span,
              'Training parametres': parametres
}



mlflow.set_experiment(f"V1 Evaluation") # Skapar ett experiment med rubrik


with mlflow.start_run(run_name=f'{reg_name} Evaluation'): # Starta logging

    for key, param in training_specifications.items(): # Lägger till alla parametrar i experimentet
        mlflow.log_param(key, param)

    mlflow.set_tag(reg_name, dt) # Lägger till egna tags om man vill

    for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
        mlflow.log_metric(test, result)

print("Hej")






# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv





