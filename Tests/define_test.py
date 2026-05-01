import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Tests.ValidationV1_sc import *
import matplotlib.pyplot as plt
from scipy import stats


def runModelTesting(Model, parameter_name, parameters, reg, train_span, dt, test_span, experiment_name, layers=None):

    mlflow.set_tracking_uri("sqlite:///C:/Users/eliza/Desktop/Kandidatarbetet/Tests/mlflow.db")

    reg_name = reg.value

    reg.run(Model, layers)

    predicted_return, true_return = Model.makePredAlternative(test_span)

    meta_vals = Model.test_meta
    true_price = [dic['prc_f'] for dic in meta_vals]
    predicted_price = [dic['prc_t']*pred for dic,pred in zip(meta_vals,predicted_return)]
    std_predict = np.std(predicted_return)
    std_true = np.std(true_return)
    # Kör tester - börjar med Olles

    all_results = run_all_validation(true_price, predicted_price, true_return, predicted_return, meta_vals, dt, k=None, top_n=10, bottom_n=10)

    portfolio_metrics = all_results['portfolio_metrics']
    ic_metrics = all_results['ic_metrics']
    reg_metrics = all_results['regression_metrics']
    test_results = portfolio_metrics | ic_metrics | reg_metrics

    korr = np.corrcoef(predicted_return, true_return)[0,1]
    z_score = korr / (1/np.sqrt(len(true_return)))
    p_two_tailed = 2 * (1 - stats.norm.cdf(abs(z_score)))

    test_results['Korrelation'] = korr
    test_results['Standardavvikelse'] = std_predict
    test_results['Z-score'] = z_score
    test_results['R2'] = korr**2
    test_results['p-värde'] = p_two_tailed


    if len(parameters) >= 20:
        parametrar = 'All'
    else:
        parametrar = 'Selected'
    # Logga parametrar och resultat

    training_specifications = {'Träningsdatum': train_span, 
                  'Antal månader': Model.trained_months,
                  'dt': dt,
                  'Regression': reg_name,
                  'Testdatum': test_span,
                  'Variabelgrupp': parameter_name,
                  'Antal datapunkter': Model.data_points,
                  'Hidden layers': layers
    }

    mlflow.set_experiment(experiment_name) # Skapar ett experiment med rubrik

    with mlflow.start_run(run_name=f'{reg_name} Evaluering'): # Starta logging

        for key, param in training_specifications.items(): # Lägger till alla parametrar i experimentet
            mlflow.log_param(key, param)

        mlflow.set_tag(reg_name, dt, test_span[0])# Lägger till egna tags om man vill
        mlflow.set_tag('Cut Outliers', True)
        mlflow.set_tag('Inverterad', False)


        for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
            if isinstance(result, dict):
                for subkey, subval in result.items():
                    mlflow.log_metric(f"{test}_{subkey}", subval)
            else:
                mlflow.log_metric(test, result)

    print(reg_name, dt, parameter_name)
    print("Added in mlflow")

    print(np.corrcoef(predicted_return, true_return))

    #plt.plot(np.arange(len(true_return)), true_return*100, alpha=0.6)
    #plt.plot(np.arange(len(true_return)), predicted_return*100, label=f'Förutspådd utveckling (korrelation {np.round(,3)})', alpha=1.0)
    #plt.xlabel('Mätpunkter')
    #plt.ylabel('Avkastning [%]')
    #plt.suptitle('Prediktionsjämförelse')
    #plt.legend()
    #plt.show()