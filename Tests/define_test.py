import mlflow
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Tests.ValidationV1_sc import *
import matplotlib.pyplot as plt


def runModelTesting(Model, parameters, reg, train_span, dt, test_span, experiment_name, layers=None):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    reg_name = reg.value

    reg.run(Model, layers)


    months = pd.date_range(start=test_span[0], end=test_span[1], freq='MS')

    predicted_return, true_return = Model.makePredAlternative(test_span)

    meta_vals = Model.test_meta
    true_price = [dic['prc_f'] for dic in meta_vals]
    predicted_price = [dic['prc_t']*pred for dic,pred in zip(meta_vals,predicted_return)]

    # Kör tester - börjar med Olles

    all_results = run_all_validation(true_price, predicted_price, true_return, predicted_return, meta_vals, k=None, top_n=10, bottom_n=10)

    portfolio_metrics = all_results['portfolio_metrics']
    ic_metrics = all_results['ic_metrics']
    reg_metrics = all_results['regression_metrics']
    test_results = portfolio_metrics | ic_metrics | reg_metrics

    test_results['Covariance'] = np.corrcoef(predicted_return, true_return)[0,1]
    test_results['Mean_overshoot'] = np.sum([p-t for p,t in zip(predicted_return, true_return)])/len(true_return)

    # Logga parametrar och resultat

    training_specifications = {'Training dates': train_span, 
                  'Months predicted ahead': dt,
                  'Regression type': reg_name,
                  'Test dates': test_span,
                  'Training parameters': [str(parameter) for parameter in parameters],
                  'Datapoints used in training': Model.data_points,
                  'Hidden layers': layers
    }

    mlflow.set_experiment(experiment_name) # Skapar ett experiment med rubrik

    with mlflow.start_run(run_name=f'{reg_name} Evaluation'): # Starta logging

        for key, param in training_specifications.items(): # Lägger till alla parametrar i experimentet
            mlflow.log_param(key, param)

        mlflow.set_tag(reg_name, dt, test_span[0]) # Lägger till egna tags om man vill

        for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
            mlflow.log_metric(test, result)

    print("Added in mlflow")

    print(np.corrcoef(predicted_return, true_return))
   
    #plt.plot(np.arange(len(true_return)), true_return, label='True')
    #plt.plot(np.arange(len(true_return)), predicted_return, label='Predicted')
    #plt.legend()
    #plt.show()