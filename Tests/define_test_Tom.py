import mlflow
from pathlib import Path
import pandas as pd
import numpy as np
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Tests.ValidationV1_sc_Tom import *
import matplotlib.pyplot as plt
from scipy import stats


def runModelTesting(Model, parameter_name, parameters, reg, train_span, dt, test_span, experiment_name, industry,layers=None):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    reg_name = reg.value

    reg.run(Model, layers)

    predicted_return, true_return, actual_return = Model.makePredAlternative(test_span)

    meta_vals = Model.test_meta
    true_price = [dic['prc_f'] for dic in meta_vals]
    predicted_price = [dic['prc_t'] * (1 + pred) for dic, pred in zip(meta_vals, predicted_return)]
    std_predict = np.std(predicted_return)
    std_true = np.std(true_return)

    # Kör tester - börjar med Olles

    all_results = run_all_validation(true_price, predicted_price, true_return, predicted_return, meta_vals, dt, k=None, top_n=10, bottom_n=10, y_portfolio_return=actual_return)

    # Primary strategy: long-short top/bottom 10%.
    # Long-only top 10% is also computed and logged with LongOnly_ prefix.
    portfolio_metrics = all_results['portfolio_metrics']['primary_long_short_10pct']
    long_only_metrics = all_results['portfolio_metrics'].get('complementary_long_only_10pct', {})
    ic_metrics = all_results['ic_metrics']
    reg_metrics = all_results['regression_metrics']

    # Keep the old unprefixed names for the long-short strategy so existing
    # analysis/plots do not break. Add long-only metrics separately.
    long_only_prefixed = {f'LongOnly_{key}': value for key, value in long_only_metrics.items()}
    test_results = portfolio_metrics | long_only_prefixed | ic_metrics | reg_metrics

    # Radkorrelation sparas som diagnostik, men signifikansmåttet baseras
    # på månadsvisa IC-värden. Det är mer rimligt för paneldata eftersom alla
    # aktie-rader inte är oberoende observationer.
    row_corr = np.corrcoef(predicted_return, true_return)[0, 1]
    monthly_ic = compute_monthly_ic(all_results['eval_df'])
    if len(monthly_ic) >= 2:
        mean_ic = float(monthly_ic.mean())
        ic_std = float(monthly_ic.std(ddof=1))
        if np.isfinite(ic_std) and ic_std > 0:
            ic_tstat = mean_ic / (ic_std / np.sqrt(len(monthly_ic)))
            p_two_tailed = 2 * (1 - stats.t.cdf(abs(ic_tstat), df=len(monthly_ic) - 1))
        else:
            ic_tstat = np.nan
            p_two_tailed = np.nan
    else:
        mean_ic = np.nan
        ic_tstat = np.nan
        p_two_tailed = np.nan

    test_results['Korrelation'] = mean_ic
    test_results['Row_Korrelation'] = row_corr
    test_results['Standardavvikelse'] = std_predict
    test_results['Z-score'] = ic_tstat
    test_results['IC_tstat'] = ic_tstat
    test_results['Row_R2_from_corr'] = row_corr**2
    test_results['p-värde'] = p_two_tailed

    train_months = Model.trained_months
    if train_months < 36:
        span = 'Short span'
    elif train_months < 73:
        span = 'Med span'
    else:
        span = 'Long span'

    # Logga parametrar och resultat

    training_specifications = {'Träningsdatum': train_span, 
                  'Antal månader': train_months,
                  'dt': dt,
                  'Regression': reg_name,
                  'Testdatum': test_span,
                  'Variabelgrupp': parameter_name,
                  'Antal datapunkter': Model.data_points,
                  'Hidden layers': layers,
                  'Training span': span,
                  "Industry": industry
    }

    mlflow.set_experiment(experiment_name) # Skapar ett experiment med rubrik

    with mlflow.start_run(run_name=f'{reg_name} Evaluering'): # Starta logging

        for key, param in training_specifications.items(): # Lägger till alla parametrar i experimentet
            mlflow.log_param(key, param)

        mlflow.set_tags({'Regression': reg_name, 'dt': dt, 'Test start': test_span[0], 'LOG': True})

        for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
            try:
                val = float(result)
                if np.isfinite(val):
                    mlflow.log_metric(test, val)
            except (TypeError, ValueError):
                pass

    # Spara också varje körning till CSV så att rapporttabeller kan återskapas
    # utan att man måste exportera från MLflow.
    try:
        results_dir = Path(__file__).resolve().parent.parent / 'Results'
        results_dir.mkdir(parents=True, exist_ok=True)
        safe_experiment = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in experiment_name)
        csv_path = results_dir / f'{safe_experiment}_results.csv'
        row = training_specifications | test_results
        pd.DataFrame([row]).to_csv(csv_path, mode='a', header=not csv_path.exists(), index=False)
    except Exception as e:
        print(f'Could not save CSV result row: {e}')

    print(reg_name, dt, parameter_name)
    print("Added in mlflow")

    print(np.corrcoef(predicted_return, true_return))

    #plt.plot(np.arange(len(true_return)), true_return*100, alpha=0.6, label='Korrekt utveckling')
    #plt.plot(np.arange(len(true_return)), predicted_return*100, label=f'Förutspådd utveckling', alpha=1.0)
    #plt.xlabel('Mätpunkter')
    #plt.ylabel('Avkastning [%]')
    #plt.suptitle('Prediktionsjämförelse')
    #plt.legend()
    #plt.show()
