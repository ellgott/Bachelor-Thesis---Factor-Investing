import mlflow
from pathlib import Path
import pandas as pd
import numpy as np
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Tests.ValidationV1_sc import *
import matplotlib.pyplot as plt
from scipy import stats


def _safe_log_metric(name, value):
    """
    Log a metric to MLflow, handling NaN/inf/None safely.

    MLflow silently drops NaN values from log_metric, which makes it
    look like a metric was never computed. This wrapper substitutes a
    sentinel value AND logs a tag indicating the metric was invalid,
    so you can find these runs later.
    """
    if value is None:
        mlflow.set_tag(f"missing_{name}", "None")
        return
    try:
        v = float(value)
    except (TypeError, ValueError):
        mlflow.set_tag(f"missing_{name}", "non_numeric")
        return
    if np.isnan(v):
        mlflow.set_tag(f"missing_{name}", "nan")
        return
    if np.isinf(v):
        # MLflow accepts inf but it's almost always a bug. Tag it.
        mlflow.set_tag(f"missing_{name}", "inf")
        return
    mlflow.log_metric(name, v)


def runModelTesting(Model, parameter_name, parameters, reg, train_span, dt,
                    test_span, experiment_name, industry, layers=None):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    reg_name = reg.value
    reg.run(Model, layers)

    predicted_return, true_return = Model.makePredAlternative(test_span)

    meta_vals = Model.test_meta
    true_price = [dic['prc_f'] for dic in meta_vals]
    predicted_price = [dic['prc_t']*pred for dic, pred in zip(meta_vals, predicted_return)]
    std_predict = np.std(predicted_return)
    std_true = np.std(true_return)

    all_results = run_all_validation(
        true_price, predicted_price, true_return, predicted_return,
        meta_vals, dt, k=None, top_n=10, bottom_n=10
    )

    portfolio_metrics = all_results['portfolio_metrics']['primary_long_short_10pct']
    ic_metrics = all_results['ic_metrics']
    reg_metrics = all_results['regression_metrics']
    test_results = portfolio_metrics | ic_metrics | reg_metrics

    korr = np.corrcoef(predicted_return, true_return)[0, 1]
    # Guard against |korr| == 1 which would blow up the Fisher transform
    if np.isnan(korr) or abs(korr) >= 1:
        z_n = np.nan
        z_score = np.nan
        p_two_tailed = np.nan
    else:
        z_n = 0.5 * np.log((1 + korr) / (1 - korr))
        z_score = z_n * np.sqrt(len(predicted_return))
        p_two_tailed = 2 * (1 - stats.norm.cdf(abs(z_score)))

    test_results['Korrelation'] = korr
    test_results['Standardavvikelse'] = std_predict
    test_results['Z-score'] = z_score
    test_results['R2_pearson'] = korr ** 2 if not np.isnan(korr) else np.nan
    test_results['p-värde'] = p_two_tailed

    train_months = Model.trained_months
    if train_months < 36:
        span = 'Short span'
    elif train_months < 73:
        span = 'Med span'
    else:
        span = 'Long span'

    training_specifications = {
        'Träningsdatum': train_span,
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

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f'{reg_name} Evaluering'):
        for key, param in training_specifications.items():
            mlflow.log_param(key, param)

        # FIX 1: set_tag takes (key, value) only — your original line
        #     mlflow.set_tag(reg_name, dt, test_span[0])
        # passes 3 positional args and raises TypeError. Replaced with
        # individual tag calls.
        mlflow.set_tag("regression", reg_name)
        mlflow.set_tag("dt", dt)
        mlflow.set_tag("test_start", test_span[0])

        # FIX 2: NaN-safe logging. Any metric that comes back NaN is
        # tagged as missing_<metric_name> so the run is searchable.
        for test, result in test_results.items():
            _safe_log_metric(test, result)

        # FIX 3: log how many rebalance months actually contributed.
        # If Portfolio_Months <= 1 the Sharpe/Vol will be NaN by design.
        n_periods = portfolio_metrics.get('Months', 0)
        if n_periods is not None and not pd.isna(n_periods) and n_periods <= 1:
            mlflow.set_tag("portfolio_warning",
                           f"only_{int(n_periods)}_rebalances")

    print(reg_name, dt, parameter_name)
    print("Added in mlflow")
    print(np.corrcoef(predicted_return, true_return))
