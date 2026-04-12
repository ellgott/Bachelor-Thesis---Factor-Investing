"""
Grouped factors WITH all groups (including SIZE), using Ridge.
No validation period — entire OOS is live.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import run_grouped_pipeline, run_alpha_test, log_alpha_to_mlflow

model = ExpandingOOSModel()

run_grouped_pipeline(
    model,
    crsp_path="Data/crspv1.csv",
    compustat_path="Data/compustatv1.csv",
    macro_path="Data/macro_features.csv",
    vix_path="Data/vix.csv",
    vvix_path="Data/vvix.csv",
    fg_path="Data/fear-greed-index.csv",
    dt=3,
    reg_type='elasticnet',
    val_months=0,
    live_months=126,
    rebal_months=3,
    n_long=100,
    n_short=100,
    exclude_groups=None,
    log_mlflow=True,
)

for period in ['live']:
    results = run_alpha_test(model, period=period)
    if results is not None:
        log_alpha_to_mlflow(results, reg_type='ridge_all_groups', period=period)
