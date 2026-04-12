"""
Grouped factors WITHOUT SIZE, using Ridge regression.

Removes GRP_SIZE to prevent small-cap premium from dominating.
Ridge keeps all remaining factors instead of killing them like ElasticNet.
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
    val_months=42,
    live_months=42,
    rebal_months=3,
    n_long=100,
    n_short=100,
    exclude_groups=['SIZE', 'LIQUIDITY'],   # Remove size and liquidity bias
    log_mlflow=True,
)

# Alpha test
print("\n\n" + "█" * 60)
print("  ALPHA TESTS (no SIZE, elasticnet)")
print("█" * 60)

for period in ['val', 'live']:
    results = run_alpha_test(model, period=period)
    if results is not None:
        log_alpha_to_mlflow(results, reg_type='elasticnet_no_size', period=period)
