"""
Run alpha test on a regular (non-grouped) pipeline.
Tests whether the model's portfolio generates alpha beyond
Fama-French 3, Fama-French 5, and Carhart factors.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.factor_analysis import run_alpha_test, log_alpha_to_mlflow

model = ExpandingOOSModel()

# Run the normal pipeline first
model.run_pipeline(
    crsp_path="Data/crspv1.csv",
    compustat_path="Data/compustatv1.csv",
    macro_path="Data/macro_features.csv",
    vix_path="Data/vix.csv",
    vvix_path="Data/vvix.csv",
    fg_path="Data/fear-greed-index.csv",
    dt=3,
    reg_type='ridge',
    val_months=42,
    live_months=42,
    rebal_months=3,
    n_long=100,
    n_short=50,
    log_mlflow=True,
)

# Then test alpha against FF3 / Carhart / FF5
print("\n\n" + "█" * 60)
print("  ALPHA TESTS")
print("█" * 60)

for period in ['val', 'live']:
    results = run_alpha_test(model, period=period)
    if results is not None:
        log_alpha_to_mlflow(results, reg_type='ridge', period=period)
