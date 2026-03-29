import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from V1.expanding_oos import ExpandingOOSModel

model = ExpandingOOSModel()

model.run_pipeline(
    crsp_path="Data/crspv1.csv",
    compustat_path="Data/compustatv1.csv",
    macro_path="Data/macro_features.csv",       # None if missing
    vix_path="Data/vix.csv",                    # None if missing
    vvix_path="Data/vvix.csv",                  # None if missing
    fg_path="Data/fear-greed-index.csv",        # None if missing
    dt=1,                                        # months ahead
    reg_type='elasticnet',                       # ols / ridge / lasso / elasticnet
    val_months=42,
    live_months=42,
    rebal_months=1,
    n_long=100,
    n_short=100,
    log_mlflow=True,
)
