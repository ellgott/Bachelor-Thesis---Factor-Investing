import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.expanding_oos import ExpandingOOSModel

model = ExpandingOOSModel()

model.run_pipeline(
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
    n_short=50,
    log_mlflow=True,
)
