import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from V1.expanding_oos import ExpandingOOSModel

model = ExpandingOOSModel()

# ═══════════════════════════════════════════════════════════
# CSV MODE — Full S&P 500 (~700 stocks)
# ═══════════════════════════════════════════════════════════
# Reads crspv1.csv + compustatv1.csv directly.
# Factors are computed automatically (BM, EP, MOM12_1, etc.)

model.run_csv_pipeline(
    crsp_path="Data/crspv1.csv",
    compustat_path="Data/compustatv1.csv",
    macro_path="Data/macro_features.csv",
    vix_path="Data/vix.csv",
    vvix_path="Data/vvix.csv",
    fg_path="Data/fear-greed-index.csv",
    dt=1,
    reg_type='elasticnet',
    val_months=42,
    live_months=42,
    rebal_months=1,
    n_long=100,
    n_short=100,
    log_mlflow=True,
    experiment_name="V1 Evaluation"
)

# ═══════════════════════════════════════════════════════════
# JSON MODE — Original 46 stocks (uncomment to use)
# ═══════════════════════════════════════════════════════════
# from V1.Parametrar_enum import Factors, Macro, Sentiment
#
# model.run_full_pipeline(
#     parameters=[p.value for p in Factors]
#              + [p.value for p in Macro]
#              + [p.value for p in Sentiment],
#     time_span=['2005-01-31', '2024-12-31'],
#     dt=1,
#     reg_type='elasticnet',
#     n_long=15,
#     n_short=10,
#     log_mlflow=True
# )
