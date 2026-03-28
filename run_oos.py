import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.Parametrar_enum import Factors, Macro, Sentiment

model = ExpandingOOSModel()

# Inkluderar Sentiment (VIX, VVIX, FG, VVIX_VIX).
# Om de saknas i JSON-filen hoppas de över automatiskt.
# Kör add_sentiment_to_merged.py först om du vill ha dem.

model.run_full_pipeline(
    parameters=[p.value for p in Factors]
             + [p.value for p in Macro]
             + [p.value for p in Sentiment],
    time_span=['2005-01-31', '2024-12-31'],
    dt=1,
    reg_type='elasticnet',
    n_long=15,
    n_short=10,
    log_mlflow=True
)
