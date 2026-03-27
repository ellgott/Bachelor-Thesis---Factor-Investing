import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from V1.expanding_oos import ExpandingOOSModel
from V1.Parametrar_enum import Factors, Macro, Sentiment

model = ExpandingOOSModel()

# Kör EN regression:
model.run_full_pipeline(
    parameters=[p.value for p in Factors]
             + [p.value for p in Macro]
             + [p.value for p in Sentiment],
    time_span=['2005-01-31', '2024-12-31'],
    dt=1,
    reg_type='elasticnet',       # byt till 'ols', 'ridge', 'lasso'
    n_long=15,
    n_short=10,
    log_mlflow=True
)

# ELLER: jämför alla fyra regressioner:
# comparison = model.compare_all_regressions(
#     parameters=[p.value for p in Factors]
#              + [p.value for p in Macro]
#              + [p.value for p in Sentiment],
#     time_span=['2005-01-31', '2024-12-31'],
#     dt=1,
#     n_long=15,
#     n_short=10,
#     log_mlflow=True
# )
```

**8. Kör**
```
python run_oos.py
```

**9. Kolla MLflow**

Efter körningen, starta MLflow-servern:
```
mlflow server --port 5000
