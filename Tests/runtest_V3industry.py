import mlflow
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from V1.Parametrar_enum import Parametrar, regressionType, Groups, Groups_Tom
from Tests.ValidationV1_sc import *
from V3.class_V3industry import FactorInvestingModel
from define_test import runModelTesting


# ============================================================
# Experiment
# ============================================================

experiment_name = "Final Tests V3 Industry Split - Final Groups"

TRACKING_DB = Path(__file__).resolve().parent.parent / "mlflow_industry_v3.db"
ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "mlruns_industry_v3"

mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")
mlflow.set_experiment(experiment_name)

print("MLflow tracking URI:", mlflow.get_tracking_uri())
print("MLflow DB path:", TRACKING_DB)



# ============================================================
# Feature-set
# ============================================================
# Huvudspecifikation:
# Alla individuella parametrar används för samtliga branscher.
# Detta gör resultaten jämförbara mellan branschmodeller och totalmodell.

parameter_list = [
    Groups_Tom.grouped()
]


# ============================================================
# Modeller
# ============================================================
# Neural Network körs inte som standard eftersom branschurvalen kan vara små
# och NN kan bli långsamt/instabilt.

reg_list = [
    regressionType.Ridge,
    regressionType.OLS,
    regressionType.ElasticNet,
    regressionType.Lasso,
    regressionType.BayesianRidge,
]


# ============================================================
# Tidsperioder
# ============================================================

train_spans = [
    ["2005-01", "2015-01"],
    ["2012-01", "2022-01"],
]

test_spans = [
    ["2015-02", "2019-02"],
    ["2022-02", "2025-12"],
]

dt_list = [3, 6, 9, 12]


# ============================================================
# Branscher
# ============================================================

industry_values = [
    "Tech",
    "Financials",
    "Consumer",
    "Pharma_Healthcare",
    "Industrials",
    "Utilities",
    "Energy",
]


# ============================================================
# Skip-regler
# ============================================================

MIN_TRAIN_OBS = 300
MIN_TRAIN_FIRMS = 20


# ============================================================
# Kör tester
# ============================================================

for industry in industry_values:
    print(f"\n========== Running industry: {industry} ==========\n")

    for test_span, train_span in zip(test_spans, train_spans):
        for dt in dt_list:
            for parameters in parameter_list:

                # Bygg modellen en gång per industry/train/test/dt/parameter-set.
                # Samma Model-objekt skickas sedan till runModelTesting för olika regressioner.
                Model = FactorInvestingModel()
                Model.set_industry_filter(industry)

                try:
                    Model.chooseParameters(parameters, train_span, dt)
                    Model.buildFloatMatrice()
                except Exception as e:
                    print(
                        f"FAILED BUILD | industry={industry} | "
                        f"train_span={train_span} | test_span={test_span} | "
                        f"dt={dt} | error={e}"
                    )
                    continue

                if not hasattr(Model, "float_X") or Model.float_X.shape[0] == 0:
                    print(
                        f"SKIPPING | industry={industry} | "
                        f"train_span={train_span} | test_span={test_span} | "
                        f"dt={dt} | reason=empty train matrix"
                    )
                    continue

                if Model.float_X.shape[0] < MIN_TRAIN_OBS:
                    print(
                        f"SKIPPING | industry={industry} | "
                        f"train_span={train_span} | test_span={test_span} | "
                        f"dt={dt} | reason=too few train obs "
                        f"({Model.float_X.shape[0]})"
                    )
                    continue

                n_firms = getattr(Model, "n_firms", None)

                if n_firms is not None and n_firms < MIN_TRAIN_FIRMS:
                    print(
                        f"SKIPPING | industry={industry} | "
                        f"train_span={train_span} | test_span={test_span} | "
                        f"dt={dt} | reason=too few firms ({n_firms})"
                    )
                    continue

                for reg in reg_list:
                    try:
                        print(
                            f"RUNNING | industry={industry} | reg={reg} | "
                            f"train_span={train_span} | test_span={test_span} | "
                            f"dt={dt} | n_obs={Model.float_X.shape[0]} | "
                            f"n_firms={getattr(Model, 'n_firms', 'NA')}"
                        )

                        runModelTesting(
                            Model,
                            parameters,
                            reg,
                            train_span,
                            dt,
                            test_span,
                            experiment_name,
                            None,
                        )

                    except Exception as e:
                        print(
                            f"FAILED | industry={industry} | reg={reg} | "
                            f"train_span={train_span} | test_span={test_span} | "
                            f"dt={dt} | error={e}"
                        )
                        continue
