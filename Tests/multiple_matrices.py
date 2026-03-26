import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from V1.test_v1_class import FactorInvestingModel
from V1.Parametrar_enum import Parameter, regressionType, Alla_parametrar

# BM; LOG verkar inte fungera

parametres = [ # Välj paramterar
    Alla_parametrar.VOLATILITET.value,
    Alla_parametrar.inflation_yoy.value,
]


train_span = ['2008-01', '2010-02']
dt = 3


# Träna modellen
Model = FactorInvestingModel()
Model.chooseParametres(parametres, train_span, dt)
Model.buildFloatMatrice() 

