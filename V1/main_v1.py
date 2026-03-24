from test_v1_class import FactorInvestingModel
from Parametrar_enum import Parameter, regressionType

# -----------------------------------------------------------------------------------
# Initiera modell
# -----------------------------------------------------------------------------------

Test = FactorInvestingModel() # initierar modell

# -----------------------------------------------------------------------------------
# Välj parametrar, tidsspann och dt
# -----------------------------------------------------------------------------------
parametres = [
    Parameter.EXCHCD.value,
    Parameter.SICCD.value, 
    Parameter.VOLATILITET.value,
]

reg = regressionType.OLS
name = reg.value
time_span = ['2017-01', '2023-02'] 
dt = 3 # Hur många månader fram ska modellen förutspå?

# -----------------------------------------------------------------------------------
# Kör koden
# -----------------------------------------------------------------------------------
Test.chooseParametres(parametres, time_span, dt)

Test.buildFloatMatrice() 

reg.run(Test)

# -----------------------------------------------------------------------------------
# Skapa
# 
# r en prediktion för en specifik aktie och datum
# -----------------------------------------------------------------------------------

pred = Test.makePred(company="FDX", date="2023-03")
print(pred)


# TODO Pairplot