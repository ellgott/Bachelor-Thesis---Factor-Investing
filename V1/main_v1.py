from V1_class_Gabriella import FactorInvestingModel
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
reg = regressionType.Lasso

time_span = ['2017-01-31', '2023-02-28'] # TODO lägg till så att "alla" datum funkar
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
"""
prediktion = Test.makePred(company="AAPL", date="2023-02-28")
print(prediktion)"""
pred = Test.makePred(company="FDX", date="2023-02-28")
print(pred)