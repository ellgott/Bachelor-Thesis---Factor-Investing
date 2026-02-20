import mlflow

mlflow.set_experiment("MLflow Example") # Skapar ett experiment med rubrik


# KOD - tester, träning osv


# Definiera paramterar som ni vill - bra om keys är identiska för samma sorts tester - nedan är exempelvärde
parameters = {'Training size': 2, 
              'Layers': 20,
}

# Samma sak här fast för test - bara exempelvärden
test_results = {'MSE': 0,
                'Highest val': 20,
                'Lowest val': 10,
}

with mlflow.start_run(run_name='First run'): # Starta logging

    for key, param in parameters.items(): # Lägger till alla parametrar i experimentet
        mlflow.log_param(key, param)

    mlflow.set_tag("Dataset", "Tech, 2001-2008") # Lägger till egna tags om man vill

    for test, result in test_results.items(): # Lägger till alla testresultat i experimentet
        mlflow.log_metric(test, result)

# Sedan är allt sparat! När du senare går in och ska kolla på dina testresultat kan du bygga grafer mot olika paramterar osv

# För att se dina experiment och testdatan, följ länken till servern som dyker upp efter följande terminalkommando:

# mlflow server --port xxxx

# Avsluta servern korrekt (ctrl+C) på mac annars behöver man ändra port nästa gång (inte så stor kensekvens)


# Man kan också spara sina färdigtränade modeller på mlflow, och ladda dem igen senare utan att behöva träna om dem, sortera dem efter resultat osv
# Det kan göras på olika sätt beroende på hur din modell är uppbyggd - fråga Chat :) Men smidigt är pickle eller pytorch


