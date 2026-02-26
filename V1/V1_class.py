import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import Tuple, Dict
from sklearn.linear_model import RidgeCV, Ridge

import warnings
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
json_crisp = BASE_DIR / "Data" / "data_izq.js"
json_compustat = BASE_DIR / "Data" / "data_f82.js"

min_oos_months = 24        # Minsta antal månader innan OOS börjar
top_perentage        = 0.20      # Topp-20 % portfölj
rounding_decimals      = 5         # Avrundning i slutresultat

# Ridge-regularisering: candidat-alfas för cross-validation
# Sätts till None → automatisk CV varje månad via RidgeCV
# Sätts till ett tal (t.ex. 1.0) → fast alfa utan CV

ridge_alpha    = None      # None = auto-CV, eller float för fast alfa
ridge_cv_alphas = np.logspace(-3, 3, 50)  # sökrymd om CV används


class RidgeModel():

    def __init__(self):

        BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        json_crisp = BASE_DIR / "Data" / "data_izq.js"
        json_compustat = BASE_DIR / "Data" / "data_f82.js"

        with open(json_crisp, "r", encoding="utf-8") as f:
            self.crisp_dic = json.load(f)

        with open(json_compustat, "r", encoding="utf-8") as f:
            self.compustat_dic = json.load(f)


    def _prepareRidge(self):
        """Bygger flera träningsmatriser som vi kan konkatera"""
        #self.parametres, self.time_span (tuple), alpha: float = None definieras i omfattande runTraining()

        # Bygger matris av mätpunkter och array av mätvärden
        columns = []
        y = []
        dt = 3 # Kollar stängningspris om tre månader

        for key in self.crisp_dic.keys():
            company = self.crisp_dic[key]
            idx_start = company['date'].index(self.time_span[0])
            idx_end = company['date'].index(self.time_span[1])
            length = idx_end - idx_start
            
            for i in range(idx_start, idx_end):
                column = []
                for param in self.parametres:
                    if company[param][i] != 'Nan':
                        column.append(company[param][i])

                if len(column) == len(param):
                    columns.append(column)
                    y.append(company['PRC'][i+dt]) # Stängningspris om dt månader
        
        self.X = np.column_stack(columns)
        self.y = np.array(y)

# Upptäcker ett fel i inläsning av data i Data/___.json som jag behöver fixa innan träningsdatan kan byggas


    def _runRidge(self):
        pass
    
    def runTraning(self):
        pass