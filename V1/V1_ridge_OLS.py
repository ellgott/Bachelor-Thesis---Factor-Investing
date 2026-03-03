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

# To do:
# Ändrade i y-arrayen - kolla upp så att det funkar
# Konkatera fler matriser/dictionaries?
# Fixa så att den kollar efter i+dt st gubbar så vi slipper index-fel


class OLSModel():

    def __init__(self):

        BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        json_crisp = BASE_DIR / "Data" / "CRSP.js"
        json_compustat = BASE_DIR / "Data" / "compustat.js"

        with open(json_crisp, "r", encoding="utf-8") as f:
            self.crisp_dic = json.load(f)

        with open(json_compustat, "r", encoding="utf-8") as f:
            self.compustat_dic = json.load(f)

        self.parametres = ['EXCHCD','SICCD','NCUSIP','TICKER'] # Dessa sätts som standard om ingenting annat anges
        self.time_span = ['2017-01-31', '2023-02-28'] 
        self.dt = 3

    def chooseParametres(self, parameters, time_span, dt=3):

        self.parametres = parameters # Välj paramterar
        self.time_span = time_span # Välj tidsfönster
        self.dt = dt
    
    def _convertToFloat(self,d):
        try:
            result = float(d)
        except ValueError:
            result = 'NaN'
        return result
        
    def buildFloatMatrice(self):

        self._buildMatrice() # Börjar med att bygga matris för alla valda paramterar

        self.float_X = self.X
        self.float_y = self.y

        float_rows = []
        for row in self.float_X:
            float_row = [self._convertToFloat(d) for d in row]
            if 'NaN' not in float_row:
                float_rows.append(float_row)
        
        self.float_X = np.row_stack(float_rows).T
        self.float_y = np.array([float(d) for d in self.float_y])


    def _buildMatrice(self):
        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""

        # Bygger matris av mätpunkter och array av mätvärden
        columns = []
        y = []


        for key in self.crisp_dic.keys():

            company = self.crisp_dic[key]
            dates = company['date']

            if self.time_span[0] in dates and self.time_span[1] in dates: # Har företaget mätdata i dessa punkter
                idx_start = dates.index(self.time_span[0])
                idx_end = dates.index(self.time_span[1])

            else: # Bugg: Kan ha mätdata i dessa punkter men inte start- och änd-punkterna. Morgondagens problem
                print(f'Company {key} lacks data in the chosen time span')
                continue
            
            for i in range(idx_start, idx_end):

                add = False # Om en hel array av paramterar kan läggas till så blir denna True

                column = []

                for param in self.parametres:

                    if company[param][i] == 'NaN':
                        print(f'{key} has no {param} in {dates[i]}') 
                        break # Om ett av företagen saknar fullständiga värden i en mätpunkt, hoppar vi över det.
                                # Bugg: Kan rensa bort giltiga värden här som ändå hade kunnat användas senare i float-matris
                    else:
                        column.append(company[param][i])
                    
                    if param == self.parametres[-1]:
                        add = True

                if add == True:
                    columns.append(column)
                    y.append(float(company['PRC'][i+self.dt])/float(company['PRC'][i]) - 1.0) # Procentuell förändring om dt månader
        
        self.X = np.column_stack(columns)
        self.y = np.array(y)

    def _OLS(self):
        X = self.float_X
        y = self.float_y[np.newaxis, :].T
        self.beta = (np.linalg.inv(X.T@X)@X.T@y).T
        print(y.shape)
        print(self.beta.shape)

        
        
    def runTraning(self):
        self._OLS()
    
    def makePred(self, X):
        self.y_hat = self.beta@X
        pass
