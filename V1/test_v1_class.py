import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from typing import Tuple, Dict
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, ElasticNetCV, ElasticNet
import warnings

from V1.date_resolver import resolve_month_date

warnings.filterwarnings("ignore")

# To do:
# Ändrade i y-arrayen - kolla upp så att det funkar
# Konkatera fler matriser/dictionaries?
# Fixa så att den kollar efter i+dt st gubbar så vi slipper index-fel


class FactorInvestingModel():

    def __init__(self):

        BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
        parquet_file = BASE_DIR / "Data" / "Dataframes" / "merged_df_with_z_vb_v2.parquet"
        file = BASE_DIR / "Data" / "MergedData" / "merged_dic_1.js"

        if parquet_file.exists():
            df = pd.read_parquet(parquet_file)

            if "date" not in df.columns and "datadate" in df.columns:
                df = df.rename(columns={"datadate": "date"})

            id_col = None
            for candidate in ["PERMNO", "permno", "GVKEY", "gvkey", "TICKER", "ticker"]:
                if candidate in df.columns:
                    id_col = candidate
                    break

            if id_col is None:
                raise ValueError(
                    "Could not find company id column in parquet file. "
                    "Expected e.g. PERMNO, GVKEY, company, or TICKER."
                )

            if "date" not in df.columns:
                raise ValueError("Could not find date column in parquet file.")

            df = df.sort_values([id_col, "date"]).reset_index(drop=True)

            self.file = {}
            for company_id, group in df.groupby(id_col, sort=False):
                company_dict = {}
                for col in group.columns:
                    if col == id_col:
                        continue
                    company_dict[col] = group[col].tolist()
                self.file[str(company_id)] = company_dict
        else:
            with open(file, "r", encoding="utf-8") as f:
                self.file = json.load(f)

        self.parametres = ['EXCHCD','SICCD','NCUSIP','TICKER'] # Dessa sätts som standard om ingenting annat anges
        self.time_span = ['2017-01-31', '2023-02-28'] 
        self.dt = 3

        self.companies = self.file.keys()

    def chooseParametres(self, parameters, time_span, dt=3):

        self.parametres = parameters # Välj paramterar
        self.dt = dt

        start_date = resolve_month_date(time_span[0], self.file, prefer="most_common")
        end_date = resolve_month_date(time_span[1], self.file, prefer="most_common")

        self.time_span = [start_date, end_date]
    
    def _convertToFloat(self,d):
        try:
            result = float(d)
        except (ValueError, TypeError):
            result = np.nan
        if np.isnan(result):
            return np.nan
        return result
    

    def _safe_float(self, x):
        try:
            x = float(x)
        except (ValueError, TypeError):
            return None
        
        if not np.isfinite(x):
            return None
        
        return x
    
        
    def buildFloatMatrice(self):

        self._buildMatrice() # Börjar med att bygga matris för alla valda paramterar

        float_rows = []
        float_y = [] 
        float_meta = []

        for row, y_val, meta_val in zip(self.X, self.y, self.meta): # zip gör att man behandlar varje rad i X och motsvarande y-värde samtidigt
            float_row = [self._convertToFloat(d) for d in row]
            
            if np.all(np.isfinite(float_row)):
                float_rows.append(float_row)
                float_y.append(y_val)
                float_meta.append(meta_val)
        
        self.float_X = np.asarray(float_rows) if float_rows else np.empty((0, len(self.parametres)))
        self.float_y = np.asarray(float_y, dtype=float)
        self.float_meta = float_meta

        

    def _buildMatrice(self):

        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""

        columns = []
        y = []
        meta = [] # Metadata som sparas för varje rad i X och y, kan användas för att analysera resultaten senare

        start_dt = pd.to_datetime(self.time_span[0])
        end_dt = pd.to_datetime(self.time_span[1])

        for key in self.file.keys():
            company = self.file[key] # Hämtar bolagets data samt datum
            dates = company['date']
            parsed_dates = pd.to_datetime(dates) # Gör om datumen till pandas datetime-objekt för att kunna jämföra dem med start- och slutdatumet

            # Bygger en lista med alla index i där datumet ligger inom det valda tidsspannet
            valid_idx = [i for i, d in enumerate(parsed_dates) if start_dt <= d <= end_dt] 

            # Hoppar över bolag som inte har några giltiga datum i det valda tidsspannet
            if len(valid_idx) == 0:
                print(f'Company {key} lacks data in the chosen time span')
                continue

            for i in valid_idx:
                j = i + self.dt

                if j >= len(dates): # Dubbelkollar så att vi inte går utanför listan när vi kollar dt månader framåt
                    continue

                if pd.to_datetime(dates[j]) > end_dt: # Framtida datum måste ligga innanför valt intervall
                    continue

                prc_t_f = self._safe_float(company['PRC'][i])
                prc_f_f = self._safe_float(company['PRC'][j])

                if prc_t_f is None or prc_f_f is None:
                    continue

                row = []
                add = True

                for param in self.parametres:
                    v = self._safe_float(company[param][i]) # Hämtar värdet av varje parameter för det specifika företaget och datumet
                    if v is None:
                        print(f'{key} has no {param} in {dates[i]}') 
                        add = False
                        break
                    row.append(v) # Om värdet finns läggs det till i raden

                if add:
                    columns.append(row)
                    y.append(prc_f_f / prc_t_f - 1.0)

                    # Sparar metadata för varje rad i X och y, kan användas för att analysera resultaten senare
                    meta.append({
                        'company': key,
                        'date_t': dates[i],
                        'date_f': dates[j],
                        "i": i,
                        "j": j,
                        'prc_t': prc_t_f,
                        'prc_f': prc_f_f
                    })
            
        self.X = np.asarray(columns, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.meta = meta
    

    def _runRidge(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        alphas = np.logspace(-6, 6, 50) # Skapar olika alpha-värden
        ridge_cv = RidgeCV(alphas=alphas, cv=5) # Testar alphavärdena med 5-fold cross-validation med 5-fold cross-validation
        ridge_cv.fit(X, y) # Loopar över alla alphavärden och väljer ut bästa alpha

        best_alpha = ridge_cv.alpha_

        model = Ridge(alpha=best_alpha) # Modellen tränas med det bästa alpha-värdet
        model.fit(X, y)
        
        # Sparar resultaten
        self.model = model
        self.best_alpha = best_alpha
        self.coef_ = model.coef_
        self.intercept_ = model.intercept_

        return model
    
    def _runOLS(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        model = LinearRegression()
        model.fit(X, y)

        self.model = model
        self.coef_ = model.coef_.copy()
        self.intercept_ = model.intercept_

        return model

    def _runLasso(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        model = LassoCV(cv=5)
        model.fit(X, y)

        self.model = model
        self.coef_ = model.coef_
        self.intercept_ = model.intercept_

        return model

    def _runElasticNet(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        l1_ratios = np.linspace(0.01, 1, 10) # Skapar olika l1_ratio-värden
        model_cv = ElasticNetCV(l1_ratio=l1_ratios, cv=5, max_iter=10000, random_state=42) # Testar l1_ratio-värdena med 5-fold cross-validation
        model_cv.fit(X, y) # Loopar över alla l1_ratio-värden och väljer ut bästa l1_ratio
        
        best_alpha = model_cv.alpha_
        best_l1_ratio = model_cv.l1_ratio_

        model = ElasticNet(alpha=best_alpha, l1_ratio=best_l1_ratio, max_iter=10000, random_state=42) # Modellen tränas med det bästa alpha- och l1_ratio-värdet
        model.fit(X, y)

        self.model = model
        self.best_alpha = best_alpha
        self.best_l1_ratio = best_l1_ratio
        self.coef_ = model.coef_
        self.intercept_ = model.intercept_
        
        return model
        
    def runTraning(self):
        pass   

    def makePred(self, company: str, date: str): # TODO Gör storskalig prediktion
        """
        Args:
            company (str): Företagets namn eller ticker-symbol
            date (str): Datum i formatet 'YYYY-MM-DD'
        """
        if company in self.file:
            key = company
        else: 
            key = None
            for k, comp in self.file.items():
                if "TICKER" in comp and company in comp["TICKER"]:
                    key = k
                    break
            if key is None:
                raise ValueError(f"Company {company} not found in data.")
            
        # Hämtar bolagets data samt datum 
        comp = self.file[key]
        dates = comp['date']

        try:
            input_date = pd.to_datetime(date)
        except Exception:
            raise ValueError(f"Could not interpret date '{date}'.")
        
        input_year = input_date.year
        input_month = input_date.month

        matched_index = None
        for idx, d in enumerate(dates):
            d_parsed = pd.to_datetime(d)
            if d_parsed.year == input_year and d_parsed.month == input_month:
                matched_index = idx
                break

        if matched_index is None:
            raise ValueError(f"No data found for company {company} in month {input_month} of year {input_year}.")
        
        
        i = matched_index

        # Lägger till korrekta värden att jämföra med i tester
        if i+self.dt >= len(comp['PRC']):
            correct_return = None
            correct_price = None
        else:
            prc_now = self._safe_float(comp['PRC'][i])
            prc_future = self._safe_float(comp['PRC'][i + self.dt])

            if prc_now is None or prc_future is None:
                correct_return = None
                correct_price = None
            else:
                correct_return = float(comp['PRC'][i+self.dt])/float(comp['PRC'][i])-1
                correct_price = float(comp['PRC'][i+self.dt])

        row = []
        for param in self.parametres:
            v = self._safe_float(comp[param][i])

            if v is None:
                raise ValueError(f"Parameter {param} is invalid for company {key} on date {date}")

            row.append(v)
        
        X_new = np.asarray([row], dtype=float)

        pred_return = float(self.model.predict(X_new)[0])

        prc_t = self._safe_float(comp['PRC'][i])
        pred_price = None if prc_t is None else prc_t * (1 + pred_return)

        return pred_return, pred_price, correct_return, correct_price
    
    def model_validation(self):
        """
        En validation som ska kolla hur bra de olika modellerna med olika parametrar är. Ska 
        ta träningsdata från start och exv till 2020, och sedan ska valideringsdata från 2021
        och framåt användas för att validera modellen
        """
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        # TODO behöver nog ändra i matris-funktionerna för att spara värden vid varje tidpunkt

        pass 
        