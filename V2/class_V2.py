import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, ElasticNetCV, ElasticNet
from sklearn.neural_network import MLPRegressor

import warnings

warnings.filterwarnings("ignore")

class FactorInvestingModel():

    def __init__(self):

        print("CLASS FILE:", __file__)

        file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"

        self.df = pd.read_parquet(file).copy() # Kopierar df för att inte ändra originalet

        print("Loaded raw shape:", self.df.shape)
        print(self.df.head())

        # Viktig data
        self.id_col = "PERMNO"
        self.date_col = "date"

        # Rätt datumformat
        self.df[self.date_col] = pd.to_datetime(
        self.df[self.date_col].astype(str).str.strip(),
        format="%Y-%m",
        errors="coerce"
        )


        print("After datetime conversion:")
        print(self.df[self.date_col].head())
        print("NaT in date:", self.df[self.date_col].isna().sum())

        # Tar bort rader utan id eller datum
        self.df = self.df.dropna(subset=[self.id_col, self.date_col])

        self.df[self.id_col] = self.df[self.id_col].astype(str).str.strip()

        # Sortera datum
        self.df = self.df.sort_values(by=[self.id_col, self.date_col]).reset_index(drop=True)
        
        self.parameters = ['ROA', 'VOL'] # Dessa sätts som standard om ingenting annat anges
        self.time_span = ['2017-01-31', '2023-02-28'] 
        self.dt = 3

        self.companies = self.df[self.id_col].unique().tolist() # Lista med alla unika företag i datan

    def chooseParameters(self, parameters, time_span, dt=3):

        self.parameters = parameters # Välj paramterar
        self.dt = dt

        start = pd.to_datetime(time_span[0])
        end = pd.to_datetime(time_span[1])

        self.time_span = [(start.year, start.month), (end.year, end.month)] # Välj tidsspann
    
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
    
        
    def buildFloatMatrice(self, test=False):

        self._buildMatrice(test) # Börjar med att bygga matris för alla valda paramterar

        float_rows = []
        float_y = [] 
        float_meta = []

        for row, y_val, meta_val in zip(self.X, self.y, self.meta): # zip gör att man behandlar varje rad i X och motsvarande y-värde samtidigt
            float_row = [self._convertToFloat(d) for d in row]
            
            if np.all(np.isfinite(float_row)):
                float_rows.append(float_row)
                float_y.append(y_val)
                float_meta.append(meta_val)
        
        if test==False:
            self.float_X = np.asarray(float_rows) if float_rows else np.empty((0, len(self.parameters)))
            self.float_y = np.asarray(float_y, dtype=float)
            self.float_meta = float_meta
            self.data_points, _ = self.float_X.shape
        
        if test:
            self.test_X = np.asarray(float_rows) if float_rows else np.empty((0, len(self.parameters)))
            self.test_y = np.asarray(float_y, dtype=float)
            self.test_meta = float_meta
            self.test_data_points, _ = self.float_X.shape


        print("Matrix successfully built")
        

    def _buildMatrice(self, test):

        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""

        self.df = self.df.sort_values([self.id_col, self.date_col])

        columns = []
        y = []
        total_growth = []
        meta = [] # Metadata som sparas för varje rad i X och y, kan användas för att analysera resultaten senare

        if test==False:
            (start_year, start_month), (end_year, end_month) = self.time_span
            start_date = pd.Timestamp(start_year, start_month, 1)
            end_date = pd.Timestamp(end_year, end_month, 1) + pd.offsets.MonthEnd(0)
        else:
            (start_year, start_month), (end_year, end_month) = self.test_span
            start_date = pd.Timestamp(start_year, start_month, 1)
            end_date = pd.Timestamp(end_year, end_month, 1) + pd.offsets.MonthEnd(0)

        # Testar att lägga till medelutveckling av alla företag
        self.df['PRC_ahead'] = self.df.groupby(self.id_col)['PRC'].shift(-self.dt)

        # beräkna avkastning
        self.df['Return_ahead'] = self.df['PRC_ahead'] / self.df['PRC'] - 1

        # ta bort rader där vi saknar framtida värde
        self.df = self.df.dropna(subset=['Return_ahead'])

        # medel per datum
        self.df['Mean_return_ahead'] = self.df.groupby('date')['Return_ahead'].transform('mean')

        self.df['Excess_return'] = self.df['Return_ahead'] - self.df['Mean_return_ahead']

        print("Parameters:", self.parameters)
        print("time_span:", self.time_span)
        print("Global min date:", self.df[self.date_col].min())
        print("Global max date:", self.df[self.date_col].max())
        print("Number of rows:", len(self.df))
        print("Number of companies:", self.df[self.id_col].nunique())

        total_candidates = 0
        skipped_no_future = 0
        skipped_future_outside_span = 0
        skipped_bad_price = 0
        skipped_missing_param = 0
        kept_rows = 0

        for key, company in self.df.groupby(self.id_col): 
            company = company.reset_index(drop=True) # Gör om index så att det går från 0 till n-1 för varje företag
            dates = company[self.date_col].to_numpy()
            prc = pd.to_numeric(company['PRC'], errors='coerce').to_numpy() # Gör om PRC-kolumnen till numerisk, icke-konverterbara värden blir NaN
            excess_return = pd.to_numeric(company['Excess_return'], errors='coerce').to_numpy()

            param_arrays = {param: pd.to_numeric(company[param], errors="coerce").to_numpy() for param in self.parameters if param in company.columns} # Gör om alla valda parametrar till numeriska arrayer, icke-konverterbara värden blir NaN
            
            # Bygger en lista med alla index i där datumet ligger inom det valda tidsspannet
            valid_idx = np.where((dates >= start_date) & (dates <= end_date))[0]

            # Hoppar över bolag som inte har några giltiga datum i det valda tidsspannet
            if len(valid_idx) == 0:
                continue

            for i in valid_idx:
                total_candidates += 1
                j = i + self.dt

                if j >= len(company):
                    skipped_no_future += 1
                    continue

                future_date = dates[j]

                if future_date > end_date:    
                    skipped_future_outside_span += 1
                    continue

                prc_t = prc[i]
                prc_f = prc[j]

                return_ahead = excess_return[i]

                if not np.isfinite(prc_t) or not np.isfinite(prc_f):
                    skipped_bad_price += 1
                    continue

                row = []
                add = True

                for param in self.parameters:
                    if param not in param_arrays:
                        skipped_missing_param += 1
                        add = False
                        break

                    v = param_arrays[param][i]

                    if not np.isfinite(v):
                        skipped_missing_param += 1
                        add = False
                        break

                    row.append(v)

                if add:
                    columns.append(row)
                    y.append(return_ahead)
                    total_growth.append(prc_f/prc_t -1)

                    # Sparar metadata för varje rad i X och y, kan användas för att analysera resultaten senare
                    meta.append({
                        'company': key,
                        'date_t': dates[i],
                        'date_f': dates[j],
                        "i": i,
                        "j": j,
                        'prc_t': prc_t,
                        'prc_f': prc_f
                    })
                    kept_rows += 1
        
        print(f"Total candidates: {total_candidates}")
        print(f"Skipped: no future row: {skipped_no_future}")
        print(f"Skipped: future outside span: {skipped_future_outside_span}")
        print(f"Skipped: bad PRC: {skipped_bad_price}")
        print(f"Skipped: missing/invalid parameter: {skipped_missing_param}")
        print(f"Kept rows: {kept_rows}")
            
        self.X = np.asarray(columns, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.growth = np.asarray(total_growth, dtype=float)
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
        
    def _runNeuralNetwork(self, layers=(10,)):

        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)


        self.model = MLPRegressor(
        hidden_layer_sizes=layers,
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42)

        self.model.fit(X,y)

    def makePredAlternative(self, test_span):

        start = pd.to_datetime(test_span[0])
        end = pd.to_datetime(test_span[1])

        self.test_span = [(start.year, start.month), (end.year, end.month)]

        self.buildFloatMatrice(test=True)

        X = self.test_X
        y_true = self.test_y

        y_pred = self.model.predict(X)

        return y_pred, y_true

    def makePred(self, company: str, date: str): # TODO Gör storskalig prediktion
        """
        Args:
            company (str): Företagets namn eller ticker-symbol
            date (str): Datum i formatet 'YYYY-MM-DD'
        """

        input_date = pd.to_datetime(date)

        company_str = str(company).strip()
        comp_df = self.df[self.df[self.id_col].astype(str).str.strip() == company_str]

        if comp_df.empty:
            if "TICKER" not in self.df.columns:
                return None, None, None, None
            
            ticker_mask = self.df["TICKER"].astype(str).str.upper().str.strip().eq(company_str.upper())
            comp_df = self.df[ticker_mask].copy()

        if comp_df.empty:
            return None, None, None, None
        
        comp_df = comp_df.sort_values(self.date_col).reset_index(drop=True)

        month_mask = (comp_df[self.date_col].dt.year == input_date.year) & (comp_df[self.date_col].dt.month == input_date.month)
        
        matched_rows = comp_df[month_mask]

        if matched_rows.empty:
            return None, None, None, None
                
        i = matched_rows.index[0]

        if i + self.dt >= len(comp_df):
            correct_return = None
            correct_price = None
        else:
            prc_now = self._safe_float(comp_df.iloc[i]['PRC'])
            prc_future = self._safe_float(comp_df.iloc[i + self.dt]['PRC'])

            if prc_now is None or prc_future is None or prc_now == 0:
                correct_return = None
                correct_price = None
            else:
                correct_return = prc_future / prc_now - 1.0
                correct_price = prc_future

        row = []
        for param in self.parameters:
            if param not in comp_df.columns:
                return None, None, None, None
            
            v = self._safe_float(comp_df.iloc[i][param])

            if v is None:
                return None, None, None, None

            row.append(v)
        
        X_new = np.asarray([row], dtype=float)

        if not hasattr(self, 'model'):
            raise ValueError("Model has not been trained yet.")

        pred_return = float(self.model.predict(X_new)[0])

        prc_t = self._safe_float(comp_df.iloc[i]['PRC'])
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
        