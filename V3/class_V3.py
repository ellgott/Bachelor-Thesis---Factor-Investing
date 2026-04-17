import pandas as pd
from pathlib import Path
import numpy as np
import pymc as pm
import arviz as az
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, ElasticNetCV, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from V1.Parametrar_enum import Groups
from enum import Enum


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


        self.companies = self.df[self.id_col].unique().tolist() # Lista med alla unika företag i datan

    def chooseParameters(self, parameters, time_span, dt):

        self.original_parameters = parameters
        self._build_selected_group_features(parameters)

        self.parameters = [self._parameter_name(p) for p in parameters] # Lista med alla valda parametrar i str-format, används för att bygga matriserna
        self.dt = dt

        start = pd.to_datetime(time_span[0])
        end = pd.to_datetime(time_span[1])

        self.time_span = [(start.year, start.month), (end.year, end.month)] # Välj tidsspann

        # Testar att lägga till medelutveckling av alla företag
        self.df['PRC_ahead'] = self.df.groupby(self.id_col)['PRC'].shift(-self.dt) # Denna rad intressant

        # beräkna avkastning
        self.df['Return_ahead'] = self.df['PRC_ahead'] / self.df['PRC'] - 1

        # ta bort rader där vi saknar framtida värde
        self.df = self.df.dropna(subset=['Return_ahead'])

        # medel per datum
        self.df['Mean_return_ahead'] = self.df.groupby('date')['Return_ahead'].transform('mean')

        self.df['Excess_return'] = self.df['Return_ahead'] - self.df['Mean_return_ahead']

        print(self.df[['PRC', 'PRC_ahead', 'Return_ahead', 'Mean_return_ahead', 'Excess_return', self.date_col]].head(20))
    
    def _convertToFloat(self,d):
        try:
            result = float(d)
        except (ValueError, TypeError):
            result = np.nan
        if np.isnan(result):
            return 'NaN'
        return result
    

    def _safe_float(self, x):
        try:
            x = float(x)
        except (ValueError, TypeError):
            return None
        
        if not np.isfinite(x):
            return None
        
        return x

 
    def _parameter_name(self, p):
        if isinstance(p, str):
            return p
        if isinstance(p, Enum):
            if isinstance(p.value, str):
                return p.value
            return p.name
        return str(p)
    

    def _build_selected_group_features(self, parameters):
        for p in parameters:
            if isinstance(p, Groups):
                self.df[p.name] = p.compute(self.df)
    
        
    def buildFloatMatrice(self, test=False):

        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""

        self.df = self.df.sort_values([self.id_col, self.date_col])

        if test==False:
            (start_year, start_month), (end_year, end_month) = self.time_span

        else:
            (start_year, start_month), (end_year, end_month) = self.test_span
        
        start_date = pd.Timestamp(start_year, start_month, 1)
        end_date = pd.Timestamp(end_year, end_month, 1) + pd.offsets.MonthEnd(0)
        num_months = (end_date.to_period('M') - start_date.to_period('M')).n
        

        df_filtered = self.df[(self.df[self.date_col] >= start_date) &(self.df[self.date_col] <= end_date)]

        if test == False:
            print("Paramteters:")
            n=1
            for p in self.parameters:
                print(f'{n}: {p}')
                n+=1
            print("time_span:", self.time_span)
            print("Global min date:", self.df[self.date_col].min())
            print("Global max date:", self.df[self.date_col].max())
            print("Number of rows:", len(self.df))
            print("Number of companies:", self.df[self.id_col].nunique())


        meta_parameters = [self.id_col, self.date_col, 'PRC', 'PRC_ahead']

        # Tar med korrekt data när vi bygger matrisen
        all_parameters = self.parameters.copy()
        for m in meta_parameters:
            all_parameters.append(m)
        all_parameters.append('Excess_return')
        all_parameters.append('Return_ahead')
        all_parameters.append('Mean_return_ahead')

        X = []
        meta = [] # Metadata som sparas för varje rad i X och y, kan användas för att analysera resultaten senare

        y_excess = []
        y_return = []
        y_price = []
        y_price_ahead = []

        for row in df_filtered.itertuples(index=False):

            X_list = [self._convertToFloat(getattr(row, p)) for p in self.parameters]

            if all(isinstance(x, float) for x in X_list):
                y_e = self._convertToFloat(getattr(row, 'Excess_return'))
                y_r = self._convertToFloat(getattr(row, 'Return_ahead'))
                y_p = self._convertToFloat(getattr(row, 'PRC'))
                y_pa = self._convertToFloat(getattr(row, 'PRC_ahead'))

                if all(isinstance(x, float) for x in [y_e, y_r, y_p, y_pa]):
                    meta.append({
                            'company': getattr(row, self.id_col),
                            'date_t': getattr(row, self.date_col),
                            'prc_t': getattr(row, 'PRC'),
                            'prc_f': getattr(row, 'PRC_ahead'),
                            'Mean_return_ahead': getattr(row, 'Mean_return_ahead')})
                    
                    X.append(X_list)
                    y_excess.append(y_e)
                    y_return.append(y_r)
                    y_price.append(y_p)
                    y_price_ahead.append(y_pa)



        if test==True:    
            self.test_X = np.asarray(X, dtype=float)
            self.test_y = np.asarray(y_return, dtype=float)
            self.test_return = np.asarray(y_return, dtype=float)
            self.test_meta = meta
        else:
            self.float_X = np.asarray(X, dtype=float)
            self.float_y = np.asarray(y_excess, dtype=float)
            self.float_growth = np.asarray(y_return, dtype=float)
            self.float_meta = meta
            self.data_points = self.float_X.shape[0]
            self.trained_months = num_months
            print(f'X shape: {self.float_X.shape}')
            print(f'y shape: {self.float_y.shape}')


                 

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
        
        self.bayesian = False
        self.BNN = False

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

        self.bayesian = False
        self.BNN = False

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

        self.bayesian = False
        self.BNN = False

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

        self.bayesian = False
        self.BNN = False
        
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
        alpha=1e-3,
        learning_rate_init=1e-3,
        early_stopping=True,
        max_iter=1000,
        random_state=42)


        self.model.fit(X,y)
        self.bayesian = False

    def _runBayesianRidge(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Bayesiansk regression
        model = BayesianRidge(
            compute_score=True,   # log-likelihood under träning
            fit_intercept=True
        )

        model.fit(self.float_X, self.float_y)

        self.model = model
        self.bayesian = True
        self.BNN = False



    def makePredAlternative(self, test_span):

        start = pd.to_datetime(test_span[0])
        end = pd.to_datetime(test_span[1])

        self.test_span = [(start.year, start.month), (end.year, end.month)]

        self.buildFloatMatrice(test=True)

        
        y_true_excess = self.test_y # Return utöver index (vad modellen tränas på)
        y_true_return = self.test_return

        X = self.test_X

        if self.bayesian:
            y_pred_excess, y_std = self.model.predict(X, return_std=True)
        else:
            y_pred_excess = self.model.predict(X)

        y_pred_return = [e+self.test_meta[i]['Mean_return_ahead'] for i,e in enumerate(y_pred_excess)] #pred return (utöver index) ihop med den faktiska indexutvecklingen

        return y_pred_return, y_true_return



