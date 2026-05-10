import pandas as pd
from pathlib import Path
import numpy as np
import pymc as pm
import arviz as az
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, ElasticNetCV, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from enum import Enum



import warnings
Path(__file__).resolve().parent.parent
from V1.Parametrar_enum import Groups_Tom_with_VIX, Sentiment_factors

warnings.filterwarnings("ignore")

class FactorInvestingModel():

    def __init__(self):

        #print("CLASS FILE:", __file__)

        file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"

        self.df = pd.read_parquet(file).copy() # Kopierar df för att inte ändra originalet
        self.df.drop_duplicates(subset=['date', 'PERMNO'], keep='first', inplace=True) # Testar att rensa bort alla felaktiga rader - kanske är keep first naivt

        # VVIX_VIX
        self.df['VVIX_VIX'] = np.where((self.df["VIX"].notna()) & (self.df["VIX"] !=0),
                                       self.df["VVIX"] / self.df["VIX"],
                                       np.nan)

        # VVIX_VIX
        self.df['z_VVIX_VIX'] = np.where((self.df["z_VIX"].notna()) & (self.df["z_VIX"] !=0),
                                       self.df["z_VVIX"] / self.df["z_VIX"],
                                       np.nan)

        # Viktig data
        self.id_col = "PERMNO"
        self.date_col = "date"

        # Rätt datumformat
        self.df[self.date_col] = pd.to_datetime(
        self.df[self.date_col].astype(str).str.strip(),
        format="%Y-%m",
        errors="coerce"
        )


        #print("After datetime conversion:")
        #print(self.df[self.date_col].head())
        #print("NaT in date:", self.df[self.date_col].isna().sum())

        # Tar bort rader utan id eller datum
        self.df = self.df.dropna(subset=[self.id_col, self.date_col])

        self.df[self.id_col] = self.df[self.id_col].astype(str).str.strip()

        # Sortera datum
        self.df = self.df.sort_values(by=[self.id_col, self.date_col]).reset_index(drop=True)


        self.companies = self.df[self.id_col].unique().tolist() # Lista med alla unika företag i datan

        self.sic2_filter = False

    def chooseParameters(self, parameters, time_span, dt):

        self.original_parameters = parameters

        self._build_selected_group_features(parameters)
        self._build_selected_group_sentiment_interactions(parameters)

        self.parameters = [self._parameter_name(p) for p in parameters]
        
        if any(isinstance(p, Groups_Tom_with_VIX) and getattr(p, 'is_group', False) for p in parameters):
            interaction_parameters = []

            interaction_parameters = [f"{p.name}_x_{s.value}" 
                                      for p in parameters
                                      if isinstance(p, Groups_Tom_with_VIX) and getattr(p, 'is_group', False)
                                      for s in Sentiment_factors.all()]
            self.parameters += interaction_parameters
        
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

 
    # --------------------------------------------------------------------------
    # Enumklasser för att hantera parametrar och grupper av parametrar
    # --------------------------------------------------------------------------
    def _has_groups(self, parameters):
        return any(getattr(p, 'is_group', False) for p in parameters)
    
    def _parameter_name(self, p):
        if isinstance(p, str):
            return p
        if isinstance(p, Enum):
            return p.value if isinstance(p.value, str) else p.name
        return str(p)
    

    def _build_selected_group_features(self, parameters):
        if not self._has_groups(parameters):
            return
        
        for p in parameters:
            if getattr(p, 'is_group', False):
                self.df[p.name] = p.compute(self.df)

    def _build_selected_group_sentiment_interactions(self, parameters):
        if not self._has_groups(parameters):
            return
        
        for p in parameters:
            if not isinstance(p, Groups_Tom_with_VIX):
                continue

            if not getattr(p, 'is_group', False):
                continue

            group_name = p.name

            if group_name not in self.df.columns:
                self.df[group_name] = p.compute(self.df)

            for s in Sentiment_factors.all(): # TODO
                sentiment_name = s.value
                interaction_name = f"{group_name}_x_{sentiment_name}"
                self.df[interaction_name] = self.df[group_name] * self.df[sentiment_name]


    def _RMT(self,X, Test=False):

        '''Använder Random Matrix Theory för att separera variablernas beroenden'''

        if Test == False:
            N,P = X.shape

            C_corr = np.corrcoef(X.T)

            eigenvalues, V = np.linalg.eigh(C_corr)
            E = np.diag(eigenvalues)

            lam_max = (1+np.sqrt(P/N))**2 # maxvärde för egenvärdet för att det ska räknas som brus

            lam_noise = np.sum([l for l in eigenvalues if l<lam_max])/len([l for l in eigenvalues if l<lam_max]) # Medelvärdet av brusiga egenvärden

            for i in range(len(eigenvalues)): # Ersätter brusiga egenvärden
                if E[i,i] < lam_max:
                    E[i,i] = lam_noise

            self.C_clean_sqrt = V@np.diag(np.sqrt(eigenvalues))@V.T

            L_corr, V_corr = np.linalg.eigh(C_corr)

            self.C_corr_inv_sqrt = V_corr @ np.diag(1.0 / np.sqrt(L_corr)) @ V_corr.T

            X_denoised = X@self.C_corr_inv_sqrt@self.C_clean_sqrt
        
        if Test==True:
            X_denoised = X@self.C_corr_inv_sqrt@self.C_clean_sqrt

        return X_denoised
    
        
    def buildFloatMatrice(self, test=False):

        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""


        if test==False:
            (start_year, start_month), (end_year, end_month) = self.time_span
            self.scaler = StandardScaler()

        else:
            (start_year, start_month), (end_year, end_month) = self.test_span
        
        start_date = pd.Timestamp(start_year, start_month, 1)
        end_date = pd.Timestamp(end_year, end_month, 1) + pd.offsets.MonthEnd(0)
        num_months = (end_date.to_period('M') - start_date.to_period('M')).n
        

        df_filtered = self.df[(self.df[self.date_col] >= start_date) &(self.df[self.date_col] <= end_date)] # Ny df med rätt datum

        if self.sic2_filter:
            df_filtered = df_filtered[df_filtered['SIC2'].isin(self.sic2_filter)]

        # Testar att lägga till medelutveckling av alla företag
        df_filtered['PRC_ahead'] = df_filtered.groupby(self.id_col)['PRC'].shift(-self.dt) # Denna rad intressant

        # beräkna avkastning
        df_filtered["Return_ahead"] = (
            df_filtered.groupby(self.id_col)["ret_monthly"]
            .transform(lambda x: (1 + x)
            .rolling(self.dt)
            .apply(np.prod, raw=True)
            .shift(-self.dt) - 1)
            )

        # ta bort rader där vi saknar framtida värde
        df_filtered = df_filtered.dropna(subset=['Return_ahead'])

        # medel per datum
        df_filtered['Mean_return_ahead'] = df_filtered.groupby(self.date_col)['Return_ahead'].transform('mean')

        df_filtered['Excess_return'] = df_filtered['Return_ahead'] - df_filtered['Mean_return_ahead']

        # PATCH (Bugg 7): Winsorisering ska använda TRÄNINGSDATAS percentiler också för test.
        # Att räkna ut percentiler på testdata är information leak — testset blir "renare"
        # än det skulle vara out-of-sample i praktiken. Vi sparar bounds vid träning och
        # återanvänder dem vid test.
        if test == False:
            lower_bound = np.percentile(df_filtered['Excess_return'], 1)
            upper_bound = np.percentile(df_filtered['Excess_return'], 99)
            self._winsor_lower = lower_bound
            self._winsor_upper = upper_bound
        else:
            # Använd träningens bounds; om de saknas (defensiv kod), räkna ut dem från test
            lower_bound = getattr(self, '_winsor_lower', np.percentile(df_filtered['Excess_return'], 1))
            upper_bound = getattr(self, '_winsor_upper', np.percentile(df_filtered['Excess_return'], 99))

        df_filtered["Excess_return"] = df_filtered["Excess_return"].clip(lower=lower_bound, upper=upper_bound)


        if test == False:
            print("time_span:", self.time_span)
        #    print("Local min date:", df_filtered[self.date_col].min())
        #    print("Local max date:", df_filtered[self.date_col].max())
            print("Number of rows:", len(df_filtered))
        #    print("Number of companies:", self.df[self.id_col].nunique())


        # Tar med korrekt data när vi bygger matrisen
        
        X = []
        meta = [] # Metadata som sparas för varje rad i X och y, kan användas för att analysera resultaten senare

        y_excess = []
        y_return = []
        y_price = []
        y_price_ahead = []

        failures = {p: 0 for p in self.parameters}

        n = 0
        limit = self.dt

        for row in df_filtered.itertuples(index=False): # Testar att bara använda oberoende mätpunkter

            X_list = [self._convertToFloat(getattr(row, p)) for p in self.parameters]
            n += 1

            if all(isinstance(x, float) for x in X_list):
                # PATCH (Bugg 9): Tränar direkt på Excess_return istället för log(1+x).
                # Detta gör tränings- och test-targetet konsistent med predictions-utgången
                # och slipper edge case där Excess_return < -1 ger log av negativt tal.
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
            else:
                for i, p in enumerate(failures.keys()):
                    if isinstance(X_list[i], str):
                        failures[p] +=1

        
        if test==True:    
            X = np.asarray(X)
            X.reshape(1,-1)
            X = self.scaler.transform(X)

            self.test_X = np.asarray(X, dtype=float)
            self.test_y = np.asarray(y_excess, dtype=float) # Korrekt förutsägelse är excess
            self.test_return = np.asarray(y_return, dtype=float)
            self.test_meta = meta
        else:
            X = np.asarray(X)
            X.reshape(1,-1)
            X = self.scaler.fit_transform(X)

            self.float_X = np.asarray(X, dtype=float)
            self.float_y = np.asarray(y_excess, dtype=float) # Tränar på excess
            self.float_return = np.asarray(y_return, dtype=float)
            self.float_meta = meta
            self.data_points = self.float_X.shape[0]
            self.trained_months = num_months

            print(f'Usable datapoints: {round((self.float_X.shape[0]/len(df_filtered))*100, 0)}%')
            #for p, val in failures.items():
            #    if val/len(df_filtered) > 0.05:
            #        print(f'Failures in {p}: {round(val/len(df_filtered)*100, 0)}%')
            print(f'X shape: {self.float_X.shape}')
            print(f'y shape: {self.float_y.shape}')


                 

    def _runRidge(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        # Skapar np-array om obj ej är en array
        X = np.asarray(self.float_X, dtype=float) 
        y = np.asarray(self.float_y, dtype=float)

        alphas = np.logspace(-6, 6, 50) # Skapar olika alpha-värden
        ridge_cv = RidgeCV(alphas=alphas, cv=5, fit_intercept=True) # Testar alphavärdena med 5-fold cross-validation med 5-fold cross-validation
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

        model = LinearRegression(fit_intercept=True)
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
        alpha=1e-3,
        learning_rate_init=1e-3,
        early_stopping=True,
        max_iter=1000,
        random_state=42)


        self.model.fit(X,y)

    def _runBayesianRidge(self):
        if not hasattr(self, 'float_X') or not hasattr(self, 'float_y'):
            self.buildFloatMatrice() # Bygger matriser om de inte redan finns

        noise_amplitude_ratio = 10.0
        noise_variance = noise_amplitude_ratio**2

        # Precision är inversen av varians (1 / sigma^2)
        alpha_init = 1.0 / noise_variance

        # Bayesiansk regression
        model = BayesianRidge(
            compute_score=True,
            fit_intercept=True,
            alpha_init=alpha_init,     # Startvärde för brus-precision (lågt vid högt brus)
            lambda_init=1.0,           # Startvärde för vikt-precision
            alpha_1=1e-6,              # Formparameter för Gamma-prior på alpha
            alpha_2=1e-6,              # Skalparameter för Gamma-prior på alpha
            lambda_1=1e-6,             # Formparameter för Gamma-prior på lambda
            lambda_2=1e-6              # Skalparameter för Gamma-prior på lambda
            )

        model.fit(self.float_X, self.float_y)

        self.model = model

    def setIndustry(self, industry):

        if industry == "Energy":
            self.sic2_filter = [13,29]

        # Materials / Mining
        if industry == "Materials":
            self.sic2_filter = [10,12, 14]

        if industry == "Consumer":
            self.sic2_filter = list(np.arange(20,24)) + list(np.arange(50,60)) + list(np.arange(70,73)) + [27]

        if industry == "Pharma_Healthcare":
            self.sic2_filter = [28,38, 80]

        if industry == "Tech":
            self.sic2_filter = [35, 36, 37, 73]

        if industry == "Industrials":
            self.sic2_filter = list(np.arange(24,40)) + list(np.arange(40,48))

        if industry == "Utilities":
            self.sic2_filter = [49]

        if industry == "Financials":
            self.sic2_filter = list(np.arange(60,70))

        if self.sic2_filter == False:
            print("Invalid sector. Try 'Energy', 'Utilities', 'Tech', 'Financials', 'Industrials', 'Pharma_Healthcare', 'Consumer', 'Materials'.")




    def makePredAlternative(self, test_span):

        start = pd.to_datetime(test_span[0])
        end = pd.to_datetime(test_span[1])

        self.test_span = [(start.year, start.month), (end.year, end.month)]

        self.buildFloatMatrice(test=True)

        y_true_excess = self.test_y # Return utöver index (vad modellen tränas på)
        y_true_return = self.test_return
        X = self.test_X

        # PATCH (Bugg 6): Sedan vi nu tränar direkt på Excess_return (utan log-transform)
        # behöver vi inte längre konvertera prediktionerna med exp(y)-1.
        # Tränings-y och predicted-y är nu i samma enhet (excess return-space).
        y_pred_excess = self.model.predict(X)

        return y_pred_excess, y_true_excess
