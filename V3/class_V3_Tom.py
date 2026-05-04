import pandas as pd
from pathlib import Path
import numpy as np
import pymc as pm
import arviz as az
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, ElasticNetCV, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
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

        # Kontroll av dubbletter innan de tas bort. Detta gör datahanteringen
        # mer reproducerbar än att tyst behålla första raden.
        dup_mask = self.df.duplicated(subset=['date', 'PERMNO'], keep=False)
        self.duplicate_row_count = int(dup_mask.sum())
        if self.duplicate_row_count > 0:
            print(f"WARNING: {self.duplicate_row_count} duplicate date/PERMNO rows found. Keeping first occurrence.")
            try:
                results_dir = Path(__file__).resolve().parent.parent / "Results"
                results_dir.mkdir(parents=True, exist_ok=True)
                preview_cols = [c for c in ['date', 'PERMNO', 'TICKER', 'CUSIP', 'NCUSIP'] if c in self.df.columns]
                self.df.loc[dup_mask, preview_cols].head(200).to_csv(
                    results_dir / "duplicate_rows_preview.csv", index=False
                )
            except Exception as e:
                print(f"Could not save duplicate preview: {e}")
        self.df.drop_duplicates(subset=['date', 'PERMNO'], keep='first', inplace=True)

        # VVIX_VIX
        self.df['VVIX_VIX'] = np.where((self.df["VIX"].notna()) & (self.df["VIX"] !=0),
                                       self.df["VVIX"] / self.df["VIX"],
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

            for s in Sentiment_factors.all():
                sentiment_name = s.value
                interaction_name = f"{group_name}_x_{sentiment_name}"
                self.df[interaction_name] = self.df[group_name] * self.df[sentiment_name]


    # --------------------------------------------------------------------------
    # Månadsbaserad TimeSeriesSplit för paneldata
    # --------------------------------------------------------------------------
    def _month_time_series_cv(self, dates, n_splits=5):
        """Skapar CV-splittar där hela månader ligger i train eller validation.

        Detta undviker att samma kalendermånad delas mellan tränings- och
        valideringsfoldar, vilket kan hända med vanlig KFold/TimeSeriesSplit på
        panelrader.
        """
        dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        months = np.array(sorted(dates.dropna().dt.to_period('M').unique()))

        if len(months) <= 2:
            return TimeSeriesSplit(n_splits=2)

        n_splits = min(n_splits, len(months) - 1)
        month_cv = TimeSeriesSplit(n_splits=n_splits)
        splits = []

        row_months = dates.dt.to_period('M')
        for train_month_idx, val_month_idx in month_cv.split(months):
            train_months = set(months[train_month_idx])
            val_months = set(months[val_month_idx])
            train_idx = np.flatnonzero(row_months.isin(train_months).values)
            val_idx = np.flatnonzero(row_months.isin(val_months).values)
            if len(train_idx) > 0 and len(val_idx) > 0:
                splits.append((train_idx, val_idx))

        return splits if splits else TimeSeriesSplit(n_splits=n_splits)

    def _cv_from_train_dates(self):
        if hasattr(self, 'float_dates') and len(self.float_dates) > 0:
            return self._month_time_series_cv(self.float_dates, n_splits=5)
        return TimeSeriesSplit(n_splits=5)

    # --------------------------------------------------------------------------
    # Tidsstandardisering av råa sentimentserier
    # --------------------------------------------------------------------------
    def _standardize_sentiment_window(self, df_filtered, test=False):
        """Standardiserar VIX/VVIX/VVIX_VIX med träningsperiodens statistik.

        De här serierna är gemensamma för alla aktier i samma månad och ska
        därför inte z-standardiseras tvärsnittligt. Vi beräknar medelvärde och
        standardavvikelse på träningsfönstret och återanvänder samma statistik
        på testfönstret för att undvika look-ahead bias.
        """
        raw_sentiment_cols = [c for c in ["VIX", "VVIX", "VVIX_VIX"] if c in df_filtered.columns]
        if not raw_sentiment_cols:
            return df_filtered

        if not test:
            self.sentiment_standardization_stats = {}
            monthly_values = df_filtered.groupby(self.date_col)[raw_sentiment_cols].first()
            for col in raw_sentiment_cols:
                mean = float(monthly_values[col].mean())
                std = float(monthly_values[col].std())
                if not np.isfinite(std) or std < 1e-12:
                    std = 1.0
                self.sentiment_standardization_stats[col] = (mean, std)
        else:
            if not hasattr(self, 'sentiment_standardization_stats'):
                raise RuntimeError("Sentiment standardization stats missing. Build training matrix before test matrix.")

        for col in raw_sentiment_cols:
            mean, std = self.sentiment_standardization_stats.get(col, (0.0, 1.0))
            df_filtered[col] = (df_filtered[col] - mean) / std

        # Interaktioner med VIX/VVIX/VVIX_VIX skapades tidigare på rå skala.
        # De räknas därför om här efter tidsstandardisering.
        for par in getattr(self, 'parameters', []):
            for sentiment_col in raw_sentiment_cols:
                suffix = f"_x_{sentiment_col}"
                if isinstance(par, str) and par.endswith(suffix):
                    base_name = par[:-len(suffix)]
                    if base_name in df_filtered.columns:
                        df_filtered[par] = df_filtered[base_name] * df_filtered[sentiment_col]

        return df_filtered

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
        

        df_filtered = self.df[(self.df[self.date_col] >= start_date) &(self.df[self.date_col] <= end_date)].copy() # Ny df med rätt datum

        if self.sic2_filter:
            df_filtered = df_filtered[df_filtered['SIC2'].isin(self.sic2_filter)].copy()

        # Tidsstandardisera råa sentimentserier med träningsperiodens statistik.
        # Detta gör VIX/VVIX/VVIX_VIX konsekventa med rapportens metodbeskrivning.
        df_filtered = self._standardize_sentiment_window(df_filtered, test=test)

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

        lower_bound = np.percentile(df_filtered['Excess_return'], 1)  # Omformaterar högstavärdena av datan för att minska outliers
        upper_bound = np.percentile(df_filtered['Excess_return'], 99)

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
        row_dates = []

        failures = {p: 0 for p in self.parameters}

        n = 0
        limit = self.dt

        for row in df_filtered.itertuples(index=False): # Testar att bara använda oberoende mätpunkter

            X_list = [self._convertToFloat(getattr(row, p)) for p in self.parameters]
            n += 1

            if all(isinstance(x, float) for x in X_list):
                y_e = self._convertToFloat(getattr(row, 'Excess_return')) # Target: relativ framtida avkastning på vanlig decimalskala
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
                    row_dates.append(getattr(row, self.date_col))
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
            self.test_dates = np.asarray(row_dates)
        else:
            X = np.asarray(X)
            X.reshape(1,-1)
            X = self.scaler.fit_transform(X)

            self.float_X = np.asarray(X, dtype=float)
            self.float_y = np.asarray(y_excess, dtype=float) # Tränar på excess
            self.float_return = np.asarray(y_return, dtype=float)
            self.float_meta = meta
            self.float_dates = np.asarray(row_dates)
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
        ridge_cv = RidgeCV(alphas=alphas, cv=self._cv_from_train_dates(), fit_intercept=True) # Testar alphavärdena med 5-fold cross-validation med 5-fold cross-validation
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

        model = LassoCV(cv=self._cv_from_train_dates(), max_iter=10000, random_state=42)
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
        model_cv = ElasticNetCV(l1_ratio=l1_ratios, cv=self._cv_from_train_dates(), max_iter=10000, random_state=42) # Testar l1_ratio-värdena med 5-fold cross-validation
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

        y_true_excess = self.test_y      # Relativ framtida avkastning, samma skala som modellen tränas på
        y_true_return = self.test_return # Faktisk framtida avkastning, används för portföljmått
        X = self.test_X

        y_pred_excess = self.model.predict(X)

        return y_pred_excess, y_true_excess, y_true_return



