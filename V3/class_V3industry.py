import pandas as pd
from pathlib import Path
import numpy as np
import pymc as pm
import arviz as az
from sklearn.linear_model import (
    RidgeCV,
    Ridge,
    LinearRegression,
    LassoCV,
    ElasticNetCV,
    ElasticNet,
    BayesianRidge,
)
from sklearn.neural_network import MLPRegressor
from enum import Enum

import warnings

from V1.Parametrar_enum import Groups, Groups_Tom

warnings.filterwarnings("ignore")


class FactorInvestingModel:

    def __init__(self):

        file = Path(__file__).parent.parent / "Data" / "Dataframes" / "merged_df_with_z_vb.parquet"

        self.df = pd.read_parquet(file).copy()

        # Rensa eventuella duplicerade rader
        self.df.drop_duplicates(subset=["date", "PERMNO"], keep="first", inplace=True)

        # VVIX / VIX
        self.df["VVIX_VIX"] = np.where(
            (self.df["VIX"].notna()) & (self.df["VIX"] != 0),
            self.df["VVIX"] / self.df["VIX"],
            np.nan
        )

        # Viktig data
        self.id_col = "PERMNO"
        self.date_col = "date"

        # Rätt datumformat
        self.df[self.date_col] = pd.to_datetime(
            self.df[self.date_col].astype(str).str.strip(),
            format="%Y-%m",
            errors="coerce"
        )

        # Tar bort rader utan id eller datum
        self.df = self.df.dropna(subset=[self.id_col, self.date_col])

        self.df[self.id_col] = self.df[self.id_col].astype(str).str.strip()

        # Sortera datum
        self.df = self.df.sort_values(by=[self.id_col, self.date_col]).reset_index(drop=True)

        # Skapa bred industrigrupp från SIC2
        sic2 = pd.to_numeric(self.df["SIC2"], errors="coerce")
        self.df["industry_group"] = sic2.apply(self._map_sic2_to_industry_group)

        # Spara ren kopia efter att industry_group och VVIX_VIX skapats
        self.raw_df = self.df.copy()

        # Standardinställningar för industrifilter
        self.industry_col = "industry_group"
        self.industry_filter = None

        self.companies = self.df[self.id_col].unique().tolist()

        print("industry_group created:", "industry_group" in self.df.columns)
        print(self.df[["SIC2", "industry_group"]].head(10))

    def _map_sic2_to_industry_group(self, sic2):
        if pd.isna(sic2):
            return None

        try:
            sic2 = int(sic2)
        except (ValueError, TypeError):
            return None

        # Energy
        if sic2 in [13, 29]:
            return "Energy"

        # Materials / Mining
        elif sic2 in [10, 12, 14]:
            return "Materials"

        # Consumer
        elif 20 <= sic2 <= 23 or sic2 == 27 or 50 <= sic2 <= 59 or 70 <= sic2 <= 72:
            return "Consumer"

        # Pharma / Healthcare
        elif sic2 in [28, 38, 80]:
            return "Pharma_Healthcare"

        # Tech
        elif sic2 in [35, 36, 37, 73]:
            return "Tech"

        # Industrials
        elif 24 <= sic2 <= 39 or 40 <= sic2 <= 47:
            return "Industrials"

        # Utilities
        elif sic2 == 49:
            return "Utilities"

        # Financials
        elif 60 <= sic2 <= 69:
            return "Financials"

        else:
            return "Other"

    def set_industry_filter(self, industry_value=None, industry_col="industry_group"):
        self.industry_filter = industry_value
        self.industry_col = industry_col

    def chooseParameters(self, parameters, time_span, dt):

        # Återställ datan så att tidigare branschtest/gruppfeatures inte ligger kvar
        self.df = self.raw_df.copy()

        self.original_parameters = parameters

        # Bygger endast gruppfeatures om vanliga Groups skickas in
        self._build_selected_group_features(parameters)

        # Lista med alla valda parametrar i str-format
        self.parameters = [self._parameter_name(p) for p in parameters]

        self.dt = dt

        start = pd.to_datetime(time_span[0])
        end = pd.to_datetime(time_span[1])

        self.time_span = [(start.year, start.month), (end.year, end.month)]

    def _convertToFloat(self, d):
        try:
            result = float(d)
        except (ValueError, TypeError):
            result = np.nan

        if np.isnan(result):
            return "NaN"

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
        return any(isinstance(p, (Groups, Groups_Tom)) for p in parameters)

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
            if isinstance(p, (Groups, Groups_Tom)):
                self.df[p.name] = p.compute(self.df)

    def buildFloatMatrice(self, test=False):
        """Bygger matriser med alla valda parametrar i det valda tidsspannet"""

        self.df = self.df.sort_values([self.id_col, self.date_col])

        if test is False:
            (start_year, start_month), (end_year, end_month) = self.time_span
        else:
            (start_year, start_month), (end_year, end_month) = self.test_span

        start_date = pd.Timestamp(start_year, start_month, 1)
        end_date = pd.Timestamp(end_year, end_month, 1) + pd.offsets.MonthEnd(0)
        num_months = (end_date.to_period("M") - start_date.to_period("M")).n

        df_filtered = self.df[
            (self.df[self.date_col] >= start_date) &
            (self.df[self.date_col] <= end_date)
        ].copy()

        # Framtida pris
        df_filtered["PRC_ahead"] = df_filtered.groupby(self.id_col)["PRC"].shift(-self.dt)

        # Framtida totalavkastning över dt månader baserad på ret_monthly
        df_filtered["Return_ahead"] = (
            df_filtered.groupby(self.id_col)["ret_monthly"]
            .transform(
                lambda x: (1 + x)
                .rolling(self.dt)
                .apply(np.prod, raw=True)
                .shift(-self.dt) - 1
            )
        )

        # Ta bort rader där vi saknar framtida värde
        df_filtered = df_filtered.dropna(subset=["Return_ahead"]).copy()

        # Om det inte finns någon data kvar efter target-beräkning
        if len(df_filtered) == 0:
            print("No rows left after Return_ahead calculation.")
            self._set_empty_matrices(test=test, num_months=num_months)
            return

        # Medelavkastning per datum, beräknad på hela tillgängliga urvalet
        # innan industrifiltret appliceras.
        df_filtered["Mean_return_ahead"] = df_filtered.groupby(self.date_col)["Return_ahead"].transform("mean")

        df_filtered["Excess_return"] = df_filtered["Return_ahead"] - df_filtered["Mean_return_ahead"]

        lower_bound = np.percentile(df_filtered["Excess_return"], 1)
        upper_bound = np.percentile(df_filtered["Excess_return"], 99)

        df_filtered["Excess_return"] = df_filtered["Excess_return"].clip(
            lower=lower_bound,
            upper=upper_bound
        )

        # Branschfilter appliceras efter att target/benchmark har beräknats
        if self.industry_filter is not None:
            df_filtered = df_filtered[df_filtered[self.industry_col] == self.industry_filter].copy()

        # Om branschfiltret ger tom data
        if len(df_filtered) == 0:
            print(f"No rows left after industry filter: {self.industry_filter}")
            self._set_empty_matrices(test=test, num_months=num_months)
            return

        print(f'Mean of excess return: {np.sum(df_filtered["Excess_return"]) / len(df_filtered["Excess_return"])}')

        if test is False:
            print("Parameters:")
            n = 1
            for p in self.parameters:
                print(f"{n}: {p}")
                n += 1

            print("Industry filter:", self.industry_filter)
            print("time_span:", self.time_span)
            print("Local min date:", df_filtered[self.date_col].min())
            print("Local max date:", df_filtered[self.date_col].max())
            print("Number of rows:", len(df_filtered))
            print("Number of companies:", df_filtered[self.id_col].nunique())

        X = []
        meta = []

        y_excess = []
        y_return = []
        y_price = []
        y_price_ahead = []

        failures = {p: 0 for p in self.parameters}

        for row in df_filtered.itertuples(index=False):

            X_list = [self._convertToFloat(getattr(row, p)) for p in self.parameters]

            if all(isinstance(x, float) for x in X_list):
                y_e = self._convertToFloat(getattr(row, "Excess_return"))
                y_r = self._convertToFloat(getattr(row, "Return_ahead"))
                y_p = self._convertToFloat(getattr(row, "PRC"))
                y_pa = self._convertToFloat(getattr(row, "PRC_ahead"))

                if all(isinstance(x, float) for x in [y_e, y_r, y_p, y_pa]):
                    meta.append({
                        "company": getattr(row, self.id_col),
                        "date_t": getattr(row, self.date_col),
                        "prc_t": getattr(row, "PRC"),
                        "prc_f": getattr(row, "PRC_ahead"),
                        "Mean_return_ahead": getattr(row, "Mean_return_ahead"),
                        "industry_group": getattr(row, "industry_group")
                    })

                    X.append(X_list)
                    y_excess.append(y_e)
                    y_return.append(y_r)
                    y_price.append(y_p)
                    y_price_ahead.append(y_pa)
            else:
                for i, p in enumerate(failures.keys()):
                    if isinstance(X_list[i], str):
                        failures[p] += 1

        if test is True:
            self.test_X = np.asarray(X, dtype=float)
            self.test_y = np.asarray(y_excess, dtype=float)
            self.test_return = np.asarray(y_return, dtype=float)
            self.test_meta = meta
            self.test_n_obs = len(X)
            self.test_n_firms = len(set(m["company"] for m in meta)) if len(meta) > 0 else 0
        else:
            self.float_X = np.asarray(X, dtype=float)
            self.float_y = np.asarray(y_excess, dtype=float)
            self.float_return = np.asarray(y_return, dtype=float)
            self.float_meta = meta
            self.data_points = self.float_X.shape[0]
            self.trained_months = num_months
            self.n_obs = len(X)
            self.n_firms = len(set(m["company"] for m in meta)) if len(meta) > 0 else 0

            print(f'Usable datapoints: {round((self.float_X.shape[0] / len(df_filtered)) * 100, 0)}%')
            for p, val in failures.items():
                if len(df_filtered) > 0 and val / len(df_filtered) > 0.05:
                    print(f"Failures in {p}: {round(val / len(df_filtered) * 100, 0)}%")

            print(f"X shape: {self.float_X.shape}")
            print(f"y shape: {self.float_y.shape}")

            if len(self.float_y) > 0:
                print(f"Mean of excess y: {np.sum(self.float_y) / len(self.float_y)}")
            else:
                print("Mean of excess y: NaN")

    def _set_empty_matrices(self, test=False, num_months=0):
        if test is True:
            self.test_X = np.empty((0, 0), dtype=float)
            self.test_y = np.asarray([], dtype=float)
            self.test_return = np.asarray([], dtype=float)
            self.test_meta = []
            self.test_n_obs = 0
            self.test_n_firms = 0
        else:
            self.float_X = np.empty((0, 0), dtype=float)
            self.float_y = np.asarray([], dtype=float)
            self.float_return = np.asarray([], dtype=float)
            self.float_meta = []
            self.data_points = 0
            self.trained_months = num_months
            self.n_obs = 0
            self.n_firms = 0

    def _runRidge(self):
        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

        X = np.asarray(self.float_X, dtype=float)
        y = np.asarray(self.float_y, dtype=float)

        alphas = np.logspace(-6, 6, 50)
        ridge_cv = RidgeCV(alphas=alphas, cv=5, fit_intercept=True)
        ridge_cv.fit(X, y)

        best_alpha = ridge_cv.alpha_

        model = Ridge(alpha=best_alpha)
        model.fit(X, y)

        self.model = model
        self.best_alpha = best_alpha
        self.coef_ = model.coef_
        self.intercept_ = model.intercept_

        self.bayesian = False
        self.BNN = False

        return model

    def _runOLS(self):
        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

        X = np.asarray(self.float_X, dtype=float)
        y = np.asarray(self.float_y, dtype=float)

        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)

        self.model = model
        self.coef_ = model.coef_.copy()
        self.intercept_ = model.intercept_

        self.bayesian = False
        self.BNN = False

        return model

    def _runLasso(self):
        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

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
        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

        X = np.asarray(self.float_X, dtype=float)
        y = np.asarray(self.float_y, dtype=float)

        l1_ratios = np.linspace(0.01, 1, 10)
        model_cv = ElasticNetCV(
            l1_ratio=l1_ratios,
            cv=5,
            max_iter=10000,
            random_state=42
        )
        model_cv.fit(X, y)

        best_alpha = model_cv.alpha_
        best_l1_ratio = model_cv.l1_ratio_

        model = ElasticNet(
            alpha=best_alpha,
            l1_ratio=best_l1_ratio,
            max_iter=10000,
            random_state=42
        )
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

        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

        X = np.asarray(self.float_X, dtype=float)
        y = np.asarray(self.float_y, dtype=float)

        self.model = MLPRegressor(
            hidden_layer_sizes=layers,
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate_init=1e-3,
            early_stopping=True,
            max_iter=1000,
            random_state=42
        )

        self.model.fit(X, y)

        self.bayesian = False
        self.BNN = False

        return self.model

    def _runBayesianRidge(self):
        if not hasattr(self, "float_X") or not hasattr(self, "float_y"):
            self.buildFloatMatrice()

        model = BayesianRidge(
            compute_score=True,
            fit_intercept=True
        )

        model.fit(self.float_X, self.float_y)

        self.model = model
        self.bayesian = True
        self.BNN = False

        return model

    def makePredAlternative(self, test_span):

        start = pd.to_datetime(test_span[0])
        end = pd.to_datetime(test_span[1])

        self.test_span = [(start.year, start.month), (end.year, end.month)]

        self.buildFloatMatrice(test=True)

        y_true_excess = self.test_y
        X = self.test_X

        y_pred_excess = self.model.predict(X)

        return y_pred_excess, y_true_excess
