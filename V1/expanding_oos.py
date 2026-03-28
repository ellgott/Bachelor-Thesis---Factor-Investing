"""
expanding_oos.py
────────────────
Expanding-window out-of-sample prediction för gruppens V1-projekt.

Ärver FactorInvestingModel utan att ändra den.
Stöder ALLA regressionstyper: OLS, Ridge, Lasso, ElasticNet.
Lägger till:
  1. Fixad index-hantering (date=241 vs PRC=482)
  2. Cross-sectional z-scoring per månad
  3. VIX/FRED faktor-interaktioner
  4. Expanding-window OOS prediction (ingen data leakage)
  5. Portföljkonstruktion (long/short)
  6. Performance-utvärdering
  7. MLflow-loggning (kompatibel med gruppens befintliga experiment)

Placering: V1/expanding_oos.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import (
    LinearRegression,
    RidgeCV, Ridge,
    LassoCV, Lasso,
    ElasticNetCV, ElasticNet
)
from typing import List, Dict, Optional, Tuple
import warnings
import time

from V1.test_v1_class import FactorInvestingModel
from V1.Parametrar_enum import (
    Alla_parametrar, Factors, Macro, Sentiment,
    regressionType
)

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
# Regressions-runners (en per typ)
# ══════════════════════════════════════════════════════════════

def _fit_ols(X, y):
    model = LinearRegression(fit_intercept=True)
    model.fit(X, y)
    return np.concatenate([[model.intercept_], model.coef_]), {'n_nonzero': int(np.sum(model.coef_ != 0))}


def _fit_ridge(X, y):
    alphas = np.logspace(-6, 6, 50)
    model = RidgeCV(alphas=alphas, fit_intercept=True, cv=5)
    model.fit(X, y)
    return np.concatenate([[model.intercept_], model.coef_]), {
        'alpha': model.alpha_,
        'n_nonzero': int(np.sum(model.coef_ != 0))
    }


def _fit_lasso(X, y):
    model = LassoCV(fit_intercept=True, cv=5, max_iter=10000, random_state=42)
    model.fit(X, y)
    return np.concatenate([[model.intercept_], model.coef_]), {
        'alpha': model.alpha_,
        'n_nonzero': int(np.sum(model.coef_ != 0))
    }


def _fit_elasticnet(X, y):
    model = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=np.logspace(-4, 1, 30),
        fit_intercept=True, cv=5, max_iter=5000, random_state=42
    )
    model.fit(X, y)
    return np.concatenate([[model.intercept_], model.coef_]), {
        'alpha': model.alpha_,
        'l1_ratio': model.l1_ratio_,
        'n_nonzero': int(np.sum(model.coef_ != 0))
    }


REGRESSION_DISPATCH = {
    'ols':        _fit_ols,
    'ridge':      _fit_ridge,
    'lasso':      _fit_lasso,
    'elasticnet': _fit_elasticnet,
}


class ExpandingOOSModel(FactorInvestingModel):
    """
    Ärver FactorInvestingModel och lägger till expanding-window OOS
    med valfri regressionstyp (OLS, Ridge, Lasso, ElasticNet),
    z-scoring, interaktionstermer, portföljkonstruktion och MLflow-loggning.

    Alla befintliga metoder (runRidge, runOLS, makePred, etc.) fungerar
    exakt som innan.
    """

    # ── Konfiguration ──
    VIX_INTERACT_FACTORS = ["REV1", "VOL12", "LEVERAGE", "MOM12_1", "MOM6_1"]
    FRED_INTERACT_PAIRS = [
        ("credit_spread", "LEVERAGE"),
        ("term_spread",   "MOM12_1"),
        ("inflation_yoy", "EP"),
        ("ip_growth_yoy", "ROA"),
    ]

    def __init__(self):
        super().__init__()
        self._panel = None
        self._oos_results = None
        self._portfolios = {}
        self._train_stats = []
        self._features = []
        self._reg_type = None

    def chooseParametres(self, parameters, time_span, dt=3):
        """
        Överskuggar förälderns chooseParametres.
        Filtrerar bort parametrar som inte finns i JSON-filen
        och hanterar datum utan att förlita sig på resolve_month_date.
        """
        # Kolla vilka parametrar som faktiskt finns i JSON
        sample_company = self.file[list(self.file.keys())[0]]
        available = set(sample_company.keys())
        valid_params = [p for p in parameters if p in available]
        skipped = [p for p in parameters if p not in available]

        if skipped:
            print(f"OBS: Följande parametrar saknas i JSON och hoppas över: {skipped}")
            print(f"     Kör add_sentiment_to_merged.py om du vill ha VIX/VVIX/FG")

        self.parametres = valid_params
        self.dt = dt

        # Hitta bästa matchande datum (year+month) utan resolve_month_date
        dates = sample_company['date']
        parsed = pd.to_datetime(dates)

        start_target = pd.to_datetime(time_span[0])
        end_target = pd.to_datetime(time_span[1])

        # Hitta första datum med rätt år+månad eller närmast efter
        start_match = None
        for d in parsed:
            if d >= start_target.replace(day=1):
                start_match = d
                break
        if start_match is None:
            start_match = parsed[0]

        # Hitta sista datum med rätt år+månad eller närmast före
        end_match = None
        for d in reversed(parsed):
            if d <= end_target + pd.offsets.MonthEnd(0):
                end_match = d
                break
        if end_match is None:
            end_match = parsed[-1]

        self.time_span = [str(start_match.date()), str(end_match.date())]
        print(f"Parametrar: {len(valid_params)} (av {len(parameters)} valda)")
        print(f"Tidsperiod: {self.time_span[0]} → {self.time_span[1]}")

    # ══════════════════════════════════════════════════════════
    # 1. FIXAD INDEX-HANTERING
    # ══════════════════════════════════════════════════════════

    def _get_aligned_index(self, company: dict, param: str, date_idx: int) -> int:
        """
        merged_dic_v1.js har två olika arraylängder:
          - 'date' och beräknade faktorer (BM, MOM12_1, etc.): 241 element
          - Rå CRSP-fält (PRC, RET, BID, ASK, VOL, TICKER, etc.): 482 element

        Index i i date-arrayen motsvarar INTE index i i PRC-arrayen.
        Denna metod mappar korrekt.
        """
        n_dates = len(company.get('date', []))
        n_param = len(company.get(param, []))

        if n_param == n_dates:
            return date_idx
        elif n_dates > 0 and n_param == n_dates * 2:
            return date_idx * 2
        else:
            return date_idx

    def _buildMatrice(self):
        """Överskuggar förälderns _buildMatrice med korrekt index-hantering."""
        columns = []
        y = []
        meta = []

        start_dt = pd.to_datetime(self.time_span[0])
        end_dt = pd.to_datetime(self.time_span[1])

        for key in self.file.keys():
            company = self.file[key]
            dates = company['date']
            parsed_dates = pd.to_datetime(dates)
            n_dates = len(dates)

            valid_idx = [i for i, d in enumerate(parsed_dates)
                         if start_dt <= d <= end_dt]
            if not valid_idx:
                continue

            for i in valid_idx:
                j = i + self.dt
                if j >= n_dates:
                    continue
                if pd.to_datetime(dates[j]) > end_dt:
                    continue

                prc_i = self._get_aligned_index(company, 'PRC', i)
                prc_j = self._get_aligned_index(company, 'PRC', j)
                if prc_i >= len(company['PRC']) or prc_j >= len(company['PRC']):
                    continue

                prc_t_f = self._safe_float(company['PRC'][prc_i])
                prc_f_f = self._safe_float(company['PRC'][prc_j])
                if prc_t_f is None or prc_f_f is None:
                    continue

                row = []
                add = True
                for param in self.parametres:
                    idx = self._get_aligned_index(company, param, i)
                    if idx >= len(company.get(param, [])):
                        add = False
                        break
                    v = self._safe_float(company[param][idx])
                    if v is None:
                        add = False
                        break
                    row.append(v)

                if add:
                    columns.append(row)
                    y.append(prc_f_f / prc_t_f - 1.0)
                    meta.append({
                        'company': key,
                        'date_t': dates[i],
                        'date_f': dates[j],
                        'i': i, 'j': j,
                        'prc_t': prc_t_f,
                        'prc_f': prc_f_f
                    })

        self.X = np.asarray(columns, dtype=float) if columns else np.empty((0, len(self.parametres)))
        self.y = np.asarray(y, dtype=float)
        self.meta = meta

    # ══════════════════════════════════════════════════════════
    # 2. PANEL-BYGGARE
    # ══════════════════════════════════════════════════════════

    def build_panel(self) -> pd.DataFrame:
        if not hasattr(self, 'float_X'):
            self.buildFloatMatrice()

        records = []
        for row, y_val, m in zip(self.float_X, self.float_y, self.float_meta):
            rec = {'company': m['company'], 'date': m['date_t']}
            for param_name, val in zip(self.parametres, row):
                rec[param_name] = val
            rec['fwd_ret'] = y_val
            rec['prc_t'] = m['prc_t']
            records.append(rec)

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['company', 'date']).reset_index(drop=True)
        self._panel = df
        print(f"Panel: {len(df):,} rader, {df['company'].nunique()} bolag, "
              f"{df['date'].nunique()} mån ({df['date'].min():%Y-%m} → {df['date'].max():%Y-%m})")
        return df

    # ══════════════════════════════════════════════════════════
    # 3. Z-SCORING & INTERAKTIONER
    # ══════════════════════════════════════════════════════════

    def _zscore_cross_sectional(self, df, factors):
        z_names = []
        for f in factors:
            if f not in df.columns:
                continue
            z_col = f"z_{f}"
            g = df.groupby('date')[f]
            df[z_col] = (df[f] - g.transform('mean')) / g.transform('std')
            df[z_col] = df[z_col].replace([np.inf, -np.inf], np.nan).fillna(0)
            z_names.append(z_col)
        return df, z_names

    def _build_interactions(self, df, z_factors):
        interaction_names = []

        vix_col = next((c for c in ['z_VIX', 'VIX'] if c in df.columns), None)
        if vix_col:
            for fac in self.VIX_INTERACT_FACTORS:
                z_fac = f"z_{fac}"
                if z_fac in z_factors:
                    name = f"VIX_x_{fac}"
                    df[name] = df[vix_col] * df[z_fac]
                    interaction_names.append(name)

        for macro_var, stock_fac in self.FRED_INTERACT_PAIRS:
            z_m, z_s = f"z_{macro_var}", f"z_{stock_fac}"
            if z_m in z_factors and z_s in z_factors:
                name = f"FRED_{macro_var}_x_{stock_fac}"
                df[name] = df[z_m] * df[z_s]
                interaction_names.append(name)

        if interaction_names:
            print(f"Interaktionstermer: {len(interaction_names)}")
        return df, interaction_names

    # ══════════════════════════════════════════════════════════
    # 4. EXPANDING-WINDOW OOS
    # ══════════════════════════════════════════════════════════

    def run_expanding_oos(self, reg_type='elasticnet',
                          val_months=42, live_months=42,
                          rebal_months=3, add_interactions=True):
        """
        Expanding-window OOS med valfri regressionstyp.

        Args:
            reg_type: 'ols', 'ridge', 'lasso', eller 'elasticnet'
            val_months: Antal valideringsmånader
            live_months: Antal live/test-månader
            rebal_months: Hur ofta modellen refittas
            add_interactions: Om VIX/FRED-interaktioner ska skapas
        """
        if reg_type not in REGRESSION_DISPATCH:
            raise ValueError(f"reg_type måste vara en av: {list(REGRESSION_DISPATCH.keys())}")

        self._reg_type = reg_type
        fit_fn = REGRESSION_DISPATCH[reg_type]
        print(f"Regressionstyp: {reg_type.upper()}")

        if self._panel is None:
            self.build_panel()

        df = self._panel.copy()
        stock_factors = [p for p in self.parametres if p in df.columns]
        df, z_names = self._zscore_cross_sectional(df, stock_factors)

        interaction_names = []
        if add_interactions:
            df, interaction_names = self._build_interactions(df, z_names)

        features = z_names + interaction_names
        coverage = df[features].notna().mean()
        features = [f for f in features if coverage[f] >= 0.30]
        print(f"Features (≥30% täckning): {len(features)}")

        months = sorted(df['date'].unique())
        n_total = len(months)
        live_start_idx = max(n_total - live_months, 0)
        val_start_idx = max(live_start_idx - val_months, 24)
        if val_start_idx >= live_start_idx:
            live_start_idx = min(val_start_idx + val_months, n_total)

        train_end = months[val_start_idx - 1]
        val_end = months[live_start_idx - 1] if live_start_idx > 0 else months[-1]

        print(f"\n{'='*60}")
        print(f"TRAIN:      → {pd.Timestamp(train_end):%Y-%m}  ({val_start_idx} mån)")
        print(f"VALIDATION: → {pd.Timestamp(val_end):%Y-%m}  ({live_start_idx - val_start_idx} mån)")
        print(f"LIVE:       → {pd.Timestamp(months[-1]):%Y-%m}  ({n_total - live_start_idx} mån)")
        print(f"{'='*60}")

        results = {'val': [], 'live': []}
        self._train_stats = []

        val_list = [m for m in months if train_end < m <= val_end]
        live_list = [m for m in months if m > val_end]

        print(f"\n── VALIDATION ({reg_type.upper()}) ──")
        results['val'] = self._predict_period(df, features, val_list, rebal_months, fit_fn, "val")
        print(f"\n── LIVE ({reg_type.upper()}) ──")
        results['live'] = self._predict_period(df, features, live_list, rebal_months, fit_fn, "live")

        compiled = {}
        for period in ['val', 'live']:
            if results[period]:
                compiled[period] = pd.concat(results[period], ignore_index=True)
                print(f"{period.upper()}: {len(compiled[period]):,} pred, "
                      f"{compiled[period]['date'].nunique()} mån")

        self._oos_results = compiled
        self._features = features
        return compiled

    def _predict_period(self, df, features, pred_months, rebal_months, fit_fn, label):
        results = []
        current_params = None
        t0 = time.time()

        for i, T in enumerate(pred_months):
            do_fit = (i % rebal_months == 0) or current_params is None

            if do_fit:
                train = df.loc[df['date'] < T, features + ['fwd_ret']].dropna()
                if len(train) < 50:
                    continue

                try:
                    params, info = fit_fn(train[features].values, train['fwd_ret'].values)
                    current_params = params

                    y_hat = params[0] + train[features].values @ params[1:]
                    y_true = train['fwd_ret'].values
                    ss_res = np.sum((y_true - y_hat)**2)
                    ss_tot = np.sum((y_true - y_true.mean())**2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

                    stat = {'date': T, 'period': label, 'R2': r2,
                            'n_train': len(train), 'n_features': len(features)}
                    stat.update(info)
                    self._train_stats.append(stat)

                    if i % 6 == 0:
                        n_nz = info.get('n_nonzero', len(features))
                        extra = ""
                        if 'alpha' in info:
                            extra += f", α={info['alpha']:.4e}"
                        if 'l1_ratio' in info:
                            extra += f", l1={info['l1_ratio']:.2f}"
                        print(f"  {pd.Timestamp(T):%Y-%m}: R²={r2:.4f}, "
                              f"nonzero={n_nz}/{len(features)}{extra}, "
                              f"n={len(train)} ({time.time()-t0:.0f}s)")
                except Exception as e:
                    print(f"  Misslyckades vid {pd.Timestamp(T):%Y-%m}: {e}")
                    continue

            test = df.loc[df['date'] == T].dropna(subset=features + ['fwd_ret']).copy()
            if len(test) < 5 or current_params is None:
                continue

            test['pred_ret'] = current_params[0] + test[features].values @ current_params[1:]
            test['actual_ret'] = test['fwd_ret']
            results.append(test[['company', 'date', 'pred_ret', 'actual_ret', 'prc_t']].copy())

        return results

    # ══════════════════════════════════════════════════════════
    # 5. PORTFÖLJER
    # ══════════════════════════════════════════════════════════

    def build_portfolios(self, n_long=20, n_short=10, rebal_months=3):
        if self._oos_results is None:
            raise ValueError("Kör run_expanding_oos() först.")

        for period in ['val', 'live']:
            if period not in self._oos_results:
                continue
            oos = self._oos_results[period]
            pred_dates = sorted(oos['date'].unique())
            rebal_dates = set(pred_dates[::rebal_months])
            records = []
            cur_longs = cur_shorts = None

            for d in pred_dates:
                md = oos[oos['date'] == d].dropna(subset=['pred_ret', 'actual_ret'])
                if len(md) < n_long + n_short:
                    continue
                if d in rebal_dates or cur_longs is None:
                    ranked = md.sort_values('pred_ret', ascending=False)
                    cur_longs = set(ranked.head(n_long)['company'])
                    cur_shorts = set(ranked.tail(n_short)['company'])
                    is_rebal = True
                else:
                    is_rebal = False

                long_ret = md[md['company'].isin(cur_longs)]['actual_ret'].mean()
                short_ret = md[md['company'].isin(cur_shorts)]['actual_ret'].mean()
                records.append({
                    'date': d, 'long_ret': long_ret, 'short_ret': short_ret,
                    'ls_ret': 0.5 * long_ret - 0.5 * short_ret,
                    'n_long': len(md[md['company'].isin(cur_longs)]),
                    'n_short': len(md[md['company'].isin(cur_shorts)]),
                    'rebalanced': is_rebal
                })

            if records:
                self._portfolios[period] = pd.DataFrame(records)
                print(f"{period.upper()}: {len(records)} portföljmånader")

    # ══════════════════════════════════════════════════════════
    # 6. METRICS (kompatibla med gruppens MLflow-metrics)
    # ══════════════════════════════════════════════════════════

    def compute_all_metrics(self, period='live'):
        """
        Beräknar exakt samma 18 metrics som gruppens ValidationV1_sc +
        runtest_V1.py loggar till MLflow.
        """
        metrics = {}

        if self._oos_results is None or period not in self._oos_results:
            return metrics

        oos = self._oos_results[period].dropna(subset=['pred_ret', 'actual_ret'])
        if len(oos) < 20:
            return metrics

        pred = oos['pred_ret'].values
        actual = oos['actual_ret'].values
        residuals = actual - pred
        n = len(actual)
        k = len(self._features) if self._features else 1

        mse = np.mean(residuals**2)
        metrics['MSE'] = mse
        metrics['RMSE'] = np.sqrt(mse)
        metrics['MAE'] = np.mean(np.abs(residuals))

        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((actual - actual.mean())**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        metrics['R2'] = r2
        metrics['Adj_R2'] = (1 - (1 - r2) * (n - 1) / (n - k - 1)) if n > k + 1 and ss_tot > 0 else 0.0

        if period in self._portfolios:
            p = self._portfolios[period]
            rets = p['long_ret'].values
            r_clean = rets[~np.isnan(rets)]
            if len(r_clean) > 0:
                avg = np.mean(r_clean)
                metrics['Ann_Return'] = (1 + avg)**12 - 1
                metrics['Volatility'] = np.std(r_clean, ddof=1) * np.sqrt(12)
                metrics['Sharpe'] = metrics['Ann_Return'] / metrics['Volatility'] if metrics['Volatility'] > 0 else 0.0
                cum = np.cumprod(1 + r_clean)
                peak = np.maximum.accumulate(cum)
                metrics['Max_Drawdown'] = float(((cum - peak) / peak).min())
                metrics['Hit_Rate'] = float(np.mean(r_clean > 0))
                metrics['Months'] = float(len(r_clean))
                metrics['Turnover'] = float(p['rebalanced'].sum() / len(p)) if len(p) > 0 else 0.0

        monthly_ics = []
        for _, g in oos.groupby('date'):
            if len(g) < 5:
                continue
            ic = g['pred_ret'].corr(g['actual_ret'])
            if np.isfinite(ic):
                monthly_ics.append(ic)

        if monthly_ics:
            metrics['Mean_IC'] = float(np.mean(monthly_ics))
            metrics['IC_Std'] = float(np.std(monthly_ics))
            metrics['IC_IR'] = float(np.mean(monthly_ics) / np.std(monthly_ics)) if np.std(monthly_ics) > 0 else 0.0
            metrics['Pct_Positive_IC'] = float(np.mean(np.array(monthly_ics) > 0))
            metrics['IC_Months'] = float(len(monthly_ics))

        metrics['Mean over/undershoot'] = float(np.mean(actual - pred))

        return metrics

    # ══════════════════════════════════════════════════════════
    # 7. MLFLOW-LOGGNING
    # ══════════════════════════════════════════════════════════

    def log_to_mlflow(self, experiment_name="V1 Evaluation",
                      run_name=None, period='live', extra_tags=None):
        """
        Loggar till MLflow med exakt samma format som gruppens
        runtest_V1.py.
        """
        try:
            import mlflow
        except ImportError:
            print("MLflow inte installerat. Kör: pip install mlflow")
            return

        metrics = self.compute_all_metrics(period)
        if not metrics:
            print("Inga metrics att logga.")
            return

        reg_name = self._reg_type or 'unknown'
        if run_name is None:
            run_name = f"{reg_name} Evaluation"

        training_specs = {
            'Training dates': str(self.time_span),
            'Months predicted ahead': str(self.dt),
            'Regression type': reg_name,
            'Test dates': f"{period} period (expanding window)",
            'Training parametres': str(self.parametres),
        }
        if self._features:
            training_specs['N_features_z_and_interactions'] = str(len(self._features))

        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=run_name):
            for key, val in training_specs.items():
                mlflow.log_param(key, val)

            mlflow.set_tag(reg_name, str(self.dt))
            mlflow.set_tag('method', 'expanding_window')
            mlflow.set_tag('period', period)
            if extra_tags:
                for k, v in extra_tags.items():
                    mlflow.set_tag(k, str(v))

            for key, val in metrics.items():
                if isinstance(val, (int, float)) and np.isfinite(val):
                    mlflow.log_metric(key, val)

        print(f"✓ MLflow: experiment='{experiment_name}', run='{run_name}' ({reg_name}, {period})")

    # ══════════════════════════════════════════════════════════
    # 8. PLOTS
    # ══════════════════════════════════════════════════════════

    def plot_cumulative(self):
        n_periods = sum(1 for p in ['val', 'live'] if p in self._portfolios)
        if n_periods == 0:
            print("Inga portföljer. Kör build_portfolios() först.")
            return
        fig, axes = plt.subplots(1, n_periods, figsize=(8 * n_periods, 5))
        if n_periods == 1: axes = [axes]
        idx = 0
        reg_label = (self._reg_type or '').upper()
        for period, title in [('val', 'VALIDATION'), ('live', 'LIVE (True OOS)')]:
            if period not in self._portfolios: continue
            p = self._portfolios[period]
            axes[idx].plot(p['date'], (1 + p['long_ret']).cumprod(), label='Long', lw=2)
            axes[idx].plot(p['date'], (1 + p['ls_ret']).cumprod(), label='Long/Short', lw=1.5, ls='--')
            axes[idx].set_title(f'{reg_label} — Kumulativ avkastning — {title}')
            axes[idx].set_ylabel('Tillväxt (1 kr)')
            axes[idx].legend(); axes[idx].grid(alpha=0.3)
            idx += 1
        fig.tight_layout(); plt.show()

    def plot_monthly_ic(self):
        if not self._oos_results: return
        n = sum(1 for p in ['val', 'live'] if p in self._oos_results)
        fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
        if n == 1: axes = [axes]
        idx = 0
        reg_label = (self._reg_type or '').upper()
        for period, title in [('val', 'VALIDATION IC'), ('live', 'LIVE IC')]:
            if period not in self._oos_results: continue
            oos = self._oos_results[period]
            ic = oos.groupby('date').apply(lambda g: g['pred_ret'].corr(g['actual_ret']))
            colors = ['green' if v > 0 else 'red' for v in ic.values]
            axes[idx].bar(ic.index, ic.values, width=25, alpha=0.6, color=colors)
            axes[idx].axhline(ic.mean(), color='blue', ls='--', lw=1.5,
                              label=f'Mean IC = {ic.mean():.4f}')
            axes[idx].axhline(0, color='black', lw=0.5)
            axes[idx].set_title(f'{reg_label} — {title}'); axes[idx].legend(); axes[idx].grid(alpha=0.3)
            idx += 1
        fig.tight_layout(); plt.show()

    def plot_diagnostics(self):
        if not self._train_stats:
            print("Inga diagnostik. Kör run_expanding_oos() först.")
            return
        stats = pd.DataFrame(self._train_stats)
        has_alpha = 'alpha' in stats.columns and stats['alpha'].notna().any()
        has_l1 = 'l1_ratio' in stats.columns and stats['l1_ratio'].notna().any()
        n_plots = 1 + int(has_alpha) + int(has_l1)
        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
        if n_plots == 1: axes = [axes]
        reg_label = (self._reg_type or '').upper()

        pi = 0
        if has_alpha:
            axes[pi].semilogy(stats['date'], stats['alpha'], marker='.', ms=3)
            axes[pi].set_title(f'{reg_label}: α per rebalansering'); axes[pi].grid(alpha=0.3, which='both')
            pi += 1
        if has_l1:
            axes[pi].plot(stats['date'], stats['l1_ratio'], marker='.', ms=3)
            axes[pi].set_title(f'{reg_label}: L1 ratio'); axes[pi].set_ylim(-0.05, 1.05); axes[pi].grid(alpha=0.3)
            pi += 1
        axes[pi].plot(stats['date'], stats['n_nonzero'], marker='.', ms=3)
        axes[pi].axhline(stats['n_features'].iloc[0], color='red', ls='--',
                        label=f"Totalt: {stats['n_features'].iloc[0]}")
        axes[pi].set_title(f'{reg_label}: icke-noll koefficienter'); axes[pi].legend(); axes[pi].grid(alpha=0.3)

        fig.tight_layout(); plt.show()

    # ══════════════════════════════════════════════════════════
    # 9. KÖR ALLT (en regressionstyp)
    # ══════════════════════════════════════════════════════════

    def run_full_pipeline(self, parameters=None, time_span=None,
                          dt=1, reg_type='elasticnet',
                          val_months=42, live_months=42,
                          rebal_months=3, n_long=20, n_short=10,
                          log_mlflow=False, experiment_name="V1 Evaluation"):
        """
        Kör hela pipelinen med en vald regressionstyp.

        Args:
            reg_type: 'ols', 'ridge', 'lasso', eller 'elasticnet'
            log_mlflow: True → loggar till MLflow
        """
        if parameters is None:
            parameters = [p.value for p in Factors]
        if time_span is None:
            time_span = ['2005-01-31', '2024-12-31']

        print("═" * 60)
        print(f"  {reg_type.upper()} EXPANDING-WINDOW OOS PIPELINE")
        print("═" * 60)
        print(f"  Parametrar: {len(parameters)}")
        print(f"  Period: {time_span[0]} → {time_span[1]}")
        print(f"  dt: {dt} mån\n")

        self.chooseParametres(parameters, time_span, dt=dt)
        self.buildFloatMatrice()
        self.build_panel()
        self.run_expanding_oos(reg_type=reg_type, val_months=val_months,
                               live_months=live_months, rebal_months=rebal_months)
        self.build_portfolios(n_long=n_long, n_short=n_short,
                              rebal_months=rebal_months)

        for period in ['val', 'live']:
            m = self.compute_all_metrics(period)
            if m:
                label = 'VALIDATION' if period == 'val' else 'LIVE'
                print(f"\n{'='*50}")
                print(f"  {reg_type.upper()} — {label} METRICS")
                print(f"{'='*50}")
                for k, v in m.items():
                    print(f"  {k:25s}: {v:.6f}" if isinstance(v, float) else f"  {k:25s}: {v}")

        if log_mlflow:
            for period in ['val', 'live']:
                if period in self._oos_results:
                    self.log_to_mlflow(experiment_name=experiment_name, period=period)

        self.plot_cumulative()
        self.plot_monthly_ic()
        self.plot_diagnostics()

    # ══════════════════════════════════════════════════════════
    # 10. KÖR ALLA REGRESSIONSTYPER
    # ══════════════════════════════════════════════════════════

    def compare_all_regressions(self, parameters=None, time_span=None,
                                 dt=1, val_months=42, live_months=42,
                                 rebal_months=3, n_long=20, n_short=10,
                                 log_mlflow=False, experiment_name="V1 Evaluation"):
        """
        Kör alla fyra regressionstyper och jämför deras metrics.

        Returnerar en DataFrame med metrics per regressionstyp.
        """
        if parameters is None:
            parameters = [p.value for p in Factors]
        if time_span is None:
            time_span = ['2005-01-31', '2024-12-31']

        all_metrics = {}

        for reg_type in ['ols', 'ridge', 'lasso', 'elasticnet']:
            print(f"\n{'█'*60}")
            print(f"  {reg_type.upper()}")
            print(f"{'█'*60}\n")

            # Ny instans för varje regression
            model = ExpandingOOSModel()
            model.chooseParametres(parameters, time_span, dt=dt)
            model.buildFloatMatrice()
            model.build_panel()
            model.run_expanding_oos(reg_type=reg_type, val_months=val_months,
                                    live_months=live_months, rebal_months=rebal_months)
            model.build_portfolios(n_long=n_long, n_short=n_short,
                                   rebal_months=rebal_months)

            for period in ['val', 'live']:
                m = model.compute_all_metrics(period)
                if m:
                    key = f"{reg_type}_{period}"
                    all_metrics[key] = m

                    if log_mlflow:
                        model.log_to_mlflow(experiment_name=experiment_name, period=period)

        # Sammanställ jämförelse
        if all_metrics:
            comparison = pd.DataFrame(all_metrics).T
            print(f"\n{'═'*70}")
            print("  JÄMFÖRELSE — ALLA REGRESSIONER")
            print(f"{'═'*70}")
            key_cols = [c for c in ['R2', 'Sharpe', 'Ann_Return', 'Max_Drawdown',
                                     'Mean_IC', 'IC_IR', 'Hit_Rate'] if c in comparison.columns]
            print(comparison[key_cols].round(4).to_string())
            return comparison

        return pd.DataFrame()


if __name__ == "__main__":
    model = ExpandingOOSModel()

    # Kör alla fyra och jämför:
    comparison = model.compare_all_regressions(
        parameters=[p.value for p in Factors] + [p.value for p in Macro],
        time_span=['2005-01-31', '2024-12-31'],
        dt=1, n_long=15, n_short=10,
        log_mlflow=True
    )
