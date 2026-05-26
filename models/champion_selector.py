import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from .metrics import mape, wmape, bias_pct

FEATURES = [
    't','month_num','units','wac_price','commercial_mix_pct','medicaid_mix_pct','medicare_mix_pct',
    'channel_specialty_pct','channel_retail_pct','channel_institution_pct'
]

class ChampionSelector:
    def __init__(self, horizon=12, holdout=9):
        self.horizon = horizon
        self.holdout = holdout
        self.metrics = ['gross_sales','rebates','chargebacks','medicaid','medicare','copay','returns','admin_fees','other_deductions']

    def _prep(self, df):
        d = df.copy().sort_values('month')
        d['month'] = pd.to_datetime(d['month'])
        d['t'] = np.arange(len(d))
        d['month_num'] = d['month'].dt.month
        return d

    def _future_features(self, hist, drivers):
        f = drivers.copy().sort_values('month')
        f['month'] = pd.to_datetime(f['month'])
        f['t'] = np.arange(len(hist), len(hist)+len(f))
        f['month_num'] = f['month'].dt.month
        f['units'] = f['forecast_units']
        f['wac_price'] = f['forecast_wac_price']
        return f

    def _candidate_models(self):
        return {
            'Ridge Regression': Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=1.0))]),
            'Random Forest': RandomForestRegressor(n_estimators=180, max_depth=5, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42, max_depth=3),
        }

    def run_for_brand(self, actuals, drivers, brand):
        hist = self._prep(actuals[actuals['brand'] == brand])
        future = self._future_features(hist, drivers[drivers['brand'] == brand])
        results, forecasts = [], []
        train = hist.iloc[:-self.holdout]
        valid = hist.iloc[-self.holdout:]
        for metric in self.metrics:
            candidates = self._candidate_models()
            # naive moving average
            ma_pred = np.repeat(train[metric].tail(6).mean(), len(valid))
            rows = [{'metric':metric,'model':'6M Moving Average','mape':mape(valid[metric], ma_pred),'wmape':wmape(valid[metric], ma_pred),'bias_pct':bias_pct(valid[metric], ma_pred)}]
            # exp smoothing
            try:
                ets = ExponentialSmoothing(train[metric], trend='add', seasonal='add', seasonal_periods=12).fit(optimized=True)
                ets_pred = ets.forecast(len(valid))
                rows.append({'metric':metric,'model':'Exp. Smoothing','mape':mape(valid[metric], ets_pred),'wmape':wmape(valid[metric], ets_pred),'bias_pct':bias_pct(valid[metric], ets_pred)})
            except Exception:
                pass
            for name, model in candidates.items():
                model.fit(train[FEATURES], train[metric])
                pred = model.predict(valid[FEATURES])
                rows.append({'metric':metric,'model':name,'mape':mape(valid[metric], pred),'wmape':wmape(valid[metric], pred),'bias_pct':bias_pct(valid[metric], pred)})
            score_df = pd.DataFrame(rows).sort_values(['mape','wmape']).reset_index(drop=True)
            champion = score_df.iloc[0].to_dict()
            results.extend(score_df.to_dict('records'))
            # fit champion on full history and forecast
            if champion['model'] == '6M Moving Average':
                yhat = np.repeat(hist[metric].tail(6).mean(), len(future))
            elif champion['model'] == 'Exp. Smoothing':
                try:
                    model = ExponentialSmoothing(hist[metric], trend='add', seasonal='add', seasonal_periods=12).fit(optimized=True)
                    yhat = model.forecast(len(future)).values
                except Exception:
                    yhat = np.repeat(hist[metric].tail(6).mean(), len(future))
            else:
                model = self._candidate_models()[champion['model']]
                model.fit(hist[FEATURES], hist[metric])
                yhat = model.predict(future[FEATURES])
            for month, val in zip(future['month'], yhat):
                forecasts.append({'month':month,'brand':brand,'metric':metric,'forecast':max(float(val),0),'champion_model':champion['model'],'mape':champion['mape']})
        scores = pd.DataFrame(results)
        fc = pd.DataFrame(forecasts)
        wide = fc.pivot_table(index=['month','brand'], columns='metric', values='forecast').reset_index()
        wide['total_gtn'] = wide[['rebates','chargebacks','medicaid','medicare','copay','returns','admin_fees','other_deductions']].sum(axis=1)
        wide['net_sales'] = wide['gross_sales'] - wide['total_gtn']
        wide['gtn_pct'] = wide['total_gtn'] / wide['gross_sales']
        return scores, fc, wide
