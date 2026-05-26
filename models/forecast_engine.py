import pandas as pd
from .champion_selector import ChampionSelector

def run_forecast(actuals, drivers, brand, horizon=12):
    selector = ChampionSelector(horizon=horizon)
    scores, long_fc, wide_fc = selector.run_for_brand(actuals, drivers.head(horizon*actuals.brand.nunique()), brand)
    return scores, long_fc, wide_fc.head(horizon)

def apply_scenario(forecast, price_pct=0, volume_pct=0, rebate_pct=0, medicaid_mix_pct=0):
    f = forecast.copy()
    gross_factor = (1 + price_pct/100) * (1 + volume_pct/100)
    f['gross_sales'] *= gross_factor
    f['rebates'] *= (1 + rebate_pct/100) * gross_factor
    f['medicaid'] *= (1 + medicaid_mix_pct/100) * gross_factor
    for col in ['chargebacks','medicare','copay','returns','admin_fees','other_deductions']:
        f[col] *= gross_factor
    f['total_gtn'] = f[['rebates','chargebacks','medicaid','medicare','copay','returns','admin_fees','other_deductions']].sum(axis=1)
    f['net_sales'] = f['gross_sales'] - f['total_gtn']
    f['gtn_pct'] = f['total_gtn'] / f['gross_sales']
    return f
