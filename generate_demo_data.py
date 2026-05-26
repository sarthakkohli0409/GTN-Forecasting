import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
base = Path(__file__).parent
out = base / 'data'
out.mkdir(exist_ok=True)
months = pd.date_range('2022-01-01', periods=48, freq='MS')
brands = [
    {'brand':'Dovato','base_units':42000,'wac':3050,'growth':0.012,'gtn':0.36},
    {'brand':'Cabenuva','base_units':18000,'wac':4300,'growth':0.022,'gtn':0.31},
    {'brand':'Juluca','base_units':25000,'wac':2850,'growth':-0.002,'gtn':0.34},
]
rows=[]
for b in brands:
    for i, m in enumerate(months):
        season = 1 + 0.06*np.sin(2*np.pi*(i%12)/12) + (0.035 if m.month in [3,6,9,12] else 0)
        units = b['base_units']*((1+b['growth'])**i)*season*np.random.normal(1,0.035)
        wac = b['wac']*((1.045)**(i//12))
        gross = units*wac
        commercial_mix = np.clip(0.58 - 0.0015*i + np.random.normal(0,0.01),0.45,0.7)
        medicaid_mix = np.clip(0.16 + 0.0012*i + np.random.normal(0,0.007),0.1,0.25)
        medicare_mix = np.clip(0.20 + 0.0005*i + np.random.normal(0,0.006),0.15,0.27)
        specialty_mix = np.clip(0.52 + 0.002*i + np.random.normal(0,0.012),0.45,0.68)
        retail_mix = np.clip(0.35 - 0.001*i + np.random.normal(0,0.010),0.22,0.42)
        institution_mix = max(0.03, 1-specialty_mix-retail_mix)
        rebate_rate = b['gtn']*0.48 + medicaid_mix*0.22 + (0.012 if i>30 else 0) + np.random.normal(0,0.006)
        chargeback_rate = 0.045 + institution_mix*0.06 + np.random.normal(0,0.003)
        medicaid_rate = medicaid_mix*(0.32 + np.random.normal(0,0.015))
        medicare_rate = medicare_mix*(0.18 + np.random.normal(0,0.010))
        copay_rate = commercial_mix*(0.035 + np.random.normal(0,0.004))
        returns_rate = 0.012 + (0.018 if m.month==1 else 0) + np.random.normal(0,0.003)
        admin_fee_rate = 0.018 + np.random.normal(0,0.002)
        other_rate = 0.012 + np.random.normal(0,0.002)
        if b['brand']=='Cabenuva' and i in [27,28,29]: rebate_rate += 0.025
        rebates = gross*max(rebate_rate,0)
        chargebacks = gross*max(chargeback_rate,0)
        medicaid = gross*max(medicaid_rate,0)
        medicare = gross*max(medicare_rate,0)
        copay = gross*max(copay_rate,0)
        returns = gross*max(returns_rate,0)
        admin_fees = gross*max(admin_fee_rate,0)
        other = gross*max(other_rate,0)
        total_gtn = rebates+chargebacks+medicaid+medicare+copay+returns+admin_fees+other
        net = gross-total_gtn
        rows.append(dict(month=m.strftime('%Y-%m-%d'),brand=b['brand'],gross_sales=round(gross,2),units=round(units,0),wac_price=round(wac,2),rebates=round(rebates,2),chargebacks=round(chargebacks,2),medicaid=round(medicaid,2),medicare=round(medicare,2),copay=round(copay,2),returns=round(returns,2),admin_fees=round(admin_fees,2),other_deductions=round(other,2),total_gtn=round(total_gtn,2),net_sales=round(net,2),gtn_pct=round(total_gtn/gross,4),commercial_mix_pct=round(commercial_mix,4),medicaid_mix_pct=round(medicaid_mix,4),medicare_mix_pct=round(medicare_mix,4),channel_specialty_pct=round(specialty_mix,4),channel_retail_pct=round(retail_mix,4),channel_institution_pct=round(institution_mix,4)))
actuals=pd.DataFrame(rows)
actuals.to_csv(out/'gtn_actuals.csv',index=False)

future_months = pd.date_range(months[-1]+pd.offsets.MonthBegin(1), periods=12, freq='MS')
rows=[]
for b in brands:
    hist=actuals[actuals.brand==b['brand']].copy()
    last_units=hist.units.iloc[-1]
    last_wac=hist.wac_price.iloc[-1]
    for j,m in enumerate(future_months, start=1):
        annual_increase = 0.045 if m.month==1 else 0
        rows.append(dict(month=m.strftime('%Y-%m-%d'),brand=b['brand'],forecast_units=round(last_units*((1+b['growth'])**j)*(1+0.04*np.sin(2*np.pi*(m.month-1)/12)),0),forecast_wac_price=round(last_wac*(1+annual_increase),2),price_increase_pct=annual_increase,volume_growth_pct=b['growth'],channel_retail_pct=round(hist.channel_retail_pct.tail(6).mean()-0.0005*j,4),channel_specialty_pct=round(hist.channel_specialty_pct.tail(6).mean()+0.0008*j,4),channel_institution_pct=round(hist.channel_institution_pct.tail(6).mean(),4),medicaid_mix_pct=round(hist.medicaid_mix_pct.tail(6).mean()+0.0008*j,4),medicare_mix_pct=round(hist.medicare_mix_pct.tail(6).mean()+0.0003*j,4),commercial_mix_pct=round(hist.commercial_mix_pct.tail(6).mean()-0.001*j,4)))
pd.DataFrame(rows).to_csv(out/'forecast_drivers.csv',index=False)
contracts=[]
for brand in [b['brand'] for b in brands]:
    for channel, rr, ar, cr in [('Commercial',0.18,0.018,0.03),('Medicaid',0.47,0.014,0.01),('Medicare',0.22,0.016,0.02),('Specialty Pharmacy',0.14,0.021,0.04),('Institution',0.09,0.015,0.11)]:
        if brand=='Cabenuva': rr += 0.02
        contracts.append(dict(brand=brand,payer_channel=channel,rebate_rate=rr,admin_fee_rate=ar,chargeback_rate=cr,effective_start_date='2022-01-01',effective_end_date='2026-12-31'))
pd.DataFrame(contracts).to_csv(out/'contract_assumptions.csv',index=False)
