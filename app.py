import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from models.forecast_engine import run_forecast, apply_scenario
from ai.groq_client import ask_groq
from ai.prompt_templates import build_context

BASE = Path(__file__).parent
st.set_page_config(page_title='GTN Forecast AI | ProcDNA x ViiV', layout='wide', initial_sidebar_state='collapsed')

@st.cache_data
def load_css():
    return (BASE/'styles'/'theme.css').read_text()
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

@st.cache_data
def load_data():
    actuals = pd.read_csv(BASE/'data'/'gtn_actuals.csv', parse_dates=['month'])
    drivers = pd.read_csv(BASE/'data'/'forecast_drivers.csv', parse_dates=['month'])
    contracts = pd.read_csv(BASE/'data'/'contract_assumptions.csv')
    return actuals, drivers, contracts


ACTUALS_REQUIRED = ['month','brand','gross_sales','units','wac_price','rebates','chargebacks','medicaid','medicare','copay','returns','admin_fees','other_deductions']
DRIVERS_REQUIRED = ['month','brand','forecast_units','forecast_wac_price','price_increase_pct','volume_growth_pct','channel_retail_pct','channel_specialty_pct','channel_institution_pct','medicaid_mix_pct','medicare_mix_pct','commercial_mix_pct']
CONTRACTS_REQUIRED = ['brand','payer_channel','rebate_rate','admin_fee_rate','chargeback_rate','effective_start_date','effective_end_date']
BUCKET_COLS = ['rebates','chargebacks','medicaid','medicare','copay','returns','admin_fees','other_deductions']

def make_template(kind):
    if kind == 'actuals':
        df = pd.DataFrame([{
            'month':'2024-01-01','brand':'ExampleBrand','gross_sales':100000000,'units':25000,'wac_price':4000,
            'rebates':22000000,'chargebacks':5000000,'medicaid':7000000,'medicare':4500000,'copay':2500000,
            'returns':1500000,'admin_fees':1200000,'other_deductions':800000
        }])
    elif kind == 'drivers':
        df = pd.DataFrame([{
            'month':'2026-01-01','brand':'ExampleBrand','forecast_units':28000,'forecast_wac_price':4200,
            'price_increase_pct':0.03,'volume_growth_pct':0.04,'channel_retail_pct':0.32,'channel_specialty_pct':0.58,
            'channel_institution_pct':0.10,'medicaid_mix_pct':0.18,'medicare_mix_pct':0.22,'commercial_mix_pct':0.60
        }])
    else:
        df = pd.DataFrame([{
            'brand':'ExampleBrand','payer_channel':'Commercial','rebate_rate':0.22,'admin_fee_rate':0.015,
            'chargeback_rate':0.03,'effective_start_date':'2024-01-01','effective_end_date':'2026-12-31'
        }])
    return df.to_csv(index=False).encode('utf-8')

def validate_dataset(df, required, name, date_cols=None, pct_cols=None, non_negative=None):
    errors, warnings = [], []
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"{name}: missing required columns: {', '.join(missing)}")
        return errors, warnings
    if date_cols:
        for c in date_cols:
            parsed = pd.to_datetime(df[c], errors='coerce')
            if parsed.isna().any():
                errors.append(f"{name}: invalid date values in '{c}'. Use YYYY-MM-DD.")
            else:
                df[c] = parsed
    if non_negative:
        for c in non_negative:
            vals = pd.to_numeric(df[c], errors='coerce')
            if vals.isna().any(): errors.append(f"{name}: '{c}' must be numeric.")
            if (vals < 0).any(): errors.append(f"{name}: '{c}' cannot contain negative values.")
    if pct_cols:
        for c in pct_cols:
            vals = pd.to_numeric(df[c], errors='coerce')
            if vals.isna().any(): errors.append(f"{name}: '{c}' must be numeric percentage as decimal, e.g. 0.25.")
            elif ((vals < 0) | (vals > 1)).any(): errors.append(f"{name}: '{c}' must be between 0 and 1.")
    if 'brand' in df.columns and df['brand'].nunique() < 1:
        errors.append(f"{name}: at least one brand is required.")
    if 'month' in df.columns:
        months = pd.to_datetime(df['month'], errors='coerce')
        if months.nunique() < 24 and name == 'Historical GTN Actuals':
            warnings.append(f"{name}: fewer than 24 historical months. Forecast may be unstable.")
    return errors, warnings

def prepare_actuals(df):
    df = df.copy()
    df['month'] = pd.to_datetime(df['month'])
    for c in ACTUALS_REQUIRED:
        if c not in ['month','brand']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['total_gtn'] = df[BUCKET_COLS].sum(axis=1)
    df['net_sales'] = df['gross_sales'] - df['total_gtn']
    df['gtn_pct'] = df['total_gtn'] / df['gross_sales'].replace(0, pd.NA)
    # add optional driver fields so model has a consistent shape
    for c, default in [('commercial_mix_pct',0.58),('medicaid_mix_pct',0.18),('medicare_mix_pct',0.22),('channel_specialty_pct',0.55),('channel_retail_pct',0.35),('channel_institution_pct',0.10)]:
        if c not in df.columns: df[c] = default
    return df

def prepare_drivers(df):
    df = df.copy(); df['month'] = pd.to_datetime(df['month'])
    for c in DRIVERS_REQUIRED:
        if c not in ['month','brand']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def get_active_data():
    if st.session_state.get('data_mode') == 'uploaded' and all(k in st.session_state for k in ['uploaded_actuals','uploaded_drivers','uploaded_contracts']):
        return st.session_state.uploaded_actuals, st.session_state.uploaded_drivers, st.session_state.uploaded_contracts, 'Client Upload'
    a,d,c = load_data()
    return a,d,c,'Demo Dataset'


def money(x): return f"${x/1_000_000:,.1f}M"
def pct(x): return f"{x*100:.1f}%"

def brand_header(title='AI-Assisted GTN Forecasting'):
    st.markdown(f"""
    <div class='topbar'>
      <div style='display:flex;align-items:center;justify-content:space-between;'>
        <div><div class='logo-text'>ProcDNA × ViiV</div><div class='logo-sub'>{title}</div></div>
        <div><span class='pill'>Demo MVP</span>&nbsp;&nbsp; <span style='color:#60708f;'>Finance Forecasting Copilot</span></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def login_page():
    c1, c2 = st.columns([1.15,.85], gap='large')
    with c1:
        st.markdown("""
        <div class='hero'>
          <div class='icon-box'>∑</div>
          <h1>Forecast GTN.<br><span>Explain every movement.</span></h1>
          <p>AI-assisted pharma finance forecasting for gross-to-net deductions, net sales, accrual risk, and scenario planning. Built for Finance teams that need accuracy, transparency, and fast executive readouts.</p>
          <br><br><br><br><p style='font-size:13px;color:#7285a8'>© 2026 ProcDNA. Demo environment.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.markdown("""
        <div class='login-card'>
        <h2>Login to Your Account</h2>
        <p class='small-muted'>Please enter your details.</p>
        </div>
        """, unsafe_allow_html=True)
        with st.container(border=False):
            email = st.text_input('Email Address', value='admin@gtnforecast.com')
            password = st.text_input('Password', value='password123', type='password')
            if st.button('Sign In  →', use_container_width=True):
                st.session_state.page='selection'
                st.rerun()
        st.markdown("<div class='footer-note'><b>Dev Note:</b> Use <code>admin@gtnforecast.com</code> and <code>password123</code> to test the login.</div>", unsafe_allow_html=True)

def selection_page():
    brand_header('Choose a Workspace')
    st.markdown("<h1 style='text-align:center'>Choose a Workspace</h1><p class='small-muted' style='text-align:center'>Select a module to continue.</p><br>", unsafe_allow_html=True)
    cols = st.columns(3, gap='large')
    cards = [
        ('GTN Forecasting','Forecast GTN buckets, net sales, champion models, and forecast accuracy.','Open Forecasting  →','dashboard','◫'),
        ('Scenario Simulator','Stress-test price, volume, rebate, and payer mix assumptions.','Open Simulator  →','simulator','↯'),
        ('Forecast Explainability','Review model selection, risks, drivers, and AI-led summaries.','Open Explainability  →','explainability','◎')]
    for col,(title,desc,btn,page,icon) in zip(cols,cards):
        with col:
            st.markdown(f"<div class='workspace-card'><div class='icon-box'>{icon}</div><h2>{title}</h2><p class='small-muted'>{desc}</p></div>", unsafe_allow_html=True)
            if st.button(btn, key=page, use_container_width=True):
                st.session_state.page=page
                st.rerun()

def run_model_for_current_data(brand):
    actuals, drivers, _, _ = get_active_data()
    return run_forecast(actuals, drivers, brand, horizon=12)

def dashboard_page():
    actuals, drivers, contracts, data_mode = get_active_data()
    brand_header('GTN Forecasting Dashboard')
    if st.button('← Back to Selection'):
        st.session_state.page='selection'; st.rerun()

    st.markdown("<div class='card'><h3><span class='pill'>1</span> Data Intake</h3><p class='small-muted'>Use demo data for instant walkthroughs, or upload client data in the required templates.</p></div>", unsafe_allow_html=True)
    intake_tab, template_tab = st.tabs(['Upload / Validate', 'Download Templates'])
    with template_tab:
        c1,c2,c3 = st.columns(3)
        c1.download_button('Download Historical GTN Actuals Template', make_template('actuals'), 'gtn_actuals_template.csv', 'text/csv', use_container_width=True)
        c2.download_button('Download Forecast Drivers Template', make_template('drivers'), 'forecast_drivers_template.csv', 'text/csv', use_container_width=True)
        c3.download_button('Download Contract Assumptions Template', make_template('contracts'), 'contract_assumptions_template.csv', 'text/csv', use_container_width=True)
        st.info('Percent fields should be decimals, e.g. 25% = 0.25. Dates should use YYYY-MM-DD. Monthly grain is recommended.')
    with intake_tab:
        c1,c2,c3,c4 = st.columns([1,1,1,.8])
        actual_file = c1.file_uploader('Historical GTN Actuals CSV', type=['csv'])
        driver_file = c2.file_uploader('Forecast Drivers CSV', type=['csv'])
        contract_file = c3.file_uploader('Contract Assumptions CSV', type=['csv'])
        use_demo = c4.button('Use Demo Dataset', use_container_width=True)
        validate = st.button('Validate Uploaded Data', use_container_width=True)
        if use_demo:
            st.session_state.data_mode='demo'
            st.success('Demo dataset loaded: 48 months of synthetic GTN history plus 12 months of forecast drivers.')
        if validate:
            if not all([actual_file, driver_file, contract_file]):
                st.error('Please upload all three required files before validation.')
            else:
                raw_a, raw_d, raw_c = pd.read_csv(actual_file), pd.read_csv(driver_file), pd.read_csv(contract_file)
                errors, warnings = [], []
                e,w = validate_dataset(raw_a, ACTUALS_REQUIRED, 'Historical GTN Actuals', ['month'], non_negative=[c for c in ACTUALS_REQUIRED if c not in ['month','brand']]); errors+=e; warnings+=w
                e,w = validate_dataset(raw_d, DRIVERS_REQUIRED, 'Forecast Drivers', ['month'], pct_cols=['price_increase_pct','volume_growth_pct','channel_retail_pct','channel_specialty_pct','channel_institution_pct','medicaid_mix_pct','medicare_mix_pct','commercial_mix_pct'], non_negative=['forecast_units','forecast_wac_price']); errors+=e; warnings+=w
                e,w = validate_dataset(raw_c, CONTRACTS_REQUIRED, 'Contract Assumptions', ['effective_start_date','effective_end_date'], pct_cols=['rebate_rate','admin_fee_rate','chargeback_rate']); errors+=e; warnings+=w
                if errors:
                    for err in errors: st.error(err)
                else:
                    st.session_state.uploaded_actuals = prepare_actuals(raw_a)
                    st.session_state.uploaded_drivers = prepare_drivers(raw_d)
                    st.session_state.uploaded_contracts = raw_c
                    st.session_state.data_mode='uploaded'
                    st.success('Validation passed. Client upload is now active for forecasting.')
                    for warn in warnings: st.warning(warn)
                    st.rerun()

    actuals, drivers, contracts, data_mode = get_active_data()
    left, right = st.columns([1.45,1], gap='large')
    with left:
        brand = st.selectbox('Select Brand', sorted(actuals.brand.unique()))
        st.caption(f'Active source: {data_mode}. Historical rows: {len(actuals):,}. Forecast driver rows: {len(drivers):,}.')
    with right:
        months = actuals[actuals.brand==brand]['month'].nunique()
        st.markdown(f"""
        <div class='dark-status'><h3>Ready to Forecast</h3>
        <div>File Status <b style='float:right'>{data_mode}</b></div>
        <div>History <b style='float:right'>{months} Months</b></div>
        <div>Forecast Horizon <b style='float:right'>12 Months</b></div>
        <div>Logic <b style='float:right'>Champion Model</b></div></div>
        """, unsafe_allow_html=True)

    if st.button('Run AI Forecast Engine', use_container_width=True):
        st.session_state.ran=True
    scores, long_fc, forecast = run_model_for_current_data(brand)
    hist = actuals[actuals.brand==brand]
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.markdown(f"<div class='kpi'><div class='kpi-label'>12M Gross Sales</div><div class='kpi-value'>{money(forecast.gross_sales.sum())}</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi'><div class='kpi-label'>12M GTN</div><div class='kpi-value'>{money(forecast.total_gtn.sum())}</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='kpi'><div class='kpi-label'>Avg GTN %</div><div class='kpi-value'>{pct(forecast.gtn_pct.mean())}</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='kpi'><div class='kpi-label'>12M Net Sales</div><div class='kpi-value'>{money(forecast.net_sales.sum())}</div></div>", unsafe_allow_html=True)
    k5.markdown(f"<div class='kpi'><div class='kpi-label'>Median MAPE</div><div class='kpi-value'>{scores.groupby('metric').mape.min().median():.1f}%</div></div>", unsafe_allow_html=True)
    st.markdown('### Forecast Outputs')
    chart_df = pd.concat([
        hist[['month','gross_sales','total_gtn','net_sales']].assign(type='Actual'),
        forecast[['month','gross_sales','total_gtn','net_sales']].assign(type='Forecast')
    ])
    fig = px.line(chart_df, x='month', y=['gross_sales','total_gtn','net_sales'], line_dash='type', title='Actual vs Forecast: Gross Sales, GTN, Net Sales')
    st.plotly_chart(fig, use_container_width=True)
    c1,c2 = st.columns([1,1])
    with c1:
        bucket_sum = forecast[BUCKET_COLS].sum().reset_index(); bucket_sum.columns=['Bucket','Forecast']
        st.plotly_chart(px.bar(bucket_sum, x='Bucket', y='Forecast', title='12M Forecasted GTN Bucket Contribution'), use_container_width=True)
    with c2:
        champ = scores.sort_values('mape').groupby('metric').first().reset_index()[['metric','model','mape','wmape','bias_pct']]
        st.markdown('#### Champion Models')
        st.dataframe(champ, use_container_width=True, hide_index=True)

def simulator_page():
    actuals, drivers, contracts, data_mode = get_active_data()
    brand_header('Scenario Simulator')
    if st.button('← Back to Selection'):
        st.session_state.page='selection'; st.rerun()
    brand = st.selectbox('Brand', sorted(actuals.brand.unique()))
    scores, long_fc, base = run_model_for_current_data(brand)
    st.markdown('### Configure Assumptions')
    c1,c2,c3,c4 = st.columns(4)
    price = c1.slider('Price increase %', -5.0, 15.0, 3.0, .5)
    volume = c2.slider('Volume growth %', -10.0, 20.0, 4.0, .5)
    rebate = c3.slider('Rebate rate change %', -10.0, 20.0, 5.0, .5)
    medicaid = c4.slider('Medicaid mix impact %', -10.0, 20.0, 3.0, .5)
    scen = apply_scenario(base, price, volume, rebate, medicaid)
    k1,k2,k3,k4 = st.columns(4)
    k1.metric('Scenario Gross Sales', money(scen.gross_sales.sum()), money(scen.gross_sales.sum()-base.gross_sales.sum()))
    k2.metric('Scenario GTN', money(scen.total_gtn.sum()), money(scen.total_gtn.sum()-base.total_gtn.sum()))
    k3.metric('Scenario GTN %', f"{scen.gtn_pct.mean()*100:.1f}%", f"{(scen.gtn_pct.mean()-base.gtn_pct.mean())*100:.1f} pts")
    k4.metric('Scenario Net Sales', money(scen.net_sales.sum()), money(scen.net_sales.sum()-base.net_sales.sum()))
    comp = pd.DataFrame({'month':base.month, 'Base Net Sales':base.net_sales, 'Scenario Net Sales':scen.net_sales, 'Base GTN %':base.gtn_pct*100, 'Scenario GTN %':scen.gtn_pct*100})
    st.plotly_chart(px.line(comp, x='month', y=['Base Net Sales','Scenario Net Sales'], title='Base vs Scenario Net Sales'), use_container_width=True)
    st.plotly_chart(px.line(comp, x='month', y=['Base GTN %','Scenario GTN %'], title='Base vs Scenario GTN %'), use_container_width=True)
    st.session_state.last_context = build_context(brand, base, scen, scores)

def explainability_page():
    actuals, drivers, contracts, data_mode = get_active_data()
    brand_header('Forecast Explainability & AI Copilot')
    if st.button('← Back to Selection'):
        st.session_state.page='selection'; st.rerun()
    brand = st.selectbox('Brand', sorted(actuals.brand.unique()))
    scores, long_fc, forecast = run_model_for_current_data(brand)
    context = build_context(brand, forecast, forecast, scores)
    st.markdown('### Model Leaderboard')
    metric = st.selectbox('Metric', sorted(scores.metric.unique()))
    st.dataframe(scores[scores.metric==metric].sort_values('mape'), use_container_width=True, hide_index=True)
    st.markdown('### Conversational AI Summary')
    default_q = 'Summarize the forecast, key GTN risks, and recommended Finance review actions.'
    question = st.text_area('Ask the GTN forecasting copilot', value=default_q, height=90)
    if st.button('Ask Copilot', use_container_width=True):
        answer = ask_groq(question, st.session_state.get('last_context', context))
        st.markdown(f"<div class='chat-answer'>{answer}</div>", unsafe_allow_html=True)
    st.markdown("<div class='footer-note'><b>Groq setup:</b> Add <code>GROQ_API_KEY</code> in Render environment variables. Without it, the app uses a deterministic demo copilot fallback.</div>", unsafe_allow_html=True)

if 'page' not in st.session_state:
    st.session_state.page='login'
page=st.session_state.page
if page=='login': login_page()
elif page=='selection': selection_page()
elif page=='dashboard': dashboard_page()
elif page=='simulator': simulator_page()
elif page=='explainability': explainability_page()
else: login_page()
