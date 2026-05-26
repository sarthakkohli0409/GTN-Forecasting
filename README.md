# ProcDNA x ViiV AI-Assisted GTN Forecasting MVP

A production-style Streamlit demo for pharma gross-to-net forecasting.

## What it does
- Uses 48 months of synthetic GTN history across 3 brands
- Forecasts each GTN component separately
- Tests multiple algorithms and selects the champion model by lowest MAPE
- Rolls up gross sales, GTN deductions, net sales, and GTN %
- Provides scenario simulation for price, volume, rebate, and Medicaid mix
- Includes conversational AI summaries using Groq, with fallback logic if no API key is provided

## Demo login
- Email: `admin@gtnforecast.com`
- Password: `password123`

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional Groq setup
Set the environment variable:
```bash
GROQ_API_KEY=your_key_here
```
Optional model override:
```bash
GROQ_MODEL=llama-3.1-8b-instant
```

## Deploy on Render
1. Push this folder to GitHub.
2. In Render, create a new Web Service from the repo.
3. Use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Add `GROQ_API_KEY` as an environment variable if using live AI.

## Files
- `app.py`: Streamlit UX and app workflow
- `data/gtn_actuals.csv`: synthetic 48-month historical GTN data
- `data/forecast_drivers.csv`: 12-month future driver assumptions
- `data/contract_assumptions.csv`: simplified contract rates
- `models/champion_selector.py`: model testing and champion selection
- `models/forecast_engine.py`: forecast and scenario logic
- `ai/groq_client.py`: Groq integration and fallback answer logic
- `styles/theme.css`: TerriSense-inspired enterprise styling

## Notes
This is a demo accelerator, not a validated financial forecasting production system. Real deployment would require client data mapping, finance sign-off, model validation, security review, and governance controls.

## Data intake workflow

The dashboard now supports two data paths:

1. **Use Demo Dataset**
   - Loads the bundled 48-month synthetic GTN history and 12-month forecast assumptions.
   - Best for quick walkthroughs and client demos.

2. **Upload Client Data**
   - Download the three CSV templates from the app:
     - `gtn_actuals_template.csv`
     - `forecast_drivers_template.csv`
     - `contract_assumptions_template.csv`
   - Fill them using monthly data.
   - Upload all three files.
   - Click **Validate Uploaded Data**.
   - The app checks required columns, date formats, numeric fields, non-negative financials, and percentage ranges.
   - Once validation passes, the uploaded data becomes the active forecast source.

Recommended history: 36-60 monthly periods. Minimum usable history: 24 months.
