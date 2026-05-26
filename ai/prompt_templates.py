def build_context(brand, base, scenario, scores):
    base_gtn = base['total_gtn'].sum()
    scen_gtn = scenario['total_gtn'].sum()
    base_net = base['net_sales'].sum()
    scen_net = scenario['net_sales'].sum()
    base_pct = base['gtn_pct'].mean()*100
    scen_pct = scenario['gtn_pct'].mean()*100
    top_models = scores.sort_values('mape').groupby('metric').first().reset_index()[['metric','model','mape']].to_dict('records')
    return f"""
Brand: {brand}
Base 12M GTN: ${base_gtn:,.0f}
Scenario 12M GTN: ${scen_gtn:,.0f}
Base 12M Net Sales: ${base_net:,.0f}
Scenario 12M Net Sales: ${scen_net:,.0f}
Base average GTN %: {base_pct:.1f}%
Scenario average GTN %: {scen_pct:.1f}%
Champion models by metric: {top_models}
"""

SYSTEM_PROMPT = """You are a pharma finance GTN forecasting copilot. Be concise, executive-friendly, and practical. Explain forecast movement, risks, assumptions, and model choices. Do not invent facts beyond the provided context. Use bullets when useful."""
