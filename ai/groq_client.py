import os
from .prompt_templates import SYSTEM_PROMPT

def ask_groq(user_question, context):
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        return fallback_answer(user_question, context)
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv('GROQ_MODEL','llama-3.1-8b-instant'),
            messages=[
                {'role':'system','content':SYSTEM_PROMPT},
                {'role':'user','content':f'Context:\n{context}\n\nQuestion: {user_question}'}
            ],
            temperature=0.25,
            max_tokens=550,
        )
        return response.choices[0].message.content
    except Exception as e:
        return fallback_answer(user_question, context) + f"\n\n_Groq fallback used: {e}_"

def fallback_answer(question, context):
    q = question.lower()
    if 'risk' in q:
        return "Key risks are rebate expansion, Medicaid mix shift, chargeback volatility, and accrual true-up exposure. Review buckets with higher MAPE or persistent positive/negative bias before Finance sign-off."
    if 'model' in q or 'algorithm' in q:
        return "The app uses a champion-model framework. Each GTN component is backtested across candidate algorithms, then the lowest-MAPE model is selected for that metric. Finance should still review bias, stability, and business reasonableness."
    if 'why' in q or 'driver' in q:
        return "The main GTN drivers are gross sales movement, rebate rate changes, payer mix, Medicaid/Medicare exposure, and chargeback/channel mix. Scenario changes are applied at the component level so Finance can see which bucket is driving net sales movement."
    return "The forecast rolls up component-level GTN predictions into total GTN, net sales, and GTN %. Use the scenario panel to test price, volume, rebate, and Medicaid mix assumptions, then review model selection and bucket contribution before sharing with Finance."
