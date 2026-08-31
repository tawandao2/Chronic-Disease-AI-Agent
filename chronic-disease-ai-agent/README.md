# Chronic Disease Data Agent

A natural-language agent for exploring U.S. chronic disease data. Ask a plain-English question, and the agent (powered by Google's Gemini) figures out how to filter and summarize the underlying CDC dataset, then answers with real numbers and a chart.

![Demo](assets/demo.gif)

## How it works

The user's question and the dataset's schema (available topics, questions, states, years) are sent to Gemini, which returns a structured JSON query plan rather than a free-text answer. That plan is then executed against the real data with pandas. This keeps the LLM from ever guessing or hallucinating numbers, it only decides how to query, and the actual computation happens in code.

```
Your question
     |
     v
Gemini reads the question + dataset schema
     |
     v
Gemini returns a structured plan (topic, state, operation, etc.) as JSON
     |
     v
Pandas filters and aggregates the real CSV data using that plan
     |
     v
Answer table + chart
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Get a free Gemini API key at https://aistudio.google.com/apikey

3. Run the app:
   ```
   streamlit run app.py
   ```

4. Paste your API key into the sidebar and start asking questions.

## Example questions

- Which state has the highest diabetes rate?
- Show me obesity trends over time for Texas
- Compare smoking rates between California and Florida
- What are the top 5 states for adult depression?
- Top 10 states for cardiovascular disease deaths
- How has physical inactivity changed since 2019 nationally?

## Data

CDC U.S. Chronic Disease Indicators (2019-2022), filtered to five topics: Diabetes, Nutrition/Physical Activity/Weight Status, Tobacco, Cardiovascular Disease, and Mental Health. State-level, overall population (no demographic breakdowns), 9,034 rows.

## Tech stack

- Python
- Streamlit (interface)
- Google Gemini API (the reasoning layer)
- Pandas (data filtering and aggregation)
- Plotly (charts)

## Repository structure

```
app.py
requirements.txt
data/
  chronic_disease_indicators.csv
assets/
  demo.gif
```

## Author

Tawanda Matiashe
M.S. Business Analytics, Lehigh University
tawandamatiashe2@gmail.com
