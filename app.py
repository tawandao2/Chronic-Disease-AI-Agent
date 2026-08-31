import streamlit as st
import pandas as pd
import google.generativeai as genai
import json
import plotly.express as px

st.set_page_config(page_title="Chronic Disease Data Agent", layout="wide")

# --- Load data -----------------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/chronic_disease_indicators.csv")
    return df

df = load_data()

# Restrict to the 50 states + DC, excluding national aggregates and territories
US_STATES_AND_DC = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","DC","FL","GA","HI","ID","IL","IN","IA",
    "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM",
    "NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT","VA","WA",
    "WV","WI","WY"
}
STATE_ABBRS = US_STATES_AND_DC & set(df['LocationAbbr'].unique())

TOPICS = sorted(df['Topic'].unique().tolist())
QUESTIONS = sorted(df['Question'].unique().tolist())
YEARS = sorted(df['YearStart'].unique().tolist())

# --- Sidebar: API key -----------------------------------------------------

st.sidebar.title("Setup")
api_key = st.sidebar.text_input("Gemini API Key", type="password")
st.sidebar.markdown("[Get a free key at aistudio.google.com](https://aistudio.google.com/apikey)")

if api_key:
    genai.configure(api_key=api_key)

# --- Header ----------------------------------------------------------------

st.title("🩺 Chronic Disease Data Agent")
st.markdown(
    "Ask a plain-English question about U.S. chronic disease indicators "
    "(diabetes, obesity, tobacco use, cardiovascular disease, and mental health) "
    "across states from 2019–2022. The agent decides how to query the data, "
    "runs the query, and answers using the real numbers."
)

with st.expander("Example questions"):
    st.markdown(
        "- Which state has the highest diabetes rate?\n"
        "- Show me obesity trends over time for Texas\n"
        "- Compare smoking rates between California and Florida\n"
        "- What are the top 5 states for adult depression?\n"
        "- How has physical inactivity changed since 2019 nationally?"
    )

question = st.text_input("Your question:", placeholder="e.g. Which state has the highest diabetes rate?")

# --- Agent: turn the question into structured filters ----------------------

SYSTEM_PROMPT = f"""You are a data analyst agent. You have access to a dataset of U.S. chronic disease
indicators with these columns: YearStart, LocationAbbr, LocationDesc, Topic, Question,
DataValueUnit, DataValueType, DataValue, LowConfidenceLimit, HighConfidenceLimit.

Available Topics: {TOPICS}
Available Years: {YEARS}
Available Questions (indicator descriptions): {QUESTIONS}

Given a user's plain-English question, respond with ONLY a JSON object (no other text) describing
how to filter and aggregate the data to answer it. Use this schema:

{{
  "topic": "<one of the available topics, or null>",
  "question_match": "<a keyword or phrase to search for within the Question column, or null>",
  "states": ["<state abbreviation(s)>"] or null for all states,
  "years": [<year(s)>] or null for all years,
  "operation": "top_n" | "bottom_n" | "trend" | "compare" | "average" | "lookup",
  "n": <number, only if operation is top_n or bottom_n, else null>,
  "chart_type": "bar" | "line" | null
}}

Only pick a topic and question_match that are clearly relevant to the user's question.
If the question implies a specific state, use its two-letter abbreviation.
Respond with ONLY the JSON object, nothing else.
"""

def get_query_plan(user_question):
    model = genai.GenerativeModel("gemini-3.6-flash")
    response = model.generate_content(SYSTEM_PROMPT + f"\n\nUser question: {user_question}")
    text = response.text.strip()
    # Strip markdown code fences if Gemini adds them
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def run_query(plan, data):
    result = data.copy()

    if plan.get("topic"):
        result = result[result["Topic"] == plan["topic"]]

    if plan.get("question_match"):
        result = result[result["Question"].str.contains(plan["question_match"], case=False, na=False)]

    if plan.get("states"):
        result = result[result["LocationAbbr"].isin(plan["states"])]
    else:
        # Default to state-level rows only, exclude national aggregates
        result = result[result["LocationAbbr"].isin(STATE_ABBRS)]

    if plan.get("years"):
        result = result[result["YearStart"].isin(plan["years"])]

    return result


def summarize(plan, filtered):
    op = plan.get("operation")

    if filtered.empty:
        return "No matching data found for that question.", None

    if op == "top_n":
        n = plan.get("n") or 5
        latest_year = filtered["YearStart"].max()
        subset = filtered[filtered["YearStart"] == latest_year]
        subset = subset.sort_values("DataValue", ascending=False).head(n)
        summary = subset[["LocationDesc", "YearStart", "DataValue", "DataValueUnit"]]
        return summary, ("bar", subset, "LocationDesc", "DataValue")

    elif op == "bottom_n":
        n = plan.get("n") or 5
        latest_year = filtered["YearStart"].max()
        subset = filtered[filtered["YearStart"] == latest_year]
        subset = subset.sort_values("DataValue", ascending=True).head(n)
        summary = subset[["LocationDesc", "YearStart", "DataValue", "DataValueUnit"]]
        return summary, ("bar", subset, "LocationDesc", "DataValue")

    elif op == "trend":
        subset = filtered.groupby("YearStart")["DataValue"].mean().reset_index()
        return subset, ("line", subset, "YearStart", "DataValue")

    elif op == "compare":
        subset = filtered.groupby("LocationDesc")["DataValue"].mean().reset_index()
        return subset, ("bar", subset, "LocationDesc", "DataValue")

    elif op == "average":
        avg = filtered["DataValue"].mean()
        return f"Average value: {avg:.2f} {filtered['DataValueUnit'].iloc[0]}", None

    else:  # lookup
        summary = filtered[["LocationDesc", "YearStart", "Question", "DataValue", "DataValueUnit"]]
        return summary, None


# --- Main interaction --------------------------------------------------------

if question:
    if not api_key:
        st.warning("Enter your Gemini API key in the sidebar to run the agent.")
    else:
        with st.spinner("Thinking through your question..."):
            try:
                plan = get_query_plan(question)
            except Exception as e:
                st.error(f"Couldn't parse the agent's plan: {e}")
                plan = None

        if plan:
            with st.expander("See how the agent interpreted your question"):
                st.json(plan)

            filtered = run_query(plan, df)
            summary, chart_info = summarize(plan, filtered)

            st.subheader("Answer")
            if isinstance(summary, str):
                st.write(summary)
            else:
                st.dataframe(summary, use_container_width=True)

            if chart_info:
                chart_type, chart_df, x_col, y_col = chart_info
                if chart_type == "bar":
                    fig = px.bar(chart_df, x=x_col, y=y_col, title=question)
                else:
                    fig = px.line(chart_df, x=x_col, y=y_col, title=question, markers=True)
                st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("Data: CDC U.S. Chronic Disease Indicators (2019–2022), state-level, overall population.")
