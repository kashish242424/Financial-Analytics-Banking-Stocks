import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Banking Stocks Analytics", page_icon="📊", layout="wide")
ROOT = Path(__file__).parent
DATA = ROOT / "data"

BANKS = [
    "Jammu & Kashmir Bank", "State Bank of India", "Karnataka Bank",
    "Ujjivan Small Finance Bank", "IDBI Bank", "AU Small Finance Bank"
]
FILES = {
    "Annual Financial Data": "Annual_Bank_Financial_Data.xlsx",
    "Machine Learning – ROA / ROE / NIM": "Three_Target_Regression_Results.xlsx",
    "Portfolio Optimisation": "Six_Bank_Portfolio_Optimisation_Results.xlsx",
    "Algorithmic Trading": "Six_Bank_Algorithmic_Trading_Results.xlsx",
    "Distributed Lag Model (3 banks)": "DLM_Banking_Stocks_Results.xlsx",
    "Logistic Regression (earlier classification)": "Logistic_Regression_Banking_Results.xlsx",
    "Decision Tree (earlier classification)": "Decision_Tree_Banking_Results.xlsx",
    "Random Forest (earlier classification)": "Random_Forest_Banking_Results.xlsx",
}

@st.cache_data
def get_sheets(path):
    return pd.ExcelFile(path).sheet_names

@st.cache_data
def read_sheet(path, sheet):
    return pd.read_excel(path, sheet_name=sheet)

def find_bank_column(df):
    for c in df.columns:
        if str(c).strip().lower() in ["bank", "bank name", "ticker"]:
            return c
    return None

def interpret_chart(df, x_col, y_col, bank_name):
    clean = df[[x_col, y_col]].dropna()
    if clean.empty:
        return "There are not enough valid observations to interpret this chart."
    high = clean.loc[clean[y_col].idxmax()]
    low = clean.loc[clean[y_col].idxmin()]
    bank_text = f" for {bank_name}" if bank_name != "All Banks" else " across the selected banks"
    return (
        f"This chart compares **{y_col}** by **{x_col}**{bank_text}. "
        f"The highest displayed value is **{high[y_col]:,.3f}** ({high[x_col]}) and "
        f"the lowest is **{low[y_col]:,.3f}** ({low[x_col]}). "
        "Interpret the difference in the context of the metric's units and the period covered; "
        "this descriptive pattern does not by itself establish causation."
    )

st.title("Banking Stocks Reliability in Trading Application of Analytics")
st.caption("Financial Analytics Project | Six-bank annual analysis and three-bank DLM")

with st.sidebar:
    st.header("Dashboard filters")
    bank_choice = st.selectbox("Select Bank", ["All Banks"] + BANKS)
    section = st.selectbox("Select Analysis", list(FILES.keys()))
    target_choice = st.selectbox("Regression target", ["ROA", "ROE", "NIM"])

st.info(
    "Choose an analysis from the sidebar. Each available table can be viewed in full, "
    "and numeric tables can be explored through charts with an automatically generated descriptive interpretation."
)

filename = FILES[section]
path = DATA / filename
if not path.exists():
    st.warning(
        f"`data/{filename}` is not present yet. For the three-target regression section, "
        "run the notebook in `notebooks/Banking_Financial_Performance_Regression.ipynb`, "
        "then upload `Three_Target_Regression_Results.xlsx` into the data folder."
    )
    st.stop()

try:
    sheets = get_sheets(str(path))
except Exception as e:
    st.error(f"Could not open workbook: {e}")
    st.stop()

# For new three-target regression results, show target-specific sheets.
if section == "Machine Learning – ROA / ROE / NIM":
    prefix = {"ROA":"ROA", "ROE":"ROE", "NIM":"NIM"}[target_choice]
    target_sheets = [s for s in sheets if s.startswith(prefix + "_")]
    if not target_sheets:
        st.warning("Target-specific sheets are not available in this workbook.")
        st.stop()
    sheet_choice = st.selectbox("Select result", target_sheets)
else:
    sheet_choice = st.selectbox("Select output table", sheets)

df = read_sheet(str(path), sheet_choice)
bank_col = find_bank_column(df)

if bank_choice != "All Banks" and bank_col:
    df = df[df[bank_col].astype(str).str.contains(bank_choice, case=False, na=False)]

# DLM output intentionally covers the three selected banks only.
if section == "Distributed Lag Model (3 banks)":
    st.caption("DLM coverage: Jammu & Kashmir Bank, State Bank of India and Karnataka Bank.")

st.subheader(f"{section} — {sheet_choice}")
a, b, c = st.columns(3)
a.metric("Rows displayed", f"{len(df):,}")
b.metric("Columns", f"{len(df.columns):,}")
c.metric("Selected bank", bank_choice)

st.markdown("### Complete output")
st.dataframe(df, use_container_width=True, hide_index=True, height=450)

numeric_cols = df.select_dtypes(include="number").columns.tolist()
if numeric_cols and len(df) > 0:
    st.markdown("### Explore a chart")
    x_candidates = [c for c in df.columns if c not in numeric_cols]
    if not x_candidates:
        x_candidates = df.columns.tolist()
    left, right = st.columns(2)
    with left:
        x_col = st.selectbox("Category / X-axis", x_candidates, key="chart_x")
    with right:
        y_col = st.selectbox("Measure / Y-axis", numeric_cols, key="chart_y")
    chart_df = df[[x_col, y_col]].dropna()
    if not chart_df.empty:
        fig = px.bar(chart_df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Interpretation**")
        st.write(interpret_chart(chart_df, x_col, y_col, bank_choice))

st.download_button(
    "Download displayed table as CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name=f"{section.lower().replace(' ', '_')}_{sheet_choice}.csv",
    mime="text/csv"
)

with st.expander("Model and data notes"):
    st.write(
        "The dashboard displays stored notebook outputs; it does not retrain models. "
        "ROA, ROE and NIM are separate continuous dependent variables in the new regression notebook. "
        "The earlier Logistic Regression, Decision Tree and Random Forest classification outputs are "
        "retained as historical analyses and should not be presented as substitutes for continuous-target regression. "
        "DLM remains a three-bank analysis, as specified for that part of the project."
    )
