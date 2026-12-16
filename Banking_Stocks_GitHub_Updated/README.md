# Banking Stocks Financial Analytics Dashboard

## Files
- `app.py`: Streamlit dashboard with bank filter, analysis selector, full Excel sheet viewing, chart exploration and short descriptive interpretations.
- `requirements.txt`: Python dependencies.
- `data/`: annual bank data and existing model outputs.
- `notebooks/`: model notebooks, including a new separate ROA/ROE/NIM regression notebook.

## Important next step
Run `notebooks/Banking_Financial_Performance_Regression.ipynb` in Google Colab using `data/Annual_Bank_Financial_Data.xlsx` (upload when prompted). Download `Three_Target_Regression_Results.xlsx` and add it to `data/` in this repository. The dashboard will then show separate ROA, ROE and NIM result sheets.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
In Streamlit Community Cloud, select this GitHub repository, branch `main`, and main file path `app.py`.

## Scope
The dashboard provides six-bank selection for annual financial, portfolio and trading outputs. DLM is explicitly a three-bank component (Jammu & Kashmir Bank, State Bank of India and Karnataka Bank).
