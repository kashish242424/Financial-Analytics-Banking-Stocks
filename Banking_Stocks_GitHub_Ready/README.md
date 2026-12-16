# Banking Stocks Reliability in Trading Application of Analytics

Streamlit dashboard for the six-bank Financial Analytics project.

## Repository structure

- `app.py` — Streamlit dashboard
- `requirements.txt` — Python dependencies
- `data/` — six Excel output workbooks
- `notebooks/` — model notebooks used to generate the outputs

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload the contents of this folder to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**.
4. Select your repository, branch `main`, and main file path `app.py`.
5. Deploy.

## Important validation note

The DLM workbook included in this package is the latest file supplied for packaging. Its `Out_of_Sample` sheet currently contains fewer than six bank rows. Regenerate the DLM notebook for all six banks and replace `data/DLM_Banking_Stocks_Results.xlsx` before presenting the DLM as a completed six-bank analysis. The dashboard displays a warning when it detects fewer than six rows.

The dashboard displays saved workbook outputs; it does not execute or retrain the models.

## Data provenance

The Excel files in `data/` are the outputs supplied for this project. Retain the original data-source references and methodology in the project report.
