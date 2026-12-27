# ClinicAI (core version)
Cleans clinical data, compares models and ranks appointment no-show risk. Sample data is fictional.

## Run in VS Code (Python 3.12+)
1. Unzip, open the ClinicAI folder, open a terminal.
2. `python -m venv .venv`
3. Windows: `.venv\Scripts\activate`. Mac/Linux: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `python -m streamlit run app.py`
6. Tests: `python -m pytest`

## Deploy to Streamlit Community Cloud
Push this folder to a GitHub repository, then at share.streamlit.io create an app with entry point `app.py`
and Python 3.12. No secrets are needed. Uploads and models live in memory only and are not persisted.
Do not upload real patient data to a public deployment.

## Troubleshooting
- "No module named ...": activate .venv and reinstall requirements.
- Sample file not found: run Streamlit from the ClinicAI folder.

## Not included yet
PHP/MySQL backend, AI assistant, SHAP, clustering, regression, text vectorisation, feature engineering,
scaler comparison and manual hyperparameter controls.
