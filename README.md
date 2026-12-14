# Heart Disease Clinical Risk Screening & Cohort Analytics

## Flat 3-File Git Repository Setup (No `.streamlit` Folder Needed)
1. Rename `app.py.txt` to `app.py`.
2. Keep these three files together in your Git repository root:
   - `app.py`
   - `heart_patients_named.csv`
   - `requirements.txt`
3. When `app.py` starts, it automatically generates `.streamlit/config.toml` with the custom medical dashboard theme (`#D93848` crimson, `#F8FAFC` background, `#E2E8F0` sidebar).

## Local Run Instructions
```bash
pip install -r requirements.txt
streamlit run app.py
```
