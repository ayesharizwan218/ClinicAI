import io
import os
import sys
import importlib.util

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd, streamlit as st
from sklearn.inspection import permutation_importance

try:
    from python_ml import core
except ModuleNotFoundError:
    core_path = os.path.join(ROOT, "python_ml", "core.py")
    spec = importlib.util.spec_from_file_location("clinicai_core", core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

st.set_page_config(page_title="ClinicAI", layout="wide")
st.title("ClinicAI")
st.caption("Operational decision support only. Never use a score to diagnose, refuse care or cancel an appointment.")

def downloads(sheets, stem):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items(): d.to_excel(w, sheet_name=name[:31], index=False)
    st.download_button("Download Excel", buf.getvalue(), f"{stem}.xlsx")
    first = list(sheets)[0]
    st.download_button(f"Download {first} CSV", sheets[first].to_csv(index=False), f"{stem}.csv")

def read(f):
    return pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)

page = st.sidebar.radio("Go to", ["Data and cleaning", "Explore", "Models", "Predictions"])
up = st.sidebar.file_uploader("Clinical data", type=["csv", "xlsx", "xls"])
try:
    raw = read(up) if up else pd.read_csv("data/sample_clinical_data.csv")
    cleaned, log = core.clean(raw)
except Exception as e:
    st.error(f"Could not read this file. {e}"); st.stop()
if not up: st.sidebar.info("Showing the fictional sample data.")
key = (up.file_id if up else "sample")
if st.session_state.get("key") != key:
    st.session_state.clear(); st.session_state.key = key

if page == "Data and cleaning":
    a, b, c, d = st.columns(4)
    a.metric("Rows", len(raw)); b.metric("Columns", raw.shape[1])
    c.metric("Missing values", int(raw.isna().sum().sum())); d.metric("Duplicate rows", int(raw.duplicated().sum()))
    st.subheader("Original"); st.dataframe(raw.head(50))
    fill = st.selectbox("Fill missing values in the export", ["Leave blank", "median", "mean"],
                        help="Median resists extreme values. Text columns use the mode. Training always imputes inside each fold.")
    final, fills = core.impute(cleaned, fill) if fill != "Leave blank" else (cleaned, log.iloc[0:0])
    changes = pd.concat([log, fills], ignore_index=True)
    st.subheader("What changed"); st.dataframe(changes)
    st.subheader("Cleaned"); st.dataframe(final.head(50))
    x, y = st.columns(2)
    x.metric("Quality before", f"{core.quality(raw)}%"); y.metric("Quality after", f"{core.quality(final)}%")
    st.caption("Quality = share of filled cells × share of unique rows. It does not measure accuracy.")
    downloads({"Cleaned Data": final, "Original Data": raw, "Data Quality Report": changes}, "clinicai_cleaned")

elif page == "Explore":
    num = cleaned.select_dtypes("number")
    if num.empty: st.info("No numeric columns to summarise."); st.stop()
    stats = num.describe().T
    stats["median"], stats["variance"] = num.median(), num.var()
    q1, q3 = num.quantile(.25), num.quantile(.75)
    stats["iqr_outliers"] = ((num < q1 - 1.5 * (q3 - q1)) | (num > q3 + 1.5 * (q3 - q1))).sum()
    st.subheader("Statistics"); st.dataframe(stats)
    st.subheader("Correlation"); st.dataframe(num.corr().style.background_gradient(cmap="Blues").format("{:.2f}"))
    col = st.selectbox("Distribution of", cleaned.columns)
    s = cleaned[col].dropna()
    counts = pd.cut(s, 15).astype(str).value_counts(sort=False) if col in num else s.astype(str).value_counts().head(20)
    st.bar_chart(counts, sort=False)

elif page == "Models":
    cols = list(cleaned.columns)
    target = st.selectbox("Column to predict (two values)", cols, index=cols.index("no_show") if "no_show" in cols else len(cols) - 1)
    tune = st.checkbox("Tune settings with randomised search (slower)")
    iterations = st.slider("Search iterations", 3, 30, 8, disabled=not tune)
    folds = st.slider("Cross-validation folds", 3, 10, 5)
    if st.button("Train models"):
        try:
            with st.spinner("Training"):
                r = core.train(cleaned, target, tune, iterations, folds)
                r["target"] = target
                st.session_state.result = r
        except ValueError as e:
            st.error(str(e))
    r = st.session_state.get("result")
    if not r: st.stop()
    st.write(f"Best model by cross-validated F1: **{r['name']}**. Predicting **{r['target']} = {r['positive']}**.")
    st.dataframe(r["table"])
    st.bar_chart(r["table"].set_index("model")[["cv_f1", "train_f1"]], stack=False)
    t = st.slider("Threshold", 0.05, 0.95, 0.5, 0.01)
    o = core.scores(r["y_train"], r["oof"], t)
    st.write("Precision is the share of flagged visits that were right. Recall is the share of real cases found. These use training folds, so choosing a threshold here does not touch the test set.")
    for c, m in zip(st.columns(3), ("precision", "recall", "f1")): c.metric(m.title(), f"{o[m]:.2f}")
    s = core.scores(r["y_test"], r["p_test"], t)
    st.subheader("Held-out test results")
    for c, m in zip(st.columns(6), ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")): c.metric(m, f"{s[m]:.2f}")
    cm = pd.DataFrame(s["confusion"], ["Actual no", "Actual yes"], ["Predicted no", "Predicted yes"])
    st.dataframe(cm)
    if st.button("Show which columns matter"):
        X = core.features(cleaned, r["target"])
        data = cleaned.dropna(subset=[r["target"]])
        y = (data[r["target"]].astype(str).str.lower() == r["positive"]).astype(int)
        imp = permutation_importance(r["model"], data[X], y, scoring="f1", n_repeats=5, random_state=42)
        st.bar_chart(pd.Series(imp.importances_mean, index=X))
        st.caption("Drop in F1 when a column is shuffled, measured on all labelled rows. A clue, not a cause.")
    downloads({"Model Performance": r["table"]}, "clinicai_models")

else:
    r = st.session_state.get("result")
    if not r: st.info("Train a model on the Models page first."); st.stop()
    f = st.file_uploader("New appointments (optional)", type=["csv", "xlsx", "xls"])
    try:
        new = core.clean(read(f))[0] if f else cleaned
        out = core.predict(r, new)
    except Exception as e:
        st.error(str(e)); st.stop()
    if not f: st.warning("Scoring the loaded data, which includes training rows. Upload new appointments for real use.")
    st.bar_chart(out.risk_band.value_counts().reindex(["Low", "Medium", "High"], fill_value=0), sort=False)
    st.write("Call high-risk appointments first. Scores rank priority and are not calibrated probabilities.")
    st.dataframe(out)
    downloads({"Predictions": out}, "clinicai_predictions")
