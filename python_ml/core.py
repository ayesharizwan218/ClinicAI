import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Never used as predictors: identifiers, direct identifiers, post-appointment data
EXCLUDE = ("_id", "name", "phone", "cnic", "check_in", "check_out")
RANGES = {"age": (0, 120), "distance_km": (0, 500), "days_until_appointment": (0, 730),
          "previous_appointments": (0, 500), "previous_no_shows": (0, 500)}
MODELS = {
    "Logistic regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"C": [0.01, 0.1, 1, 10]}),
    "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
        {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [1, 5, 20], "ccp_alpha": [0, 0.005]}),
    "Random forest": (RandomForestClassifier(class_weight="balanced", random_state=42),
        {"n_estimators": [100, 200], "max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 15], "max_features": ["sqrt", 0.6]}),
    "Gradient boosting": (GradientBoostingClassifier(random_state=42),
        {"n_estimators": [50, 100], "learning_rate": [0.03, 0.1], "max_depth": [2, 3], "subsample": [0.8, 1.0]}),
}

def clean(raw):
    """Return (cleaned copy, change log). Does not impute or touch the input."""
    df, log = raw.copy(), []
    def note(col, change, n):
        if n: log.append({"column": col, "change": change, "records": int(n)})
    names = df.columns.astype(str).str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    note("(headers)", "Standardised column names", (names != df.columns.astype(str)).sum())
    df.columns = names
    if df.columns.duplicated().any():
        raise ValueError("Two columns have the same name after tidying. Rename one and upload again.")
    empty = df.columns[df.isna().all()]
    note(", ".join(empty), "Removed empty columns", len(empty))
    df = df.drop(columns=empty)
    for c in df.columns:
        if not (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])): continue
        old = df[c]
        s = old.map(lambda v: " ".join(v.split()) if isinstance(v, str) else v)
        s = s.mask(s.astype(str).str.lower().isin(["", "na", "n/a", "null", "none", "?", "nan"]))
        num = pd.to_numeric(s, errors="coerce")
        if s.notna().any() and num.notna().sum() >= 0.9 * s.notna().sum():
            note(c, "Non-numeric text set to missing", (s.notna() & num.isna()).sum())
            df[c] = num
            continue
        if "date" in c:
            d = pd.to_datetime(s, errors="coerce", format="mixed")
            note(c, "Unreadable dates set to missing", (s.notna() & d.isna()).sum())
            df[c] = d
            continue
        if s.nunique() <= 30: s = s.map(lambda v: v.title() if isinstance(v, str) else v)
        if c == "gender": s = s.replace({"M": "Male", "F": "Female"})
        note(c, "Tidied spaces, case and missing markers", (old.fillna("~").astype(str) != s.fillna("~").astype(str)).sum())
        df[c] = s
    for c, (lo, hi) in RANGES.items():
        if c in df and pd.api.types.is_numeric_dtype(df[c]):
            bad = df[c].notna() & ~df[c].between(lo, hi)
            note(c, f"Outside {lo} to {hi}, set to missing", bad.sum())
            df[c] = df[c].mask(bad)
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    note("(rows)", "Removed exact duplicate rows", n - len(df))
    return df, pd.DataFrame(log, columns=["column", "change", "records"])

def impute(df, method="median"):
    out, log = df.copy(), []
    for c in out.columns:
        n = int(out[c].isna().sum())
        if not n or out[c].dropna().empty or pd.api.types.is_datetime64_any_dtype(out[c]): continue
        numeric = pd.api.types.is_numeric_dtype(out[c])
        how = method if numeric else "mode"
        value = out[c].median() if how == "median" else out[c].mean() if how == "mean" else out[c].mode()[0]
        out[c] = out[c].fillna(value)
        log.append({"column": c, "change": f"Filled with {how} ({value})", "records": n})
    return out, pd.DataFrame(log, columns=["column", "change", "records"])

def quality(df):
    """Percent of cells filled, times share of rows that are unique."""
    return 0.0 if df.empty else round(100 * df.notna().mean().mean() * (1 - df.duplicated().mean()), 1)

def pipeline(X, model):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("hot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat)])
    return Pipeline([("prep", prep), ("model", model)])

def features(df, target):
    keep = []
    for c in df.columns:
        if c == target or any(k in c for k in EXCLUDE): continue
        if pd.api.types.is_datetime64_any_dtype(df[c]) or df[c].nunique() < 2: continue
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50: continue
        keep.append(c)
    return keep

def train(df, target, tune=False, iterations=10, folds=5):
    data = df.dropna(subset=[target])
    labels = sorted(data[target].astype(str).str.lower().unique())
    if len(labels) != 2: raise ValueError("Choose a target with exactly two values, such as yes/no.")
    positive = next((v for v in labels if v in ("yes", "1", "1.0", "true")), labels[1])
    y = (data[target].astype(str).str.lower() == positive).astype(int)
    if y.value_counts().min() < 2 * folds: raise ValueError(f"Each class needs at least {2 * folds} records.")
    cols = features(data, target)
    if not cols: raise ValueError("No usable predictor columns were found.")
    X = data[cols].copy()
    for c in X.select_dtypes(exclude="number"): X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    rows, fitted = [], {}
    base = [("Baseline (most frequent)", (DummyClassifier(strategy="most_frequent"), {}))]
    for name, (est, space) in base + list(MODELS.items()):
        pipe, params = pipeline(X, est), {}
        if tune and space:
            size = int(np.prod([len(v) for v in space.values()]))
            search = RandomizedSearchCV(pipe, {f"model__{k}": v for k, v in space.items()},
                n_iter=min(iterations, size), cv=cv, scoring="f1", random_state=42)
            search.fit(Xtr, ytr)
            pipe, params = search.best_estimator_, search.best_params_
        s = cross_validate(pipe, Xtr, ytr, cv=cv, return_train_score=True,
                           scoring=["f1", "precision", "recall"]) if name != base[0][0] else None
        row = {"model": name}
        for m in ("f1", "precision", "recall"):
            row[f"cv_{m}"] = round(s[f"test_{m}"].mean(), 3) if s else 0.0
        row["train_f1"] = round(s["train_f1"].mean(), 3) if s else 0.0
        gap = row["train_f1"] - row["cv_f1"]
        row["fit_check"] = "baseline" if not s else "possible overfit" if gap > 0.1 else "possible underfit" if row["train_f1"] < 0.4 else "ok"
        row["parameters"] = str({k.split("__")[1]: v for k, v in params.items()} or "defaults")
        rows.append(row)
        if s: fitted[name] = pipe
    table = pd.DataFrame(rows)
    best = max(fitted, key=lambda n: table.set_index("model").loc[n, "cv_f1"])
    oof = cross_val_predict(fitted[best], Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    model = fitted[best].fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    return {"model": model, "name": best, "features": cols, "table": table, "positive": positive,
            "y_train": ytr.values, "oof": oof, "y_test": yte.values, "p_test": p}

def scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "confusion": confusion_matrix(y, pred, labels=[0, 1])}

def predict(result, df):
    missing = [c for c in result["features"] if c not in df]
    if missing: raise ValueError("The file is missing: " + ", ".join(missing))
    X = df[result["features"]].copy()
    for c in X.select_dtypes(exclude="number"): X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    p = result["model"].predict_proba(X)[:, 1]
    out = df.copy()
    out["risk_score"] = p.round(3)
    out["risk_band"] = pd.cut(p, [-1, 0.33, 0.66, 2], labels=["Low", "Medium", "High"]).astype(str)
    return out.sort_values("risk_score", ascending=False)
