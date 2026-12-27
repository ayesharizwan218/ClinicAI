import pandas as pd
from python_ml import core

raw = pd.read_csv("data/sample_clinical_data.csv")

def test_cleaning():
    df, log = core.clean(raw)
    assert len(df) == 1500 and df.age.max() <= 120 and len(log)
    assert set(df.gender) == {"Female", "Male"}
    assert core.impute(df)[0].age.isna().sum() == 0

def test_train_predict_and_excel(tmp_path):
    df, _ = core.clean(raw)
    r = core.train(df, "no_show", tune=True, iterations=2, folds=3)
    assert not {"check_in_time", "appointment_id"} & set(r["features"])
    out = core.predict(r, df)
    assert out.risk_score.between(0, 1).all()
    out.to_excel(tmp_path / "x.xlsx", index=False)
    assert len(pd.read_excel(tmp_path / "x.xlsx")) == len(df)
