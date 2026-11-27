import json

import joblib
import pandas as pd

import churn_utils as cu
import train


def test_train_end_to_end_and_artifacts_load(tmp_path):
    data = tmp_path / "data.csv"
    out = tmp_path / "models"
    cu.make_training_data(n=600, seed=1).to_csv(data, index=False)

    metrics = train.main(["--data", str(data), "--out", str(out)])

    assert metrics["test_roc_auc"] > 0.6
    assert json.loads((out / "metrics.json").read_text())["rows"] == 600

    model, enc, err = cu.load_artifacts(tmp_path)  # looks in tmp_path/models
    assert err is None
    probs = cu.score(cu.make_demo_data(25), model, enc)
    assert len(probs) == 25 and ((probs >= 0) & (probs <= 1)).all()


def test_train_accepts_ibm_style_columns(tmp_path):
    df = cu.make_training_data(n=400, seed=2).rename(
        columns={"Tenure": "tenure", "MonthlyBilling": "MonthlyCharges", "CustomerID": "customerID"}
    )
    df["Churn"] = df["Churn"].map({1: "Yes", 0: "No"})
    path = tmp_path / "ibm.csv"
    df.to_csv(path, index=False)
    metrics = train.main(["--data", str(path), "--out", str(tmp_path / "m")])
    assert metrics["rows"] == 400
