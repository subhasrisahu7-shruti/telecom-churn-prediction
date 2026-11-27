"""
Train the churn model and save artifacts to models/.

Usage
    python train.py                                   # trains on data/telecom_sample.csv (synthetic demo data)
    python train.py --data path/to/your_dataset.csv   # real data, e.g. the IBM Telco Customer Churn CSV
    python train.py --data my.csv --out models

The CSV needs Tenure, MonthlyBilling, Contract and Churn columns. Common aliases such as
`tenure` / `MonthlyCharges` and Churn = Yes/No are recognised automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

import churn_utils as cu

ROOT = Path(__file__).resolve().parent
CHURN_MAP = {"yes": 1, "1": 1, "true": 1, "no": 0, "0": 0, "false": 0}


def load_training_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"{path} not found, generating a synthetic sample dataset there.")
        path.parent.mkdir(parents=True, exist_ok=True)
        cu.make_training_data().to_csv(path, index=False)
    raw = pd.read_csv(path)
    df, messages, fatal = cu.validate_input(raw)
    for m in messages:
        print("note:", m)
    if fatal:
        raise SystemExit(f"Cannot train: {messages[-1]}")
    if "Churn" not in df.columns:
        raise SystemExit("Cannot train: the CSV needs a Churn column (Yes/No or 1/0).")
    y = df["Churn"].astype(str).str.strip().str.lower().map(CHURN_MAP)
    keep = y.notna()
    if (~keep).any():
        print(f"note: dropped {int((~keep).sum())} rows with an unrecognised Churn value")
    df = df[keep].reset_index(drop=True)
    df["Churn"] = y[keep].astype(int).to_numpy()
    return df


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "telecom_sample.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = load_training_data(args.data)
    encoder = OrdinalEncoder(categories=[cu.CONTRACT_OPTIONS]).fit(df[["Contract"]])
    X = cu.build_features(df, encoder)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    model = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=args.seed,
    )
    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_avg_precision": round(float(average_precision_score(y_test, proba)), 4),
        "test_accuracy_at_0.5": round(float(accuracy_score(y_test, pred)), 4),
        "test_precision_at_0.5": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "test_recall_at_0.5": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "features": cu.FEATURE_ORDER,
        "trained_on": str(args.data),
        "xgboost": xgboost.__version__,
        "scikit_learn": sklearn.__version__,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / cu.MODEL_FILE)
    joblib.dump(encoder, args.out / cu.ENCODER_FILE)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model, encoder and metrics.json to {args.out}/")
    return metrics


if __name__ == "__main__":
    main()
