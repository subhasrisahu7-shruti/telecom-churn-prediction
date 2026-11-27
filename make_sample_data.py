"""
Regenerate the synthetic sample files in data/ (reproducible, fixed seeds).

    python scripts/make_sample_data.py

Outputs
    data/telecom_sample.csv   labelled (has a Churn column), used by train.py
    data/sample_customers.csv unlabelled, used as the dashboard's built-in batch demo
These are SYNTHETIC rows, not real customers.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import churn_utils as cu  # noqa: E402

data_dir = ROOT / "data"
data_dir.mkdir(exist_ok=True)

cu.make_training_data(n=1500, seed=42).to_csv(data_dir / "telecom_sample.csv", index=False)
cu.make_demo_data(n=300, seed=7).to_csv(data_dir / "sample_customers.csv", index=False)
print("Wrote data/telecom_sample.csv and data/sample_customers.csv")
