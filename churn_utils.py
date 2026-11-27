"""
Core logic for the churn decision-intelligence suite (no Streamlit imports, so it is easy to test).

Contents
- artifact loading, input validation, feature building, scoring
- action playbook rules and retention-campaign economics
- what-if simulator (offer a discount and/or a different contract)
- synthetic data generators for demos and tests
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration - keep in sync with train.py
# ----------------------------------------------------------------------------
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
FEATURE_ORDER = ["Tenure", "MonthlyBilling", "Contract"]  # model column names, in training order
# dashboard/CSV column -> model column name (edit the right-hand side if your model used other names)
COLUMN_MAP = {"Tenure": "Tenure", "MonthlyBilling": "MonthlyBilling", "Contract": "Contract"}
REQUIRED_COLUMNS = ["Tenure", "MonthlyBilling", "Contract"]

MODEL_DIRS = ["models", "."]  # searched in this order, relative to this file
MODEL_FILE = "telecom_churn_model.pkl"
ENCODER_FILE = "contract_encoder.pkl"

NO_ACTION = "No action"

TEMPLATE_CSV = (
    "CustomerID,Tenure,MonthlyBilling,Contract\n"
    "C0001,3,89.50,Month-to-month\n"
    "C0002,28,54.20,One year\n"
    "C0003,60,72.00,Two year\n"
)

# ----------------------------------------------------------------------------
# Artifacts
# ----------------------------------------------------------------------------
def load_artifacts(base_dir: str | Path | None = None):
    """Return (model, encoder, error). Looks in models/ first, then the repo root."""
    base = Path(base_dir) if base_dir else Path(__file__).resolve().parent
    for folder in MODEL_DIRS:
        model_path = base / folder / MODEL_FILE
        if not model_path.exists():
            continue
        try:
            model = joblib.load(model_path)
            enc_path = base / folder / ENCODER_FILE
            encoder = joblib.load(enc_path) if enc_path.exists() else None
            return model, encoder, None
        except Exception as exc:  # noqa: BLE001
            return None, None, str(exc)
    return None, None, f"{MODEL_FILE} not found in models/ or the repo root"


# ----------------------------------------------------------------------------
# Input cleaning
# ----------------------------------------------------------------------------
_ALIASES = {
    "tenure": "Tenure",
    "tenuremonths": "Tenure",
    "monthlybilling": "MonthlyBilling",
    "monthlycharges": "MonthlyBilling",
    "monthlycharge": "MonthlyBilling",
    "contract": "Contract",
    "contracttype": "Contract",
    "customerid": "CustomerID",
    "customer": "CustomerID",
    "churn": "Churn",
}
_CONTRACT_LOOKUP = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in CONTRACT_OPTIONS}
_CONTRACT_LOOKUP.update(
    {"monthly": "Month-to-month", "1year": "One year", "oneyearcontract": "One year",
     "2year": "Two year", "twoyearcontract": "Two year"}
)


def _norm(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common aliases (e.g. IBM Telco's tenure / MonthlyCharges) to the app's column names."""
    rename = {c: _ALIASES[_norm(c)] for c in df.columns if _norm(c) in _ALIASES}
    out = df.rename(columns=rename)
    return out.loc[:, ~out.columns.duplicated()]


def normalize_contract(value):
    if pd.isna(value):
        return np.nan
    return _CONTRACT_LOOKUP.get(_norm(value), np.nan)


def validate_input(df: pd.DataFrame):
    """Clean an uploaded frame. Returns (clean_df | None, messages, is_fatal)."""
    messages: list[str] = []
    df = standardize_columns(df.copy())
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"], True

    n_before = len(df)
    df["Tenure"] = pd.to_numeric(df["Tenure"], errors="coerce")
    df["MonthlyBilling"] = pd.to_numeric(df["MonthlyBilling"], errors="coerce")
    df["Contract"] = df["Contract"].map(normalize_contract)
    bad = df[REQUIRED_COLUMNS].isna().any(axis=1) | (df["Tenure"] < 0) | (df["MonthlyBilling"] < 0)
    if bad.any():
        messages.append(
            f"Dropped {int(bad.sum())} of {n_before} rows with missing/invalid Tenure, MonthlyBilling "
            f"or Contract (valid contracts: {', '.join(CONTRACT_OPTIONS)})."
        )
    df = df[~bad].reset_index(drop=True)
    if df.empty:
        return None, messages + ["No valid rows left after cleaning."], True

    if "CustomerID" not in df.columns:
        df.insert(0, "CustomerID", [f"C{i + 1}" for i in range(len(df))])
        messages.append("No CustomerID column found, generated IDs C1, C2, ...")
    elif df["CustomerID"].duplicated().any():
        messages.append(f"{int(df['CustomerID'].duplicated().sum())} duplicate CustomerID values found.")
    return df, messages, False


# ----------------------------------------------------------------------------
# Features + scoring
# ----------------------------------------------------------------------------
def encode_contract(series: pd.Series, encoder) -> pd.Series:
    if encoder is None:
        mapping = {c: i for i, c in enumerate(CONTRACT_OPTIONS)}
        return series.map(mapping).fillna(0)
    attempts = (
        lambda: encoder.transform(series.to_frame()),
        lambda: encoder.transform(series.values.reshape(-1, 1)),
        lambda: encoder.transform(series.values),
    )
    for attempt in attempts:
        try:
            return pd.Series(np.asarray(attempt()).ravel(), index=series.index)
        except Exception:  # noqa: BLE001
            continue
    raise ValueError("Could not apply the contract encoder to the Contract column.")


def build_features(df: pd.DataFrame, encoder) -> pd.DataFrame:
    """Raw dashboard columns -> model input frame (encoded, correct column order)."""
    return pd.DataFrame(
        {
            COLUMN_MAP["Tenure"]: df["Tenure"].astype(float).values,
            COLUMN_MAP["MonthlyBilling"]: df["MonthlyBilling"].astype(float).values,
            COLUMN_MAP["Contract"]: encode_contract(df["Contract"], encoder).values,
        },
        index=df.index,
    )[FEATURE_ORDER]


def demo_score(df: pd.DataFrame) -> np.ndarray:
    """Heuristic fallback so the dashboard still works if no trained model is available."""
    contract_risk = df["Contract"].map({"Month-to-month": 1.2, "One year": -0.3, "Two year": -1.2}).fillna(0)
    z = -0.8 + contract_risk - 0.035 * df["Tenure"] + 0.012 * (df["MonthlyBilling"] - 60)
    return (1 / (1 + np.exp(-z))).to_numpy()


def score(df: pd.DataFrame, model, encoder) -> np.ndarray:
    if model is None:
        return demo_score(df)
    X = build_features(df, encoder)
    try:
        return model.predict_proba(X)[:, 1]
    except Exception:  # noqa: BLE001
        return model.predict_proba(X.values)[:, 1]


def assign_tiers(prob, high: float, med: float) -> np.ndarray:
    prob = np.asarray(prob)
    return np.select([prob >= high, prob >= med], ["High", "Medium"], default="Low")


# ----------------------------------------------------------------------------
# Action playbooks
# ----------------------------------------------------------------------------
def default_playbook() -> pd.DataFrame:
    """Editable cost / save-rate assumptions per action. Replace with your own campaign data."""
    return pd.DataFrame(
        [
            ("New-customer rescue call", "Phone", 20.0, 0.35, "24 hours"),
            ("Contract upgrade call", "Phone", 20.0, 0.30, "48 hours"),
            ("Bill review and plan right-sizing", "Phone / chat", 15.0, 0.25, "72 hours"),
            ("Loyalty offer call", "Phone", 20.0, 0.20, "72 hours"),
            ("Contract incentive email", "Email", 2.0, 0.08, "7 days"),
            ("Engagement nurture (SMS / email)", "SMS / email", 1.0, 0.04, "14 days"),
            ("Loyalty rewards / upsell", "Email", 1.0, 0.00, "30 days"),
            (NO_ACTION, "-", 0.0, 0.00, "-"),
        ],
        columns=["Action", "Channel", "Cost", "SaveRate", "SLA"],
    )


def assign_actions(df: pd.DataFrame, new_tenure_max: int = 6, high_bill_min: float = 90.0) -> pd.DataFrame:
    """Rule-based playbook. Needs Tier, Tenure, MonthlyBilling, Contract. First matching rule wins."""
    tier, tenure, bill, contract = df["Tier"], df["Tenure"], df["MonthlyBilling"], df["Contract"]
    mtm = contract == "Month-to-month"
    rules = [
        (tier.eq("High") & (tenure <= new_tenure_max), "New-customer rescue call",
         f"High risk and tenure <= {new_tenure_max} months"),
        (tier.eq("High") & mtm, "Contract upgrade call", "High risk on a month-to-month contract"),
        (tier.eq("High") & (bill >= high_bill_min), "Bill review and plan right-sizing",
         f"High risk and monthly bill >= {high_bill_min:g}"),
        (tier.eq("High"), "Loyalty offer call", "High risk, no specific driver rule matched"),
        (tier.eq("Medium") & mtm, "Contract incentive email", "Medium risk on a month-to-month contract"),
        (tier.eq("Medium"), "Engagement nurture (SMS / email)", "Medium risk"),
        (tier.eq("Low") & (tenure >= 24) & ~mtm, "Loyalty rewards / upsell",
         "Low risk, long-tenure customer on a term contract"),
    ]
    conds = [r[0].to_numpy() for r in rules]
    out = df.copy()
    out["Action"] = np.select(conds, [r[1] for r in rules], default=NO_ACTION)
    out["Reason"] = np.select(conds, [r[2] for r in rules], default="Low risk, no intervention needed")
    return out


def apply_economics(df: pd.DataFrame, playbook: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Add Channel, SLA, ActionCost, ExpectedSaved and NetBenefit using the playbook assumptions."""
    pb = playbook.drop_duplicates("Action").set_index("Action")
    out = df.copy()
    out["Channel"] = out["Action"].map(pb["Channel"]).fillna("-")
    out["SLA"] = out["Action"].map(pb["SLA"]).fillna("-")
    out["ActionCost"] = out["Action"].map(pb["Cost"]).fillna(0.0).astype(float)
    save_rate = out["Action"].map(pb["SaveRate"]).fillna(0.0).astype(float)
    # Expected revenue protected = P(churn) x monthly bill x P(offer saves a churner) x months of revenue kept
    out["ExpectedSaved"] = out["ChurnProb"] * out["MonthlyBilling"] * save_rate * horizon
    out["NetBenefit"] = out["ExpectedSaved"] - out["ActionCost"]
    return out


def prioritise(df: pd.DataFrame, budget: float | None = None) -> pd.DataFrame:
    """Rank actionable customers by net benefit; optionally stop when the budget is used up."""
    out = df.copy()
    actionable = (out["Action"] != NO_ACTION) & (out["NetBenefit"] > 0)
    ranked = out[actionable].sort_values("NetBenefit", ascending=False)
    if budget is not None:
        ranked = ranked[ranked["ActionCost"].cumsum() <= budget]
    out["Priority"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[ranked.index, "Priority"] = list(range(1, len(ranked) + 1))
    out["InPlan"] = out["Priority"].notna()
    return out


def plan_summary(df: pd.DataFrame) -> dict:
    plan = df[df["InPlan"]]
    cost, saved = float(plan["ActionCost"].sum()), float(plan["ExpectedSaved"].sum())
    return {
        "customers": int(len(plan)),
        "cost": cost,
        "saved": saved,
        "net": saved - cost,
        "roi": (saved - cost) / cost if cost > 0 else float("nan"),
    }


def plan_by_action(df: pd.DataFrame) -> pd.DataFrame:
    plan = df[df["InPlan"]]
    if plan.empty:
        return pd.DataFrame(columns=["Action", "Customers", "Cost", "ExpectedSaved", "Net", "ROI"])
    g = plan.groupby("Action").agg(
        Customers=("CustomerID", "count"), Cost=("ActionCost", "sum"),
        ExpectedSaved=("ExpectedSaved", "sum"),
    ).reset_index()
    g["Net"] = g["ExpectedSaved"] - g["Cost"]
    g["ROI"] = np.where(g["Cost"] > 0, g["Net"] / g["Cost"].replace(0, np.nan), np.nan)
    return g.sort_values("Net", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# What-if simulator
# ----------------------------------------------------------------------------
def expected_revenue(prob, monthly_bill, horizon: int):
    """Revenue expected over the horizon, assuming a churner pays nothing afterwards (simplification)."""
    return (1 - np.asarray(prob)) * np.asarray(monthly_bill) * horizon


def whatif_grid(base: dict, model, encoder, contracts, discounts, horizon: int, offer_cost: float) -> pd.DataFrame:
    """Score every (contract, discount%) scenario for one customer and compute the net gain vs doing nothing.

    base = {"Tenure": .., "MonthlyBilling": .., "Contract": ..}; discounts are percentages (0-100).
    """
    base_df = pd.DataFrame([base])
    p0 = float(score(base_df, model, encoder)[0])
    rev0 = float(expected_revenue(p0, base["MonthlyBilling"], horizon))

    frames = []
    for contract in contracts:
        d = np.asarray(discounts, dtype=float)
        scen = pd.DataFrame(
            {
                "Tenure": base["Tenure"],
                "MonthlyBilling": base["MonthlyBilling"] * (1 - d / 100),
                "Contract": contract,
            }
        )
        p1 = score(scen, model, encoder)
        changed = (d > 0) | (contract != base["Contract"])
        frames.append(
            pd.DataFrame(
                {
                    "Contract": contract,
                    "Discount": d,
                    "NewBill": scen["MonthlyBilling"].to_numpy(),
                    "ChurnProb": p1,
                    "ExpectedRevenue": expected_revenue(p1, scen["MonthlyBilling"], horizon),
                    "OfferCost": np.where(changed, offer_cost, 0.0),
                }
            )
        )
    grid = pd.concat(frames, ignore_index=True)
    grid["BaselineProb"], grid["BaselineRevenue"] = p0, rev0
    grid["NetGain"] = grid["ExpectedRevenue"] - grid["BaselineRevenue"] - grid["OfferCost"]
    return grid


# ----------------------------------------------------------------------------
# Synthetic data (demo / tests / sample files)
# ----------------------------------------------------------------------------
def make_demo_data(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "CustomerID": [f"C{1000 + i}" for i in range(n)],
            "Tenure": rng.integers(1, 73, n),
            "MonthlyBilling": rng.normal(65, 25, n).clip(18, 140).round(2),
            "Contract": rng.choice(CONTRACT_OPTIONS, n, p=[0.55, 0.25, 0.20]),
        }
    )


def make_training_data(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Synthetic labelled data. NOT real customers: use a real dataset for any real conclusions."""
    df = make_demo_data(n, seed)
    rng = np.random.default_rng(seed + 1)
    df["Churn"] = (rng.random(n) < demo_score(df)).astype(int)
    return df
