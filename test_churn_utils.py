import numpy as np
import pandas as pd
import pytest

import churn_utils as cu


def test_standardize_aliases_and_contract_normalisation():
    raw = pd.DataFrame(
        {"customerID": ["a", "b"], "tenure": [5, "12"], "MonthlyCharges": ["70.5", 99],
         "Contract Type": ["month to month", "Two year"], "Extra": [1, 2]}
    )
    clean, msgs, fatal = cu.validate_input(raw)
    assert not fatal and msgs == []
    assert list(clean["Contract"]) == ["Month-to-month", "Two year"]
    assert clean["Tenure"].tolist() == [5, 12]
    assert clean["MonthlyBilling"].tolist() == [70.5, 99]


def test_validate_drops_bad_rows_and_flags_missing_columns():
    raw = pd.DataFrame({"Tenure": [1, -3, "x", 10], "MonthlyBilling": [50, 50, 50, 60],
                        "Contract": ["One year", "One year", "One year", "bogus"]})
    clean, msgs, fatal = cu.validate_input(raw)
    assert len(clean) == 1 and not fatal
    assert any("Dropped 3" in m for m in msgs)

    _, msgs, fatal = cu.validate_input(pd.DataFrame({"Tenure": [1]}))
    assert fatal and "MonthlyBilling" in msgs[0]


def test_tiers():
    assert list(cu.assign_tiers([0.9, 0.5, 0.1], 0.6, 0.35)) == ["High", "Medium", "Low"]


def _plan_frame():
    return pd.DataFrame(
        {
            "CustomerID": list("abcdefg"),
            "Tier": ["High", "High", "High", "High", "Medium", "Medium", "Low"],
            "Tenure": [3, 20, 20, 20, 20, 20, 40],
            "MonthlyBilling": [60, 60, 100, 60, 60, 60, 60],
            "Contract": ["One year", "Month-to-month", "One year", "One year",
                         "Month-to-month", "Two year", "Two year"],
            "ChurnProb": [0.9, 0.8, 0.7, 0.65, 0.5, 0.4, 0.05],
        }
    )


def test_playbook_rules_first_match_wins():
    out = cu.assign_actions(_plan_frame(), new_tenure_max=6, high_bill_min=90)
    assert list(out["Action"]) == [
        "New-customer rescue call", "Contract upgrade call", "Bill review and plan right-sizing",
        "Loyalty offer call", "Contract incentive email", "Engagement nurture (SMS / email)",
        "Loyalty rewards / upsell",
    ]


def test_economics_priority_and_budget():
    df = cu.assign_actions(_plan_frame())
    df = cu.apply_economics(df, cu.default_playbook(), horizon=12)
    row = df.iloc[0]
    expected = 0.9 * 60 * 0.35 * 12
    assert row["ExpectedSaved"] == pytest.approx(expected)
    assert row["NetBenefit"] == pytest.approx(expected - 20)

    plan = cu.prioritise(df)
    ranked = plan[plan["InPlan"]].sort_values("Priority")
    assert ranked["NetBenefit"].is_monotonic_decreasing
    assert (ranked["NetBenefit"] > 0).all()
    assert "g" not in set(ranked["CustomerID"])  # rewards action has 0 save rate -> negative net

    tight = cu.prioritise(df, budget=25)
    assert tight.loc[tight["InPlan"], "ActionCost"].sum() <= 25
    s = cu.plan_summary(tight)
    assert s["net"] == pytest.approx(s["saved"] - s["cost"])
    assert not cu.plan_by_action(plan).empty


def test_whatif_grid_math_with_demo_model():
    base = {"Tenure": 6, "MonthlyBilling": 80.0, "Contract": "Month-to-month"}
    grid = cu.whatif_grid(base, None, None, cu.CONTRACT_OPTIONS, [0, 10, 20], horizon=12, offer_cost=15)
    same = grid[(grid["Contract"] == "Month-to-month") & (grid["Discount"] == 0)].iloc[0]
    assert same["NetGain"] == pytest.approx(0.0) and same["OfferCost"] == 0
    two_year = grid[(grid["Contract"] == "Two year") & (grid["Discount"] == 0)].iloc[0]
    assert two_year["ChurnProb"] < two_year["BaselineProb"]
    manual = (1 - two_year["ChurnProb"]) * 80 * 12 - (1 - two_year["BaselineProb"]) * 80 * 12 - 15
    assert two_year["NetGain"] == pytest.approx(manual)


def test_missing_model_falls_back_to_demo(tmp_path):
    model, enc, err = cu.load_artifacts(tmp_path)
    assert model is None and enc is None and "not found" in err
    p = cu.score(cu.make_demo_data(10), None, None)
    assert p.shape == (10,) and ((p > 0) & (p < 1)).all()
