"""
Telecom Churn Decision Intelligence Dashboard

Tabs
1. Customer & What-If : score one customer, explain it with SHAP, simulate retention offers and their ROI
2. Batch & Playbooks  : upload a CSV, score everyone, get a prioritised action list with campaign economics
3. Portfolio insights : revenue at risk, risk distribution, global and per-customer SHAP drivers

Run:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import churn_utils as cu

try:
    import shap

    SHAP_OK = True
except Exception:  # noqa: BLE001
    SHAP_OK = False

st.set_page_config(page_title="Churn Decision Intelligence", page_icon="📉", layout="wide")

TIER_COLORS = {"High": "#d62728", "Medium": "#ff9f1c", "Low": "#2ca02c"}
TIER_SCALE = alt.Scale(domain=list(TIER_COLORS), range=list(TIER_COLORS.values()))
SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_customers.csv"


@st.cache_resource
def get_artifacts():
    return cu.load_artifacts()


model, encoder, load_err = get_artifacts()


# ----------------------------------------------------------------------------
# SHAP helpers
# ----------------------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


@st.cache_resource(show_spinner=False)
def get_explainer(_model, _encoder):
    """Return (explainer, preprocessor_or_None, unit). TreeExplainer first, model-agnostic fallback."""
    steps = getattr(_model, "steps", None)
    pre = _model[:-1] if steps and len(steps) > 1 else None
    est = steps[-1][1] if steps else _model
    try:
        unit = "log-odds" if any(t in type(est).__name__ for t in ("XGB", "LGBM", "GradientBoosting")) else "probability"
        return shap.TreeExplainer(est), pre, unit
    except Exception:  # noqa: BLE001
        background = cu.build_features(cu.make_demo_data(100), _encoder)

        def predict(X):
            return _model.predict_proba(pd.DataFrame(X, columns=cu.FEATURE_ORDER))[:, 1]

        return shap.Explainer(predict, background), None, "probability"


def explain(X: pd.DataFrame):
    """Return (shap_values[n, f], base_values[n], unit) or None if the model cannot be explained."""
    try:
        explainer, pre, unit = get_explainer(model, encoder)
        Xin = pre.transform(X) if pre is not None else X
        sv = explainer(Xin)
        vals, base = np.asarray(sv.values), np.asarray(sv.base_values)
        if vals.ndim == 3:  # (n, features, classes) -> churn class
            vals, base = vals[:, :, 1], (base[:, 1] if base.ndim == 2 else base)
        base = np.broadcast_to(base, (vals.shape[0],))
        if vals.shape[1] != len(cu.FEATURE_ORDER):
            return None
        return vals, base, unit
    except Exception:  # noqa: BLE001
        return None


def render_explanation(raw_row: pd.DataFrame, title: str):
    """Explain one customer (1-row frame with Tenure, MonthlyBilling, Contract)."""
    st.subheader(title)
    if model is None:
        st.info("Explainability needs the trained model. Run `python train.py` to create one.")
        return
    if not SHAP_OK:
        st.warning("Install SHAP to enable explanations:  `pip install shap`")
        return
    res = explain(cu.build_features(raw_row, encoder))
    if res is None:
        st.warning("SHAP could not explain this model/feature setup. Check FEATURE_ORDER and COLUMN_MAP in churn_utils.py.")
        return
    vals, base, unit = res
    vals, base = vals[0], float(base[0])
    total = base + vals.sum()
    base_p, pred_p = (sigmoid(base), sigmoid(total)) if unit == "log-odds" else (base, total)

    r = raw_row.iloc[0]
    shown = {cu.COLUMN_MAP[k]: r[k] for k in cu.COLUMN_MAP}
    labels = [
        f"{n} = {shown[n]:.2f}" if isinstance(shown[n], (int, float, np.number)) else f"{n} = {shown[n]}"
        for n in cu.FEATURE_ORDER
    ]
    df = pd.DataFrame({"Feature": labels, "Impact": vals})
    df["Abs"] = df["Impact"].abs()
    df["Effect"] = np.where(df["Impact"] > 0, "Increases churn risk", "Decreases churn risk")
    ranked = df.sort_values("Abs", ascending=False)

    m1, m2 = st.columns(2)
    m1.metric("Average customer risk (baseline)", f"{base_p:.1%}")
    m2.metric("This customer", f"{pred_p:.1%}", f"{pred_p - base_p:+.1%} vs baseline", delta_color="inverse")

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("Feature:N", sort=ranked["Feature"].tolist(), title=None),
            x=alt.X("Impact:Q", title=f"SHAP value ({unit}); right = pushes churn up"),
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(domain=["Increases churn risk", "Decreases churn risk"], range=["#d62728", "#2ca02c"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Feature", alt.Tooltip("Impact:Q", format=".3f"), "Effect"],
        )
        .properties(height=140)
    )
    st.altair_chart(chart, width="stretch")

    top = ranked.iloc[0]
    st.markdown(
        f"**Main driver:** `{top['Feature']}` is the biggest factor, "
        f"{'raising' if top['Impact'] > 0 else 'lowering'} this customer's churn risk. "
        + " ".join(
            f"`{row.Feature}` {'raises' if row.Impact > 0 else 'lowers'} it." for row in ranked.iloc[1:].itertuples()
        )
    )
    st.caption(
        "SHAP splits the gap between the average customer's risk and this customer's risk across the input "
        "features. Impacts add up to the model's output for this customer."
    )


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Business assumptions")
    cur = st.text_input("Currency symbol", "$")
    high_thr = st.slider("High-risk threshold", 0.30, 0.95, 0.60, 0.05)
    med_thr = st.slider("Medium-risk threshold", 0.10, high_thr, min(0.35, high_thr), 0.05)
    horizon = st.slider("Revenue horizon (months)", 3, 36, 12)

    st.header("Data")
    upload = st.file_uploader("Upload customer CSV", type="csv")
    st.caption("No file? The built-in synthetic sample is used.")

    st.divider()
    if model is None:
        st.warning("No trained model found, running in DEMO mode with a heuristic score. Run `python train.py`.")
        if load_err:
            st.caption(f"Reason: {load_err[:160]}")
    else:
        st.success("Trained model loaded")

st.title("📉 Telecom Churn Decision Intelligence")
st.caption("Score customers, explain the risk, test retention offers, and turn it into a prioritised action plan.")

# ----------------------------------------------------------------------------
# Data preparation (shared by the batch and insights tabs)
# ----------------------------------------------------------------------------
data, data_messages, data_fatal = None, [], False
try:
    if upload is not None:
        raw = pd.read_csv(upload)
        source = "uploaded file"
    elif SAMPLE_PATH.exists():
        raw, source = pd.read_csv(SAMPLE_PATH), "built-in synthetic sample (data/sample_customers.csv)"
    else:
        raw, source = cu.make_demo_data(), "generated synthetic sample"
    data, data_messages, data_fatal = cu.validate_input(raw)
except Exception as exc:  # noqa: BLE001
    data_messages, data_fatal, source = [f"Could not read the CSV: {exc}"], True, "uploaded file"

if data is not None:
    data["ChurnProb"] = cu.score(data, model, encoder)
    data["Tier"] = cu.assign_tiers(data["ChurnProb"], high_thr, med_thr)
    data["ExpectedLoss"] = data["ChurnProb"] * data["MonthlyBilling"]  # expected monthly revenue loss

tab_single, tab_batch, tab_insights = st.tabs(
    ["Customer & What-If", "Batch scoring & playbooks", "Portfolio insights"]
)

# ----------------------------------------------------------------------------
# Tab 1 - single customer + what-if simulator
# ----------------------------------------------------------------------------
with tab_single:
    c1, c2 = st.columns([1, 1.2])
    with c1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        billing = st.number_input(f"Monthly billing ({cur})", 10.0, 200.0, 70.0, 1.0)
        contract = st.selectbox("Contract type", cu.CONTRACT_OPTIONS)
    row = pd.DataFrame({"Tenure": [tenure], "MonthlyBilling": [billing], "Contract": [contract]})
    prob = float(cu.score(row, model, encoder)[0])
    tier = str(cu.assign_tiers([prob], high_thr, med_thr)[0])
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability", f"{prob:.1%}")
        m2.metric("Risk tier", tier)
        m3.metric("Expected monthly loss", f"{cur}{prob * billing:,.2f}")
        st.progress(min(max(prob, 0.0), 1.0))
        single = cu.assign_actions(row.assign(Tier=tier))
        st.info(f"**Suggested action:** {single['Action'].iloc[0]}  \n*Why:* {single['Reason'].iloc[0]}")

    st.divider()
    render_explanation(row, "Why this score? (SHAP)")

    # ---- What-if simulator ----------------------------------------------------
    st.divider()
    st.subheader("What-if retention simulator")
    st.caption(
        "Test an offer on this customer: a discount, a contract change, or both. "
        "Net gain = expected revenue with the offer - expected revenue without it - offer cost."
    )
    w1, w2, w3 = st.columns(3)
    offer_cost = w1.number_input(f"Offer handling cost ({cur})", 0.0, 500.0, 10.0, 1.0)
    max_disc = w2.slider("Max discount to test (%)", 5, 50, 30, 5)
    scen_contract = w3.selectbox("Scenario contract", cu.CONTRACT_OPTIONS, index=cu.CONTRACT_OPTIONS.index(contract))
    scen_disc = st.slider("Scenario discount (%)", 0, max_disc, min(10, max_disc))

    base = {"Tenure": tenure, "MonthlyBilling": billing, "Contract": contract}
    discounts = np.arange(0, max_disc + 1, 1)
    grid = cu.whatif_grid(base, model, encoder, cu.CONTRACT_OPTIONS, discounts, horizon, offer_cost)
    this = cu.whatif_grid(base, model, encoder, [scen_contract], [scen_disc], horizon, offer_cost).iloc[0]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Churn probability", f"{this.ChurnProb:.1%}", f"{this.ChurnProb - this.BaselineProb:+.1%}", delta_color="inverse")
    s2.metric("New monthly bill", f"{cur}{this.NewBill:,.2f}", f"{this.NewBill - billing:+,.2f}", delta_color="off")
    s3.metric(f"Expected revenue ({horizon} mo)", f"{cur}{this.ExpectedRevenue:,.0f}",
              f"{this.ExpectedRevenue - this.BaselineRevenue:+,.0f}")
    s4.metric("Net gain after offer cost", f"{cur}{this.NetGain:,.0f}")

    line = (
        alt.Chart(grid)
        .mark_line()
        .encode(
            x=alt.X("Discount:Q", title="Discount (%)"),
            y=alt.Y("NetGain:Q", title=f"Net gain over {horizon} months ({cur})"),
            color=alt.Color("Contract:N", title="Contract after offer"),
            tooltip=["Contract", "Discount", alt.Tooltip("ChurnProb:Q", format=".1%"), alt.Tooltip("NetGain:Q", format=",.0f")],
        )
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
    st.altair_chart(line + zero, width="stretch")

    best = grid.loc[grid["NetGain"].idxmax()]
    if best["NetGain"] > 0:
        st.success(
            f"**Best offer:** {best['Contract']} with a {best['Discount']:.0f}% discount "
            f"→ churn risk {best['BaselineProb']:.1%} → {best['ChurnProb']:.1%}, "
            f"net gain about {cur}{best['NetGain']:,.0f} over {horizon} months."
        )
    else:
        st.warning("No tested offer pays for itself for this customer. Doing nothing (or a cheaper touch) is better.")
    st.caption(
        "Assumption: a churner stops paying, and the model's learned link between contract/price and churn "
        "is treated as the effect of the offer. That is correlation, not a proven causal effect, so validate "
        "with an A/B retention test before committing budget."
    )

# ----------------------------------------------------------------------------
# Tab 2 - batch scoring + playbooks
# ----------------------------------------------------------------------------
with tab_batch:
    st.markdown(f"Scoring **{source}**.")
    for msg in data_messages:
        (st.error if data_fatal else st.warning)(msg)

    t1, t2 = st.columns([3, 1])
    with t1:
        with st.expander("Expected CSV format"):
            st.markdown(
                "**Required:** `Tenure` (months), `MonthlyBilling` (number), `Contract` "
                "(`Month-to-month`, `One year`, `Two year`). **Optional:** `CustomerID`. "
                "Aliases such as `tenure`, `MonthlyCharges` and `Contract Type` are recognised, and extra columns are ignored."
            )
    t2.download_button("Download CSV template", cu.TEMPLATE_CSV, "customer_template.csv", "text/csv")

    if data is None:
        st.info("Fix the issues above or upload a valid CSV to continue.")
    else:
        with st.expander("Playbook rules and economics (editable)", expanded=False):
            st.caption("Edit the cost and save-rate assumptions with your own campaign data. Rules run top to bottom; first match wins.")
            r1, r2 = st.columns(2)
            new_tenure_max = r1.number_input("'New customer' means tenure <= (months)", 1, 24, 6)
            high_bill_min = r2.number_input(f"'High bill' means monthly bill >= ({cur})", 20.0, 300.0, 90.0, 5.0)
            playbook = st.data_editor(
                cu.default_playbook(),
                disabled=["Action", "Channel", "SLA"],
                hide_index=True,
                width="stretch",
                column_config={
                    "Cost": st.column_config.NumberColumn(f"Cost per customer ({cur})", min_value=0.0, step=1.0),
                    "SaveRate": st.column_config.NumberColumn("Save rate", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
                },
                key="playbook_editor",
            )
        b1, b2 = st.columns([1, 2])
        use_budget = b1.checkbox("Limit by budget", value=False)
        budget = b2.number_input(f"Campaign budget ({cur})", 0.0, 1e9, 1000.0, 100.0, disabled=not use_budget)

        plan = cu.assign_actions(data, int(new_tenure_max), float(high_bill_min))
        plan = cu.apply_economics(plan, playbook, horizon)
        plan = cu.prioritise(plan, float(budget) if use_budget else None)
        summ = cu.plan_summary(plan)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Customers scored", f"{len(plan):,}")
        k2.metric("In action plan", f"{summ['customers']:,}")
        k3.metric("Plan cost", f"{cur}{summ['cost']:,.0f}")
        k4.metric(f"Expected revenue saved ({horizon} mo)", f"{cur}{summ['saved']:,.0f}")
        k5.metric("Net benefit / ROI", f"{cur}{summ['net']:,.0f}", f"{summ['roi']:.1f}x ROI" if summ["cost"] > 0 else None)
        st.caption(
            "Only customers with a positive expected net benefit are included. "
            "Expected saved = churn probability x monthly bill x save rate x horizon months."
        )

        st.subheader("Plan by action")
        by_action = cu.plan_by_action(plan)
        if by_action.empty:
            st.info("No customer clears the cost threshold with the current settings.")
        else:
            st.dataframe(
                by_action.style.format(
                    {"Cost": "{:,.0f}", "ExpectedSaved": "{:,.0f}", "Net": "{:,.0f}", "ROI": "{:.1f}x"}
                ),
                hide_index=True,
                width="stretch",
            )

        st.subheader("Action queue")
        cols = ["Priority", "CustomerID", "Action", "Channel", "SLA", "Reason", "Contract", "Tenure",
                "MonthlyBilling", "ChurnProb", "Tier", "ActionCost", "ExpectedSaved", "NetBenefit"]
        queue = plan[plan["InPlan"]].sort_values("Priority")[cols]
        st.dataframe(
            queue.style.format(
                {"ChurnProb": "{:.1%}", "MonthlyBilling": "{:.2f}", "ActionCost": "{:.0f}",
                 "ExpectedSaved": "{:,.0f}", "NetBenefit": "{:,.0f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        d1, d2 = st.columns(2)
        d1.download_button("Download action playbook (CSV)", queue.round(4).to_csv(index=False).encode(),
                           "action_playbook.csv", "text/csv")
        d2.download_button("Download all scored customers (CSV)",
                           plan.drop(columns=["InPlan"]).round(4).to_csv(index=False).encode(),
                           "scored_customers.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 3 - portfolio insights
# ----------------------------------------------------------------------------
with tab_insights:
    if data is None:
        st.info("Upload a valid CSV (or fix the issues in the batch tab) to see portfolio insights.")
    else:
        high = data[data["Tier"] == "High"]
        mrr_total = data["MonthlyBilling"].sum()
        mrr_at_risk = high["MonthlyBilling"].sum()
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Customers", f"{len(data):,}")
        i2.metric("High-risk customers", f"{len(high):,}", f"{len(high) / len(data):.1%} of base")
        i3.metric("MRR at risk (high tier)", f"{cur}{mrr_at_risk:,.0f}", f"{mrr_at_risk / mrr_total:.1%} of MRR")
        i4.metric("Expected annual loss", f"{cur}{data['ExpectedLoss'].sum() * 12:,.0f}")

        ch1, ch2 = st.columns(2)
        with ch1:
            st.subheader("Risk distribution")
            st.altair_chart(
                alt.Chart(data).mark_bar().encode(
                    x=alt.X("ChurnProb:Q", bin=alt.Bin(maxbins=25), title="Churn probability"),
                    y=alt.Y("count()", title="Customers"),
                    color=alt.Color("Tier:N", scale=TIER_SCALE),
                ),
                width="stretch",
            )
        with ch2:
            st.subheader("MRR at risk by contract")
            by_contract = data.groupby(["Contract", "Tier"], as_index=False)["MonthlyBilling"].sum().rename(
                columns={"MonthlyBilling": "MRR"}
            )
            st.altair_chart(
                alt.Chart(by_contract).mark_bar().encode(
                    x=alt.X("Contract:N", title=None),
                    y=alt.Y("MRR:Q", title=f"MRR ({cur})"),
                    color=alt.Color("Tier:N", scale=TIER_SCALE),
                ),
                width="stretch",
            )

        st.divider()
        st.subheader("What drives churn across the portfolio (SHAP)")
        if model is not None and SHAP_OK:
            sample = data.sample(min(len(data), 1000), random_state=0)
            res = explain(cu.build_features(sample, encoder))
            if res is not None:
                imp = pd.DataFrame({"Feature": cu.FEATURE_ORDER, "Mean |SHAP|": np.abs(res[0]).mean(axis=0)})
                st.altair_chart(
                    alt.Chart(imp).mark_bar().encode(
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        x=alt.X("Mean |SHAP|:Q", title=f"Average impact on churn score ({res[2]})"),
                    ).properties(height=140),
                    width="stretch",
                )
            else:
                st.warning("SHAP could not explain this model/feature setup.")
        else:
            st.info("Train or load the model and `pip install shap` to see global drivers.")

        top_ids = data.sort_values("ExpectedLoss", ascending=False)["CustomerID"].head(200).tolist()
        pick = st.selectbox("Explain a high-exposure customer", top_ids)
        render_explanation(data[data["CustomerID"] == pick].head(1), f"Why is {pick} at risk?")
