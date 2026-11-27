# Telecom Churn Decision Intelligence Suite

An end-to-end machine learning project that predicts which telecom customers are likely to cancel, **explains why**, and turns the predictions into a **prioritised retention plan with a dollar value attached**.

Most churn projects stop at "here is a model with 80% accuracy". This one goes on to answer what a retention team actually asks:

- Which customers should we call first, and what should we offer them?
- How much revenue is at risk, and does a campaign pay for itself?
- Why is *this* customer flagged?
- Would a discount or a contract upgrade for this customer be worth the cost?

<!-- Add screenshots after you run the app, for example:
![Dashboard](docs/dashboard.png)
-->

## Features

| Area | What it does |
|---|---|
| **Churn model** | XGBoost classifier on tenure, monthly billing and contract type, with stratified split, cross-validation and saved metrics |
| **Revenue at risk** | MRR in the high-risk tier, expected monthly/annual loss, risk distribution and MRR at risk by contract |
| **Individual explainability** | SHAP waterfall-style chart and plain-English main driver for any single customer, plus global feature importance |
| **What-if retention simulator** | Try a discount and/or contract change on one customer, see the new churn risk, expected revenue and **net gain after offer cost**, and find the best offer automatically |
| **Batch CSV scoring** | Upload a customer file, get validation messages, scores, risk tiers and downloadable results. Common column aliases (for example IBM Telco's `tenure` / `MonthlyCharges`) are recognised |
| **Automated action playbooks** | Rule-based next-best-action per customer (call, email, bill review, rewards...) with channel and SLA, ranked by expected net benefit, optionally capped by a campaign budget |
| **ROI calculator** | Editable cost and save-rate assumptions per action, plan cost, expected revenue saved, net benefit and ROI, broken down by action |

## Quickstart

```bash
git clone https://github.com/subhasrisahu7-shruti/telecom-churn-prediction.git
cd telecom-churn-prediction

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py            # trains on data/telecom_sample.csv and writes models/
streamlit run app.py       # opens the dashboard
```

No model yet? The dashboard still opens in **demo mode** with a heuristic score so you can explore the UI.

### Train on real data

The bundled `data/telecom_sample.csv` is **synthetic** so the repo runs out of the box. For real results, train on a real dataset such as the public IBM *Telco Customer Churn* CSV:

```bash
python train.py --data path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The CSV needs `Tenure`, `MonthlyBilling`, `Contract` and `Churn` (Yes/No or 1/0). Aliases like `tenure` and `MonthlyCharges` are mapped automatically. Metrics are written to `models/metrics.json`.

## Project structure

```
├── app.py                  # Streamlit dashboard (3 tabs)
├── churn_utils.py          # scoring, validation, playbook rules, ROI and what-if logic (no Streamlit)
├── train.py                # training + evaluation, writes models/
├── models/                 # model, encoder and metrics.json produced by train.py
├── data/
│   ├── telecom_sample.csv      # synthetic labelled data used by train.py
│   └── sample_customers.csv    # synthetic unlabelled data for the batch demo
├── scripts/make_sample_data.py # regenerates the synthetic CSVs (fixed seeds)
├── tests/                  # pytest suite (validation, playbook rules, ROI math, training smoke test)
├── .github/workflows/ci.yml    # runs the tests on every push
├── requirements.txt / requirements-dev.txt
└── README.md
```

## How it works

### 1. Model
`train.py` encodes `Contract` (ordinal: month-to-month, one year, two year), makes an 80/20 stratified split, runs 5-fold cross-validated ROC-AUC on the training part, fits an XGBoost classifier, and reports ROC-AUC, average precision, and accuracy / precision / recall at a 0.5 threshold on the held-out set. No class weighting is applied, so predicted probabilities stay on a natural scale and can be used directly in the expected-value calculations below.

### 2. Revenue at risk
- **MRR at risk** = sum of monthly billing for customers in the High tier.
- **Expected monthly loss** = churn probability x monthly billing, summed over customers.

### 3. Action playbook
Rules run top to bottom and the first match wins:

| Condition | Action |
|---|---|
| High risk and tenure <= 6 months | New-customer rescue call |
| High risk and month-to-month | Contract upgrade call |
| High risk and monthly bill >= 90 | Bill review and plan right-sizing |
| High risk (other) | Loyalty offer call |
| Medium risk and month-to-month | Contract incentive email |
| Medium risk (other) | Engagement nurture (SMS / email) |
| Low risk, tenure >= 24, term contract | Loyalty rewards / upsell |
| Everything else | No action |

Thresholds, costs and save rates are editable in the app.

### 4. Campaign economics
```
expected revenue saved = churn probability x monthly bill x save rate x horizon (months)
net benefit            = expected revenue saved - action cost
```
Only customers with a **positive** net benefit enter the plan; they are ranked by net benefit and, if a budget is set, taken in order until it runs out.

### 5. What-if simulator
```
expected revenue = (1 - churn probability) x monthly bill x horizon
net gain         = expected revenue (with offer) - expected revenue (baseline) - offer cost
```
The simulator re-scores the customer with a lower bill and/or a different contract and plots net gain against discount depth for each contract option.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover column-alias handling, input validation, playbook rule order, the ROI and budget maths, the what-if formula, and an end-to-end training run.

## Limitations (read before quoting results)

- **Synthetic sample data.** Metrics from `data/telecom_sample.csv` say nothing about real-world performance. Retrain on a real dataset and put those numbers here.
- **Three features only.** The model uses tenure, monthly billing and contract type. Adding services, payment method, support tickets and usage would likely improve it.
- **What-if is correlational.** The simulator assumes the model's link between price/contract and churn works as a lever. That is not proven causation, so validate offers with an A/B test before committing budget.
- **Playbook costs and save rates are placeholders.** Replace them with real campaign results.
- **Pickle files are version-sensitive.** If a model fails to load after upgrading libraries, re-run `python train.py`.

## Roadmap

- [ ] More features and a comparison against logistic regression and random forest
- [ ] Probability calibration and a cost-sensitive decision threshold
- [ ] Model monitoring: score drift and retention-campaign tracking
- [ ] Deploy on Streamlit Community Cloud and link it here

## Results (fill in after training on real data)

| Metric | Value |
|---|---|
| ROC-AUC (hold-out) | _from `models/metrics.json`_ |
| Average precision | _from `models/metrics.json`_ |
| Recall at 0.5 threshold | _from `models/metrics.json`_ |
