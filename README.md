# Telecom Churn Decision Intelligence Suite

An end-to-end machine learning project that predicts which telecom customers are likely to leave, explains why they may leave, and helps businesses prioritise customer retention.

The project combines machine learning, explainable AI, customer risk analysis, and retention campaign economics.

## Features

| Feature | Description |
|---|---|
| Churn Prediction | XGBoost model to predict customer churn risk |
| Customer Risk Analysis | Classifies customers into Low, Medium, and High risk |
| Explainable AI | Uses SHAP to explain important churn factors |
| Revenue at Risk | Estimates monthly revenue exposed to churn |
| What-If Simulator | Explores how hypothetical price and contract changes affect model predictions |
| Batch Scoring | Upload customer CSV files and download churn predictions |
| Retention Playbooks | Recommends possible customer retention actions |
| ROI Calculator | Estimates campaign costs, expected savings, and net benefits |

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Altair
- GitHub Actions

## Project Structure

```text
telecom-churn-prediction/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── telecom_sample.csv
│   └── sample_customers.csv
│
├── models/
├── scripts/
├── tests/
│
├── app.py
├── churn_utils.py
├── train.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/subhasrisahu7-shruti/telecom-churn-prediction.git
cd telecom-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

The default training dataset is synthetic. Use a real dataset for meaningful performance evaluation.

### 5. Run the application

```bash
streamlit run app.py
```

## Real Dataset Benchmarking

The project supports the public IBM Telco Customer Churn dataset.

Dataset: IBM Telco Customer Churn

Expected columns include:

- Tenure
- MonthlyBilling
- Contract
- Churn

Common IBM column aliases such as `tenure` and `MonthlyCharges` are supported.

To train using the real dataset:

```bash
python train.py --data path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Training metrics are saved in:

```text
models/metrics.json
```

## Model Evaluation

The training pipeline currently reports:

- ROC-AUC
- Average Precision
- Accuracy
- Precision
- Recall
- Cross-validation ROC-AUC

Real benchmark results will be added here after evaluation on the IBM dataset.

| Metric | Result |
|---|---|
| Hold-out ROC-AUC | Pending real dataset evaluation |
| Average Precision | Pending real dataset evaluation |
| Accuracy | Pending real dataset evaluation |
| Precision | Pending real dataset evaluation |
| Recall | Pending real dataset evaluation |

## How the Project Works

### 1. Churn Prediction

The model uses customer tenure, monthly billing, and contract type to estimate churn probability.

### 2. Customer Explainability

SHAP explanations help identify the features influencing individual predictions.

### 3. Revenue at Risk

The application estimates revenue exposure using customer monthly billing and predicted churn probabilities.

### 4. Retention Playbooks

Rule-based recommendations help prioritise customers for possible retention actions.

### 5. What-If Simulator

The simulator explores hypothetical changes in monthly billing and contract type and compares the resulting model predictions.

**Important:** These are model-based scenarios, not proven causal effects. Actual retention uplift must be measured through controlled A/B testing or suitable treatment-outcome data.

## Automated Testing

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run tests:

```bash
pytest -q
```

GitHub Actions automatically runs the test suite when code is pushed or a pull request is created.

## Project Limitations

- The default sample training data is synthetic.
- The current model uses only three customer features.
- Real-world performance must be established using an appropriate real dataset.
- What-If predictions do not prove that discounts or contract changes cause lower churn.
- Campaign costs and save rates are assumptions until replaced with measured campaign results.
- Model files may need to be retrained after dependency upgrades.

## Future Improvements

- Train and benchmark on real telecom customer data.
- Compare XGBoost with Logistic Regression and Random Forest.
- Add more customer features.
- Improve probability calibration.
- Develop a validated uplift modelling approach using treatment and outcome data.
- Add model monitoring and retention campaign tracking.
- Deploy the application using Streamlit Community Cloud.

## Author

**Subha Sri Sahu**

GitHub: [subhasrisahu7-shruti](https://github.com/subhasrisahu7-shruti)

---

*This project is developed as a machine learning and data science portfolio project focused on telecom customer churn prediction and retention decision intelligence.*
