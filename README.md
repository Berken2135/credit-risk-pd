# Credit Risk — Probability of Default (PD)

A small, clear credit-risk project: predict whether a credit card client will
**default next month** using the UCI *Default of Credit Card Clients* dataset
(30,000 Taiwan clients, 2005).

It covers the full basic flow — data check and cleaning, EDA, two models,
evaluation, and a 5-grade scorecard — kept simple on purpose.

## Key results (test set, 8,990 clients)

| Metric | Logistic Regression (main) | Random Forest |
|--------|:--:|:--:|
| ROC AUC | 0.721 | 0.773 |
| Gini | 0.443 | 0.546 |
| KS | 0.371 | 0.422 |

- About **22%** of clients default.
- The strongest driver is the **latest repayment status (`PAY_0`)**: once a
  client is 2+ months late, the default rate jumps above 65%.
- The scorecard separates risk well at the top — grade **E defaults ~54%** vs
  grade **A ~12%**.

### Default rate by latest repayment status (PAY_0)
![Default rate by PAY_0](reports/figures/04_default_by_pay0.png)

### Real default rate by risk grade (A = safest)
![Default rate by risk grade](reports/figures/06_scorecard.png)

## How to run

```bash
# 1. (optional) create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. open the notebook and run all cells
jupyter notebook notebooks/credit_risk.ipynb
```

The notebook downloads the data from UCI on the first run and caches it in
`data/`. You can also download it on its own with:

```bash
python -m src.download_data
```

## Project layout

```
credit-risk-pd/
├── README.md
├── requirements.txt
├── notebooks/
│   └── credit_risk.ipynb        # full analysis, start here
├── src/
│   ├── download_data.py         # download + build the clean CSV
│   ├── data_prep.py             # load, quality check, clean, add bands
│   └── evaluation.py            # AUC, Gini, KS, calibration, scorecard
└── reports/
    ├── Credit_Risk_Report.md    # 1-2 page written summary
    └── figures/                 # charts saved by the notebook
```

## Method in short

- 70/30 train/test split, stratified on the target (seed 42).
- **Logistic Regression** (standardised features) as the main, explainable
  model; **Random Forest** as a comparison.
- Evaluated with ROC AUC, Gini, KS, confusion matrix and a calibration check.
- Clients ranked by predicted PD into 5 grades (A–E) for a simple scorecard.

See [`reports/Credit_Risk_Report.md`](reports/Credit_Risk_Report.md) for the
full write-up, including top risk drivers, model limits and recommendations.

## Data

UCI Machine Learning Repository — *Default of Credit Card Clients* (id 350).
The dataset is not committed; it is downloaded by the notebook.
