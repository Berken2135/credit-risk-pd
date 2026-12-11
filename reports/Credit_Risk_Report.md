# Credit Risk Report: Probability of Default (PD)

**Goal:** predict the probability that a credit card client will default on
their payment next month, using the UCI *Default of Credit Card Clients*
dataset (30,000 Taiwan clients, data from 2005).

All numbers below come straight from the code in `notebooks/credit_risk.ipynb`.

---

## 1. Data

- **Source:** UCI Machine Learning Repository, "Default of Credit Card Clients"
  (id 350), downloaded with Python.
- **Size:** 30,000 clients, 23 features and 1 target (`default` = 1 if the
  client defaulted next month, else 0).
- **Features:** credit limit (`LIMIT_BAL`), sex, education, marriage, age, six
  months of repayment status (`PAY_0`, `PAY_2`...`PAY_6`), six months of bill
  amounts (`BILL_AMT1-6`) and six months of previous payments (`PAY_AMT1-6`).

### Data quality check and cleaning

| Check | Result | Action |
|-------|--------|--------|
| Missing values | 0 | none needed |
| Duplicate rows | 35 exact duplicates | dropped |
| `EDUCATION` odd codes | 0 (14), 5 (280), 6 (51) are undocumented | folded into 4 = "others" |
| `MARRIAGE` odd codes | 0 (54) is undocumented | folded into 3 = "others" |
| Class balance | 22.1% default | kept; handled with the right metrics |

After cleaning: **29,965 clients**, default rate **22.1%**.

---

## 2. Method

- **Split:** 70% train (20,975 clients) / 30% test (8,990 clients), stratified
  on the target so both sides keep the 22.1% default rate. Random seed 42.
- **Main model:** Logistic Regression (features standardised first). Chosen
  because it is easy to explain and outputs a probability directly.
- **Comparison model:** Random Forest (300 trees, max depth 8, min 30 samples
  per leaf).
- **Evaluation:** ROC AUC, Gini (2*AUC - 1), KS statistic, confusion matrix at
  the 0.5 threshold, and a calibration check. All computed on the test set.

---

## 3. Results

| Metric | Logistic Regression (main) | Random Forest |
|--------|:--:|:--:|
| ROC AUC | 0.721 | 0.773 |
| Gini | 0.443 | 0.546 |
| KS | 0.371 | 0.422 |
| Accuracy | 0.812 | 0.820 |
| Recall (defaulters caught) | 0.243 | 0.350 |
| Precision (of predicted defaulters) | 0.726 | 0.684 |

**Confusion matrix at threshold 0.5 (test set, 8,990 clients):**

Logistic Regression — true neg 6,819 | false pos 182 | false neg 1,506 | true pos 483
Random Forest — true neg 6,679 | false pos 322 | false neg 1,293 | true pos 696

The Random Forest ranks risk a little better (higher AUC, Gini, KS) and catches
more defaulters. The Logistic Regression is close behind and far easier to
explain, so it stays the main model.

**Calibration (main model):** grouping test clients into probability bins, the
predicted PD tracks the real default rate well through the low-to-mid range
(e.g. the 0.3-0.4 bin defaults 36.8% vs 34.6% predicted). In the highest bins
the model slightly under-predicts, but those bins hold very few clients. See
`reports/figures/05_calibration.png`.

---

## 4. Risk grades (scorecard)

Test clients were ranked by predicted PD from the main model and split into
5 equal-size grades (**A = safest, E = riskiest**). The default rate is the
**real** rate observed in each grade.

| Grade | Clients | Avg predicted PD | Real default rate |
|:--:|:--:|:--:|:--:|
| A | 1,798 | 6.4% | 12.0% |
| B | 1,798 | 13.3% | 13.6% |
| C | 1,798 | 19.2% | 12.2% |
| D | 1,798 | 24.3% | 19.1% |
| E | 1,798 | 47.0% | 53.8% |

The grades separate risk clearly at the top: grade E defaults about **4.5x**
more often than grade A. The middle grades (B/C) are not perfectly ordered —
their real default rates are close and slightly out of order — which matches the
model's modest AUC. For a credit decision, the strongest value is in flagging
grade E.

---

## 5. Top risk drivers

From the standardised logistic regression coefficients (bigger size = stronger
effect; + raises PD, - lowers it):

1. **`PAY_0` (+0.64)** — latest repayment delay. The single strongest driver.
2. **`BILL_AMT1` (-0.51) and `BILL_AMT2` (+0.31)** — most recent bill amounts.
3. **`PAY_AMT1` (-0.27), `PAY_AMT2` (-0.19)** — recent payments made (paying
   more lowers risk).
4. **`PAY_2` (+0.12)** — repayment delay one month earlier.

The Random Forest agrees: `PAY_0` (importance 0.33) and `PAY_2` (0.15) are its
two most important features. The EDA confirms it — once `PAY_0` shows a client
is 2+ months late, the default rate jumps above 65%, versus the 22% average.

Other patterns from the EDA:
- **Lower credit limits default more:** 31.8% in the 0-50k band vs 13.3% in the
  350k+ band.
- **Age** has only a mild effect (about 20-28% across bands).

---

## 6. Limits of the model

- **Modest ranking power.** An AUC around 0.72-0.77 is useful but not strong;
  the model separates the highest-risk clients well but is fuzzy in the middle.
- **Low recall at threshold 0.5.** The main model catches only 24% of real
  defaulters at the default cut-off. A lower threshold would catch more, at the
  cost of more false alarms — the right trade-off depends on business cost.
- **Imbalanced classes** (22% default) were not resampled, to keep the project
  simple; this is part of why recall is low at 0.5.
- **One snapshot, one market.** The data is from Taiwan in 2005. It should not
  be used for today's clients or other markets without refitting.
- **No hyper-parameter tuning** and no out-of-time validation — this is a
  learning project, not a production scorecard.

---

## 7. Recommendations

- Use the model to **rank and triage**, not to auto-decide: review grade E
  applications closely and fast-track grade A.
- **Pick the threshold from cost.** If missing a defaulter is expensive, lower
  the cut-off below 0.5 to raise recall.
- **Watch repayment status (`PAY_0`)** as an early-warning flag; it carries most
  of the signal on its own.
- **Next steps** to improve the model: try class weights or resampling, tune the
  Random Forest / add XGBoost, engineer features (e.g. utilisation = bill /
  limit, trend in delays), and validate on a later time period.
