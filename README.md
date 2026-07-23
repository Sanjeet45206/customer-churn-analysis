# Customer Churn Analysis 📉

Predicting telecom customer churn with Python, Pandas and Scikit-learn — and turning the model into concrete retention strategy.

## Problem

Around 1 in 4 customers of this telecom company cancel their service. Acquiring a new customer costs far more than retaining an existing one, so the business needs to know **who is likely to leave and why** — before they leave.

## Dataset

[IBM Telco Customer Churn](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) — 7,043 customers × 21 features (demographics, subscribed services, contract, billing).

## Approach

1. **Cleaning** — fixed `TotalCharges` stored as text (11 blank values for tenure-0 customers), removed the ID column, encoded the target.
2. **EDA** — churn rate analysis across contract type, tenure, charges, services and payment method (Seaborn/Matplotlib).
3. **Modeling** — Logistic Regression (baseline) and Random Forest with one-hot encoding, stratified 80/20 split, feature scaling and `class_weight='balanced'` to handle the 73/27 class imbalance.
4. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves.
5. **Feature importance → business recommendations.**

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | **0.783** | 0.614 | **0.842** |
| Random Forest | 0.764 | 0.541 | 0.719 | 0.618 | 0.841 |

With balanced class weights, the models catch **72–78% of actual churners** (recall) at ROC-AUC ≈ 0.84. In churn prediction, recall matters more than raw accuracy — a missed churner is a lost customer, while a false alarm only costs a retention offer.

![Feature importance]
<img width="697" height="484" alt="feature_importance" src="https://github.com/user-attachments/assets/9dba70a3-7d07-4632-b1c3-0bcbc375563f" />


## Key Insights

- **Contract type is the #1 churn driver** — month-to-month customers churn at ~43% vs ~3% for two-year contracts.
- **Churn peaks in the first 12 months** of tenure; long-tenure customers rarely leave.
- **Fiber optic customers churn ~42%** vs ~19% for DSL — a premium-product problem.
- Customers **without Tech Support / Online Security** churn 2–3× more.
- **Electronic-check payers** churn the most; auto-pay customers the least.

## Recommendations

1. Incentivize month-to-month customers to move to annual contracts.
2. Target retention offers at customers in their first year.
3. Bundle Tech Support & Online Security into fiber plans.
4. Investigate fiber pricing/reliability.
5. Nudge electronic-check payers to auto-pay.
6. Score all customers monthly; route the top-risk decile to the retention team.

## Project Structure

```
├── churn_analysis.ipynb   # Full analysis notebook (EDA → models → insights)
├── telco_churn.csv        # Dataset
├── images/                # Exported charts
└── requirements.txt
```

## Run It

```bash
pip install -r requirements.txt
jupyter notebook churn_analysis.ipynb
```

---
*B Sanjeet Shetty · [GitHub](https://github.com/Sanjeet45206) · [LinkedIn](https://www.linkedin.com/in/sanjeet-shetty-978654280)*
