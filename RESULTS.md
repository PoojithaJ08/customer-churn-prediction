# Results — Customer Churn Prediction

All figures below are the model's reported results, as documented in
[`docs/model_card.md`](docs/model_card.md) and the project README.
The dataset is synthetic (50,000 generated customer records, ~12% baseline
churn), produced by `data/generate_data.py`.

## Model performance (Random Forest, 300 trees)

| Metric | Value |
|---|---|
| ROC-AUC (5-fold CV) | 0.809 ± 0.005 |
| ROC-AUC (test) | 0.805 |
| Accuracy (test) | 75.9% |
| Precision (churn = 1) | 28.6% |
| Recall (churn = 1) | 67.5% |

## Why recall is prioritised

Precision is intentionally low: the model is tuned to catch churners.
A false positive costs roughly $5–10 (a retention outreach); a missed
churner costs $500–2,000 in lifetime value. At 67.5% recall the model
identifies ~4,000 of the ~6,000 customers who would otherwise churn each
year, 60 days before they leave.

## Business impact (project estimates)

| Item | Value |
|---|---|
| Customers scored | 50,000 |
| At-risk customers flagged (top 20% by risk) | 10,000 |
| Expected retention improvement | ~25% on targeted campaigns |
| Estimated annual savings | $500K+ |

## Top churn drivers

1. NPS score
2. Month-to-month contract
3. Days since last login
4. Feature usage %
5. Support tickets

## Retraining trigger

Per the model card: retrain if holdout AUC drops below 0.75.

See `docs/model_card.md` for feature definitions, limitations, and full
retraining guidance, and `dashboard/images/` for the evaluation charts
(model comparison, feature importance, risk tiers, business impact).
