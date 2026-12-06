# Summary Report — Credit Card Fraud Detection (Supervised Learning, Set C)

## 1. Business problem and why accuracy fails
A digital-payments company processes millions of transactions a day and only about 0.17% are fraudulent. A missed fraud costs the full transaction value (assumed ₹4,500) plus chargebacks and lost trust, while a false alarm only costs ₹150 of analyst time. Because 99.8% of transactions are legitimate, a model that approves everything scores ~99.8% accuracy yet catches 0% of fraud (precision undefined/0, recall 0). Accuracy is therefore meaningless here; I used Precision, Recall, F1 and, as the primary metric, **PR-AUC**, which ignores the huge pool of true negatives and honestly reflects false alarms.

## 2. Imbalance handling strategy
Data: SYNTHETIC replica of the Kaggle dataset (creditcard.csv not found); a stratified 50,000-row sample (86 frauds) was split 80/20 with stratification and the test set was never resampled. I compared (a) `class_weight='balanced'` on the original data, (b) SMOTE (fraud raised to 10% of majority) and (c) random undersampling for Logistic Regression. **SMOTE** gave the best PR-AUC (0.704) and was reused for the Random Forest. XGBoost used its native `scale_pos_weight` = 579. Scaling was fitted on training data only to avoid leakage.

## 3. Recommended model and threshold
The final model is a **tuned XGBoost** (RandomizedSearchCV, 15 iterations, 3-fold, PR-AUC scoring; best CV PR-AUC 0.925) with test PR-AUC 0.840 versus 0.814 before tuning, and 0.807 for Random Forest and 0.704 for Logistic Regression. At the **F1-optimal threshold 0.028** it reaches Precision 0.88, Recall 0.82, F1 0.85; the default 0.5 gives F1 0.83. If risk demands Recall ≥ 0.90 the threshold 1.9e-05 gives Precision 0.01. The threshold is ultimately a business decision and can be moved without retraining.

## 4. Cost-benefit result
On the 10,000-transaction hold-out (17 frauds), the F1-optimal threshold flags 16 transactions, catching 14 frauds (₹63,000 saved) for an investigation cost of ₹2,400; 3 frauds are missed (₹13,500). Net benefit is **₹60,600**, i.e. about **₹303,000 per 50,000 transactions**, versus ₹382,500 of fraud exposure with no model. The best of the five tested thresholds equals the F1-optimal one. With so few fraud cases in the test set these figures carry noticeable uncertainty.

## 5. Production improvements
Score transactions in real time behind a low-latency API (target < 100 ms) with the saved pipeline; choose the threshold on a separate validation set or out-of-fold predictions rather than the test set; monitor data and concept drift (PSI on inputs, rolling PR-AUC, alert-rate and fraud-rate dashboards) and retrain on a schedule; add a feedback loop where analyst decisions and chargeback labels flow back into training data; consider cost-sensitive thresholds per merchant/amount band, add behavioural features (velocity, device, geo) and keep human review for the grey zone.
