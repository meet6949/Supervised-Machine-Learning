# 💳 Credit Card Fraud Detection — Imbalanced Classification with Threshold Optimisation

**Red & White Skill Education · Practical Exam · Supervised Learning (Set C)**
Author: **Meet** · GitHub: [`meet6949`](https://github.com/meet6949)

A fraud-detection pipeline for a Paytm/Razorpay-style payments company. It handles extreme class imbalance (0.17 % fraud),
compares Logistic Regression, Random Forest and XGBoost, tunes the **decision threshold** beyond the default 0.5 and finishes with a **₹ cost-benefit simulation**.

---
## 🎥 Video
**Video link (Google Drive / YouTube Unlisted):** `PASTE_YOUR_VIDEO_LINK_HERE`

## 📊 Dataset
* Kaggle — [Credit Card Fraud Detection (mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · 284,807 rows · 492 frauds (0.173 %)
* A stratified **50,000-row sample** is used (`train_test_split(stratify=y, random_state=42)`), then split 80/20 (train 40,000 / test 10,000).
* **Data source used for the results below: SYNTHETIC replica of the Kaggle dataset (creditcard.csv not found).**
  The notebook automatically uses the real `creditcard.csv` if it sits next to it; otherwise it generates a synthetic replica
  (`generate_synthetic_data.py`). ⚠️ Re-run the notebook with the real Kaggle file to get the final numbers for your submission — the notebook, plots, `summary_report.md`, `results.json` and the `.pkl` regenerate automatically, but the numbers typed in this README (results / cost tables, threshold) must then be copied from the new `results.json`.

## 🎯 Optimal Threshold Used
| Purpose | Threshold |
|---|---|
| **Deployed (F1-optimal)** | **0.0283** |
| Recall ≥ 0.90 (risk-officer mode) | 1.85e-05 |
| Default | 0.5 |

The deployed threshold is stored in `fraud_detection_model.pkl` as `pipeline.threshold_` and in `model_threshold.json`.

## 🧱 Project Structure
```
├── FraudDetection_SupervisedLearning.ipynb   # fully executed notebook (Steps 1–8)
├── fraud_detection_model.pkl                 # sklearn Pipeline (features → scaler → tuned XGBoost)
├── summary_report.md                         # ~450-word business report
├── requirements.txt
├── README.md
├── fraud_utils.py                            # feature-engineering helper (needed to load the pickle)
├── generate_synthetic_data.py                # fallback data generator (same schema as Kaggle data)
├── model_threshold.json                      # chosen thresholds
├── results.json                              # all final metrics
└── images/                                   # plots used in this README
```

## 🔬 Approach
1. **Theory notes** – why accuracy fails, PR trade-off, SMOTE / undersampling / class weights, PR-AUC, cost of FP vs FN.
2. **EDA** – log-scale class plot, Amount & hour distributions (fraud vs legit), V1–V10 correlation heatmap.
3. **Feature engineering** – `Amount_log = log1p(Amount)`, `Hour = (Time % 86400)//3600`; Time & Amount dropped; scaler on `Amount_log`, `Hour` only (fitted on train only → no leakage).
4. **Imbalance strategies (train only, test never touched)** – original + class weights, SMOTE (10 %), RandomUnderSampler (10 %).
5. **Models** – Logistic Regression ×3, Random Forest (best strategy: **SMOTE**), XGBoost with `scale_pos_weight` = 578.7, `RandomizedSearchCV` (15 iter, 3-fold, `average_precision`).
6. **Threshold optimisation** – F1-optimal and Recall ≥ 0.90 thresholds from `precision_recall_curve`.
7. **Business simulation** – ₹4,500 per fraud, ₹150 per review → net-benefit table over 5 thresholds.
8. **Pipeline + pickle + summary report.**

Best XGBoost parameters: `{'subsample': 1.0, 'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.05, 'colsample_bytree': 0.8}` · best CV PR-AUC = **0.925**

## 📈 Results (hold-out test set: 10,000 transactions, 17 frauds)
| Model | Precision | Recall | F1 | PR-AUC | Threshold |
|---|---|---|---|---|---|
| Logistic Regression (SMOTE) | 0.164 | 0.706 | 0.267 | 0.704 | 0.5 |
| Random Forest (default threshold) | 1.000 | 0.588 | 0.741 | 0.807 | 0.5 |
| XGBoost Baseline (default threshold) | 1.000 | 0.765 | 0.867 | 0.814 | 0.5 |
| XGBoost Tuned (threshold 0.5) | 1.000 | 0.706 | 0.828 | 0.840 | 0.5 |
| XGBoost Tuned (F1-optimal threshold) | 0.875 | 0.824 | 0.848 | 0.840 | 0.028 |
| XGBoost Tuned (Recall ≥ 0.90 threshold) | 0.007 | 0.941 | 0.014 | 0.840 | 0 |

![All PR curves](images/12_all_pr_curves.png)
![Threshold optimisation](images/10_threshold_optimisation.png)

## 💰 Cost-Benefit (tuned XGBoost)
Assumptions: fraud value ₹4,500 · review cost ₹150.

| Threshold | TP | FP | FN | Money Saved | Investigation Cost | Money Lost | Net Benefit |
|---|---|---|---|---|---|---|---|
| 0.1 | 12 | 1 | 5 | ₹54,000 | ₹1,950 | ₹22,500 | ₹52,050 |
| 0.2 | 12 | 0 | 5 | ₹54,000 | ₹1,800 | ₹22,500 | ₹52,200 |
| 0.3 | 12 | 0 | 5 | ₹54,000 | ₹1,800 | ₹22,500 | ₹52,200 |
| 0.5 | 12 | 0 | 5 | ₹54,000 | ₹1,800 | ₹22,500 | ₹52,200 |
| 0.028 | 14 | 2 | 3 | ₹63,000 | ₹2,400 | ₹13,500 | ₹60,600 |

Net benefit at the F1-optimal threshold ≈ **₹60,600** per 10,000 transactions ≈ **₹303,000 per 50,000 transactions**.

![Net benefit curve](images/13_net_benefit_curve.png)

> ⚠️ With only 17 fraud cases in the test set the numbers are noisy, and the thresholds were chosen on the same test set (as the exam requires).
> In production, tune the threshold on a separate validation set / out-of-fold predictions.

## 🖼️ More screenshots
| | |
|---|---|
| ![Class distribution](images/01_class_distribution.png) | ![Amount](images/02_amount_distribution.png) |
| ![Time](images/03_time_distribution.png) | ![Correlation](images/04_correlation_heatmap.png) |
| ![RF importance](images/08_rf_feature_importance.png) | ![Confusion matrices](images/11_confusion_matrices.png) |

## ▶️ How to Run
```bash
git clone https://github.com/meet6949/credit-fraud-detection-supervised-learning.git
cd credit-fraud-detection-supervised-learning
pip install -r requirements.txt

# (recommended) download creditcard.csv from Kaggle and place it in this folder
jupyter notebook FraudDetection_SupervisedLearning.ipynb      # Run All
```

### Use the saved model
```python
import joblib, pandas as pd
model = joblib.load("fraud_detection_model.pkl")      # keep fraud_utils.py in the same folder
tx = pd.DataFrame([...])                               # raw columns: Time, V1..V28, Amount
proba = model.predict_proba(tx)[:, 1]
is_fraud = proba >= model.threshold_                   # threshold = 0.0283
```

## 🛠️ Tech Stack
Python · pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · Matplotlib · Seaborn · joblib

## 📝 Deliverables
Notebook ✔ · `fraud_detection_model.pkl` ✔ · `summary_report.md` ✔ · `requirements.txt` ✔ · README ✔ · Video (add link above)



## VIDEO LINK

https://drive.google.com/file/d/183l95r0XZWNSnyqB47AQSyLUxhUqUq1W/view?usp=sharing