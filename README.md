# Customer Churn Prediction

Predicting telecom customer churn using **Logistic Regression**, with feature
engineering and **SMOTE** to handle class imbalance — built end-to-end in a
Jupyter Notebook.

![Model Evaluation](images/model_evaluation.png)

## 📌 Overview

Customer churn is one of the costliest problems for subscription-based
businesses. This project builds a classification model that flags customers
likely to churn, so retention teams can intervene early.

- **Dataset:** 7,000 synthetic telecom customer records (`data/telecom_customer_churn.csv`),
  generated to mirror the structure and churn distribution of the widely used
  IBM Telco Customer Churn dataset (~29% churn rate).
- **Model:** Logistic Regression, trained on SMOTE-balanced data.
- **Result:** **82% accuracy**, **0.90 ROC-AUC** on held-out test data.

## 🧰 Tech Stack

- Python (Pandas, NumPy)
- scikit-learn (Logistic Regression, preprocessing, metrics)
- imbalanced-learn (SMOTE)
- Matplotlib, Seaborn (visualization)
- Jupyter Notebook

## 📁 Project Structure

```
customer-churn-prediction/
├── data/
│   └── telecom_customer_churn.csv   # dataset (generated)
├── notebooks/
│   └── churn_prediction.ipynb       # full analysis & model
├── images/                          # exported charts
├── generate_data.py                 # synthetic dataset generator
├── requirements.txt
└── README.md
```

## ▶️ How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate the dataset
python generate_data.py

# 4. Launch the notebook
jupyter notebook notebooks/churn_prediction.ipynb
```

## 🔍 Approach

1. **EDA** — explored churn distribution, tenure, monthly charges, and
   contract type against churn.
2. **Feature Engineering** — encoded categorical variables, scaled numeric
   features, split into train/test sets (stratified).
3. **Class Imbalance Handling** — applied **SMOTE** on the training set only,
   to avoid leaking synthetic samples into evaluation.
4. **Modeling** — trained a Logistic Regression classifier on the balanced
   training data.
5. **Evaluation** — confusion matrix, ROC curve, precision/recall, and
   feature-importance analysis via model coefficients.

## 📊 Key Findings

- **Contract type** (month-to-month), **tenure**, and **fiber-optic internet
  service** are the strongest predictors of churn.
- Customers paying via **electronic check** and those without **tech support**
  also show elevated churn risk.
- These insights can guide targeted retention offers — e.g., incentives for
  longer-term contracts or bundled tech support for at-risk segments.

## 📈 Sample Visuals

| Churn Distribution | Feature Importance |
|---|---|
| ![Churn Distribution](images/churn_distribution.png) | ![Feature Importance](images/feature_importance.png) |

## 📝 License

This project is open source and available under the [MIT License](LICENSE).
