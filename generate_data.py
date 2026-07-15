"""
Generates a synthetic telecom customer churn dataset that mimics the
structure and statistical properties of the well-known Telco Customer
Churn dataset (IBM sample dataset).

Run:
    python generate_data.py

Output:
    data/telecom_customer_churn.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 7000  # number of customer records

customer_id = [f"CUST-{10000 + i}" for i in range(N)]
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])

tenure = np.random.exponential(scale=24, size=N).astype(int)
tenure = np.clip(tenure, 0, 72)

contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.24, 0.21]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    N,
    p=[0.34, 0.23, 0.22, 0.21],
)

internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22]
)
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No",
    "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58]),
)

online_security = np.where(
    internet_service == "No",
    "No internet service",
    np.random.choice(["Yes", "No"], N, p=[0.29, 0.71]),
)
tech_support = np.where(
    internet_service == "No",
    "No internet service",
    np.random.choice(["Yes", "No"], N, p=[0.29, 0.71]),
)
streaming_tv = np.where(
    internet_service == "No",
    "No internet service",
    np.random.choice(["Yes", "No"], N, p=[0.38, 0.62]),
)

base_charge = np.where(
    internet_service == "Fiber optic",
    70,
    np.where(internet_service == "DSL", 45, 20),
)
monthly_charges = (
    base_charge
    + (phone_service == "Yes") * 15
    + (streaming_tv == "Yes") * 10
    + np.random.normal(0, 8, N)
)
monthly_charges = np.round(np.clip(monthly_charges, 18, 130), 2)
total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 20, N), 2)
total_charges = np.clip(total_charges, 0, None)

# --- Churn probability model (drives class imbalance ~ 26% churn, like real data) ---
churn_score = (
    -0.13 * tenure
    + (contract == "Month-to-month") * 3.2
    + (internet_service == "Fiber optic") * 1.4
    + (payment_method == "Electronic check") * 1.0
    + (senior_citizen == 1) * 0.7
    + (partner == "No") * 0.6
    + (tech_support == "No") * 0.6
    + 0.025 * (monthly_charges - monthly_charges.mean())
    + np.random.normal(0, 0.35, N)
)
churn_prob = 1 / (1 + np.exp(-(churn_score - 3.0)))
churn = np.where(churn_prob > np.random.uniform(0, 1, N), "Yes", "No")

df = pd.DataFrame(
    {
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn,
    }
)

df.to_csv("data/telecom_customer_churn.csv", index=False)
print(f"Saved {len(df)} rows to data/telecom_customer_churn.csv")
print(df["Churn"].value_counts(normalize=True))
