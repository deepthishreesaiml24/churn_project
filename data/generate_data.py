"""
Generates a realistic synthetic customer churn dataset.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000

def generate_data(n=N):
    customer_id = [f"CUST{10000+i}" for i in range(n)]
    age = np.random.randint(18, 75, n)
    gender = np.random.choice(["Male", "Female"], n)
    tenure_months = np.random.randint(0, 72, n)
    monthly_charges = np.round(np.random.uniform(15, 150, n), 2)
    total_charges = np.round(monthly_charges * tenure_months + np.random.uniform(-50, 50, n), 2)
    total_charges = np.clip(total_charges, 0, None)

    contract_type = np.random.choice(
        ["Month-to-Month", "One Year", "Two Year"], n, p=[0.55, 0.25, 0.20]
    )
    payment_method = np.random.choice(
        ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"], n
    )
    internet_service = np.random.choice(["DSL", "Fiber Optic", "No"], n, p=[0.35, 0.45, 0.20])
    tech_support = np.random.choice(["Yes", "No"], n, p=[0.4, 0.6])
    online_security = np.random.choice(["Yes", "No"], n, p=[0.35, 0.65])
    streaming_tv = np.random.choice(["Yes", "No"], n, p=[0.45, 0.55])
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.6, 0.4])
    num_support_tickets = np.random.poisson(1.5, n)
    satisfaction_score = np.clip(np.random.normal(6.5, 2, n), 0, 10).round(1)

    # Build churn probability from a logistic-style combination of features
    churn_logit = (
        -1.5
        + (contract_type == "Month-to-Month") * 1.4
        + (payment_method == "Electronic Check") * 0.5
        + (internet_service == "Fiber Optic") * 0.4
        + (tech_support == "No") * 0.5
        + (online_security == "No") * 0.3
        + (num_support_tickets > 3) * 0.8
        - (tenure_months / 72) * 2.0
        - (satisfaction_score - 5) * 0.35
        + (monthly_charges / 150) * 0.6
        + np.random.normal(0, 0.6, n)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = (churn_prob > 0.5).astype(int)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "age": age,
        "gender": gender,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "online_security": online_security,
        "streaming_tv": streaming_tv,
        "paperless_billing": paperless_billing,
        "num_support_tickets": num_support_tickets,
        "satisfaction_score": satisfaction_score,
        "churn": churn,
    })
    return df

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/customer_churn.csv", index=False)
    print(f"Generated {len(df)} rows -> data/customer_churn.csv")
    print(f"Churn rate: {df['churn'].mean():.2%}")
