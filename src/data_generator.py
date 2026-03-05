import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_financial_data(n_customers=1000, save=True):
    np.random.seed(42)

    start_date = datetime(2022, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(730)]  # 2 years

    # --- Transaction Data ---
    transactions = pd.DataFrame({
        'date': np.random.choice(dates, size=5000),
        'customer_id': np.random.randint(1, n_customers + 1, size=5000),
        'product_category': np.random.choice(
            ['Software', 'Consulting', 'Hardware', 'Support'], size=5000,
            p=[0.4, 0.3, 0.2, 0.1]
        ),
        'revenue': np.random.exponential(scale=500, size=5000).round(2),
        'cost': np.random.exponential(scale=200, size=5000).round(2),
        'region': np.random.choice(['North', 'South', 'East', 'West'], size=5000),
    })

    transactions['profit'] = (transactions['revenue'] - transactions['cost']).round(2)
    transactions['date'] = pd.to_datetime(transactions['date'])
    transactions = transactions.sort_values('date').reset_index(drop=True)

    # --- Customer Data (for churn) ---
    customers = pd.DataFrame({
        'customer_id': range(1, n_customers + 1),
        'tenure_months': np.random.randint(1, 48, size=n_customers),
        'monthly_spend': np.random.exponential(scale=300, size=n_customers).round(2),
        'support_tickets': np.random.poisson(2, size=n_customers),
        'num_products': np.random.randint(1, 6, size=n_customers),
        'region': np.random.choice(['North', 'South', 'East', 'West'], size=n_customers),
    })

    # Churn logic — more realistic
    churn_prob = (
        0.3
        - 0.005 * customers['tenure_months']
        - 0.0002 * customers['monthly_spend']
        + 0.03 * customers['support_tickets']
        - 0.05 * customers['num_products']
    ).clip(0.05, 0.95)

    customers['churned'] = (np.random.rand(n_customers) < churn_prob).astype(int)

    if save:
        os.makedirs('data', exist_ok=True)
        transactions.to_csv('data/transactions.csv', index=False)
        customers.to_csv('data/customers.csv', index=False)
        print("✅ Data saved to data/transactions.csv and data/customers.csv")

    return transactions, customers


if __name__ == "__main__":
    transactions, customers = generate_financial_data()
    print(transactions.head())
    print(customers.head())
    print(f"\nChurn rate: {customers['churned'].mean():.1%}")