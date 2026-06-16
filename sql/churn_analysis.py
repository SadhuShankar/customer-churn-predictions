import pandas as pd
import sqlite3

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

conn = sqlite3.connect("churn.db")

df.to_sql(
    "customers",
    conn,
    if_exists="replace",
    index=False
)

query = """
SELECT
    Contract,
    COUNT(*) AS customers,
    ROUND(
        SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS churn_rate
FROM customers
GROUP BY Contract
"""

result = pd.read_sql(query, conn)

print(result)

conn.close()