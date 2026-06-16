# Customer Churn Prediction

## Overview

This project predicts customer churn using Machine Learning on the IBM Telco Customer Churn dataset.

## Technologies Used

- Python
- Pandas
- SQL (SQLite)
- Scikit-learn
- Matplotlib
- Streamlit

## Dataset

- 7,043 customer records
- 21 original features

## Business Insights

- Month-to-month customers showed the highest churn rate (42.71%).
- Electronic check customers had the highest churn rate.
- Customers with shorter tenure were more likely to churn.

## Model Performance

- Random Forest Classifier
- Accuracy: 78.9%
- ROC-AUC: 0.837

## Top Features

1. TotalCharges
2. Tenure
3. MonthlyCharges
4. InternetService_Fiber optic
5. PaymentMethod_Electronic check

## Project Structure

Customer-Churn-Prediction/
│
├── app/
├── data/
├── models/
├── notebooks/
├── sql/
├── README.md
└── requirements.txt

## Run Project

```bash
streamlit run app/streamlit_app.py