import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# ==========================
# Data Cleaning
# ==========================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

df.drop(
    "customerID",
    axis=1,
    inplace=True
)

# ==========================
# Convert Target Variable
# ==========================

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# ==========================
# One-Hot Encoding
# ==========================

df = pd.get_dummies(
    df,
    drop_first=True
)

# ==========================
# Features and Target
# ==========================

X = df.drop(
    "Churn",
    axis=1
)

y = df["Churn"]

# ==========================
# Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ==========================
# Train Random Forest Model
# ==========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# ==========================
# Predictions
# ==========================

predictions = model.predict(
    X_test
)

# ==========================
# Accuracy
# ==========================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(accuracy)

# ==========================
# Confusion Matrix
# ==========================

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# ==========================
# Classification Report
# ==========================

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

# ==========================
# ROC-AUC Score
# ==========================

probabilities = model.predict_proba(
    X_test
)[:, 1]

roc = roc_auc_score(
    y_test,
    probabilities
)

print("\nROC-AUC:")
print(roc)

# ==========================
# Feature Importance
# ==========================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Features:")
print(
    importance.head(10)
)

# ==========================
# Save Model
# ==========================

joblib.dump(
    model,
    "models/churn_model.pkl"
)

print("\nModel Saved Successfully!")