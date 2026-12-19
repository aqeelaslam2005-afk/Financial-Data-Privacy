import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Load synthetic dataset
data = pd.read_csv("data/synthetic/transactions.csv")

# Select features and target
X = data[
    [
        "bank_id",
        "transaction_amount",
        "transaction_hour",
        "transaction_type"
    ]
]

y = data["is_fraud"]

# Identify numeric and categorical columns
numeric_features = [
    "transaction_amount",
    "transaction_hour"
]

categorical_features = [
    "bank_id",
    "transaction_type"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# Create model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("PR-AUC:", average_precision_score(y_test, probabilities))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))