from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score, roc_auc_score

def main():
    path = Path("data/synthetic/transactions.csv")
    if not path.exists():
        raise FileNotFoundError("Run python src/generate_data.py first.")
    df = pd.read_csv(path)
    X = df[["transaction_amount", "transaction_hour", "bank_id", "transaction_type"]]
    y = df["is_fraud"].astype(int)
    prep = ColumnTransformer([
        ("num", StandardScaler(), ["transaction_amount", "transaction_hour"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["bank_id", "transaction_type"]),
    ])
    model = Pipeline([
        ("prep", prep),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))
    print(f"PR-AUC: {average_precision_score(y_test, prob):.6f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, prob):.6f}")
    print("Caution: labels use an artificial rule; metrics are pipeline checks, not real-world fraud results.")

if __name__ == "__main__":
    main()
