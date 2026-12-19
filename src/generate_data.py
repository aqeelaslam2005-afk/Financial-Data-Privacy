import random
import csv
from pathlib import Path

random.seed(42)

output_path = Path("data/synthetic/transactions.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

transaction_types = ["Online", "Transfer", "POS"]

with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "bank_id",
        "transaction_amount",
        "transaction_hour",
        "transaction_type",
        "is_fraud"
    ])

    for _ in range(1000):
        bank_id = random.randint(1, 5)
        amount = round(random.uniform(5, 5000), 2)
        hour = random.randint(0, 23)
        transaction_type = random.choice(transaction_types)

        # Simple synthetic fraud-label rule for prototype testing
        is_fraud = (
            amount > 3000 and hour < 6
        )

        writer.writerow([
            bank_id,
            amount,
            hour,
            transaction_type,
            is_fraud
        ])

print(f"Generated 1,000 synthetic transactions: {output_path}")