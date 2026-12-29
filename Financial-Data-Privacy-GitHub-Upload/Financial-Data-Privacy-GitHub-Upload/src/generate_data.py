from pathlib import Path
import random
import pandas as pd

SEED = 42
N_RECORDS = 1000
OUTPUT = Path("data/synthetic/transactions.csv")

def main():
    random.seed(SEED)
    rows = []
    for _ in range(N_RECORDS):
        amount = round(random.uniform(5, 5000), 2)
        hour = random.randint(0, 23)
        rows.append({
            "bank_id": random.randint(1, 5),
            "transaction_amount": amount,
            "transaction_hour": hour,
            "transaction_type": random.choice(["Online", "Transfer", "POS"]),
            "is_fraud": amount > 3000 and hour < 6,
        })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"Generated {len(rows)} synthetic transactions: {OUTPUT}")

if __name__ == "__main__":
    main()
