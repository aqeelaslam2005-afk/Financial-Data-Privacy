from pathlib import Path
import pandas as pd

SOURCE = Path("data/synthetic/transactions.csv")
OUTPUT_DIR = Path("data/bank_partitions")

def main():
    if not SOURCE.exists():
        raise FileNotFoundError("Run python src/generate_data.py first.")
    df = pd.read_csv(SOURCE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for bank_id in range(1, 6):
        part = df[df["bank_id"] == bank_id].copy()
        part.to_csv(OUTPUT_DIR / f"bank_{bank_id}.csv", index=False)
        fraud = int(part["is_fraud"].astype(bool).sum())
        print(f"Bank {bank_id}: {len(part)} records, {fraud} fraud")

if __name__ == "__main__":
    main()
