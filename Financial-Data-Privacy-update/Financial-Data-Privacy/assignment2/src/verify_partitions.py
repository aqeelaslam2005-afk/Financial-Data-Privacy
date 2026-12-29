from pathlib import Path
import pandas as pd

def main():
    total = fraud_total = 0
    for bank_id in range(1, 6):
        path = Path(f"data/bank_partitions/bank_{bank_id}.csv")
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run partition_data.py")
        df = pd.read_csv(path)
        fraud = int(df["is_fraud"].astype(bool).sum())
        total += len(df)
        fraud_total += fraud
        print(f"Bank {bank_id}: {len(df)} records | Legitimate: {len(df)-fraud} | Fraud: {fraud}")
    print(f"Total records: {total}")
    print(f"Total fraud: {fraud_total}")

if __name__ == "__main__":
    main()
