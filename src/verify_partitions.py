import pandas as pd
from pathlib import Path

files = sorted(Path("data/bank_partitions").glob("*.csv"))

total_records = 0
total_fraud = 0

print("Bank | Records | Fraud")
print("-" * 25)

for file in files:
    df = pd.read_csv(file)

    records = len(df)
    fraud = int(df["is_fraud"].sum())

    total_records += records
    total_fraud += fraud

    print(f"{file.stem} | {records} | {fraud}")

print("-" * 25)
print("Total records:", total_records)
print("Total fraud:", total_fraud)