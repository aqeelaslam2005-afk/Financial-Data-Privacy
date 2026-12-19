import pandas as pd
from pathlib import Path

# Load synthetic transactions
data = pd.read_csv("data/synthetic/transactions.csv")

# Create output directory
output_dir = Path("data/bank_partitions")
output_dir.mkdir(parents=True, exist_ok=True)

# Split transactions across five banks
for bank_id in range(1, 6):
    bank_data = data[data["bank_id"] == bank_id]

    output_file = output_dir / f"bank_{bank_id}.csv"
    bank_data.to_csv(output_file, index=False)

    print(
        f"Bank {bank_id}: {len(bank_data)} transactions "
        f"saved to {output_file}"
    )

print("\nBank partitioning completed!")