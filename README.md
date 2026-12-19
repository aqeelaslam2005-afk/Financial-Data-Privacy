
# Financial Data Privacy: Five-Bank Fraud Detection Prototype

This repository supports the student research project **Audit-Gated Federated Data Management for Privacy-Preserving Cross-Bank Fraud Detection in Malaysia**.

## Project Overview

The prototype explores federated learning for cross-bank fraud detection using five simulated banks. It uses synthetic transaction data to test centralised and federated machine-learning workflows without processing real customer information.

## Implemented Components

- Synthetic transaction generator producing 1,000 artificial records.
- Five bank-wise CSV partitions and validation scripts.
- PostgreSQL database schema and connection test.
- Centralised scikit-learn Logistic Regression baseline.
- Flower 1.47.0 ClientApp/ServerApp implementation.
- Five simulated bank clients using FedAvg.
- Three federated training rounds completed successfully.
- Final federated model saved as `logreg_model.pkl`.
- Architecture, experiment, implementation-status and compliance-planning documents.

## Setup

Create and activate a Python virtual environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate and partition synthetic data:

```bash
python src/generate_data.py
python src/partition_data.py
python src/verify_partitions.py
```

Run the centralised baseline:

```bash
python src/baseline_model.py
```

## Federated Learning

The Flower application is located in `quickstart-sklearn/`.

The application uses five simulated clients and three FedAvg rounds. It was executed using WSL2 Ubuntu with Flower 1.47.0 and Ray 2.56.0.

Run the application from the project root in WSL2:

```bash
source .venv-linux/bin/activate
flwr run quickstart-sklearn local-simulation --stream
```

The local simulation requires a running Flower SuperLink configured for `local-simulation`.

## Research Limitations

The synthetic fraud labels are generated using an illustrative rule (`amount > 3000` and `hour < 6`). Results from this dataset are pipeline validation results, not evidence of real-world fraud-detection performance.

The current Flower implementation uses plain FedAvg. The following research components remain proposed and are not implemented:

- Differential privacy and DP-SGD.
- Secure aggregation and pairwise masking.
- Membership-inference and reconstruction attack testing.
- Privacy ledger and automated audit/release gate.
- Experiments using BAF and IEEE-CIS datasets.
- Dirichlet non-IID data partitioning.

No real bank deployment or real customer-data processing has been performed.

## Data and Security

Generated datasets, model binaries, credentials and temporary outputs are excluded from Git.

Do not commit real customer data, passwords, API keys or other secrets. Verify external dataset licences and current legal and regulatory requirements from authoritative sources before use.

## Repository

GitHub: https://github.com/aqeelaslam2005-afk/Financial-Data-Privacy
