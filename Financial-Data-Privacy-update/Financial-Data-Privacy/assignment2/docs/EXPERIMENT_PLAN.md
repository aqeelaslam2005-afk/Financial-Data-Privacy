# Experiment Plan

## 1. Experiments and implementation status

| ID | Experiment | Status |
|---|---|---|
| E1 | Generate 1,000 artificial transactions | Completed |
| E2 | Partition data across five banks | Completed |
| E3 | Centralised Logistic Regression baseline | Completed |
| E4 | Five-client Flower FedAvg simulation (3 rounds) | Completed |
| E5 | Bank-local model comparison | Proposed |
| E6 | Differential privacy epsilon/delta sweep | Proposed |
| E7 | Secure aggregation overhead evaluation | Proposed |
| E8 | Membership-inference and reconstruction attacks | Proposed |
| E9 | Automated audit and model-release gate tests | Proposed |

## 2. Implemented experiment settings

- Synthetic data: 1,000 artificial transaction records.
- Random seed: 42.
- Number of simulated banks: 5.
- Data partitioning: records grouped by bank_id.
- Centralised baseline: Logistic Regression with an 80/20 stratified train-test split.
- Federated learning: Flower FedAvg with five simulated clients and three communication rounds.
- Software: Flower 1.47.0 and scikit-learn 1.10.0.

## 3. Recorded results

The centralised baseline achieved:
- PR-AUC: 0.9821.
- ROC-AUC: 0.9979.

The Flower simulation completed three rounds. All five clients participated, with zero client failures. Final round evaluation accuracy was approximately 0.9158.

The centralised and federated metrics are produced by different evaluation workflows and should not be treated as a direct performance comparison.

## 4. Proposed experiments

The following experiments remain future work:

- Compare bank-local models against federated learning.
- Evaluate different differential privacy budgets and report epsilon and delta.
- Measure secure aggregation communication and computation overhead.
- Conduct membership-inference and reconstruction attack evaluations.
- Test whether the audit gate correctly rejects model releases that exceed defined privacy thresholds.

## 5. Limitations

The synthetic fraud labels use an illustrative rule (`amount > 3000` and `hour < 6`). The dataset is not representative of real banking transactions.

Differential privacy, secure aggregation, attack testing and automated audit-gate functionality have not been implemented. No experiments using BAF or IEEE-CIS datasets have been completed.
