# Experiment Plan

| ID | Experiment | Status |
|---|---|---|
| E1 | Generate 1,000 artificial transactions | Previously run; re-run for current evidence |
| E2 | Partition data across five banks | Previously run; re-run for current evidence |
| E3 | Centralised Logistic Regression baseline | Previously run; re-run before reporting |
| E4 | Five-client Flower FedAvg | Code prepared; end-to-end runtime not yet verified |
| E5 | Bank-local models and comparison | Proposed |
| E6 | DP epsilon/delta sweep | Proposed |
| E7 | Secure aggregation overhead | Proposed |
| E8 | Membership-inference and reconstruction attacks | Proposed |
| E9 | Audit/release gate tests | Proposed |

The generator uses seed 42. Baseline and client splits use stratified 80/20 partitions with random state 42. The artificial label rule is intentionally simple and is not representative of real fraud.
