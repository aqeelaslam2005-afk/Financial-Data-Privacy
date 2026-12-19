# Prototype Architecture

```text
Synthetic data generator
          |
          v
  1,000 artificial rows
          |
          v
  Split by bank_id into 5 CSVs
    |    |    |    |    |
   B1   B2   B3   B4   B5
    \    \   |   /    /
          Flower FedAvg
               |
               v
      Shared logistic model
```

Each client loads its own bank CSV and applies the same fixed feature transformation. Flower coordinates local training and FedAvg parameter aggregation.

## Trust boundaries and limitations
The current implementation uses plain FedAvg. Updates are not protected by secure aggregation, no DP noise/accountant is used, no attack evaluation is performed, and no audit gate blocks model release. PostgreSQL is a separate local database demonstration, not a live inter-bank connection.

## Proposed extensions
1. Add DP-SGD and a privacy accountant; report epsilon and delta.
2. Add a validated secure aggregation protocol.
3. Evaluate membership-inference and reconstruction attacks.
4. Implement an auditable release gate.
5. Add retention and deletion workflows with tests.
