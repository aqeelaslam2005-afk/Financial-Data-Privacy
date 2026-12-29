# Prototype Architecture

## 1. Implemented architecture

```text
             Synthetic Data Generator
                       |
                       v
             1,000 Artificial Records
                       |
                       v
              Split by bank_id
                       |
          +------------+------------+
          |            |            |
        Bank 1       Bank 2       Bank 3
          |            |            |
        Bank 4       Bank 5       (CSV partitions)
          |            |            |
          +------------+------------+
                       |
                       v
              Five Flower Clients
                       |
                       v
                Flower FedAvg
                       |
                       v
             Aggregated Logistic
                   Model

    Separate local database demonstration
                       |
                       v
                   PostgreSQL
                       |
                       v
              Connection Test