# Demonstration video plan (5 to 8 minutes, your voice or face must appear)

Before recording: finish one full `python scripts/reproduce_all.py`, open a terminal in the repository, and open `results/figures/architecture.png`.

| Time | Show | Command | Say |
|---|---|---|---|
| 0:00-1:00 | Architecture figure | - | The five-bank problem, the two trust boundaries, and what leaves a bank |
| 1:00-3:00 | Ingestion, snapshots, training, gate | `python scripts/pipeline.py` (start early and cut the waiting time) | Pseudonyms, encrypted identifiers, snapshot hashes, REL-001 approved, REL-002 blocked over budget |
| 3:00-4:15 | One experiment | `python scripts/demo.py experiment` | Plain FedAvg against the private model, and the PR-AUC lost |
| 4:15-5:15 | One attack | `python scripts/demo.py attack` | What the coordinator recovers with and without masking |
| 5:15-6:30 | Compliance | `python scripts/run_compliance.py` | Denied reads (C3), erasure (C13), and the tests that did not fully pass |
| 6:30-7:30 | Trade-off figure | open `results/figures/tradeoff.png` | The recommendation and its conditions |
