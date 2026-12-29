# Data protection impact assessment (final)

**Purpose.** Joint training of a fraud model for account-opening applications by five fictional Malaysian banks.
**Necessity.** Isolated models reach PR-AUC 0.148 on the shared test months; the gated model reaches 0.153. On each bank's own customers the gated model wins only 20 of 50 comparisons, so necessity is shown for small banks at most, not for large ones.
**Proportionality.** No record or label leaves a bank. Direct identifiers are replaced at ingestion. One field (device_fraud_count) proved uninformative and is to be removed.
**Risks before controls.** Membership disclosure, reconstruction from updates, wrongful suspicion, unequal false alarms by age, unauthorised access.
**Measured controls.** epsilon = 2 per bank and release, delta = 1/(10N). LiRA AUC on fraud records 0.495 against 0.525 without DP. Reconstruction from a masked update 37% against 83% by guessing.
**Residual risk: medium.** Customers aged 50 or over are flagged 3.6 times as often in error. Volume encryption, TLS and erasure from trained models are open. Colluding or malicious banks are out of scope.
**Approval condition.** No pilot with real data until each controller signs this assessment, confirms its lawful basis and closes the open items.
