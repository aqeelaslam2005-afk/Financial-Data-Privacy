# Compliance and Privacy Plan (Design-Level)

This is a student prototype using generated artificial records. It is not a Malaysian bank deployment and does not process real customer data.

## Legal scope to verify
- Assess the Malaysian Personal Data Protection Act 2010 (Act 709), applicable amendments, commencement instruments and subsidiary instruments from authoritative sources. Confirm scope and exemptions rather than assuming all banking/public-sector contexts are treated identically.
- Assess GDPR territorial scope under Article 3 before asserting applicability. A Malaysian student simulation is not automatically subject to GDPR.
- Identify current Bank Negara Malaysia policy documents relevant to technology risk, outsourcing, data management, operational resilience and cybersecurity only after verifying their current versions and applicability.

## Proposed controls and evidence
| Concern | Proposed control | Verification evidence |
|---|---|---|
| Purpose limitation | Document fraud-detection purpose | Approved purpose and field inventory |
| Data minimisation | Restrict features to justified fields | Feature review |
| Security | Access controls, encryption and key separation in future deployment | Configuration and security tests |
| Accountability | Processing records and audit logs | ROPA and log review |
| Retention | Defined retention and deletion workflow | Timed deletion test |
| Data subject rights | Document request handling where applicable | Rights-handling test cases |
| Inter-bank sharing | Define roles, agreements and permitted disclosures | Contract and data-flow review |

Complete DPIA screening before any real personal-data processing. Whether a full DPIA is required depends on the applicable law and risk. This file is a planning scaffold, not a completed legal assessment or legal advice.
