
# Compliance and Privacy Plan

## 1. Project Scope and Legal Context

This project is an academic prototype using 1,000 artificially generated transaction records. It does not process real customer information, connect to Malaysian banks or provide a live financial service.

The compliance analysis therefore identifies legal and regulatory requirements that would need to be assessed before deployment in a Malaysian banking environment. It does not claim that the prototype is a certified or legally compliant banking system.

## 2. Malaysian Personal Data Protection Act 2010

The Personal Data Protection Act 2010 (Act 709), as amended by the Personal Data Protection (Amendment) Act 2024 (Act A1727), is the main Malaysian personal-data protection legislation relevant to commercial transactions.

The amendments commenced in stages during 2025. Important changes include the use of the term data controller, Data Protection Officer (DPO) requirements and personal-data-breach notification obligations.

The Act contains seven personal data protection principles:

1. General Principle: Personal data processing must have an appropriate legal basis.
2. Notice and Choice Principle: Individuals must receive appropriate information about processing.
3. Disclosure Principle: Personal data must not be disclosed beyond permitted purposes.
4. Security Principle: Reasonable security measures must protect personal data.
5. Retention Principle: Personal data should not be retained longer than necessary.
6. Data Integrity Principle: Reasonable steps must maintain accurate and current information.
7. Access Principle: Individuals must have appropriate access and correction rights.

For a future banking implementation, each participating organisation would need to assess its role as a data controller or data processor, its lawful processing basis, permitted disclosures and responsibilities for customer requests.

The amended Act also provides for DPO appointments. Official guidance identifies relevant appointment criteria, including processing personal data concerning more than 20,000 individuals, sensitive personal data including financial information concerning more than 10,000 individuals, or regular and systematic monitoring activities.

The amended Act also introduces personal-data-breach notification obligations. A real deployment would require a documented incident-response process and notification in accordance with the applicable requirements and Commissioner guidance.

## 3. Bank Negara Malaysia Requirements

Bank Negara Malaysia's Risk Management in Technology (RMiT) policy is relevant to technology and cybersecurity risk management in regulated financial institutions.

The revised RMiT policy issued in November 2025 and updated in September 2026 addresses technology governance, cybersecurity, operational resilience, technology audits and external-party risks.

For a future cross-bank fraud-detection system, relevant considerations would include:

- Clear accountability and governance for the federated platform.
- Strong authentication and role-based access control.
- Encryption and secure key management.
- Monitoring, logging and incident response.
- Security assessment of third-party technology providers.
- Resilience, backup and recovery arrangements.
- Independent security and technology audits where applicable.

The participating financial institutions would need to confirm the applicability of the current RMiT requirements and any additional Bank Negara Malaysia policy documents before deployment.

## 4. GDPR Applicability

The General Data Protection Regulation (GDPR) is included as an international comparison, not as an automatically applicable law.

Under Article 3, GDPR may apply where processing occurs in the context of an establishment in the European Union, or where an organisation outside the EU offers goods or services to individuals in the EU or monitors their behaviour there.

A Malaysian academic simulation does not automatically fall within GDPR's territorial scope.

If GDPR applies to a future deployment, relevant requirements may include:

- Article 5: Data protection principles.
- Article 25: Data protection by design and by default.
- Article 30: Records of processing activities.
- Article 32: Security of processing.
- Article 35: Data protection impact assessments.

## 5. Privacy-by-Design Controls

| Privacy concern | Proposed control | Verification evidence |
|---|---|---|
| Purpose limitation | Document fraud-detection purpose | Approved purpose statement |
| Data minimisation | Use only necessary transaction features | Feature inventory |
| Pseudonymisation | Use HMAC-SHA256 identifiers with bank-held keys | Key-separation test |
| Confidentiality | Encrypt stored data and protect communications | Encryption configuration |
| Access control | Apply role-based access and least privilege | Access-control test |
| Accountability | Maintain processing records and audit logs | Processing register and log review |
| Retention | Define retention and deletion periods | Deletion test |
| Data subject rights | Establish access and correction procedures | Request-handling test |
| Inter-bank sharing | Define responsibilities and permitted disclosures | Data-sharing agreement |
| Model privacy | Introduce differential privacy and secure aggregation | Privacy and security evaluation |

Pseudonymisation does not necessarily make personal data anonymous. If an individual can still be identified using additional information, applicable data protection obligations may remain.

## 6. Data Protection Impact Assessment

A Data Protection Impact Assessment (DPIA) should be completed before a future deployment involving significant personal-data risks.

The assessment should examine:

- The purpose and necessity of cross-bank fraud detection.
- The categories and sensitivity of transaction information.
- The risks of unauthorised access and information disclosure.
- Membership-inference and reconstruction risks.
- The possibility of incorrect fraud classifications.
- The effect of automated decisions on customers.
- Measures to reduce risks and protect individuals.

Malaysia's Department of Personal Data Protection issued a DPIA guideline in April 2026. The organisation should assess the current guideline and applicable legal requirements when determining its obligations.

For this academic prototype, this section is a proposed assessment framework, not a completed DPIA.

## 7. Records of Processing Activities

A processing register should be maintained for a future deployment. It should document:

- Processing purpose.
- Data categories and data subjects.
- Participating banks and their respective roles.
- Data recipients and disclosures.
- Storage locations and retention periods.
- Security measures and access permissions.
- Data transfers, where applicable.

If GDPR applies, the relevant Article 30 record-keeping requirements must also be assessed.

## 8. Retention, Deletion and Incident Response

The proposed design uses a retention target of 12 months after data retirement, subject to legal, contractual and operational requirements.

A future implementation should include:
- Defined retention schedules.
- Secure deletion of expired records.
- Removal of unnecessary identifiers and derived data.
- Incident detection and escalation procedures.
- Breach assessment and notification procedures.
- Documented recovery and audit evidence.

The proposed deletion target is seven days after an approved deletion request. This is a project design target, not a statutory deadline.

## 9. Compliance Limitations

The current prototype uses artificial data and does not implement the full proposed privacy controls. It does not include production-grade encryption and key-management integration, differential privacy, secure aggregation, a completed DPIA, or an operational audit and release gate.

No real customer data or bank records have been used. The project therefore demonstrates a technical prototype and a proposed compliance framework rather than a production-ready banking solution.

## 10. Official References

1. Department of Personal Data Protection Malaysia. Personal Data Protection Act 2010 (Act 709) and Personal Data Protection (Amendment) Act 2024 (Act A1727). https://www.pdp.gov.my/en/akta/personal-data-protection-amendment-act-2024/

2. Department of Personal Data Protection Malaysia. Application and Non-Application of the Act. https://www.pdp.gov.my/en/akta/application-and-non-application-of-the-act/

3. Department of Personal Data Protection Malaysia. Data Protection Impact Assessment Guideline, Version 1.0, 30 April 2026. https://www.pdp.gov.my/en/akta/data-protection-impact-assessment-guideline-dpia/

4. Bank Negara Malaysia. Risk Management in Technology Policy Document, revised 2025 and updated 25 September 2026. https://www.bnm.gov.my/news/revised-policy-document-on-risk-management-in-technology-rmit/

5. European Union. Regulation (EU) 2016/679, General Data Protection Regulation. https://eur-lex.europa.eu/eli/reg/2016/679
