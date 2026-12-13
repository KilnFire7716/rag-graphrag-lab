# Model Risk & Lineage Standard (POL-MRM-04)

**Policy ID:** POL-MRM-04  
**Owner Team:** TEAM-AIGOV (AI Governance & Model Risk)  
**Applies To:** SYS-RAG-API, SYS-INGEST-01  

## Purpose
All production retrieval and generative AI systems handling internal policy or investment operations guidance must maintain auditable end-to-end data lineage and continuous drift controls.

## Mandatory Controls
- **CTL-LINEAGE-01 (End-to-End Data & Feature Lineage):** Every indexed chunk stored in `DS-CHUNKS-VEC` must preserve `doc_id`, `source_path`, `chunk_index`, and ingestion timestamp tracing back to `DS-CORP-POLICIES`.
- **CTL-DRIFT-02 (Production Drift & Fallback Alerting):** `SYS-RAG-API` must monitor retrieval similarity scores and index freshness. If `SYS-INGEST-01` fails or lags beyond SLA, responses must include a degraded-context warning.
- **CTL-ACCESS-03 (Classification & Access Boundary):** `SYS-RAG-API` may only serve documents marked `Internal` or `Public` unless caller authorization claims are verified.

## Mitigated Risks
These controls mitigate `RSK-HALLUCINATION-01` (Fabricated Policy Guidance) and `RSK-STALE-DATA-02` (Decisions Based on Outdated Rules).
