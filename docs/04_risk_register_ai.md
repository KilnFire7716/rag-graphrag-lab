# Enterprise AI Risk Register Excerpt

**Owner Team:** TEAM-AIGOV  
**Related Policy:** POL-MRM-04  

## RSK-HALLUCINATION-01: Fabricated Policy Guidance
- **Severity:** High
- **Description:** An LLM generates plausible-sounding compliance or operational rules not supported by approved source documents.
- **Mitigating Controls:** `CTL-LINEAGE-01` (source traceability) and `CTL-DRIFT-02` (degraded-context fallback).

## RSK-STALE-DATA-02: Stale Index Blindness
- **Severity:** Medium
- **Description:** Downstream consumers query outdated policy text after an upstream ingestion pipeline failure goes unnoticed.
- **Mitigating Controls:** `CTL-DRIFT-02` alerts on `SYS-RAG-API` and ingestion heartbeat checks on `SYS-INGEST-01`.

## RSK-UNAUTH-EXPOSURE-03: Over-Broad Context Retrieval
- **Severity:** High
- **Description:** Restricted documents leak into general advisory responses due to missing metadata filters.
- **Mitigating Controls:** `CTL-ACCESS-03` enforced on `SYS-RAG-API` and `DS-CHUNKS-VEC`.
