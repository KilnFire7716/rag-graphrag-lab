# Market & Policy Ingestion Pipeline Architecture (SYS-INGEST-01)

**System ID:** SYS-INGEST-01  
**Owner Team:** TEAM-DATAENG (Enterprise Data Platform Engineering)  
**Upstream Dataset:** DS-CORP-POLICIES  
**Downstream Dataset:** DS-CHUNKS-VEC  

## Overview
`SYS-INGEST-01` reads approved Markdown and PDF policy documents from `DS-CORP-POLICIES`, splits them into overlapping semantic chunks, tags each chunk with entity IDs, and upserts embeddings into `DS-CHUNKS-VEC` (hosted in Qdrant).

## Failure Modes & Dependencies
- `SYS-RAG-API` directly depends on `SYS-INGEST-01` for fresh policy updates.
- If `SYS-INGEST-01` halts due to schema validation errors or embedding timeouts, `DS-CHUNKS-VEC` stops receiving updates while existing vectors remain queryable.
- Operators must verify idempotent batch IDs before replaying failed ingestion runs to avoid duplicate chunks.
