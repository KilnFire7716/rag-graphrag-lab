# Advisory Retrieval Service Runbook (SYS-RAG-API)

**System ID:** SYS-RAG-API  
**Owner Team:** TEAM-AIPLAT (Applied AI Platform Team)  
**Reads From:** DS-CHUNKS-VEC  
**Depends On:** SYS-INGEST-01  

## Retrieval Workflow
1. Embed incoming user queries using `BAAI/bge-small-en-v1.5`.
2. Query `DS-CHUNKS-VEC` in Qdrant for top-k semantic matches.
3. Expand matched `entity_ids` across 1 to 2 hops in Neo4j to gather owning teams, upstream dependencies, and mitigated risks.
4. Synthesize the final response via local LLM inference with strict citation rules.

## Incident Handling
When `CTL-DRIFT-02` alerts fire because `DS-CHUNKS-VEC` is stale or top-1 cosine similarity falls below `0.45`, the on-call engineer from `TEAM-AIPLAT` checks `SYS-INGEST-01` batch logs with `TEAM-DATAENG`.
