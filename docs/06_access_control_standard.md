# Retrieval Access & Classification Standard (CTL-ACCESS-03)

**Control ID:** CTL-ACCESS-03  
**Parent Policy:** POL-MRM-04  
**Applies To:** SYS-RAG-API, DS-CHUNKS-VEC, DS-AUDIT-LOGS  

## Rules
- Every vector payload in `DS-CHUNKS-VEC` must declare a `classification` field (`Public`, `Internal`, or `Restricted`).
- `SYS-RAG-API` must apply a Qdrant metadata filter excluding `Restricted` chunks unless explicitly authorized.
- `DS-AUDIT-LOGS` is classified `Restricted` and is never indexed into `DS-CHUNKS-VEC`.
