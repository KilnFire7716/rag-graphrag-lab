# Local Hybrid RAG & GraphRAG Lab (with Event-Driven Ingestion & MRM Governance)

A hands-on, 100% local AI/ML engineering lab running on Windows + Docker Desktop with an NVIDIA RTX 4080 GPU. It progresses through three production-aligned stages:

1. **Stage 1 — Hybrid GraphRAG Retrieval:** Combines semantic vector search (**Qdrant** + `BAAI/bge-small-en-v1.5`) with multi-hop knowledge graph traversal (**Neo4j**) and local LLM inference (**LM Studio** hosting `google/gemma-4-12b-qat`), benchmarked up to a 500-entity corporate dataset (546 nodes, 4,015 edges).
2. **Stage 2 — Event-Driven Ingestion & Data Hygiene:** Uses **Floci** (local AWS S3 + EventBridge emulation) to trigger ingestion on `Object Created` events with **SHA-256 content-hash idempotency**, **Dead-Letter Queue (DLQ)** quarantine for malformed files, and deterministic chunk updates.
3. **Stage 3 — Telemetry, Evaluation Gates & MRM Controls:** Emits structured JSONL execution traces (`telemetry_traces.jsonl`), enforces a fail-closed golden evaluation gate (`eval_questions.jsonl`) before promotion, and documents lineage and rollback controls.

---

## Architecture Overview

```text
====================================================================================================
  STAGE 2: EVENT-DRIVEN INGESTION & DATA HYGIENE (Floci -> Qdrant & Neo4j)
====================================================================================================

  [New / Updated File]
          │
          ▼
  ┌───────────────────────────┐      ┌──────────────────────────┐
  │ Floci S3 Landing Bucket   │─────▶│ EventBridge Notification │
  │ (s3://rag-doc-landing)    │      │ ("Object Created")       │
  └───────────────────────────┘      └────────────┬─────────────┘
                                                  │
                                                  ▼
                                     ┌──────────────────────────┐
                                     │ SHA-256 Fingerprint &    │
                                     │ Neo4j Ledger Check       │
                                     └─────┬──────────────┬─────┘
                         Same hash &       │              │ New or changed
                         already indexed   ▼              ▼ hash
                                  [SKIP: Duplicate]  ┌─────────────────────────┐
                                                     │ Validate File Content   │
                                                     └─────┬─────────────┬─────┘
                                         Invalid /         │             │ Valid
                                         too short         ▼             ▼
                                        ┌────────────────────┐  ┌──────────────────────────┐
                                        │ Floci DLQ Bucket   │  │ Chunk + Embed (FastEmbed)│
                                        │ (rag-doc-quarantine│  │ -> Upsert Qdrant Vectors │
                                        └────────────────────┘  │ -> Update Neo4j Ledger   │
                                                                └──────────────────────────┘

====================================================================================================
  STAGE 1: HYBRID GRAPHRAG QUERY ENGINE (Qdrant + Neo4j -> Local Gemma 4 12B)
====================================================================================================

  [User Question] ──┬──(1) Semantic Search ("Vibe")───▶ [Qdrant Vector DB] ──▶ Top-K Text Chunks
                    │                                                              │
                    └──(2) Entity IDs + Graph Hops───▶ [Neo4j Graph DB]  ──▶ Connected Paths
                                                                                   │
                                                                                   ▼
                                                            ┌──────────────────────────────┐
                                                            │ Combined Grounded Context    │
                                                            │ -> LM Studio (Gemma 4 12B)   │
                                                            └──────────────┬───────────────┘
                                                                           │
                                                                           ▼
                                                            [Cited, Grounded Answer]

====================================================================================================
  STAGE 3: TELEMETRY, EVALUATION GATE & GOVERNANCE (stage3_eval_gate.py)
====================================================================================================

  [Golden Test Suite: eval/eval_questions.jsonl]
          │
          ▼
  [Run Vector-Only vs. Hybrid GraphRAG] ──▶ Log Latency, Tokens & Edges (telemetry_traces.jsonl)
          │
          ▼
  ┌───────────────────────────────────────┐
  │ Check Required Entity & Policy IDs    │
  └───────┬───────────────────────┬───────┘
          │ All IDs present       │ Missing required IDs
          ▼                       ▼
  [PASS -> Ready to Promote]  [FAIL (Exit Code 1) -> Block Release / Rollback Index]
```

---

## Repository Structure

```text
rag-graphrag-lab/
├── docker-compose.yml               # Local stack: Qdrant, Neo4j, and Floci
├── requirements.txt                 # Python dependencies (PEP 8 / clean local env)
├── .gitignore                       # Ignores .venv, telemetry logs, and local volumes
├── README.md                        # Architecture overview and quickstart guide
├── docs/
│   └── STAGE3_GOVERNANCE_MRM.md     # Lineage, telemetry, promotion gates & rollback playbook
├── eval/
│   └── eval_questions.jsonl         # Golden evaluation dataset for pre-promotion gating
└── scripts/
    ├── stage2_floci_pipeline.py     # Event-driven S3/EventBridge ingestion with SHA-256 & DLQ
    └── stage3_eval_gate.py          # Telemetry logger and fail-closed evaluation gate
```

---

## Quickstart (Windows PowerShell)

### 1. Start Infrastructure & Local LLM
1. Start **Qdrant**, **Neo4j**, and **Floci** via Docker Compose:
   ```powershell
   docker compose up -d
   ```
2. Open **LM Studio**, load `google/gemma-4-12b-qat` (64K context window), and start the local OpenAI-compatible server on `http://localhost:1234/v1`.

### 2. Configure Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Run Stage 2 (Event-Driven Ingestion via Floci)
```powershell
$env:AWS_ENDPOINT_URL = "http://localhost:4566"
$env:AWS_DEFAULT_REGION = "us-east-1"
$env:AWS_ACCESS_KEY_ID = "test"
$env:AWS_SECRET_ACCESS_KEY = "test"
$env:NEO4J_PASSWORD = "LocalLabPass2026"

python .\scripts\stage2_floci_pipeline.py `
  --docs-dir .\docs `
  --collection stage2_floci_docs `
  --id-prefixes "POL,CTL,SYS,DS,TEAM,RSK"
```

### 4. Run Stage 3 (Telemetry & Golden Evaluation Gate)
```powershell
$env:NEO4J_PASSWORD = "LocalLabPass2026"
$env:LM_STUDIO_MODEL = "google/gemma-4-12b-qat"

python .\scripts\stage3_eval_gate.py `
  --questions-file .\eval\eval_questions.jsonl `
  --trace-log .\telemetry_traces.jsonl `
  --min-pass-rate 1.0
```
