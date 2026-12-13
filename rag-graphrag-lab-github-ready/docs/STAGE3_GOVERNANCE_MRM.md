# Stage 3: Governance, Lineage, Telemetry & Rollback Controls

## 1. End-to-End Lineage & Provenance
- **Source & Event Lineage (Stage 2 / Floci):** Every file arriving in `rag-doc-landing` is hashed with **SHA-256** and recorded as an `:IngestedDoc` node in **Neo4j** with `doc_key`, `collection`, `content_hash`, `status` (`COMPLETED` vs. `QUARANTINED`), `chunk_count`, and `last_seen_at`.
- **Chunk-to-Source Mapping (Qdrant):** Each vector point stores deterministic IDs derived from `doc_key` and `chunk_index`, alongside payload metadata (`source_key`, `content_hash`, `entity_ids`, and chunk text) so answers can be traced back to source documents and entity IDs.
- **Graph Schema & Seed Lineage:** Structural nodes and relationships (`OWNS`, `DEPENDS_ON`, `APPLIES_TO`, `MITIGATES`, `GOVERNS`, `DEVELOPED_BY`, `PUBLISHED_BY`, etc.) are version-controlled in JSON graph seeds (`graph_seeds/*.json`).

## 2. Telemetry & Observability
- `stage3_eval_gate.py` emits structured JSONL trace records (`telemetry_traces.jsonl`) capturing `timestamp_utc`, `case_id`, `collection`, `mode` (`vector_only` vs. `hybrid_graphrag`), `model` (`google/gemma-4-12b-qat`), `top_k`, `chunks_retrieved`, `graph_edges_retrieved`, `retrieval_ms`, `llm_latency_ms`, `prompt_tokens`, `completion_tokens`, and `gate_passed`.
- In production/SOC deployments, these same fields map cleanly to OpenTelemetry spans/attributes for auditing prompts, retrieval scope, tool/DB calls, token usage, and latency drift.

## 3. Evaluation & Promotion Gates (MRM Controls)
- **Pre-Promotion Gate:** Before promoting a new embedding model, chunk size, graph seed, or prompt change, run `stage3_eval_gate.py` against `eval_questions.jsonl` with a required pass threshold (e.g., `--min-pass-rate 1.0`).
- **Fail-Closed Exit Code:** A failing evaluation gate exits with status code `1`, blocking automated or manual promotion until grounding gaps or missing entity citations are resolved.
- **Quarantine & Human Review:** Malformed or under-sized inputs route to `rag-doc-quarantine` (`QUARANTINED` in Neo4j) rather than silently poisoning index quality.

## 4. Rollback & Recovery Playbook
- **Vector Index Rollback (Qdrant):** Use distinct, versioned collection names (for example `corp_games_500_v1`, `corp_games_500_v2`) and switch the query `--collection` pointer back to the prior known-good collection if regressions appear.
- **Graph State Rollback (Neo4j):** Re-apply a previous versioned JSON graph seed via `ingest.py --graph-seed` or clean/re-seed scoped nodes so relationship regressions can be reversed deterministically.
- **Model / Runtime Rollback (LM Studio):** Pin and revert `LM_STUDIO_MODEL` (such as `google/gemma-4-12b-qat`) and keep deterministic low-temperature settings (`0.1`) for repeatable evaluation runs.
