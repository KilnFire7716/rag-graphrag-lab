"""Stage 3 Telemetry, Golden Evaluation & Promotion Gate Runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient

DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")
DEFAULT_LM_STUDIO_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
DEFAULT_LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "google/gemma-4-12b-qat")

ID_TOKEN_RE = re.compile(r"\b[A-Z]{2,10}-[A-Z0-9-]+\b")


@dataclass
class EvalCaseResult:
    case_id: str
    collection: str
    mode: str
    passed: bool
    missing_ids: list[str]
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None


def fetch_graph_context(driver: Any, entity_ids: list[str], limit: int = 45) -> list[str]:
    if not entity_ids:
        return []

    cypher = """
    MATCH (n)
    WHERE n.id IN $entity_ids
    OPTIONAL MATCH (n)-[r1]-(m)
    OPTIONAL MATCH (m)-[r2]-(k)
    WHERE k IS NULL OR NOT k.id IN $entity_ids
    RETURN DISTINCT
        coalesce(n.id, "") AS src_id,
        type(r1) AS rel1,
        coalesce(m.id, "") AS mid_id,
        coalesce(m.name, m.title, "") AS mid_label,
        type(r2) AS rel2,
        coalesce(k.id, "") AS dst_id,
        coalesce(k.name, k.title, "") AS dst_label
    LIMIT $limit
    """
    lines: list[str] = []
    with driver.session() as session:
        for rec in session.run(cypher, entity_ids=entity_ids, limit=limit):
            if rec["rel1"]:
                line = f"{rec['src_id']} -[{rec['rel1']}]-> {rec['mid_id']} ({rec['mid_label']})"
                if rec["rel2"] and rec["dst_id"]:
                    line += f" -[{rec['rel2']}]-> {rec['dst_id']} ({rec['dst_label']})"
                lines.append(line)
    return lines


def call_llm(prompt: str, base_url: str, model: str) -> tuple[str, float, int | None, int | None]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided context. Cite entity and document IDs. "
                    "If part of the answer is missing from the context, explicitly state that."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=90.0) as http:
        resp = http.post(f"{base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    return content, latency_ms, usage.get("prompt_tokens"), usage.get("completion_tokens")


def evaluate_case(
    case: dict[str, Any],
    mode: str,
    embedder: TextEmbedding,
    qdrant: QdrantClient,
    driver: Any,
    lm_url: str,
    lm_model: str,
    trace_log_path: Path,
) -> EvalCaseResult:
    case_id = case["id"]
    collection = case["collection"]
    question = case["question"]
    top_k = int(case.get("top_k", 3))
    required_ids = [rid.strip() for rid in case.get("required_ids", []) if rid.strip()]

    t_ret0 = time.perf_counter()
    q_vec = next(embedder.embed([question])).tolist()
    hits = qdrant.query_points(collection_name=collection, query=q_vec, limit=top_k).points

    chunks_text: list[str] = []
    seed_ids: list[str] = ID_TOKEN_RE.findall(question)
    for h in hits:
        payload = h.payload or {}
        seed_ids.extend(payload.get("entity_ids", []))
        chunks_text.append(
            f"[{payload.get('doc_id')} | {payload.get('title')} | score={h.score:.3f}]\n{payload.get('text')}"
        )

    graph_lines: list[str] = []
    if mode == "hybrid_graphrag":
        graph_lines = fetch_graph_context(driver, sorted(set(seed_ids)))

    retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

    prompt = "## Retrieved Document Chunks\n" + "\n\n".join(chunks_text)
    if mode == "hybrid_graphrag":
        prompt += "\n\n## Knowledge Graph Relationships\n" + ("\n".join(graph_lines) if graph_lines else "None")
    prompt += f"\n\n## Question\n{question}"

    answer, llm_ms, p_tok, c_tok = call_llm(prompt, lm_url, lm_model)
    missing_ids = [rid for rid in required_ids if rid not in answer]
    passed = len(missing_ids) == 0

    trace_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "collection": collection,
        "mode": mode,
        "model": lm_model,
        "top_k": top_k,
        "chunks_retrieved": len(hits),
        "graph_edges_retrieved": len(graph_lines),
        "retrieval_ms": retrieval_ms,
        "llm_latency_ms": llm_ms,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "required_ids": required_ids,
        "missing_ids": missing_ids,
        "gate_passed": passed,
    }
    with trace_log_path.open("a", encoding="utf-8", newline="\n") as tf:
        tf.write(json.dumps(trace_record) + "\n")

    return EvalCaseResult(
        case_id=case_id,
        collection=collection,
        mode=mode,
        passed=passed,
        missing_ids=missing_ids,
        latency_ms=llm_ms,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 evaluation & promotion gate runner.")
    parser.add_argument("--questions-file", type=Path, default=Path("eval_questions.jsonl"))
    parser.add_argument("--trace-log", type=Path, default=Path("telemetry_traces.jsonl"))
    parser.add_argument("--min-pass-rate", type=float, default=1.0, help="Required pass rate (0.0 to 1.0) for hybrid mode.")
    parser.add_argument("--mode", choices=["both", "vector_only", "hybrid_graphrag"], default="both")
    parser.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    parser.add_argument("--neo4j-uri", type=str, default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-user", type=str, default=DEFAULT_NEO4J_USER)
    parser.add_argument("--neo4j-password", type=str, default=DEFAULT_NEO4J_PASSWORD)
    parser.add_argument("--lm-url", type=str, default=DEFAULT_LM_STUDIO_URL)
    parser.add_argument("--lm-model", type=str, default=DEFAULT_LM_STUDIO_MODEL)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    cases = [
        json.loads(line)
        for line in args.questions_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    modes = ["vector_only", "hybrid_graphrag"] if args.mode == "both" else [args.mode]

    embedder = TextEmbedding(model_name=args.embedding_model)
    qdrant = QdrantClient(url=args.qdrant_url)
    driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password))

    results: list[EvalCaseResult] = []
    try:
        for case in cases:
            for m in modes:
                res = evaluate_case(
                    case=case,
                    mode=m,
                    embedder=embedder,
                    qdrant=qdrant,
                    driver=driver,
                    lm_url=args.lm_url,
                    lm_model=args.lm_model,
                    trace_log_path=args.trace_log,
                )
                results.append(res)
                status_str = "PASS" if res.passed else f"FAIL (missing={res.missing_ids})"
                print(
                    f"[{res.case_id}] [{res.collection}] [{res.mode}] -> {status_str} "
                    f"(llm={res.latency_ms}ms, tokens={res.prompt_tokens}/{res.completion_tokens})"
                )
    finally:
        driver.close()
        qdrant.close()

    hybrid_results = [r for r in results if r.mode == "hybrid_graphrag"]
    pass_rate = (sum(1 for r in hybrid_results if r.passed) / len(hybrid_results)) if hybrid_results else 0.0
    print(f"\nHybrid GraphRAG Gate Pass Rate: {pass_rate:.1%} (threshold={args.min_pass_rate:.1%})")
    print(f"Telemetry traces appended to: {args.trace_log}")

    if pass_rate < args.min_pass_rate:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
