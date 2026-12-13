"""Universal Vector-Only RAG vs. Hybrid GraphRAG comparator for any Qdrant collection."""

from __future__ import annotations

import argparse
import os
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


def fetch_graph_context(driver: Any, entity_ids: list[str]) -> list[str]:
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
    LIMIT 45
    """
    lines: list[str] = []
    with driver.session() as session:
        for rec in session.run(cypher, entity_ids=entity_ids):
            if rec["rel1"]:
                line = f"{rec['src_id']} -[{rec['rel1']}]-> {rec['mid_id']} ({rec['mid_label']})"
                if rec["rel2"] and rec["dst_id"]:
                    line += f" -[{rec['rel2']}]-> {rec['dst_id']} ({rec['dst_label']})"
                lines.append(line)
    return lines


def ask_lm_studio(prompt: str, base_url: str, model: str) -> str:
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
    with httpx.Client(timeout=90.0) as http:
        resp = http.post(f"{base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal Vector-Only vs. Hybrid GraphRAG test runner.")
    parser.add_argument("--collection", type=str, required=True, help="Qdrant collection name to query.")
    parser.add_argument("--question", type=str, required=True, help="Question to evaluate.")
    parser.add_argument("--top-k", type=int, default=2, help="Number of Qdrant chunks to retrieve.")
    parser.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    parser.add_argument("--neo4j-uri", type=str, default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-user", type=str, default=DEFAULT_NEO4J_USER)
    parser.add_argument("--neo4j-password", type=str, default=DEFAULT_NEO4J_PASSWORD)
    parser.add_argument("--lm-url", type=str, default=DEFAULT_LM_STUDIO_URL)
    parser.add_argument("--lm-model", type=str, default=DEFAULT_LM_STUDIO_MODEL)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    embedder = TextEmbedding(model_name=args.embedding_model)
    qdrant = QdrantClient(url=args.qdrant_url)
    driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password))

    try:
        q_vec = next(embedder.embed([args.question])).tolist()
        hits = qdrant.query_points(collection_name=args.collection, query=q_vec, limit=args.top_k).points

        chunks_text: list[str] = []
        entity_ids: list[str] = []
        for h in hits:
            p = h.payload or {}
            entity_ids.extend(p.get("entity_ids", []))
            chunks_text.append(f"[{p.get('doc_id')} | {p.get('title')} | score={h.score:.3f}]\n{p.get('text')}")

        vector_only_prompt = (
            "## Retrieved Document Chunks\n"
            + "\n\n".join(chunks_text)
            + f"\n\n## Question\n{args.question}"
        )

        graph_lines = fetch_graph_context(driver, sorted(set(entity_ids)))
        hybrid_prompt = (
            "## Retrieved Document Chunks\n"
            + "\n\n".join(chunks_text)
            + "\n\n## Knowledge Graph Relationships\n"
            + ("\n".join(graph_lines) if graph_lines else "None")
            + f"\n\n## Question\n{args.question}"
        )

        print("=" * 72)
        print(f"COLLECTION: {args.collection}")
        print(f"QUESTION:   {args.question}")
        print("=" * 72)
        print("\n--- [1] VECTOR-ONLY RAG ANSWER ---\n")
        print(ask_lm_studio(vector_only_prompt, args.lm_url, args.lm_model))
        print("\n--- [2] HYBRID GRAPHRAG ANSWER ---\n")
        print(ask_lm_studio(hybrid_prompt, args.lm_url, args.lm_model))
        print("\n")
    finally:
        driver.close()
        qdrant.close()


if __name__ == "__main__":
    main()
