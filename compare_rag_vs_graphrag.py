"""Compare Vector-Only RAG vs. Hybrid GraphRAG on multi-hop questions."""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "governance_docs"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "google/gemma-4-12b-qat")


def fetch_graph_context(driver: Any, entity_ids: list[str]) -> list[str]:
    """Expand 1-2 hops from matched entity IDs to pull owners, dependencies, and mitigated risks."""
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
    LIMIT 35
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


def ask_lm_studio(prompt: str) -> str:
    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided context. Cite entity and document IDs. "
                    "If the context does not contain part of the answer, explicitly say so."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    with httpx.Client(timeout=90.0) as http:
        resp = http.post(f"{LM_STUDIO_BASE_URL}/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def run_comparison(question: str, embedder: TextEmbedding, top_k: int = 2) -> None:
    qdrant = QdrantClient(url=QDRANT_URL)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        q_vec = next(embedder.embed([question])).tolist()
        hits = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k).points

        chunks_text: list[str] = []
        entity_ids: list[str] = []
        for h in hits:
            p = h.payload or {}
            entity_ids.extend(p.get("entity_ids", []))
            chunks_text.append(f"[{p.get('doc_id')} | {p.get('title')} | score={h.score:.3f}]\n{p.get('text')}")

        vector_only_prompt = (
            "## Retrieved Document Chunks\n"
            + "\n\n".join(chunks_text)
            + f"\n\n## Question\n{question}"
        )

        graph_lines = fetch_graph_context(driver, sorted(set(entity_ids)))
        hybrid_prompt = (
            "## Retrieved Document Chunks\n"
            + "\n\n".join(chunks_text)
            + "\n\n## Knowledge Graph Relationships\n"
            + ("\n".join(graph_lines) if graph_lines else "None")
            + f"\n\n## Question\n{question}"
        )

        print("=" * 72)
        print(f"QUESTION: {question}")
        print("=" * 72)
        print("\n--- [1] VECTOR-ONLY RAG ANSWER ---\n")
        print(ask_lm_studio(vector_only_prompt))
        print("\n--- [2] HYBRID GRAPHRAG ANSWER ---\n")
        print(ask_lm_studio(hybrid_prompt))
        print("\n")
    finally:
        driver.close()
        qdrant.close()


if __name__ == "__main__":
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    questions = [
        "Which teams own the systems and datasets affected if SYS-INGEST-01 stops working, and what risks are mitigated by the controls on those systems?",
        "What risks are mitigated by controls that apply to DS-CHUNKS-VEC, and which team owns that dataset?",
    ]
    for q in questions:
        run_comparison(q, embedder=embedder, top_k=2)
