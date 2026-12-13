"""Starter local RAG + GraphRAG prototype using Qdrant, Neo4j, and LM Studio."""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# --- Configuration ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "governance_docs"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "change_this_password")

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "google/gemma-4-12b-qat")


def seed_neo4j(driver: Any) -> None:
    """Populate sample policies, controls, systems, and datasets."""
    cypher = """
    MERGE (p:Policy {id: "POL-MRM-04"})
      SET p.title = "Model Risk & Lineage Standard", p.version = "2.1", p.owner = "AI Governance"
    MERGE (c1:Control {id: "CTL-LINEAGE-01"})
      SET c1.name = "End-to-End Data & Feature Lineage", c1.category = "Lineage"
    MERGE (c2:Control {id: "CTL-DRIFT-02"})
      SET c2.name = "Production Drift & Fallback Alerting", c2.category = "Monitoring"

    MERGE (s1:System {id: "SYS-RAG-API"})
      SET s1.name = "Advisory Retrieval Service", s1.tier = "Tier-1", s1.runtime = "Container"
    MERGE (s2:System {id: "SYS-INGEST-01"})
      SET s2.name = "Market & Policy Ingestion Pipeline", s2.tier = "Tier-1", s2.runtime = "Batch/Event"

    MERGE (d1:Dataset {id: "DS-CORP-POLICIES"})
      SET d1.name = "Approved Policy & Procedure Corpus", d1.classification = "Internal", d1.source_type = "Document Store"
    MERGE (d2:Dataset {id: "DS-CHUNKS-VEC"})
      SET d2.name = "Indexed Document Chunks", d2.classification = "Internal", d2.source_type = "Vector Index"

    MERGE (p)-[:ENFORCES]->(c1)
    MERGE (p)-[:ENFORCES]->(c2)
    MERGE (c1)-[:APPLIES_TO]->(s1)
    MERGE (c1)-[:APPLIES_TO]->(s2)
    MERGE (c2)-[:APPLIES_TO]->(s1)
    MERGE (s2)-[:READS_FROM]->(d1)
    MERGE (s2)-[:WRITES_TO]->(d2)
    MERGE (s1)-[:READS_FROM]->(d2)
    MERGE (s1)-[:DEPENDS_ON]->(s2)
    """
    with driver.session() as session:
        session.run(cypher)


def seed_qdrant(client: QdrantClient, embedder: TextEmbedding) -> None:
    """Create collection and index sample policy/runbook chunks."""
    sample_docs = [
        {
            "id": 1,
            "doc_id": "DOC-001",
            "title": "Lineage & Provenance Runbook",
            "source_path": "docs/lineage_runbook.md",
            "chunk_index": 0,
            "entity_ids": ["POL-MRM-04", "CTL-LINEAGE-01", "SYS-INGEST-01", "DS-CORP-POLICIES"],
            "text": (
                "Every indexed chunk must record doc_id, source_path, and ingestion batch ID so answers "
                "can be traced back to the source document and upstream dataset."
            ),
        },
        {
            "id": 2,
            "doc_id": "DOC-002",
            "title": "Retrieval Service Fallback & Drift Guide",
            "source_path": "docs/retrieval_fallback.md",
            "chunk_index": 0,
            "entity_ids": ["POL-MRM-04", "CTL-DRIFT-02", "SYS-RAG-API", "DS-CHUNKS-VEC"],
            "text": (
                "If retrieval confidence drops or the vector index is stale after an ingestion failure, "
                "the retrieval service must surface a degraded-context warning rather than fabricating policy claims."
            ),
        },
    ]

    texts = [doc["text"] for doc in sample_docs]
    embeddings = [vec.tolist() for vec in embedder.embed(texts)]
    vector_size = len(embeddings[0])

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    points = [
        PointStruct(
            id=doc["id"],
            vector=vec,
            payload={k: v for k, v in doc.items() if k != "id"},
        )
        for doc, vec in zip(sample_docs, embeddings)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def fetch_graph_context(driver: Any, entity_ids: list[str]) -> list[str]:
    """Retrieve 1-2 hop relationships around matched entity IDs."""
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
        labels(n) AS src_labels,
        type(r1) AS rel1,
        coalesce(m.id, "") AS mid_id,
        coalesce(m.name, m.title, "") AS mid_label,
        type(r2) AS rel2,
        coalesce(k.id, "") AS dst_id,
        coalesce(k.name, k.title, "") AS dst_label
    LIMIT 25
    """
    lines: list[str] = []
    with driver.session() as session:
        records = session.run(cypher, entity_ids=entity_ids)
        for rec in records:
            if rec["rel1"]:
                line = f"{rec['src_id']} -[{rec['rel1']}]-> {rec['mid_id']} ({rec['mid_label']})"
                if rec["rel2"] and rec["dst_id"]:
                    line += f" -[{rec['rel2']}]-> {rec['dst_id']} ({rec['dst_label']})"
                lines.append(line)
    return lines


def ask_lm_studio(prompt: str) -> str:
    """Send grounded context + question to LM Studio's OpenAI-compatible API."""
    payload = {
        "model": LM_STUDIO_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a technical assistant answering questions strictly from the provided "
                    "document chunks and graph relationships. Cite entity/document IDs when present "
                    "and explicitly state if information is missing."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    with httpx.Client(timeout=60.0) as http:
        resp = http.post(f"{LM_STUDIO_BASE_URL}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def query_hybrid(question: str, embedder: TextEmbedding, top_k: int = 3) -> str:
    """Combine Qdrant vector retrieval + Neo4j graph traversal + LM Studio synthesis."""
    qdrant = QdrantClient(url=QDRANT_URL)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        query_vector = next(embedder.embed([question])).tolist()
        results = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
        )

        chunk_blocks: list[str] = []
        collected_entities: list[str] = []

        for point in results.points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id", "UNKNOWN")
            title = payload.get("title", "Untitled")
            text = payload.get("text", "")
            entities = payload.get("entity_ids", [])
            collected_entities.extend(entities)
            chunk_blocks.append(f"[{doc_id} | {title} | score={point.score:.3f}]\n{text}")

        unique_entities = list(dict.fromkeys(collected_entities))
        graph_lines = fetch_graph_context(driver, unique_entities)

        context_prompt = (
            "## Retrieved Document Chunks\n"
            + ("\n\n".join(chunk_blocks) if chunk_blocks else "None")
            + "\n\n## Knowledge Graph Relationships\n"
            + ("\n".join(graph_lines) if graph_lines else "None")
            + f"\n\n## Question\n{question}"
        )
        return ask_lm_studio(context_prompt)
    finally:
        driver.close()
        qdrant.close()


if __name__ == "__main__":
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    qdrant_client = QdrantClient(url=QDRANT_URL)
    neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        seed_qdrant(qdrant_client, embedder)
        seed_neo4j(neo4j_driver)
    finally:
        neo4j_driver.close()
        qdrant_client.close()

    test_question = (
        "If the ingestion pipeline fails to update the vector index, which systems, "
        "datasets, and governance controls are impacted?"
    )
    print(query_hybrid(test_question, embedder=embedder))