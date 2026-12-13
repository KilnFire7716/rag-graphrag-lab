"""Ingest local Markdown files into Qdrant and populate the expanded Neo4j graph."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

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
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")

DOCS_DIR = Path(__file__).parent / "docs"

# Pattern matching structured graph IDs like POL-MRM-04, CTL-LINEAGE-01, SYS-RAG-API, TEAM-AIPLAT, etc.
ENTITY_ID_PATTERN = re.compile(r"\b(?:POL|CTL|SYS|DS|TEAM|RSK)-[A-Z0-9-]+\b")


def seed_expanded_graph(driver: Any) -> None:
    """Populate Neo4j with Policies, Controls, Systems, Datasets, Teams (OWNS), and Risks (MITIGATES)."""
    cypher = """
    // Policies
    MERGE (p:Policy {id: "POL-MRM-04"})
      SET p.title = "Model Risk & Lineage Standard", p.version = "2.1"

    // Controls
    MERGE (c1:Control {id: "CTL-LINEAGE-01"})
      SET c1.name = "End-to-End Data & Feature Lineage", c1.category = "Lineage"
    MERGE (c2:Control {id: "CTL-DRIFT-02"})
      SET c2.name = "Production Drift & Fallback Alerting", c2.category = "Monitoring"
    MERGE (c3:Control {id: "CTL-ACCESS-03"})
      SET c3.name = "Classification & Access Boundary", c3.category = "Security"

    // Systems
    MERGE (s1:System {id: "SYS-RAG-API"})
      SET s1.name = "Advisory Retrieval Service", s1.tier = "Tier-1", s1.runtime = "Container"
    MERGE (s2:System {id: "SYS-INGEST-01"})
      SET s2.name = "Market & Policy Ingestion Pipeline", s2.tier = "Tier-1", s2.runtime = "Batch/Event"

    // Datasets
    MERGE (d1:Dataset {id: "DS-CORP-POLICIES"})
      SET d1.name = "Approved Policy & Procedure Corpus", d1.classification = "Internal"
    MERGE (d2:Dataset {id: "DS-CHUNKS-VEC"})
      SET d2.name = "Indexed Document Chunks", d2.classification = "Internal"
    MERGE (d3:Dataset {id: "DS-AUDIT-LOGS"})
      SET d3.name = "Retrieval & Inference Trace Logs", d3.classification = "Restricted"

    // Teams
    MERGE (t1:Team {id: "TEAM-AIGOV"})
      SET t1.name = "AI Governance & Model Risk", t1.domain = "Governance"
    MERGE (t2:Team {id: "TEAM-DATAENG"})
      SET t2.name = "Enterprise Data Platform Engineering", t2.domain = "Data Engineering"
    MERGE (t3:Team {id: "TEAM-AIPLAT"})
      SET t3.name = "Applied AI Platform Team", t3.domain = "AI Engineering"

    // Risks
    MERGE (r1:Risk {id: "RSK-HALLUCINATION-01"})
      SET r1.name = "Fabricated Policy Guidance", r1.severity = "High"
    MERGE (r2:Risk {id: "RSK-STALE-DATA-02"})
      SET r2.name = "Stale Index Blindness", r2.severity = "Medium"
    MERGE (r3:Risk {id: "RSK-UNAUTH-EXPOSURE-03"})
      SET r3.name = "Over-Broad Context Retrieval", r3.severity = "High"

    // Policy & Control Enforcement
    MERGE (p)-[:ENFORCES]->(c1)
    MERGE (p)-[:ENFORCES]->(c2)
    MERGE (p)-[:ENFORCES]->(c3)

    MERGE (c1)-[:APPLIES_TO]->(s1)
    MERGE (c1)-[:APPLIES_TO]->(s2)
    MERGE (c1)-[:APPLIES_TO]->(d3)
    MERGE (c2)-[:APPLIES_TO]->(s1)
    MERGE (c3)-[:APPLIES_TO]->(s1)
    MERGE (c3)-[:APPLIES_TO]->(d2)

    // System & Data Lineage
    MERGE (s2)-[:READS_FROM]->(d1)
    MERGE (s2)-[:WRITES_TO]->(d2)
    MERGE (s1)-[:READS_FROM]->(d2)
    MERGE (s1)-[:WRITES_TO]->(d3)
    MERGE (s1)-[:DEPENDS_ON]->(s2)

    // Ownership (OWNS)
    MERGE (t1)-[:OWNS]->(p)
    MERGE (t1)-[:OWNS]->(d1)
    MERGE (t2)-[:OWNS]->(s2)
    MERGE (t3)-[:OWNS]->(s1)
    MERGE (t3)-[:OWNS]->(d2)
    MERGE (t3)-[:OWNS]->(d3)

    // Risk Mitigation (MITIGATES)
    MERGE (c1)-[:MITIGATES]->(r1)
    MERGE (c2)-[:MITIGATES]->(r1)
    MERGE (c2)-[:MITIGATES]->(r2)
    MERGE (c3)-[:MITIGATES]->(r3)
    """
    with driver.session() as session:
        session.run(cypher)


def chunk_markdown(text: str, max_chars: int = 500, overlap_chars: int = 80) -> list[str]:
    """Split markdown text into overlapping chunks along paragraph boundaries."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:] if len(current) > overlap_chars else current
                current = f"{tail}\n\n{para}".strip()
            else:
                chunks.append(para[:max_chars])
                current = para[max_chars - overlap_chars :].strip()

    if current:
        chunks.append(current)
    return chunks


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def ingest_directory(docs_dir: Path, qdrant: QdrantClient, embedder: TextEmbedding) -> int:
    """Read .md files, chunk them, extract entity IDs, and upsert into Qdrant."""
    records: list[dict[str, Any]] = []
    point_id = 1

    for md_file in sorted(docs_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        title = extract_title(raw, md_file.stem)
        doc_id = f"DOC-{md_file.stem.split('_')[0]}"
        chunks = chunk_markdown(raw)

        for idx, chunk_text in enumerate(chunks):
            entity_ids = sorted(set(ENTITY_ID_PATTERN.findall(chunk_text)))
            records.append(
                {
                    "id": point_id,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": f"docs/{md_file.name}",
                    "chunk_index": idx,
                    "entity_ids": entity_ids,
                    "text": chunk_text,
                }
            )
            point_id += 1

    if not records:
        return 0

    embeddings = [vec.tolist() for vec in embedder.embed([r["text"] for r in records])]
    vector_size = len(embeddings[0])

    # Recreate collection cleanly so re-running ingestion stays idempotent
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=rec["id"],
            vector=vec,
            payload={k: v for k, v in rec.items() if k != "id"},
        )
        for rec, vec in zip(records, embeddings)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


if __name__ == "__main__":
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    qdrant_client = QdrantClient(url=QDRANT_URL)
    neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        seed_expanded_graph(neo4j_driver)
        total_chunks = ingest_directory(DOCS_DIR, qdrant_client, embedder)
        print(f"Seeded Neo4j graph and indexed {total_chunks} chunks from {DOCS_DIR}.")
    finally:
        neo4j_driver.close()
        qdrant_client.close()
