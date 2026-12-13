"""Ingest familiar game/studio/platform Markdown docs into Qdrant (games_library) and Neo4j."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("GAMES_COLLECTION", "games_library")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")

DOCS_DIR = Path(__file__).parent / "docs"
ENTITY_ID_PATTERN = re.compile(r"\b(?:GME|DEV|PUB|PLT|GEN|PRJ)-[A-Z0-9-]+\b")


def seed_games_graph(driver: Any) -> None:
    """Populate Neo4j with Games, Developers, Publishers, Platforms, Genres, and Projects."""
    cypher = """
    // Games
    MERGE (g1:Game {id: "GME-MAFIA-TOC"})
      SET g1.title = "Mafia: The Old Country", g1.status = "Steam Library / Deck OLED"
    MERGE (g2:Game {id: "GME-PHASE10-WEB"})
      SET g2.title = "Phase 10 Online", g2.status = "Custom Multiplayer Web App"

    // Developers / Creators
    MERGE (d1:Developer {id: "DEV-HANGAR13"})
      SET d1.name = "Hangar 13", d1.type = "Studio"
    MERGE (d2:Developer {id: "DEV-KILNFIRE"})
      SET d2.name = "KilnFire7716", d2.type = "Indie / Personal Builder"

    // Publishers
    MERGE (p1:Publisher {id: "PUB-2K"})
      SET p1.name = "2K", p1.type = "Publisher"
    MERGE (p2:Publisher {id: "PUB-SELF"})
      SET p2.name = "Self-Published", p2.type = "Independent"

    // Platforms
    MERGE (pl1:Platform {id: "PLT-STEAM"})
      SET pl1.name = "Steam", pl1.category = "PC / Handheld Storefront"
    MERGE (pl2:Platform {id: "PLT-DECK-OLED"})
      SET pl2.name = "Steam Deck OLED", pl2.category = "Handheld"
    MERGE (pl3:Platform {id: "PLT-LGC2-4K"})
      SET pl3.name = "LG C2 OLED 4K Setup", pl3.category = "Living Room Display"
    MERGE (pl4:Platform {id: "PLT-WEB"})
      SET pl4.name = "Web Browser", pl4.category = "Web Runtime"

    // Genres
    MERGE (gn1:Genre {id: "GEN-ACTION-ADV"})
      SET gn1.name = "Action-Adventure"
    MERGE (gn2:Genre {id: "GEN-CARD-MP"})
      SET gn2.name = "Multiplayer Card Game"

    // Projects
    MERGE (pr1:Project {id: "PRJ-PHASE10-ONLINE"})
      SET pr1.name = "phase10-online", pr1.stack = "TypeScript, pnpm, Vitest"

    // Relationships
    MERGE (g1)-[:DEVELOPED_BY]->(d1)
    MERGE (g1)-[:PUBLISHED_BY]->(p1)
    MERGE (g1)-[:AVAILABLE_ON]->(pl1)
    MERGE (g1)-[:AVAILABLE_ON]->(pl2)
    MERGE (g1)-[:BELONGS_TO_GENRE]->(gn1)

    MERGE (g2)-[:DEVELOPED_BY]->(d2)
    MERGE (g2)-[:PUBLISHED_BY]->(p2)
    MERGE (g2)-[:AVAILABLE_ON]->(pl4)
    MERGE (g2)-[:BELONGS_TO_GENRE]->(gn2)
    MERGE (g2)-[:BUILT_IN]->(pr1)
    """
    with driver.session() as session:
        session.run(cypher)


def chunk_markdown(text: str, max_chars: int = 450, overlap_chars: int = 70) -> list[str]:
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


def ingest_games(docs_dir: Path, qdrant: QdrantClient, embedder: TextEmbedding) -> int:
    records: list[dict[str, Any]] = []
    point_id = 1

    for md_file in sorted(docs_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        title = extract_title(raw, md_file.stem)
        doc_id = f"GAME-DOC-{md_file.stem.split('_')[0]}"
        for idx, chunk_text in enumerate(chunk_markdown(raw)):
            entity_ids = sorted(set(ENTITY_ID_PATTERN.findall(chunk_text)))
            records.append(
                {
                    "id": point_id,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": f"games_test/docs/{md_file.name}",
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
        seed_games_graph(neo4j_driver)
        total = ingest_games(DOCS_DIR, qdrant_client, embedder)
        print(f"Seeded games graph in Neo4j and indexed {total} chunks into Qdrant collection '{COLLECTION_NAME}'.")
    finally:
        neo4j_driver.close()
        qdrant_client.close()
