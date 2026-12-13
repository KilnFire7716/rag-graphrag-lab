"""Parameterized Markdown + Neo4j graph ingestion script for any document corpus."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")

# Identifier validation allowlists (prevents Cypher injection from config/CLI inputs)
SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
SAFE_PROP_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"(```.*?```)", re.DOTALL)


def validate_ident(name: str, kind: str) -> str:
    if not SAFE_IDENT_RE.match(name):
        raise ValueError(f"Invalid {kind} identifier '{name}'. Must match ^[A-Za-z][A-Za-z0-9_]*$.")
    return name


def build_entity_pattern(prefixes: list[str] | None) -> re.Pattern[str]:
    """Build regex matching structured entity IDs like SYS-INGEST-01 or GME-MAFIA-TOC."""
    if prefixes:
        cleaned = [validate_ident(p.upper(), "prefix") for p in prefixes if p.strip()]
        prefix_group = "|".join(cleaned)
    else:
        # Match any uppercase PREFIX-ID token (e.g., SYS-INGEST-01, GME-MAFIA-TOC)
        prefix_group = r"[A-Z]{2,10}"
    return re.compile(rf"\b(?:{prefix_group})-[A-Z0-9-]+\b")


def strip_frontmatter(text: str) -> tuple[str, str]:
    """Separate optional YAML frontmatter block from Markdown body."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(0).strip(), text[match.end() :]


def chunk_markdown(text: str, max_chars: int = 500, overlap_chars: int = 80) -> list[str]:
    """Split Markdown into chunks while preserving fenced code blocks intact when possible."""
    _, body = strip_frontmatter(text)

    # Protect fenced code blocks from paragraph splitting
    protected: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        protected.append(m.group(1))
        return f"__CODE_BLOCK_{len(protected) - 1}__"

    stashed_body = FENCED_BLOCK_RE.sub(_stash, body)
    raw_blocks = [b.strip() for b in stashed_body.split("\n\n") if b.strip()]

    # Restore fenced blocks
    blocks: list[str] = []
    for blk in raw_blocks:
        for idx, code_blk in enumerate(protected):
            blk = blk.replace(f"__CODE_BLOCK_{idx}__", code_blk)
        blocks.append(blk)

    chunks: list[str] = []
    current = ""

    for blk in blocks:
        if len(current) + len(blk) + 2 <= max_chars:
            current = f"{current}\n\n{blk}".strip()
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:] if len(current) > overlap_chars else current
                current = f"{tail}\n\n{blk}".strip()
            else:
                chunks.append(blk[:max_chars])
                current = blk[max_chars - overlap_chars :].strip()

    if current:
        chunks.append(current)
    return chunks


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def seed_graph_from_json(driver: Any, seed_path: Path) -> tuple[int, int]:
    """Load nodes and directed edges from a JSON seed file into Neo4j."""
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    node_count = 0
    edge_count = 0

    with driver.session() as session:
        for node in nodes:
            label = validate_ident(node["label"], "node label")
            node_id = str(node["id"])
            props: dict[str, Any] = dict(node.get("props") or {})
            # Filter to valid property keys and JSON primitives
            safe_props = {
                k: v
                for k, v in props.items()
                if SAFE_PROP_KEY_RE.match(k) and isinstance(v, (str, int, float, bool))
            }
            cypher = f"""
            MERGE (n:{label} {{id: $id}})
            SET n += $props
            """
            session.run(cypher, id=node_id, props=safe_props)
            node_count += 1

        for edge in edges:
            src_id = str(edge["src"])
            dst_id = str(edge["dst"])
            rel_type = validate_ident(edge["rel"].upper(), "relationship type")
            cypher = f"""
            MATCH (a {{id: $src_id}})
            MATCH (b {{id: $dst_id}})
            MERGE (a)-[r:{rel_type}]->(b)
            """
            session.run(cypher, src_id=src_id, dst_id=dst_id)
            edge_count += 1

    return node_count, edge_count


def ingest_markdown_corpus(
    docs_dir: Path,
    collection_name: str,
    qdrant: QdrantClient,
    embedder: TextEmbedding,
    entity_pattern: re.Pattern[str],
    max_chars: int = 500,
    overlap_chars: int = 80,
    recreate_collection: bool = True,
) -> int:
    """Read all .md files in docs_dir, chunk them, extract entity IDs, and upsert to Qdrant."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    records: list[dict[str, Any]] = []
    point_id = 1

    for md_file in sorted(docs_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        title = extract_title(raw, md_file.stem)
        doc_id = f"DOC-{md_file.stem.split('_')[0].upper()}"
        chunks = chunk_markdown(raw, max_chars=max_chars, overlap_chars=overlap_chars)

        for idx, chunk_text in enumerate(chunks):
            entity_ids = sorted(set(entity_pattern.findall(chunk_text)))
            records.append(
                {
                    "id": point_id,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": str(md_file.as_posix()),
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

    if recreate_collection and qdrant.collection_exists(collection_name):
        qdrant.delete_collection(collection_name)

    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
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
    qdrant.upsert(collection_name=collection_name, points=points)
    return len(points)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universal Markdown + Neo4j graph ingestion script for Qdrant."
    )
    parser.add_argument("--docs-dir", type=Path, required=True, help="Path to directory of .md files.")
    parser.add_argument("--collection", type=str, required=True, help="Target Qdrant collection name.")
    parser.add_argument(
        "--graph-seed",
        type=Path,
        default=None,
        help="Optional JSON file defining Neo4j nodes and edges.",
    )
    parser.add_argument(
        "--id-prefixes",
        type=str,
        default="",
        help="Comma-separated entity ID prefixes (e.g., POL,CTL,SYS,DS or GME,DEV,PUB,PLT). Leave blank for any PREFIX-ID.",
    )
    parser.add_argument("--max-chars", type=int, default=500, help="Target max characters per chunk.")
    parser.add_argument("--overlap-chars", type=int, default=80, help="Overlap characters between chunks.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing Qdrant collection instead of recreating it cleanly.",
    )
    parser.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    parser.add_argument("--neo4j-uri", type=str, default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-user", type=str, default=DEFAULT_NEO4J_USER)
    parser.add_argument("--neo4j-password", type=str, default=DEFAULT_NEO4J_PASSWORD)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prefixes = [p.strip() for p in args.id_prefixes.split(",") if p.strip()] if args.id_prefixes else None
    entity_pattern = build_entity_pattern(prefixes)

    embedder = TextEmbedding(model_name=args.embedding_model)
    qdrant = QdrantClient(url=args.qdrant_url)
    neo4j_driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password))

    try:
        if args.graph_seed:
            n_cnt, e_cnt = seed_graph_from_json(neo4j_driver, args.graph_seed)
            print(f"Seeded Neo4j from {args.graph_seed}: {n_cnt} node(s), {e_cnt} edge(s).")

        chunk_count = ingest_markdown_corpus(
            docs_dir=args.docs_dir,
            collection_name=args.collection,
            qdrant=qdrant,
            embedder=embedder,
            entity_pattern=entity_pattern,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
            recreate_collection=not args.append,
        )
        print(f"Indexed {chunk_count} chunk(s) from '{args.docs_dir}' into Qdrant collection '{args.collection}'.")
    finally:
        neo4j_driver.close()
        qdrant.close()


if __name__ == "__main__":
    main()
