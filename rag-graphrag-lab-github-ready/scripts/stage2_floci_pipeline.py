"""Stage 2 Event-Driven Ingestion Pipeline using Floci (http://localhost:4566) + Qdrant & Neo4j."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
from fastembed import TextEmbedding
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DEFAULT_AWS_ENDPOINT = os.getenv("AWS_ENDPOINT_URL", "http://localhost:4566")
DEFAULT_AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
DEFAULT_AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "test")
DEFAULT_AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "test")

DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LocalLabPass2026")

LANDING_BUCKET = "rag-doc-landing"
DLQ_BUCKET = "rag-doc-quarantine"
FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)


@dataclass
class RunStats:
    indexed: int = 0
    skipped_duplicate: int = 0
    quarantined: int = 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunk_text(text: str, max_chars: int = 500, overlap_chars: int = 80) -> list[str]:
    body = FRONTMATTER_RE.sub("", text, count=1)
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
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


def validate_document(text: str) -> tuple[bool, str]:
    cleaned = FRONTMATTER_RE.sub("", text, count=1).strip()
    if not cleaned:
        return False, "Empty document body"
    if len(cleaned) < 25:
        return False, f"Document body too short ({len(cleaned)} chars < 25)"
    return True, "VALID"


def get_neo4j_doc_record(driver: Any, doc_key: str) -> dict[str, Any] | None:
    cypher = """
    MATCH (d:IngestedDoc {doc_key: $doc_key})
    RETURN d.content_hash AS content_hash,
           d.status AS status,
           d.chunk_count AS chunk_count,
           d.reason AS reason
    """
    with driver.session() as session:
        rec = session.run(cypher, doc_key=doc_key).single()
        return dict(rec) if rec else None


def upsert_neo4j_doc_record(
    driver: Any,
    doc_key: str,
    collection_name: str,
    content_hash: str,
    status: str,
    chunk_count: int,
    reason: str,
) -> None:
    cypher = """
    MERGE (d:IngestedDoc {doc_key: $doc_key})
    SET d.collection = $collection,
        d.content_hash = $content_hash,
        d.status = $status,
        d.chunk_count = $chunk_count,
        d.reason = $reason,
        d.last_seen_at = datetime()
    """
    with driver.session() as session:
        session.run(
            cypher,
            doc_key=doc_key,
            collection=collection_name,
            content_hash=content_hash,
            status=status,
            chunk_count=chunk_count,
            reason=reason,
        )


def ensure_collection(qdrant: QdrantClient, collection_name: str, vector_size: int) -> None:
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ensure_bucket(s3_client: Any, bucket_name: str, region: str) -> None:
    existing = [b["Name"] for b in s3_client.list_buckets().get("Buckets", [])]
    if bucket_name not in existing:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )


def process_s3_event(
    event: dict[str, Any],
    s3_client: Any,
    qdrant: QdrantClient,
    neo4j_driver: Any,
    embedder: TextEmbedding,
    collection_name: str,
    entity_pattern: re.Pattern[str] | None,
    max_chars: int,
    overlap_chars: int,
    stats: RunStats,
) -> None:
    bucket = event["detail"]["bucket"]["name"]
    key = event["detail"]["object"]["key"]
    doc_key = f"{bucket}/{key}"

    obj = s3_client.get_object(Bucket=bucket, Key=key)
    raw_bytes: bytes = obj["Body"].read()
    content_hash = sha256_bytes(raw_bytes)

    existing = get_neo4j_doc_record(neo4j_driver, doc_key)

    # 1. Idempotency check: same content_hash already COMPLETED -> skip work
    if existing and existing.get("status") == "COMPLETED" and existing.get("content_hash") == content_hash:
        print(f"[SKIP - DUPLICATE HASH] {doc_key} ({content_hash[:12]}...)")
        stats.skipped_duplicate += 1
        return

    # 2. Decode & schema/content validation -> quarantine failures to DLQ
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        dlq_key = f"invalid/{key}"
        s3_client.put_object(Bucket=DLQ_BUCKET, Key=dlq_key, Body=raw_bytes)
        upsert_neo4j_doc_record(
            neo4j_driver, doc_key, collection_name, content_hash, "QUARANTINED", 0, f"UTF-8 decode error: {exc}"
        )
        print(f"[DLQ - QUARANTINED] {doc_key} -> s3://{DLQ_BUCKET}/{dlq_key} (UTF-8 error)")
        stats.quarantined += 1
        return

    is_valid, reason = validate_document(text)
    if not is_valid:
        dlq_key = f"invalid/{key}.quarantine.json"
        dlq_payload = json.dumps(
            {"source_doc_key": doc_key, "content_hash": content_hash, "reason": reason, "preview": text[:200]},
            indent=2,
        ).encode("utf-8")
        s3_client.put_object(Bucket=DLQ_BUCKET, Key=dlq_key, Body=dlq_payload)
        upsert_neo4j_doc_record(neo4j_driver, doc_key, collection_name, content_hash, "QUARANTINED", 0, reason)
        print(f"[DLQ - QUARANTINED] {doc_key} -> s3://{DLQ_BUCKET}/{dlq_key} ({reason})")
        stats.quarantined += 1
        return

    # 3. Chunk, embed, and upsert into Qdrant (deterministic point IDs per doc_key + chunk_index)
    chunks = chunk_text(text, max_chars=max_chars, overlap_chars=overlap_chars)
    vectors = [vec.tolist() for vec in embedder.embed(chunks)]
    ensure_collection(qdrant, collection_name, len(vectors[0]))

    points: list[PointStruct] = []
    for idx, (chunk_str, vec) in enumerate(zip(chunks, vectors)):
        point_id = int(hashlib.md5(f"{doc_key}:{idx}".encode("utf-8")).hexdigest()[:12], 16)
        entity_ids = sorted(set(entity_pattern.findall(chunk_str))) if entity_pattern else []
        points.append(
            PointStruct(
                id=point_id,
                vector=vec,
                payload={
                    "doc_key": doc_key,
                    "source_key": key,
                    "chunk_index": idx,
                    "content_hash": content_hash,
                    "entity_ids": entity_ids,
                    "text": chunk_str,
                },
            )
        )

    qdrant.upsert(collection_name=collection_name, points=points)
    action_label = "UPDATED" if existing and existing.get("status") == "COMPLETED" else "INDEXED"
    upsert_neo4j_doc_record(
        neo4j_driver, doc_key, collection_name, content_hash, "COMPLETED", len(points), f"{action_label} cleanly"
    )
    print(f"[{action_label}] {doc_key} -> {len(points)} chunk(s) in '{collection_name}' (hash={content_hash[:12]}...)")
    stats.indexed += 1


def run_stage2_floci(
    docs_dir: Path,
    collection_name: str,
    aws_endpoint: str,
    aws_region: str,
    aws_access_key: str,
    aws_secret_key: str,
    qdrant_url: str,
    neo4j_uri: str,
    neo4j_user: str,
    neo4j_password: str,
    embedding_model: str,
    id_prefixes: str,
    max_chars: int,
    overlap_chars: int,
) -> None:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs folder not found: {docs_dir}")

    client_kwargs: dict[str, Any] = {
        "region_name": aws_region,
        "aws_access_key_id": aws_access_key,
        "aws_secret_access_key": aws_secret_key,
    }
    if aws_endpoint:
        client_kwargs["endpoint_url"] = aws_endpoint

    s3 = boto3.client("s3", **client_kwargs)
    events = boto3.client("events", **client_kwargs)

    ensure_bucket(s3, LANDING_BUCKET, aws_region)
    ensure_bucket(s3, DLQ_BUCKET, aws_region)

    events.put_rule(
        Name="rag-s3-object-created-rule",
        EventPattern=json.dumps(
            {
                "source": ["aws.s3"],
                "detail-type": ["Object Created"],
                "detail": {"bucket": {"name": [LANDING_BUCKET]}},
            }
        ),
        State="ENABLED",
    )

    prefixes = [p.strip().upper() for p in id_prefixes.split(",") if p.strip()]
    entity_pattern = re.compile(rf"\b(?:{'|'.join(prefixes)})-[A-Z0-9-]+\b") if prefixes else None

    embedder = TextEmbedding(model_name=embedding_model)
    qdrant = QdrantClient(url=qdrant_url)
    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    stats = RunStats()

    try:
        md_files = sorted(docs_dir.glob("*.md"))[:3]
        if not md_files:
            raise ValueError(f"No .md files found in {docs_dir}")

        stream: list[tuple[str, bytes]] = []
        for f in md_files:
            stream.append((f"incoming/{f.name}", f.read_bytes()))

        # 1. Invalid file -> quarantine / DLQ
        stream.append(("incoming/malformed_empty.md", b"too short"))

        # 2. Duplicate replay of first file -> idempotent skip
        stream.append((f"incoming/{md_files[0].name}", md_files[0].read_bytes()))

        # 3. Updated version of first file -> new hash -> re-index
        updated_body = (
            md_files[0].read_text(encoding="utf-8")
            + "\n\n## Stage 2 Update Note\nUpdated content verified via Floci S3 + EventBridge pipeline.\n"
        )
        stream.append((f"incoming/{md_files[0].name}", updated_body.encode("utf-8")))

        for key, payload in stream:
            s3.put_object(Bucket=LANDING_BUCKET, Key=key, Body=payload)
            event = {
                "source": "aws.s3",
                "detail-type": "Object Created",
                "detail": {"bucket": {"name": LANDING_BUCKET}, "object": {"key": key}},
            }
            events.put_events(
                Entries=[
                    {
                        "Source": event["source"],
                        "DetailType": event["detail-type"],
                        "Detail": json.dumps(event["detail"]),
                    }
                ]
            )
            process_s3_event(
                event=event,
                s3_client=s3,
                qdrant=qdrant,
                neo4j_driver=driver,
                embedder=embedder,
                collection_name=collection_name,
                entity_pattern=entity_pattern,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                stats=stats,
            )

        dlq_items = s3.list_objects_v2(Bucket=DLQ_BUCKET).get("Contents", [])
        print("\n=== Stage 2 Floci Event Pipeline Summary ===")
        print(f"Endpoint:             {aws_endpoint}")
        print(f"Indexed / Updated:    {stats.indexed}")
        print(f"Skipped (Duplicate):  {stats.skipped_duplicate}")
        print(f"Quarantined (DLQ):    {stats.quarantined}")
        print(f"DLQ Bucket Keys:      {[item['Key'] for item in dlq_items]}")
    finally:
        driver.close()
        qdrant.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 event-driven ingestion runner backed by Floci.")
    parser.add_argument("--docs-dir", type=Path, required=True, help="Directory containing .md test files.")
    parser.add_argument("--collection", type=str, default="stage2_floci_docs", help="Target Qdrant collection.")
    parser.add_argument("--id-prefixes", type=str, default="", help="Optional comma-separated entity ID prefixes.")
    parser.add_argument("--max-chars", type=int, default=500)
    parser.add_argument("--overlap-chars", type=int, default=80)
    parser.add_argument("--aws-endpoint", type=str, default=DEFAULT_AWS_ENDPOINT)
    parser.add_argument("--aws-region", type=str, default=DEFAULT_AWS_REGION)
    parser.add_argument("--aws-access-key", type=str, default=DEFAULT_AWS_ACCESS_KEY)
    parser.add_argument("--aws-secret-key", type=str, default=DEFAULT_AWS_SECRET_KEY)
    parser.add_argument("--qdrant-url", type=str, default=DEFAULT_QDRANT_URL)
    parser.add_argument("--neo4j-uri", type=str, default=DEFAULT_NEO4J_URI)
    parser.add_argument("--neo4j-user", type=str, default=DEFAULT_NEO4J_USER)
    parser.add_argument("--neo4j-password", type=str, default=DEFAULT_NEO4J_PASSWORD)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    run_stage2_floci(
        docs_dir=args.docs_dir,
        collection_name=args.collection,
        aws_endpoint=args.aws_endpoint,
        aws_region=args.aws_region,
        aws_access_key=args.aws_access_key,
        aws_secret_key=args.aws_secret_key,
        qdrant_url=args.qdrant_url,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        embedding_model=args.embedding_model,
        id_prefixes=args.id_prefixes,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )


if __name__ == "__main__":
    main()
