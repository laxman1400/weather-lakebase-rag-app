"""Batch weather embedding ingestion using psycopg2 + pgvector.

Run from the repository root:
    python notebooks/ingest_weather_embeddings.py

This intentionally does NOT use Spark/JDBC for the Lakebase write path.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

# Allow this plain Python script to import lakebase.py from the repo root even
# when invoked as `python notebooks/ingest_weather_embeddings.py`.
try:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
except NameError:  # Useful if imported into an interactive notebook.
    PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import lakebase  # noqa: E402

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping character windows."""
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def _vector_literal(vector) -> str:
    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def _embedding_id(document_id: str, chunk_index: int, model_name: str) -> str:
    # Stable across reruns while still allowing a future model migration.
    model_hash = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:10]
    return f"{document_id}:{chunk_index}:{model_hash}"


def fetch_unembedded_documents(model_name: str, limit: int) -> list[dict]:
    return lakebase.run_query(
        """
        SELECT d.id, d.location, d.source_type, d.headline, d.narrative_text
        FROM weather_documents d
        WHERE d.narrative_text IS NOT NULL
          AND btrim(d.narrative_text) <> ''
          AND NOT EXISTS (
              SELECT 1
              FROM weather_embeddings e
              WHERE e.document_id = d.id
                AND e.model_name = %s
          )
        ORDER BY d.synced_at ASC
        LIMIT %s
        """,
        (model_name, limit),
    )


def ingest(
    model_name: str = DEFAULT_MODEL,
    document_batch_size: int = 500,
    encoding_batch_size: int = 64,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, int]:
    if model_name != DEFAULT_MODEL:
        raise ValueError(
            "This homework schema uses VECTOR(384). Use "
            f"{DEFAULT_MODEL!r}, or update the schema/dimensionality first."
        )

    lakebase.ensure_weather_tables()
    documents = fetch_unembedded_documents(model_name, document_batch_size)
    if not documents:
        print("No unembedded weather documents found.")
        return {"documents": 0, "chunks": 0}

    chunk_rows: list[tuple] = []
    chunk_texts: list[str] = []
    chunk_metadata: list[tuple[str, int]] = []

    for document in documents:
        chunks = chunk_text(document["narrative_text"], chunk_size, chunk_overlap)
        for chunk_index, chunk in enumerate(chunks):
            chunk_texts.append(chunk)
            chunk_metadata.append((document["id"], chunk_index))

    if not chunk_texts:
        print("Documents were found, but none contained text to embed.")
        return {"documents": len(documents), "chunks": 0}

    print(f"Loading {model_name} ({EMBEDDING_DIM} dimensions)...")
    model = SentenceTransformer(model_name, cache_folder="/tmp/.cache/huggingface")
    print(f"Embedding {len(chunk_texts)} chunks from {len(documents)} documents...")
    vectors = model.encode(
        chunk_texts,
        batch_size=encoding_batch_size,
        show_progress_bar=True,
    )

    for (document_id, chunk_index), chunk, vector in zip(
        chunk_metadata, chunk_texts, vectors, strict=True
    ):
        chunk_rows.append(
            (
                _embedding_id(document_id, chunk_index, model_name),
                document_id,
                chunk_index,
                chunk,
                _vector_literal(vector),
                model_name,
            )
        )

    sql = """
        INSERT INTO weather_embeddings (
            id, document_id, chunk_index, chunk_text,
            embedding, model_name, created_at
        ) VALUES %s
        ON CONFLICT (document_id, chunk_index, model_name) DO UPDATE
        SET id = EXCLUDED.id,
            chunk_text = EXCLUDED.chunk_text,
            embedding = EXCLUDED.embedding,
            created_at = now()
    """
    template = "(%s, %s, %s, %s, %s::vector, %s, now())"

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, sql, chunk_rows, template=template, page_size=100)
            conn.commit()

    print(f"Inserted/updated {len(chunk_rows)} weather embeddings.")
    return {"documents": len(documents), "chunks": len(chunk_rows)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed unembedded weather documents in Lakebase")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--document-batch-size", type=int, default=500)
    parser.add_argument("--encoding-batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingest(
        model_name=args.model,
        document_batch_size=max(1, args.document_batch_size),
        encoding_batch_size=max(1, args.encoding_batch_size),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
