# Weather Semantic Search (Lakebase + pgvector)

This extension adds a complete unstructured-weather RAG retrieval pipeline to the Day-2 reference app:

1. **Harvest** narrative forecasts and active alerts from the National Weather Service (NWS).
2. **Normalize + upsert** those records into `weather_documents` in Lakebase.
3. **Chunk + embed** `narrative_text` with `sentence-transformers/all-MiniLM-L6-v2`.
4. **Store vectors** in `weather_embeddings.embedding VECTOR(384)`.
5. **Retrieve** the most semantically similar chunks through `POST /weather/search` using pgvector cosine distance (`<=>`).

## Data source

The weather content source is the National Weather Service API (`https://api.weather.gov`). I chose NWS because it is public, does not require an API key, and exposes rich free-text fields that are useful for semantic retrieval, especially:

- active alert descriptions and instructions;
- multi-period forecast `detailedForecast` narratives.

NWS `/points/{lat},{lon}` requires coordinates. To support the homework's city/state request body (for example `"Chicago, IL"`), `weather_client.py` uses the public OpenStreetMap Nominatim endpoint only as a **geocoder**. It is not used as a weather content source. Latitude/longitude input can be supplied directly to avoid geocoding entirely.

## Files added/updated

- `weather_client.py` — location resolution, NWS `/points`, active-alert and forecast fetching, normalization.
- `app.py` — adds `POST /weather/sync` and `POST /weather/search`.
- `lakebase.py` — adds `ensure_weather_tables()` DDL helper.
- `notebooks/ingest_weather_embeddings.py` — plain Python/psycopg2 embedding batch job; no Spark JDBC writes.
- `sql/05_setup_weather_tables.sql` — optional manual DDL equivalent.
- `requirements.txt` — adds `sentence-transformers`.
- `app.yaml` — adds NWS/model environment defaults.

## Schema

### `weather_documents`

| Column | Purpose |
|---|---|
| `id TEXT PRIMARY KEY` | Stable dedup key. NWS alert IDs are reused directly; forecasts use a SHA-256 hash of point + forecast period. |
| `location TEXT` | Original user-facing city/state or coordinate label. |
| `source_type TEXT` | `alert` or `forecast`. |
| `headline TEXT` | Alert event name or forecast period name. |
| `narrative_text TEXT` | Free text that is embedded. Alert description + instruction are combined. |
| `issued_at TIMESTAMPTZ` | NWS alert sent/onset time or forecast update time. |
| `effective_at TIMESTAMPTZ` | Alert effective/onset time or forecast period start. |
| `payload JSONB` | Raw source item for provenance/debugging. |
| `synced_at TIMESTAMPTZ` | Lakebase sync time. |

### `weather_embeddings`

| Column | Purpose |
|---|---|
| `id TEXT PRIMARY KEY` | Stable chunk/model identifier. |
| `document_id TEXT` | FK to `weather_documents.id`. |
| `chunk_index INTEGER` | Zero-based chunk position. |
| `chunk_text TEXT` | Text represented by the vector. |
| `embedding VECTOR(384)` | pgvector embedding. |
| `model_name TEXT` | Embedding model provenance. |
| `created_at TIMESTAMPTZ` | Vector creation/update time. |

The table has an HNSW cosine index:

```sql
CREATE INDEX IF NOT EXISTS idx_weather_embeddings_hnsw
ON weather_embeddings
USING hnsw (embedding vector_cosine_ops);
```

## Embedding/chunking decisions

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: **384**
- Chunk size: **800 characters**
- Chunk overlap: **100 characters**
- Distance: cosine distance with pgvector `<=>`
- Similarity returned by the API: `1 - cosine_distance`

Most NWS forecast periods are shorter than 800 characters, but alerts can become longer after combining their description and instruction, so the sliding-window chunker is still useful.

## End-to-end run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Create tables

The Flask routes and ingestion script both call `lakebase.ensure_weather_tables()` automatically. You can also run:

```text
sql/05_setup_weather_tables.sql
```

manually in Lakebase.

### 3. Sync weather documents

Start/deploy the Flask app, then call:

```http
POST /weather/sync
Content-Type: application/json
```

```json
{
  "locations": ["Chicago, IL", "Austin, TX"],
  "limit": 50
}
```

Coordinate inputs are also supported:

```json
{
  "locations": [
    "41.8781,-87.6298",
    {"lat": 30.2672, "lon": -97.7431, "name": "Austin, TX"}
  ]
}
```

Example response:

```json
{
  "synced": 28,
  "locations": ["Chicago, IL", "Austin, TX"],
  "errors": []
}
```

Verify Lakebase:

```sql
SELECT source_type, COUNT(*)
FROM weather_documents
GROUP BY source_type;
```

### 4. Embed unembedded documents

From the repository root:

```bash
python notebooks/ingest_weather_embeddings.py
```

Optional parameters:

```bash
python notebooks/ingest_weather_embeddings.py \
  --document-batch-size 500 \
  --encoding-batch-size 64 \
  --chunk-size 800 \
  --chunk-overlap 100
```

Verify vectors:

```sql
SELECT COUNT(*) FROM weather_embeddings;
```

### 5. Search semantically

```http
POST /weather/search
Content-Type: application/json
```

```json
{
  "query": "flash flood risk this weekend",
  "top_k": 5
}
```

The endpoint embeds the query using the same MiniLM model and performs:

```sql
SELECT
    d.id,
    d.location,
    d.source_type,
    d.headline,
    e.chunk_text,
    1 - (e.embedding <=> %s::vector) AS similarity
FROM weather_embeddings e
JOIN weather_documents d ON d.id = e.document_id
ORDER BY e.embedding <=> %s::vector
LIMIT %s;
```

`top_k` is clamped to 1–20. Missing/blank queries return HTTP 400. If the embeddings table is empty, the endpoint returns an empty `results` list plus a message telling the caller to sync and run the embedding job first.

## Known limitations / future improvements

- NWS primarily covers United States locations.
- City/state geocoding adds one external location-resolution dependency; production code would cache resolved coordinates or accept canonical lat/lon only.
- Forecasts change over time. A production pipeline should invalidate/re-embed a document when an existing stable forecast ID receives materially changed narrative text.
- The current embedding script processes a bounded batch per run. A scheduled job could loop until no unembedded rows remain.
- A production API could add `source_type`, location, or effective-time filters before vector ranking.
- The query model is loaded in the Flask process, which increases app startup time and memory use. A managed embedding endpoint would be a stronger production architecture, but the local sentence-transformers model intentionally matches this homework's ingestion model.
