# Artefact contract v1 — `index.db` (SQLite)

This file is byte-identical in `ingest/` and `ask/` (checked by
`scripts/verify-all.sh`). It is the only contract between `ragedu-ingest`
(the sole writer) and `ragedu-ask` (read-only).

## File

- Name: `index.db`, a single SQLite database file.
- Writer: `ragedu-ingest` only. Reader: `ragedu-ask`, opened with
  `mode=ro`.

## Tables

```sql
meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)
documents(
  doc_id TEXT PRIMARY KEY,          -- path relative to corpus root
  file_name TEXT NOT NULL,
  file_hash TEXT NOT NULL,          -- hash of raw file bytes (sync key)
  chunker_version INTEGER NOT NULL,
  status TEXT NOT NULL,             -- 'ok' | 'failed' | 'empty_text'
  title TEXT NOT NULL
)
chunks(
  chunk_id TEXT PRIMARY KEY,        -- stable FNV-1a hash (see below)
  doc_id TEXT NOT NULL REFERENCES documents(doc_id),
  page INTEGER NOT NULL,            -- 1-based
  section TEXT,                     -- detected heading, if any
  text TEXT NOT NULL,
  embedding BLOB                    -- f32 little-endian; NULL until embedded
)
```

## Meta keys and v1 values

| Key | v1 value | Meaning |
|---|---|---|
| `schema_version` | `1` | Artefact schema version. Ask rejects any other value. |
| `chunker_version` | `1` | Chunking algorithm version for `ragedu`. |
| `prefix_version` | `1` | Embedded-text prefix format version. |
| `embedding_model` | model's env/config id | Model that produced the vectors. |
| `embedding_dim` | e.g. `2048` | Vector dimension; must match every BLOB. |
| `created_by` | `ragedu-ingest` | Writer identity. |

`embedding_model`/`embedding_dim` may be absent before the first embedding
batch (ingest `--no-embed`); once present they are authoritative and ask
validates every chunk vector against them.

## Chunk identity and embedded text

- `chunk_id`: FNV-1a hex over `doc_id`, `page`, `section` (or empty),
  occurrence index within the page/document, and `text`, joined with `\n`.
- Embedded text: `format!("[{doc_id} | {title}] {text}")`.

## Statuses

- `ok`: text extracted and chunked.
- `failed`: file could not be read/parsed (corrupt etc.). Isolated; never
  aborts the whole ingest.
- `empty_text`: no readable text layer (e.g. scanned PDF; OCR is out of
  scope). No chunks. Also isolated.

## Reader validation duties (`ragedu-ask`)

Ask must reject, with an error that names the problem and directs the user
to re-run ingest (never panic, never guess):

- missing/unreadable DB file;
- missing meta keys or `schema_version != 1`;
- any `ok`-document chunk with NULL embedding or BLOB length != dim × 4.
