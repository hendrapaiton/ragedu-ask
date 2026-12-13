//! Read-only access to the `index.db` artefact (contract v1).
//!
//! This crate duplicates the small `Chunk`/`Meta` shapes from the ingest
//! crate on purpose: the two projects share only the versioned artefact
//! contract, never code.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rusqlite::{Connection, OpenFlags};

/// One indexed chunk with its document metadata (citations come from here).
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub title: String,
    pub file: String,
    pub page: u32,
    pub section: Option<String>,
    pub text: String,
}

/// Artefact metadata from the `meta` table.
#[derive(Debug, Clone, PartialEq)]
pub struct Meta {
    pub schema_version: u32,
    pub chunker_version: u32,
    pub embedding_model: String,
    pub embedding_dim: usize,
    pub prefix_version: u32,
    pub created_by: String,
}

/// Row counts of an index database (for `--check-db` contract reports).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbCounts {
    pub documents_total: usize,
    pub documents_ok: usize,
    pub chunks: usize,
    pub embedded_chunks: usize,
}

/// Count documents/chunks without requiring embeddings to be present.
///
/// This backs `--check-db`: a schema/meta/count contract check that also
/// works on a freshly ingested, not-yet-embedded database. Embedding
/// completeness is enforced strictly on the answering path instead.
pub fn counts(conn: &Connection) -> Result<DbCounts> {
    let count = |sql: &str| -> Result<usize> {
        conn.query_row(sql, [], |row| row.get::<_, i64>(0))
            .map(|n| n.max(0) as usize)
            .with_context(|| format!("counting rows ({sql})"))
    };
    Ok(DbCounts {
        documents_total: count("SELECT COUNT(*) FROM documents")?,
        documents_ok: count("SELECT COUNT(*) FROM documents WHERE status = 'ok'")?,
        chunks: count("SELECT COUNT(*) FROM chunks")?,
        embedded_chunks: count("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL")?,
    })
}

/// A chunk together with its decoded embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexedChunk {
    pub chunk: Chunk,
    pub vector: Vec<f32>,
}

/// Artefact schema version supported by this ask build (contract v1).
pub const SUPPORTED_SCHEMA_VERSION: u32 = 1;
/// Chunker version supported by this ask build (contract v1).
pub const SUPPORTED_CHUNKER_VERSION: u32 = 1;
/// Embedded-text prefix version supported by this ask build (contract v1).
pub const SUPPORTED_PREFIX_VERSION: u32 = 1;

/// Percent-encode a filesystem path for use in a `file:` SQLite URI.
///
/// Characters such as `?`, `#`, `%`, and spaces would otherwise be parsed
/// as URI structure (or rejected); unreserved characters and `/` pass
/// through unchanged.
fn encode_uri_path(path: &Path) -> String {
    let mut out = String::with_capacity(path.as_os_str().len() + 16);
    for byte in path.to_string_lossy().bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Open `index.db` strictly read-only (`mode=ro` + `query_only`).
pub fn open_readonly(path: &Path) -> Result<Connection> {
    let uri = format!("file:{}?mode=ro", encode_uri_path(path));
    let conn = Connection::open_with_flags(
        &uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
    .with_context(|| {
        format!(
            "opening index database {} read-only (run ragedu-ingest first)",
            path.display()
        )
    })?;
    conn.execute_batch("PRAGMA query_only = ON;")?;
    Ok(conn)
}

/// Load and validate the `meta` table against contract v1.
pub fn load_meta(conn: &Connection) -> Result<Meta> {
    let mut stmt = conn.prepare("SELECT key, value FROM meta")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    for row in rows {
        let (key, value) = row?;
        values.insert(key, value);
    }
    drop(stmt);

    let mut get = |key: &str| -> Result<String> {
        values
            .remove(key)
            .with_context(|| format!("index meta is missing required key '{key}'"))
    };
    let parse_u32 = |key: &str, value: String| -> Result<u32> {
        value
            .trim()
            .parse::<u32>()
            .with_context(|| format!("index meta key '{key}' must be an integer, got '{value}'"))
    };

    let schema_version = parse_u32("schema_version", get("schema_version")?)?;
    ensure!(
        schema_version == SUPPORTED_SCHEMA_VERSION,
        "unsupported schema_version {schema_version} (this ask supports {SUPPORTED_SCHEMA_VERSION}; re-run ragedu-ingest)"
    );
    let embedding_dim = get("embedding_dim")?
        .trim()
        .parse::<usize>()
        .context("index meta key 'embedding_dim' must be a positive integer")?;

    let chunker_version = parse_u32("chunker_version", get("chunker_version")?)?;
    ensure!(
        chunker_version == SUPPORTED_CHUNKER_VERSION,
        "unsupported chunker_version {chunker_version} (this ask supports {SUPPORTED_CHUNKER_VERSION}; re-run ragedu-ingest)"
    );
    let prefix_version = parse_u32("prefix_version", get("prefix_version")?)?;
    ensure!(
        prefix_version == SUPPORTED_PREFIX_VERSION,
        "unsupported prefix_version {prefix_version} (this ask supports {SUPPORTED_PREFIX_VERSION}; re-run ragedu-ingest)"
    );
    Ok(Meta {
        schema_version,
        chunker_version,
        embedding_model: get("embedding_model")?,
        embedding_dim,
        prefix_version,
        created_by: get("created_by")?,
    })
}

/// Decode a little-endian f32 BLOB, checking it against the meta dimension.
fn unpack_checked(bytes: &[u8], dim: usize, chunk_id: &str) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "chunk {chunk_id}: embedding blob length {} is not a multiple of 4",
        bytes.len()
    );
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    ensure!(
        floats.len() == dim,
        "chunk {chunk_id}: embedding dimension {} does not match meta embedding_dim {dim}",
        floats.len()
    );
    Ok(floats)
}

/// Load every chunk with its vector, validating embedding completeness.
pub fn load_indexed(conn: &Connection, meta: &Meta) -> Result<Vec<IndexedChunk>> {
    ensure!(
        meta.embedding_dim > 0 && !meta.embedding_model.trim().is_empty(),
        "embedding metadata incomplete (model/dim missing); run ragedu-ingest with embedding enabled"
    );
    let mut stmt = conn.prepare(
        "SELECT c.chunk_id, c.doc_id, c.page, c.section, c.text, d.title, d.file_name, c.embedding \
         FROM chunks c JOIN documents d ON d.doc_id = c.doc_id \
         WHERE d.status = 'ok' \
         ORDER BY c.doc_id, c.page, c.chunk_id",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, u32>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, Option<Vec<u8>>>(7)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (chunk_id, doc_id, page, section, text, title, file, embedding) = row?;
        let Some(blob) = embedding else {
            bail!("chunk {chunk_id} has no embedding (artefact incomplete); run ragedu-ingest");
        };
        let vector = unpack_checked(&blob, meta.embedding_dim, &chunk_id)?;
        out.push(IndexedChunk {
            chunk: Chunk {
                chunk_id,
                doc_id,
                title,
                file,
                page,
                section,
                text,
            },
            vector,
        });
    }
    Ok(out)
}
