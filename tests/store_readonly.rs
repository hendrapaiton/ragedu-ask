#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;

use ragedu_ask::store::{counts, load_indexed, load_meta, open_readonly};
use rusqlite::Connection;

fn pack(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Build a temp DB with the v1 schema and the given meta rows; returns its path.
fn make_db(name: &str, meta: &[(&str, &str)], embedding: Option<&[u8]>) -> PathBuf {
    make_db_with_status(name, meta, embedding, "ok")
}

fn make_db_with_status(
    name: &str,
    meta: &[(&str, &str)],
    embedding: Option<&[u8]>,
    status: &str,
) -> PathBuf {
    let path = std::env::temp_dir().join(format!("ragedu-ask-{name}-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let conn = Connection::open(&path).unwrap();
    conn.execute_batch(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
         CREATE TABLE documents (doc_id TEXT PRIMARY KEY, file_name TEXT NOT NULL,
             file_hash TEXT NOT NULL, chunker_version INTEGER NOT NULL,
             status TEXT NOT NULL, title TEXT NOT NULL);
         CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY,
             doc_id TEXT NOT NULL REFERENCES documents(doc_id),
             page INTEGER NOT NULL, section TEXT, text TEXT NOT NULL, embedding BLOB);",
    )
    .unwrap();
    for (key, value) in meta {
        conn.execute("INSERT INTO meta VALUES (?1, ?2)", [*key, *value])
            .unwrap();
    }
    conn.execute(
        "INSERT INTO documents VALUES ('A.pdf', 'A.pdf', 'h', 1, ?1, 'Judul')",
        [status],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO chunks VALUES ('id-1', 'A.pdf', 1, NULL, 'isi satu', ?1)",
        [embedding],
    )
    .unwrap();
    path
}

fn good_meta() -> Vec<(&'static str, &'static str)> {
    vec![
        ("schema_version", "1"),
        ("chunker_version", "1"),
        ("embedding_model", "model-x"),
        ("embedding_dim", "2"),
        ("prefix_version", "1"),
        ("created_by", "ragedu-ingest"),
    ]
}

#[test]
fn open_readonly_cannot_write() {
    let path = make_db("ro", &good_meta(), Some(&pack(&[1.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    assert!(
        conn.execute("INSERT INTO meta VALUES ('x', 'y')", [])
            .is_err()
    );
}

#[test]
fn wrong_schema_version_is_rejected() {
    let mut meta = good_meta();
    meta[0] = ("schema_version", "99");
    let path = make_db("ver99", &meta, Some(&pack(&[1.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    assert!(load_meta(&conn).is_err());
}

#[test]
fn missing_meta_key_is_rejected() {
    let meta: Vec<_> = good_meta()
        .into_iter()
        .filter(|(k, _)| *k != "created_by")
        .collect();
    let path = make_db("missing", &meta, Some(&pack(&[1.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    assert!(load_meta(&conn).is_err());
}

#[test]
fn null_embedding_is_rejected() {
    let path = make_db("nullvec", &good_meta(), None);
    let conn = open_readonly(&path).unwrap();
    let meta = load_meta(&conn).unwrap();
    assert!(load_indexed(&conn, &meta).is_err());
}

#[test]
fn wrong_dim_embedding_is_rejected() {
    let path = make_db("wrongdim", &good_meta(), Some(&pack(&[1.0, 0.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    let meta = load_meta(&conn).unwrap();
    assert!(load_indexed(&conn, &meta).is_err());
}

#[test]
fn counts_report_documents_and_embeddings() {
    let path = make_db("counts-full", &good_meta(), Some(&pack(&[1.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    let c = counts(&conn).unwrap();
    assert_eq!(c.documents_total, 1);
    assert_eq!(c.documents_ok, 1);
    assert_eq!(c.chunks, 1);
    assert_eq!(c.embedded_chunks, 1);

    // A not-yet-embedded chunk still counts (contract check must not
    // require embeddings; completeness is enforced on the answer path).
    let path = make_db("counts-pending", &good_meta(), None);
    let conn = open_readonly(&path).unwrap();
    let c = counts(&conn).unwrap();
    assert_eq!(c.chunks, 1);
    assert_eq!(c.embedded_chunks, 0);
}

#[test]
fn load_indexed_excludes_failed_documents() {
    let path = make_db_with_status(
        "failed-doc",
        &good_meta(),
        Some(&pack(&[1.0, 0.0])),
        "failed",
    );
    let conn = open_readonly(&path).unwrap();
    let meta = load_meta(&conn).unwrap();
    assert_eq!(load_indexed(&conn, &meta).unwrap().len(), 0);
}

#[test]
fn open_readonly_handles_special_characters_in_path() {
    let dir = std::env::temp_dir().join(format!("ragedu-ask-special ?#{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("index.db");
    {
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            .unwrap();
    }
    let conn = open_readonly(&path).unwrap();
    let n: i64 = conn
        .query_row("SELECT COUNT(*) FROM meta", [], |r| r.get(0))
        .expect("select on readonly db");
    assert_eq!(n, 0);
}

#[test]
fn load_indexed_happy_path() {
    let path = make_db("happy", &good_meta(), Some(&pack(&[1.0, 0.0])));
    let conn = open_readonly(&path).unwrap();
    let meta = load_meta(&conn).unwrap();
    let indexed = load_indexed(&conn, &meta).unwrap();
    assert_eq!(indexed.len(), 1);
    assert_eq!(indexed[0].vector, vec![1.0, 0.0]);
    assert_eq!(indexed[0].chunk.doc_id, "A.pdf");
    assert_eq!(indexed[0].chunk.page, 1);
}
