use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use clap::Parser;
use ragedu_ask::rag::{AskConfig, AskOutcome, answer};
use ragedu_ask::store::{counts, load_indexed, load_meta, open_readonly};

/// Answer questions from a ragedu index artefact (read-only).
#[derive(Debug, Parser)]
#[command(name = "ragedu-ask", version, about)]
struct Args {
    /// SQLite index database built by ragedu-ingest (opened read-only).
    #[arg(long, default_value = "index.db")]
    db: PathBuf,

    /// Validate the database against artefact contract v1 and print a
    /// summary, without answering a question.
    #[arg(long)]
    check_db: bool,

    /// The question to answer.
    question: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let conn = open_readonly(&args.db)?;
    let meta = load_meta(&conn)?;

    if args.check_db {
        let c = counts(&conn)?;
        println!("schema_version={}", meta.schema_version);
        println!("chunker_version={}", meta.chunker_version);
        println!("embedding_model={}", meta.embedding_model);
        println!("embedding_dim={}", meta.embedding_dim);
        println!("prefix_version={}", meta.prefix_version);
        println!("created_by={}", meta.created_by);
        println!("documents_total={}", c.documents_total);
        println!("documents_ok={}", c.documents_ok);
        println!("chunks={}", c.chunks);
        println!("embedded_chunks={}", c.embedded_chunks);
        return Ok(());
    }

    let Some(question) = args.question.as_deref().filter(|q| !q.trim().is_empty()) else {
        bail!("a question is required (or use --check-db)");
    };

    let cfg = AskConfig::from_env()?;
    ensure!(
        cfg.embedding_model == meta.embedding_model && cfg.embedding_dim == meta.embedding_dim,
        "embedding config (model {}, dim {}) does not match index meta (model {}, dim {}); re-run ragedu-ingest or fix the env config",
        cfg.embedding_model,
        cfg.embedding_dim,
        meta.embedding_model,
        meta.embedding_dim
    );

    let indexed = load_indexed(&conn, &meta)?;
    match answer(question, &indexed, &cfg).await? {
        AskOutcome::Abstained => println!("Tidak ada di dokumen."),
        AskOutcome::Answer { text, sources } => {
            println!("{text}");
            if !sources.is_empty() {
                println!();
                println!("Sumber:");
                for source in &sources {
                    println!("- {}, hal. {}", source.doc_id, source.page);
                }
            }
        }
    }
    Ok(())
}
