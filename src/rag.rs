//! Exact-cosine retrieval, abstention gate, and grounded answering.

use anyhow::{Context, Result, ensure};
use rig::AgentBuilder;
use rig::embeddings::EmbeddingsBuilder;
use rig::http_client::{
    Bytes, DynHttpClient, Exchange, HeaderMap, HttpMiddleware, Result as HttpResult,
};
use rig::providers::openai::OpenAIConfig;
use rig::wasm_compat::WasmBoxedFuture;

use crate::store::{Chunk, IndexedChunk};

const DEFAULT_BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
const DEFAULT_EMBEDDING_MODEL: &str = "nvidia/nemotron-3.5-embed-1b";
const DEFAULT_EMBEDDING_DIM: usize = 2048;
const DEFAULT_CHAT_MODEL: &str = "nvidia/nemotron-3.5-bolt-e4b";
const TOP_K: usize = 3;

/// Transport middleware: inject `input_type` into embedding requests only
/// (Rig's OpenAI dialect has no such field; verified in D46).
struct InputType(&'static str);

impl HttpMiddleware for InputType {
    fn before_request_body<'a>(
        &'a self,
        exchange: Exchange<'a>,
        _headers: &'a HeaderMap,
        body: Bytes,
    ) -> WasmBoxedFuture<'a, HttpResult<Bytes>> {
        let kind = self.0;
        Box::pin(async move {
            if exchange.uri.path().ends_with("/embeddings") {
                let mut value: serde_json::Value = serde_json::from_slice(&body)
                    .map_err(|e| rig::http_client::Error::Permanent(Box::new(e)))?;
                if let Some(obj) = value.as_object_mut() {
                    obj.insert("input_type".to_owned(), serde_json::json!(kind));
                }
                Ok(Bytes::from(serde_json::to_vec(&value).map_err(|e| {
                    rig::http_client::Error::Permanent(Box::new(e))
                })?))
            } else {
                Ok(body)
            }
        })
    }
}

fn query_embedding_provider(cfg: &AskConfig) -> rig::providers::openai::OpenAI {
    let http = DynHttpClient::new(rig::http_client::ReqwestClient::default())
        .with_middleware(InputType("query"));
    OpenAIConfig::new(cfg.api_key.clone())
        .with_base_url(cfg.base_url.clone())
        .connect(http)
}

fn chat_provider(cfg: &AskConfig) -> rig::providers::openai::OpenAI {
    OpenAIConfig::new(cfg.api_key.clone())
        .with_base_url(cfg.base_url.clone())
        .client()
}

/// Embed one question with `input_type=query` and validate its dimension.
async fn embed_query(question: &str, cfg: &AskConfig) -> Result<Vec<f32>> {
    let provider = query_embedding_provider(cfg);
    let model = provider.embedding(cfg.embedding_model.clone(), Some(cfg.embedding_dim));
    let docs = EmbeddingsBuilder::new(model)
        .documents(vec![question.to_owned()])
        .context("building query embedding request")?
        .build()
        .await
        .context("embedding question via provider")?;
    ensure!(
        docs.len() == 1,
        "provider returned {} embeddings for 1 question",
        docs.len()
    );
    ensure!(
        !docs[0].1.is_empty(),
        "provider returned no embedding for the question"
    );
    let vec_f64 = &docs[0].1[0].vec;
    ensure!(
        vec_f64.len() == cfg.embedding_dim,
        "query embedding dimension {} does not match configured {}",
        vec_f64.len(),
        cfg.embedding_dim
    );
    Ok(vec_f64.iter().map(|&x| x as f32).collect())
}

/// Numbered context passages handed to the model.
fn format_context(hits: &[(usize, f32)], index: &[IndexedChunk]) -> String {
    hits.iter()
        .enumerate()
        .map(|(n, (i, _score))| {
            let chunk = &index[*i].chunk;
            let section = chunk
                .section
                .as_ref()
                .map(|s| format!(" — {s}"))
                .unwrap_or_default();
            format!(
                "[{}] {}, hal. {}{}\n{}",
                n + 1,
                chunk.doc_id,
                chunk.page,
                section,
                chunk.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// One-shot chat answer restricted to the provided context.
async fn chat_answer(question: &str, context: &str, cfg: &AskConfig) -> Result<String> {
    let agent = AgentBuilder::new(chat_provider(cfg).chat(cfg.chat_model.clone()))
        .preamble(
            "You answer questions using only the numbered context passages in the user \
             message. Answer in the language of the question, briefly and factually. \
             If the context does not contain the answer, say so plainly. Never invent \
             document names, page numbers, or figures.",
        )
        .build();
    let prompt = format!("Context:\n{context}\n\nQuestion: {question}");
    let response = agent
        .prompt(prompt)
        .await
        .context("chat completion via provider")?;
    Ok(response.output())
}

/// Abstention threshold on the top-1 cosine score (basis value from
/// `docs/`; re-calibration on real `ragedu` data is separate measured work).
pub const ABSTAIN_THRESHOLD: f32 = 0.38;

/// Runtime configuration for query embedding + chat.
#[derive(Debug, Clone)]
pub struct AskConfig {
    pub api_key: String,
    pub base_url: String,
    pub embedding_model: String,
    pub embedding_dim: usize,
    pub chat_model: String,
}

impl AskConfig {
    /// Read configuration from environment variables (never prints values).
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("NVIDIA_API_KEY")
            .context("NVIDIA_API_KEY is not set (copy .env.example to .env and fill it in)")?;
        ensure!(!api_key.trim().is_empty(), "NVIDIA_API_KEY is empty");
        let env_or = |name: &str, default: &str| {
            std::env::var(name)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| default.to_owned())
        };
        let embedding_dim = match std::env::var("NVIDIA_EMBEDDING_DIMENSIONS") {
            Ok(v) if !v.trim().is_empty() => v
                .trim()
                .parse::<usize>()
                .context("NVIDIA_EMBEDDING_DIMENSIONS must be a positive integer")?,
            _ => DEFAULT_EMBEDDING_DIM,
        };
        ensure!(embedding_dim > 0, "embedding dimension must be > 0");
        Ok(Self {
            api_key,
            base_url: env_or("NVIDIA_BASE_URL", DEFAULT_BASE_URL),
            embedding_model: env_or("NVIDIA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_dim,
            chat_model: env_or("NVIDIA_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        })
    }
}

/// One citation: printed from chunk metadata by code, never by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub doc_id: String,
    pub page: u32,
}

/// Outcome of answering one question.
#[derive(Debug, Clone, PartialEq)]
pub enum AskOutcome {
    Answer {
        text: String,
        sources: Vec<Source>,
    },
    /// Top score below the gate threshold; no chat call was made.
    Abstained,
}

/// True when the best retrieval score is too weak to answer from.
/// Non-finite scores (NaN/infinity from corrupt vectors) abstain too.
pub fn is_abstained(top_score: f32) -> bool {
    !top_score.is_finite() || top_score < ABSTAIN_THRESHOLD
}

/// Deduplicated citations from the given chunks, in first-seen order.
pub fn citations<'a>(chunks: impl IntoIterator<Item = &'a Chunk>) -> Vec<Source> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for chunk in chunks {
        let source = Source {
            doc_id: chunk.doc_id.clone(),
            page: chunk.page,
        };
        if seen.insert((source.doc_id.clone(), source.page)) {
            out.push(source);
        }
    }
    out
}

/// Embed the question, apply the abstention gate, and (only when the gate
/// passes) produce a model answer with code-built citations.
pub async fn answer(question: &str, index: &[IndexedChunk], cfg: &AskConfig) -> Result<AskOutcome> {
    ensure!(
        !index.is_empty(),
        "index contains no chunks (run ragedu-ingest first)"
    );
    let query_vector = embed_query(question, cfg).await?;
    let hits = top_k(&query_vector, index, TOP_K);
    ensure!(
        !hits.is_empty(),
        "no indexed chunk could be scored for this question"
    );
    if is_abstained(hits[0].1) {
        return Ok(AskOutcome::Abstained);
    }
    let sources = citations(hits.iter().map(|(i, _)| &index[*i].chunk));
    let context = format_context(&hits, index);
    let text = chat_answer(question, &context, cfg).await?;
    ensure!(!text.trim().is_empty(), "model returned an empty answer");
    Ok(AskOutcome::Answer { text, sources })
}

/// Cosine similarity; errors on dimension mismatch or zero-norm vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> Result<f32> {
    use anyhow::ensure;
    ensure!(
        a.len() == b.len(),
        "dimension mismatch: query has {}, vector has {}",
        a.len(),
        b.len()
    );
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    ensure!(
        norm_a > 0.0 && norm_b > 0.0,
        "cosine undefined for zero vector"
    );
    ensure!(
        dot.is_finite() && norm_a.is_finite() && norm_b.is_finite(),
        "cosine undefined for non-finite vector values"
    );
    Ok(dot / (norm_a.sqrt() * norm_b.sqrt()))
}

/// The `k` highest-scoring chunks as `(index_into_index, cosine)` pairs,
/// sorted by descending score. Chunks whose cosine cannot be computed
/// are skipped (query dimension is validated by the caller in Task 6).
pub fn top_k(query: &[f32], index: &[IndexedChunk], k: usize) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = index
        .iter()
        .enumerate()
        .filter_map(|(i, item)| cosine(query, &item.vector).ok().map(|s| (i, s)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Chunk;

    #[test]
    fn cosine_rejects_non_finite_and_nan_abstains() {
        assert!(cosine(&[f32::NAN, 1.0], &[1.0, 1.0]).is_err());
        assert!(cosine(&[f32::INFINITY, 1.0], &[1.0, 1.0]).is_err());
        assert!(is_abstained(f32::NAN));
        assert!(is_abstained(f32::NEG_INFINITY));
    }

    #[test]
    fn cosine_known_values() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]).unwrap() - 1.0).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[0.0, 1.0]).unwrap()).abs() < 1e-6);
        assert!(cosine(&[0.0, 0.0], &[1.0, 1.0]).is_err());
        assert!(cosine(&[1.0], &[1.0, 2.0]).is_err());
    }

    fn indexed(text: &str, vector: Vec<f32>) -> IndexedChunk {
        IndexedChunk {
            chunk: Chunk {
                chunk_id: format!("id-{text}"),
                doc_id: "A.pdf".to_owned(),
                title: "Judul".to_owned(),
                file: "A.pdf".to_owned(),
                page: 1,
                section: None,
                text: text.to_owned(),
            },
            vector,
        }
    }

    fn chunk(doc_id: &str, page: u32) -> Chunk {
        Chunk {
            chunk_id: format!("{doc_id}-{page}"),
            doc_id: doc_id.to_owned(),
            title: "Judul".to_owned(),
            file: doc_id.to_owned(),
            page,
            section: None,
            text: "isi".to_owned(),
        }
    }

    #[test]
    fn abstain_below_threshold() {
        assert!(is_abstained(0.37));
        assert!(!is_abstained(0.38));
        assert!(!is_abstained(0.9));
    }

    #[test]
    fn citations_deduped_from_metadata() {
        let a = chunk("A.pdf", 3);
        let b = chunk("B.pdf", 1);
        let src = citations([&a, &a, &b]);
        assert_eq!(src.len(), 2);
        assert_eq!(
            src[0],
            Source {
                doc_id: "A.pdf".to_owned(),
                page: 3
            }
        );
        assert_eq!(
            src[1],
            Source {
                doc_id: "B.pdf".to_owned(),
                page: 1
            }
        );
    }

    #[tokio::test]
    #[ignore = "needs env config plus RAGEDU_TEST_DB pointing at a built index.db"]
    async fn live_answer_with_citations() {
        let db_path = std::env::var("RAGEDU_TEST_DB").expect("set RAGEDU_TEST_DB");
        let conn = crate::store::open_readonly(std::path::Path::new(&db_path)).unwrap();
        let meta = crate::store::load_meta(&conn).unwrap();
        let index = crate::store::load_indexed(&conn, &meta).unwrap();
        let cfg = AskConfig::from_env().unwrap();
        let outcome = answer(
            "Berapa total aset lancar pada laporan posisi keuangan?",
            &index,
            &cfg,
        )
        .await
        .unwrap();
        match outcome {
            AskOutcome::Answer { text, sources } => {
                assert!(!text.trim().is_empty());
                assert!(!sources.is_empty());
            }
            AskOutcome::Abstained => panic!("live fixture question must pass the gate"),
        }
    }

    #[test]
    fn top_k_orders_by_score_and_truncates() {
        let index = vec![
            indexed("orthogonal", vec![0.0, 1.0]),
            indexed("same", vec![1.0, 0.0]),
            indexed("half", vec![1.0, 1.0]),
        ];
        let hits = top_k(&[1.0, 0.0], &index, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 1); // "same" (cosine 1.0)
        assert_eq!(hits[1].0, 2); // "half" (cosine ~0.707)
    }
}
