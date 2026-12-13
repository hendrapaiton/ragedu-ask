# ragedu-ask

Read-only question answering over a `ragedu` index database, built in Rust
on top of the [Rig](https://github.com/0xPlaygrounds/rig) framework.

`ragedu-ask` never reads raw documents and never writes anything. It opens
`index.db` with SQLite `mode=ro`, retrieves the most relevant chunks by
exact cosine similarity, refuses to answer when nothing relevant is found,
and otherwise answers with citations (`doc_id, hal. N`) printed from the
chunk metadata by the code — never invented by the model.

## How it works

1. The index database is validated against artefact contract v1
   (`CONTRACT.md`): schema/chunker/prefix versions, embedding model and
   dimension, and vector completeness. Anything else is rejected with an
   explicit error.
2. Your question is embedded through the NVIDIA API (the `query` side of
   the embedding transport).
3. If the best cosine score is below the abstention threshold (0.38),
   the answer is exactly `Tidak ada di dokumen.` and no chat call is made.
4. Otherwise the top-3 chunks become the context for one chat completion,
   and the citations are built from their metadata.

## Requirements

- An `index.db` artefact (contract v1), obtained from the vendor — it is
  not included in this repository. **Treat it as confidential**: it
  contains the full text of every indexed chunk.
- An NVIDIA API key in the environment (about 2 requests per question:
  one query embedding, one chat completion).
- To build from source: a stable Rust toolchain (developed against
  rustc 1.99). Or download a prebuilt binary from GitHub Releases.

```bash
cp .env.example .env   # then fill in NVIDIA_API_KEY and NVIDIA_CHAT_MODEL
set -a; . ./.env; set +a
```

| Variable | Meaning |
|---|---|
| `NVIDIA_API_KEY` | Your NVIDIA API key (required, never commit `.env`) |
| `NVIDIA_BASE_URL` | Default `https://integrate.api.nvidia.com/v1` |
| `NVIDIA_EMBEDDING_MODEL` | Must match the model recorded in the index |
| `NVIDIA_EMBEDDING_DIMENSIONS` | Must match the index dimension |
| `NVIDIA_CHAT_MODEL` | An active chat model id on your NVIDIA account |

## Usage

```bash
# Sanity-check the artefact (no API calls):
./ragedu-ask --db index.db --check-db

# Ask a question:
./ragedu-ask --db index.db "Dokumen apa yang memuat laporan posisi keuangan konsolidasian Telekomunikasi Indonesia per 31 Maret 2025?"
```

Example output:

```
Laporan posisi keuangan konsolidasian Telekomunikasi Indonesia per
31 Maret 2025 dimuat dalam dokumen TLKM_FS_Bahasa_Q1_2025.pdf,
pada halaman 4.

Sumber:
- TLKM_FS_Bahasa_Q1_2025.pdf, hal. 1
- TLKM_FS_English_Q1_2025.pdf, hal. 1
- TLKM_FS_Bahasa_Q1_2025.pdf, hal. 4
```

## Build from source

```bash
cargo build --release
./target/release/ragedu-ask --help
```

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

The test suite builds its own fixture databases in a temp directory; it
needs no corpus, no index file, and no API key (live tests are `#[ignore]`d).

## License

MIT — see [LICENSE](LICENSE).
