//! `binsg-core`: binary-quantized embedding search, decoupled from any
//! specific embedding backend.
//!
//! This crate is the reusable engine behind `binsg`: a `.bsg` binary
//! file format for packed bit-vector embeddings with mmap-friendly
//! layout (`format`), an incremental directory indexer generic over any
//! `TextEmbedder` (`indexer`), and a parallel Hamming-distance top-k
//! search over the memory-mapped result (`search`).
//!
//! It has no dependency on candle, an HTTP client, or any specific
//! model — bring your own embedder by implementing `TextEmbedder`. See
//! `binsg-candle` for a ready-made local-model implementation, and the
//! `binsg` CLI crate for a complete example of wiring this together.

pub mod embed;
pub mod format;
pub mod hashing;
pub mod indexer;
pub mod search;

pub use embed::TextEmbedder;
pub use format::{hamming_distance, quantize, BsgFile, FileBlock, LineEntry};
pub use hashing::content_hash;
pub use indexer::{build_index, IndexStats};
pub use search::search_top_k;
