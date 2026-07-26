//! The one interface binsg-core needs from an embedding backend. This
//! crate never depends on candle, an HTTP client, or any specific model
//! — that's deliberate: `binsg-core` is meant to be usable by anyone who
//! wants binary-quantized, mmap-backed similarity search over their own
//! embeddings, regardless of what produces those embeddings (a local
//! candle model, a remote API call, a different Rust ML framework
//! entirely). `binsg-candle` is one implementation of this trait, not
//! the only one that could exist.

use anyhow::Result;

pub trait TextEmbedder {
    /// The dimensionality of vectors this embedder produces. Must match
    /// the `dim_bits` an index was built with for search to be
    /// meaningful; `format::BsgFile` and the CLI both check this before
    /// running a query.
    fn dim(&self) -> usize;

    /// Embeds one piece of text into a fixed-size float vector.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
}
