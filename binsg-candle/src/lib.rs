//! A local BERT-family sentence encoder (via `candle`), implementing
//! `binsg_core::TextEmbedder`. Can fetch its own weights on first use so
//! a fresh checkout doesn't need a manual setup step.
//!
//! Model files (`config.json`, `tokenizer.json`, `model.safetensors`) are
//! read from a directory; `ensure_model_files` downloads them there if
//! they're missing. Once downloaded, nothing here touches the network
//! again. Built and tested against
//! `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional output,
//! ~90MB of weights), but any BERT-architecture sentence-embedding model
//! with the same three files should work unmodified.
//!
//! This is one implementation of `TextEmbedder`, not the only one that
//! could exist — swap in an API-based embedder, a different local model,
//! or anything else that produces a fixed-size float vector per string,
//! and the rest of `binsg-core` (indexing, search, the file format)
//! doesn't need to change.

use anyhow::{Context, Result};
use binsg_core::TextEmbedder;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig, DTYPE};
use std::io::Write;
use std::path::Path;
use tokenizers::Tokenizer;

const DEFAULT_MODEL_REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";
const MODEL_FILES: &[&str] = &["config.json", "tokenizer.json", "model.safetensors"];

/// Downloads any of `config.json`, `tokenizer.json`, `model.safetensors`
/// that aren't already present in `model_dir`, from `DEFAULT_MODEL_REPO`
/// on HuggingFace. A directory that already has all three is left
/// untouched — this is what makes a no-op re-index (nothing changed)
/// require no network access at all, since callers only invoke this
/// right before actually needing the model.
pub fn ensure_model_files(model_dir: &Path) -> Result<()> {
    let missing: Vec<&str> = MODEL_FILES
        .iter()
        .copied()
        .filter(|name| !model_dir.join(name).exists())
        .collect();

    if missing.is_empty() {
        return Ok(());
    }

    std::fs::create_dir_all(model_dir)
        .with_context(|| format!("creating model directory {}", model_dir.display()))?;

    for name in missing {
        let url = format!("https://huggingface.co/{DEFAULT_MODEL_REPO}/resolve/main/{name}");
        eprintln!("binsg: fetching {name} from {DEFAULT_MODEL_REPO} (one-time setup)...");

        let response = ureq::get(&url).call().with_context(|| format!("downloading {url}"))?;

        let dest_path = model_dir.join(name);
        let tmp_path = model_dir.join(format!("{name}.part"));
        {
            let mut tmp_file =
                std::fs::File::create(&tmp_path).with_context(|| format!("creating {}", tmp_path.display()))?;
            std::io::copy(&mut response.into_reader(), &mut tmp_file)
                .with_context(|| format!("writing {}", tmp_path.display()))?;
            tmp_file.flush()?;
        }
        // Renamed into place only after the full download succeeds, so a
        // failed or interrupted download never leaves a file that looks
        // present but is actually truncated.
        std::fs::rename(&tmp_path, &dest_path).with_context(|| format!("finalizing {}", dest_path.display()))?;
    }

    eprintln!("binsg: model ready in {}", model_dir.display());
    Ok(())
}

pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    /// Output embedding dimensionality, read directly from the model's
    /// `config.json` rather than hard-coded, so this works with encoders
    /// other than MiniLM without a code change.
    pub dim: usize,
}

impl Embedder {
    /// Loads the model from `model_dir`, downloading any missing files
    /// first. This is the entry point ordinary callers (the CLI) should
    /// use; `load` (below) stays available for callers that want to
    /// manage fetching themselves, e.g. tests pointed at a fixed
    /// directory that should never hit the network.
    pub fn load_or_fetch(model_dir: &Path) -> Result<Self> {
        ensure_model_files(model_dir)?;
        Self::load(model_dir)
    }

    pub fn load(model_dir: &Path) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let raw_config = std::fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;

        let bert_config: BertConfig =
            serde_json::from_str(&raw_config).context("parsing config.json as a BERT config")?;

        // `hidden_size` isn't a public field on candle-transformers' own
        // `Config`, so it's pulled from the raw JSON separately rather
        // than hard-coding the dimensionality for one specific model.
        let dim = serde_json::from_str::<serde_json::Value>(&raw_config)?["hidden_size"]
            .as_u64()
            .context("config.json is missing a hidden_size field")? as usize;

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("loading tokenizer from {}", tokenizer_path.display()))?;

        let device = Device::Cpu;
        let weights_path = model_dir.join("model.safetensors");

        // Safety: `from_mmaped_safetensors`'s only unsafe contract is
        // that the file isn't mutated out from under the mapping while
        // it's in use; we own this directory and don't touch it after
        // load, so that holds. Memory-mapping the weights (rather than
        // reading them into a fresh buffer) is what makes loading a
        // ~90MB model file close to instant.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DTYPE, &device) }
            .with_context(|| format!("loading weights from {}", weights_path.display()))?;

        let model = BertModel::load(vb, &bert_config).context("building the BERT model")?;

        Ok(Embedder { model, tokenizer, device, dim })
    }

    /// Embeds one piece of text into a fixed-size sentence vector, using
    /// mean pooling over the model's per-token outputs, weighted by the
    /// attention mask so padding tokens don't contribute. Mean pooling
    /// (rather than e.g. taking the `[CLS]` token) is the pooling
    /// strategy this model family was actually fine-tuned to expect.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(anyhow::Error::msg)
            .context("tokenizing input text")?;

        let ids = encoding.get_ids();
        let mask = encoding.get_attention_mask();

        let input_ids = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let token_type_ids = input_ids.zeros_like()?;
        let attention_mask = Tensor::new(mask, &self.device)?.unsqueeze(0)?;

        // Shape: (1, seq_len, hidden_size).
        let hidden_states = self.model.forward(&input_ids, &token_type_ids, Some(&attention_mask))?;

        let mask_f32 = attention_mask.to_dtype(DType::F32)?.unsqueeze(2)?;
        let summed = hidden_states.broadcast_mul(&mask_f32)?.sum_keepdim(1)?;
        let counts = mask_f32.sum_keepdim(1)?;
        let mean = summed.broadcast_div(&counts)?;

        let vector: Vec<f32> = mean.squeeze(0)?.squeeze(0)?.to_vec1()?;
        Ok(vector)
    }
}

impl TextEmbedder for Embedder {
    fn dim(&self) -> usize {
        self.dim
    }
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        Embedder::embed(self, text)
    }
}
