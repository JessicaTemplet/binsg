//! `binsg`: a tiny local semantic grep — the CLI.
//!
//! All the actual logic (the `.bsg` file format, incremental directory
//! indexing, parallel Hamming-distance search) lives in `binsg-core`,
//! decoupled from any embedding backend. This crate just wires that up
//! to `binsg-candle` (a local BERT/MiniLM encoder) and a command-line
//! interface. See `binsg-core`'s docs for how the search itself works.
//!
//! Usage:
//!   binsg index ./notes --output notes.bsg
//!   binsg search "how do I reset my password" notes.bsg

use anyhow::{ensure, Context, Result};
use binsg_candle::Embedder;
use binsg_core::{format, search_top_k};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "binsg", about = "A tiny local semantic grep over binary-quantized embeddings")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Recursively embed a file or directory and write/update a .bsg index.
    Index {
        /// A text file, or a directory to walk recursively (respecting
        /// .gitignore, the same way ripgrep does).
        input: PathBuf,
        /// Where to write the .bsg file. If it already exists, this is
        /// an incremental update: unchanged files are reused as-is.
        #[arg(short, long, default_value = "out.bsg")]
        output: PathBuf,
        /// Directory holding (or to download) config.json,
        /// tokenizer.json, and model.safetensors.
        #[arg(long, default_value = "model")]
        model_dir: PathBuf,
    },
    /// Search a .bsg file for lines closest to a query.
    Search {
        /// The text to search for.
        query: String,
        /// The .bsg file to search, built with `binsg index`.
        file: PathBuf,
        /// Directory holding (or to download) config.json,
        /// tokenizer.json, and model.safetensors. Must be the same model
        /// used to build the index, or the comparison is meaningless.
        #[arg(long, default_value = "model")]
        model_dir: PathBuf,
        /// Maximum number of results to print.
        #[arg(short, long, default_value_t = 10)]
        top_k: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Index { input, output, model_dir } => run_index(&input, &output, &model_dir),
        Command::Search { query, file, model_dir, top_k } => run_search(&query, &file, &model_dir, top_k),
    }
}

fn run_index(input: &std::path::Path, output: &std::path::Path, model_dir: &std::path::Path) -> Result<()> {
    let model_dir = model_dir.to_path_buf();
    let stats = binsg_core::build_index(input, output, || Embedder::load_or_fetch(&model_dir))?;

    println!(
        "{}: {} files ({} reused, {} embedded), {} lines indexed",
        output.display(),
        stats.files_total,
        stats.files_reused,
        stats.files_reembedded,
        stats.entries_total,
    );
    Ok(())
}

fn run_search(query: &str, file: &std::path::Path, model_dir: &std::path::Path, top_k: usize) -> Result<()> {
    let bsg = format::BsgFile::open(file).with_context(|| format!("opening {}", file.display()))?;
    let embedder = Embedder::load_or_fetch(model_dir).context("loading embedding model")?;

    ensure!(
        bsg.dim_bits() as usize == embedder.dim,
        "index was built with a {}-bit model but the loaded model produces {} bits; use the same --model-dir for indexing and searching",
        bsg.dim_bits(),
        embedder.dim,
    );

    let query_vector = embedder.embed(query)?;
    let query_bits = format::quantize(&query_vector);
    let dim_bits = bsg.dim_bits() as f32;

    eprintln!("searching {} entries across {} files...", bsg.num_entries(), bsg.num_files());

    for (i, distance) in search_top_k(&bsg, &query_bits, top_k) {
        let similarity = 1.0 - (distance as f32 / dim_bits);
        let path = bsg.file_path(bsg.entry_file_index(i) as usize);
        let line = bsg.entry_line(i);
        println!("{similarity:.4}\t{path}:{line}:\t{}", bsg.entry_text(i));
    }

    Ok(())
}
