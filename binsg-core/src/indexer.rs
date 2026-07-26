//! Walks a file or directory (respecting `.gitignore`, same as
//! `ripgrep`), and builds a `.bsg` index incrementally: a file whose
//! content hash matches what's already in the previous index is copied
//! forward untouched — no re-embedding, no model call — and only new or
//! changed files actually go through the embedder.
//!
//! This is deliberately generic over `TextEmbedder` rather than tied to
//! the real candle model, so the reuse-vs-reembed decision logic (the
//! part actually worth testing carefully) can be tested fast and
//! offline against a fake embedder, instead of every test run needing
//! the real ~90MB model and a live inference pass.

use crate::embed::TextEmbedder;
use crate::format::{self, BsgFile, FileBlock, LineEntry};
use crate::hashing::content_hash;
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct IndexStats {
    pub files_total: usize,
    pub files_reused: usize,
    pub files_reembedded: usize,
    pub entries_total: usize,
}

/// Everything needed to reuse one file's previously-indexed lines
/// without touching the embedder.
struct PreviousFile {
    hash: u64,
    lines: Vec<LineEntry>,
}

fn load_previous_index(output: &Path) -> Result<HashMap<String, PreviousFile>> {
    if !output.exists() {
        return Ok(HashMap::new());
    }

    let bsg = match BsgFile::open(output) {
        Ok(b) => b,
        // A previous index that fails to open (wrong format version,
        // corrupt file) is treated as "no previous index" rather than a
        // hard error — a full re-embed is always a safe fallback.
        Err(_) => return Ok(HashMap::new()),
    };

    let mut result = HashMap::with_capacity(bsg.num_files());
    for file_i in 0..bsg.num_files() {
        let (start, count) = bsg.file_entry_range(file_i);
        let mut lines = Vec::with_capacity(count as usize);
        for entry_i in start..start + count {
            let entry_i = entry_i as usize;
            let word_count = bsg.word_count();
            let row = &bsg.matrix()[entry_i * word_count..(entry_i + 1) * word_count];
            lines.push(LineEntry {
                line_number: bsg.entry_line(entry_i),
                text: bsg.entry_text(entry_i).to_string(),
                bits: row.to_vec(),
            });
        }
        result.insert(
            bsg.file_path(file_i).to_string(),
            PreviousFile {
                hash: bsg.file_hash(file_i),
                lines,
            },
        );
    }
    Ok(result)
}

/// Lists candidate text files under `root`. If `root` is a single file,
/// that's the whole list (keeps "index one file" from the original
/// design working). If it's a directory, walks it recursively via the
/// `ignore` crate — the same gitignore/`.ignore`-aware walker `ripgrep`
/// itself uses — so a `target/`, `node_modules/`, or anything else
/// already excluded from version control is excluded here too, with no
/// separate exclude-list to maintain.
fn collect_candidate_files(root: &Path) -> Result<Vec<PathBuf>> {
    if root.is_file() {
        return Ok(vec![root.to_path_buf()]);
    }

    let mut files = Vec::new();
    let mut walker = ignore::WalkBuilder::new(root);
    // `ignore` only honors .gitignore by default when it finds an actual
    // .git directory. binsg is meant to work over any folder someone
    // wants to grep (notes, docs), not just git repos, so a .gitignore
    // file present in the tree should count regardless.
    walker.require_git(false);
    for entry in walker.build() {
        let entry = entry.context("walking input directory")?;
        if entry.file_type().is_some_and(|t| t.is_file()) {
            files.push(entry.into_path());
        }
    }
    Ok(files)
}

/// A quick, cheap binary-file filter: real text files essentially never
/// contain a NUL byte, and checking the first few KB avoids reading (or
/// worse, embedding line-by-line) a multi-megabyte binary in full.
fn looks_like_text(bytes: &[u8]) -> bool {
    let probe_len = bytes.len().min(8192);
    !bytes[..probe_len].contains(&0)
}

/// Builds (or incrementally rebuilds) the `.bsg` index at `output` from
/// the text files found under `root`. `make_embedder` is only ever
/// invoked if at least one file actually needs (re-)embedding — if every
/// file's content hash matches the previous index, this function never
/// constructs an embedder at all, which is what makes a no-op re-index
/// require no model load and no network access.
pub fn build_index<E: TextEmbedder>(
    root: &Path,
    output: &Path,
    mut make_embedder: impl FnMut() -> Result<E>,
) -> Result<IndexStats> {
    let candidates = collect_candidate_files(root)?;
    ensure!(!candidates.is_empty(), "no files found under {}", root.display());

    let previous = load_previous_index(output)?;

    let mut embedder: Option<E> = None;
    let mut dim_bits: Option<u32> = None;

    let mut blocks = Vec::with_capacity(candidates.len());
    let mut files_reused = 0;
    let mut files_reembedded = 0;

    for path in &candidates {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(_) => continue, // unreadable (permissions, dangling symlink, ...): skip, don't fail the run
        };
        if !looks_like_text(&bytes) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            continue; // not valid UTF-8: treat as binary, skip
        };

        let path_str = path.to_string_lossy().into_owned();
        let hash = content_hash(text.as_bytes());

        if let Some(prev) = previous.get(&path_str) {
            if prev.hash == hash {
                files_reused += 1;
                if dim_bits.is_none() {
                    dim_bits = Some((prev.lines.first().map(|l| l.bits.len()).unwrap_or(0) * 64) as u32);
                }
                blocks.push(FileBlock {
                    path: path_str,
                    hash,
                    lines: clone_lines(&prev.lines),
                });
                continue;
            }
        }

        // New or changed file: needs embedding. Construct the embedder
        // lazily, on the first file that actually needs it.
        if embedder.is_none() {
            embedder = Some(make_embedder()?);
        }
        let embedder_ref = embedder.as_ref().unwrap();
        if dim_bits.is_none() {
            dim_bits = Some(embedder_ref.dim() as u32);
        }

        let mut lines = Vec::new();
        for (i, line_text) in text.lines().enumerate() {
            if line_text.trim().is_empty() {
                continue;
            }
            let vector = embedder_ref.embed(line_text)?;
            lines.push(LineEntry {
                line_number: (i + 1) as u32,
                text: line_text.to_string(),
                bits: format::quantize(&vector),
            });
        }
        files_reembedded += 1;
        blocks.push(FileBlock {
            path: path_str,
            hash,
            lines,
        });
    }

    let dim_bits = dim_bits.context("no files could be read or embedded")?;
    let entries_total = blocks.iter().map(|b| b.lines.len()).sum();

    format::write_bsg_file(output, dim_bits, &blocks)?;

    Ok(IndexStats {
        files_total: blocks.len(),
        files_reused,
        files_reembedded,
        entries_total,
    })
}

fn clone_lines(lines: &[LineEntry]) -> Vec<LineEntry> {
    lines
        .iter()
        .map(|l| LineEntry {
            line_number: l.line_number,
            text: l.text.clone(),
            bits: l.bits.clone(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// A fast, deterministic, network-free stand-in for the real
    /// embedder: turns text into a reproducible pseudo-vector via a
    /// content hash. Not semantically meaningful, but exactly as good as
    /// the real thing for testing "did the incremental logic decide to
    /// call the embedder or not."
    struct FakeEmbedder {
        dim: usize,
        calls: Rc<Cell<usize>>,
    }

    impl TextEmbedder for FakeEmbedder {
        fn dim(&self) -> usize {
            self.dim
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>> {
            self.calls.set(self.calls.get() + 1);
            let h = content_hash(text.as_bytes());
            Ok((0..self.dim)
                .map(|i| if (h >> (i % 64)) & 1 == 1 { 1.0 } else { -1.0 })
                .collect())
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("binsg-indexer-test-{}-{}", std::process::id(), name));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn indexes_all_files_on_first_run() {
        let dir = temp_dir("first-run");
        std::fs::write(dir.join("a.txt"), "hello world\nsecond line\n").unwrap();
        std::fs::write(dir.join("b.txt"), "another file\n").unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        let calls_clone = Rc::clone(&calls);
        let stats = build_index(&dir, &output, || {
            Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })
        })
        .unwrap();

        assert_eq!(stats.files_total, 2);
        assert_eq!(stats.files_reembedded, 2);
        assert_eq!(stats.files_reused, 0);
        assert_eq!(stats.entries_total, 3); // 2 lines + 1 line
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn unchanged_files_are_reused_without_calling_the_embedder_again() {
        let dir = temp_dir("reuse");
        std::fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        std::fs::write(dir.join("b.txt"), "another file\n").unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        {
            let calls_clone = Rc::clone(&calls);
            build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })).unwrap();
        }
        assert_eq!(calls.get(), 2);

        // Re-index with nothing changed: the embedder must not be
        // invoked at all, for either file.
        let calls_clone = Rc::clone(&calls);
        let mut embedder_constructed = false;
        let stats = build_index(&dir, &output, || {
            embedder_constructed = true;
            Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })
        })
        .unwrap();

        assert_eq!(stats.files_reused, 2);
        assert_eq!(stats.files_reembedded, 0);
        assert_eq!(calls.get(), 2, "embed() should not be called again for unchanged files");
        assert!(!embedder_constructed, "the embedder should never even be constructed when nothing changed");
    }

    #[test]
    fn only_the_changed_file_is_reembedded() {
        let dir = temp_dir("partial-change");
        std::fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        std::fs::write(dir.join("b.txt"), "another file\n").unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        {
            let calls_clone = Rc::clone(&calls);
            build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })).unwrap();
        }
        assert_eq!(calls.get(), 2);

        // Modify only b.txt.
        std::fs::write(dir.join("b.txt"), "another file, but changed now\n").unwrap();

        let calls_clone = Rc::clone(&calls);
        let stats = build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })).unwrap();

        assert_eq!(stats.files_reused, 1);
        assert_eq!(stats.files_reembedded, 1);
        assert_eq!(calls.get(), 3, "only the changed file's one line should have been re-embedded");

        // And the search-relevant content is actually right afterward.
        let bsg = BsgFile::open(&output).unwrap();
        let texts: Vec<&str> = (0..bsg.num_entries()).map(|i| bsg.entry_text(i)).collect();
        assert!(texts.contains(&"hello world"));
        assert!(texts.contains(&"another file, but changed now"));
        assert!(!texts.contains(&"another file"));
    }

    #[test]
    fn deleted_files_drop_out_of_the_index() {
        let dir = temp_dir("deletion");
        std::fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        std::fs::write(dir.join("b.txt"), "another file\n").unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        {
            let calls_clone = Rc::clone(&calls);
            build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })).unwrap();
        }

        std::fs::remove_file(dir.join("b.txt")).unwrap();

        let calls_clone = Rc::clone(&calls);
        let stats = build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls_clone) })).unwrap();

        assert_eq!(stats.files_total, 1);
        let bsg = BsgFile::open(&output).unwrap();
        assert_eq!(bsg.num_files(), 1);
        assert_eq!(bsg.file_path(0), dir.join("a.txt").to_string_lossy());
    }

    #[test]
    fn gitignored_files_are_skipped() {
        let dir = temp_dir("gitignore");
        std::fs::write(dir.join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(dir.join("kept.txt"), "keep this line\n").unwrap();
        std::fs::write(dir.join("ignored.txt"), "should not appear\n").unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        let stats = build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls) })).unwrap();

        // .gitignore itself and ignored.txt should both be excluded from
        // the walk; only kept.txt should be indexed.
        assert_eq!(stats.files_total, 1);
        let bsg = BsgFile::open(&output).unwrap();
        assert_eq!(bsg.file_path(0), dir.join("kept.txt").to_string_lossy());
    }

    #[test]
    fn binary_looking_files_are_skipped() {
        let dir = temp_dir("binary");
        std::fs::write(dir.join("text.txt"), "a normal line\n").unwrap();
        std::fs::write(dir.join("data.bin"), [0u8, 1, 2, 3, 0, 0, 0]).unwrap();
        let output = dir.join("out.bsg");

        let calls = Rc::new(Cell::new(0));
        let stats = build_index(&dir, &output, || Ok(FakeEmbedder { dim: 64, calls: Rc::clone(&calls) })).unwrap();

        assert_eq!(stats.files_total, 1);
        let bsg = BsgFile::open(&output).unwrap();
        assert_eq!(bsg.file_path(0), dir.join("text.txt").to_string_lossy());
    }
}
