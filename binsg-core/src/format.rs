//! The `.bsg` binary file format (v2): a header, a flat matrix of packed
//! binary embedding vectors, an entry index (which file and line each
//! vector came from), a file manifest (for incremental re-indexing), and
//! a blob of raw text (entry lines, then file paths).
//!
//! ```text
//! [ header: 32 bytes                                                ]
//! [ bit matrix: num_entries * word_count u64 words, little-endian    ]
//! [ entry index: num_entries * EntryRecord (20 bytes each)           ]
//! [ file manifest: num_files * FileRecord (36 bytes each)            ]
//! [ text blob: entry texts, then file paths, all raw UTF-8           ]
//! ```
//!
//! v1 only tracked a single flat list of (bits, text). v2 adds the file
//! manifest specifically so a re-index run can tell, per source file,
//! whether its content hash still matches what's already indexed — and
//! if so, copy that file's existing rows out of the old `.bsg` instead
//! of re-embedding them. See `indexer.rs` for that logic; this module
//! only defines the on-disk shape and how to read/write it.
//!
//! Same little-endian-host assumption as v1: the bit matrix is read back
//! as a native `&[u64]` with no byte-swap pass.

use anyhow::{ensure, Result};
use memmap2::Mmap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"BSG2";
pub const HEADER_LEN: usize = 32;
const ENTRY_RECORD_LEN: usize = 20; // file_index:u32 + line:u32 + text_offset:u64 + text_len:u32
const FILE_RECORD_LEN: usize = 36; // hash:u64 + path_offset:u64 + path_len:u32 + entry_start:u64 + entry_count:u64

/// Turns a raw embedding vector into a packed binary vector: bit `i` is
/// `1` if `vector[i] > 0.0`, else `0`.
pub fn quantize(vector: &[f32]) -> Vec<u64> {
    let word_count = vector.len().div_ceil(64);
    let mut words = vec![0u64; word_count];
    for (i, &v) in vector.iter().enumerate() {
        if v > 0.0 {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

/// Hamming distance between two equal-length packed bit vectors.
/// `count_ones` compiles to a single hardware `POPCNT` on any CPU built
/// since ~2008. Lower means more similar.
pub fn hamming_distance(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// One embedded line, ready to be written into a `FileBlock`.
pub struct LineEntry {
    pub line_number: u32,
    pub text: String,
    pub bits: Vec<u64>,
}

/// All the lines belonging to one source file, plus the content hash
/// used to decide, on the next index run, whether this file needs
/// re-embedding at all.
pub struct FileBlock {
    pub path: String,
    pub hash: u64,
    pub lines: Vec<LineEntry>,
}

/// Writes a `.bsg` file. Grouping entries by `FileBlock` (rather than a
/// flat entry list with a caller-supplied file index) makes it
/// structurally impossible to write an entry index that disagrees with
/// the file manifest's entry ranges — the ranges are derived here, not
/// asserted by the caller.
pub fn write_bsg_file(path: &Path, dim_bits: u32, files: &[FileBlock]) -> Result<()> {
    let word_count = (dim_bits as usize).div_ceil(64);
    let num_entries: u64 = files.iter().map(|f| f.lines.len() as u64).sum();

    for file in files {
        for line in &file.lines {
            ensure!(
                line.bits.len() == word_count,
                "entry has {} words, expected {word_count} for {dim_bits} bits",
                line.bits.len()
            );
        }
    }

    let mut out = BufWriter::new(File::create(path)?);

    out.write_all(MAGIC)?;
    out.write_all(&dim_bits.to_le_bytes())?;
    out.write_all(&(word_count as u32).to_le_bytes())?;
    out.write_all(&num_entries.to_le_bytes())?;
    out.write_all(&(files.len() as u64).to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?; // padding, keeps the header a multiple of 8 bytes

    for file in files {
        for line in &file.lines {
            for word in &line.bits {
                out.write_all(&word.to_le_bytes())?;
            }
        }
    }

    let mut text_offset: u64 = 0;
    let mut entry_text_spans = Vec::with_capacity(num_entries as usize);
    for file in files {
        for line in &file.lines {
            entry_text_spans.push((text_offset, line.text.len() as u32));
            text_offset += line.text.len() as u64;
        }
    }
    let path_blob_start = text_offset;

    let mut entry_i = 0usize;
    for (file_index, file) in files.iter().enumerate() {
        for line in &file.lines {
            let (offset, len) = entry_text_spans[entry_i];
            out.write_all(&(file_index as u32).to_le_bytes())?;
            out.write_all(&line.line_number.to_le_bytes())?;
            out.write_all(&offset.to_le_bytes())?;
            out.write_all(&len.to_le_bytes())?;
            entry_i += 1;
        }
    }

    let mut path_offset = path_blob_start;
    let mut entry_start: u64 = 0;
    for file in files {
        out.write_all(&file.hash.to_le_bytes())?;
        out.write_all(&path_offset.to_le_bytes())?;
        out.write_all(&(file.path.len() as u32).to_le_bytes())?;
        out.write_all(&entry_start.to_le_bytes())?;
        out.write_all(&(file.lines.len() as u64).to_le_bytes())?;
        path_offset += file.path.len() as u64;
        entry_start += file.lines.len() as u64;
    }

    for file in files {
        for line in &file.lines {
            out.write_all(line.text.as_bytes())?;
        }
    }
    for file in files {
        out.write_all(file.path.as_bytes())?;
    }

    out.flush()?;
    Ok(())
}

/// A `.bsg` file opened via `mmap`, ready for searching or for use as
/// the "previous index" input to an incremental re-index.
pub struct BsgFile {
    mmap: Mmap,
    dim_bits: u32,
    word_count: usize,
    num_entries: usize,
    num_files: usize,
    matrix_offset: usize,
    entry_index_offset: usize,
    file_manifest_offset: usize,
    text_blob_offset: usize,
}

impl BsgFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // Safety: same contract memmap2::Mmap::map always carries — the
        // file isn't mutated by another process while mapped. .bsg files
        // are written once by write_bsg_file and treated read-only after.
        let mmap = unsafe { Mmap::map(&file)? };

        ensure!(mmap.len() >= HEADER_LEN, "file too small to contain a .bsg header");
        ensure!(&mmap[0..4] == MAGIC, "not a .bsg v2 file (bad magic bytes)");

        let dim_bits = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        let word_count = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let num_entries = u64::from_le_bytes(mmap[12..20].try_into().unwrap()) as usize;
        let num_files = u64::from_le_bytes(mmap[20..28].try_into().unwrap()) as usize;

        let matrix_offset = HEADER_LEN;
        let matrix_len = num_entries * word_count * 8;
        let entry_index_offset = matrix_offset + matrix_len;
        let entry_index_len = num_entries * ENTRY_RECORD_LEN;
        let file_manifest_offset = entry_index_offset + entry_index_len;
        let file_manifest_len = num_files * FILE_RECORD_LEN;
        let text_blob_offset = file_manifest_offset + file_manifest_len;

        ensure!(
            mmap.len() >= text_blob_offset,
            "file is truncated relative to what its own header describes"
        );

        Ok(BsgFile {
            mmap,
            dim_bits,
            word_count,
            num_entries,
            num_files,
            matrix_offset,
            entry_index_offset,
            file_manifest_offset,
            text_blob_offset,
        })
    }

    pub fn dim_bits(&self) -> u32 {
        self.dim_bits
    }
    pub fn word_count(&self) -> usize {
        self.word_count
    }
    pub fn num_entries(&self) -> usize {
        self.num_entries
    }
    pub fn num_files(&self) -> usize {
        self.num_files
    }

    /// The packed bit matrix, borrowed directly from the memory map with
    /// no copy: `num_entries` rows of `word_count` `u64`s each.
    pub fn matrix(&self) -> &[u64] {
        let bytes = &self.mmap[self.matrix_offset..self.entry_index_offset];
        bytemuck::try_cast_slice(bytes)
            .expect("bit matrix section is not properly aligned or sized for u64 (corrupt file?)")
    }

    fn entry_record(&self, i: usize) -> (u32, u32, u64, u32) {
        let off = self.entry_index_offset + i * ENTRY_RECORD_LEN;
        let file_index = u32::from_le_bytes(self.mmap[off..off + 4].try_into().unwrap());
        let line_number = u32::from_le_bytes(self.mmap[off + 4..off + 8].try_into().unwrap());
        let text_offset = u64::from_le_bytes(self.mmap[off + 8..off + 16].try_into().unwrap());
        let text_len = u32::from_le_bytes(self.mmap[off + 16..off + 20].try_into().unwrap());
        (file_index, line_number, text_offset, text_len)
    }

    pub fn entry_file_index(&self, i: usize) -> u32 {
        self.entry_record(i).0
    }
    pub fn entry_line(&self, i: usize) -> u32 {
        self.entry_record(i).1
    }
    pub fn entry_text(&self, i: usize) -> &str {
        let (_, _, offset, len) = self.entry_record(i);
        let start = self.text_blob_offset + offset as usize;
        std::str::from_utf8(&self.mmap[start..start + len as usize]).expect("stored text is not valid UTF-8")
    }

    fn file_record(&self, i: usize) -> (u64, u64, u32, u64, u64) {
        let off = self.file_manifest_offset + i * FILE_RECORD_LEN;
        let hash = u64::from_le_bytes(self.mmap[off..off + 8].try_into().unwrap());
        let path_offset = u64::from_le_bytes(self.mmap[off + 8..off + 16].try_into().unwrap());
        let path_len = u32::from_le_bytes(self.mmap[off + 16..off + 20].try_into().unwrap());
        let entry_start = u64::from_le_bytes(self.mmap[off + 20..off + 28].try_into().unwrap());
        let entry_count = u64::from_le_bytes(self.mmap[off + 28..off + 36].try_into().unwrap());
        (hash, path_offset, path_len, entry_start, entry_count)
    }

    pub fn file_hash(&self, i: usize) -> u64 {
        self.file_record(i).0
    }
    pub fn file_path(&self, i: usize) -> &str {
        let (_, offset, len, _, _) = self.file_record(i);
        let start = self.text_blob_offset + offset as usize;
        std::str::from_utf8(&self.mmap[start..start + len as usize]).expect("stored path is not valid UTF-8")
    }
    /// The `(start, count)` range of entry indices belonging to file `i`.
    pub fn file_entry_range(&self, i: usize) -> (u64, u64) {
        let (_, _, _, entry_start, entry_count) = self.file_record(i);
        (entry_start, entry_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("binsg-test-{}-{}", std::process::id(), name));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("test.bsg")
    }

    #[test]
    fn quantize_maps_sign_to_bits() {
        let bits = quantize(&[1.0, -1.0, 0.0, 2.5, -0.001]);
        assert_eq!(bits.len(), 1);
        assert_eq!(bits[0], (1 << 0) | (1 << 3));
    }

    #[test]
    fn identical_vectors_have_zero_hamming_distance() {
        let bits = quantize(&[1.0, -1.0, 1.0, 1.0, -1.0]);
        assert_eq!(hamming_distance(&bits, &bits), 0);
    }

    fn line(n: u32, text: &str, vector: &[f32]) -> LineEntry {
        LineEntry {
            line_number: n,
            text: text.to_string(),
            bits: quantize(vector),
        }
    }

    #[test]
    fn round_trips_through_a_real_file_with_multiple_source_files() {
        let path = temp_path("roundtrip");

        let files = vec![
            FileBlock {
                path: "notes/a.txt".to_string(),
                hash: 111,
                lines: vec![
                    line(1, "first line of a", &[1.0, -1.0, 1.0]),
                    line(2, "second line of a", &[-1.0, -1.0, 1.0]),
                ],
            },
            FileBlock {
                path: "notes/b.txt".to_string(),
                hash: 222,
                lines: vec![line(1, "only line of b", &[1.0, 1.0, -1.0])],
            },
        ];

        write_bsg_file(&path, 3, &files).unwrap();
        let bsg = BsgFile::open(&path).unwrap();

        assert_eq!(bsg.dim_bits(), 3);
        assert_eq!(bsg.num_entries(), 3);
        assert_eq!(bsg.num_files(), 2);

        assert_eq!(bsg.file_path(0), "notes/a.txt");
        assert_eq!(bsg.file_hash(0), 111);
        assert_eq!(bsg.file_entry_range(0), (0, 2));

        assert_eq!(bsg.file_path(1), "notes/b.txt");
        assert_eq!(bsg.file_hash(1), 222);
        assert_eq!(bsg.file_entry_range(1), (2, 1));

        assert_eq!(bsg.entry_file_index(0), 0);
        assert_eq!(bsg.entry_line(0), 1);
        assert_eq!(bsg.entry_text(0), "first line of a");

        assert_eq!(bsg.entry_file_index(2), 1);
        assert_eq!(bsg.entry_line(2), 1);
        assert_eq!(bsg.entry_text(2), "only line of b");

        let matrix = bsg.matrix();
        assert_eq!(matrix.len(), 3);
        assert_eq!(matrix[0], files[0].lines[0].bits[0]);
        assert_eq!(matrix[2], files[1].lines[0].bits[0]);
    }

    #[test]
    fn rejects_files_with_a_bad_magic() {
        let path = temp_path("badmagic");
        std::fs::write(&path, b"NOPE-this-is-not-a-bsg-file-at-all").unwrap();

        match BsgFile::open(&path) {
            Ok(_) => panic!("expected opening a bad-magic file to fail"),
            Err(err) => assert!(err.to_string().contains("bad magic")),
        }
    }
}
