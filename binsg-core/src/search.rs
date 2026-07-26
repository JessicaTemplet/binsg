//! The actual search: a multi-threaded scan over every packed row in a
//! memory-mapped bit matrix, ranked by Hamming distance to a query. This
//! lives in `binsg-core` (not the CLI) so any consumer of the library
//! gets the parallel, mmap-friendly scan for free rather than having to
//! reimplement it against `BsgFile`/`hamming_distance` themselves.

use crate::format::{hamming_distance, BsgFile};
use rayon::prelude::*;

/// Returns up to `top_k` `(entry_index, hamming_distance)` pairs, sorted
/// by ascending distance (closest match first). Each comparison is just
/// XOR + `count_ones` per 64-bit word, so this is dominated by memory
/// bandwidth rather than compute — which is exactly what letting the OS
/// page in the mmap lazily and rayon spread the work across cores is
/// meant to exploit.
pub fn search_top_k(bsg: &BsgFile, query_bits: &[u64], top_k: usize) -> Vec<(usize, u32)> {
    let word_count = bsg.word_count();

    let mut ranked: Vec<(usize, u32)> = bsg
        .matrix()
        .par_chunks(word_count)
        .enumerate()
        .map(|(i, row)| (i, hamming_distance(row, query_bits)))
        .collect();

    ranked.sort_unstable_by_key(|&(_, distance)| distance);
    ranked.truncate(top_k);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{write_bsg_file, FileBlock, LineEntry};

    #[test]
    fn ranks_closest_matches_first() {
        let dir = std::env::temp_dir().join(format!("binsg-search-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.bsg");

        let files = vec![FileBlock {
            path: "a.txt".to_string(),
            hash: 1,
            lines: vec![
                LineEntry { line_number: 1, text: "exact match".into(), bits: crate::format::quantize(&[1.0, 1.0, 1.0]) },
                LineEntry { line_number: 2, text: "opposite".into(), bits: crate::format::quantize(&[-1.0, -1.0, -1.0]) },
                LineEntry { line_number: 3, text: "close".into(), bits: crate::format::quantize(&[1.0, 1.0, -1.0]) },
            ],
        }];
        write_bsg_file(&path, 3, &files).unwrap();

        let bsg = BsgFile::open(&path).unwrap();
        let query = crate::format::quantize(&[1.0, 1.0, 1.0]);
        let ranked = search_top_k(&bsg, &query, 2);

        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0], (0, 0)); // exact match first, distance 0
        assert_eq!(ranked[1].0, 2); // "close" is the next-nearest
    }
}
