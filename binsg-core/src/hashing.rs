//! A content hash used purely for local change-detection between index
//! runs — "does this file's content match what's already indexed" — not
//! a security or integrity guarantee. `std`'s `DefaultHasher` (SipHash)
//! is a fine fit for that: fast, dependency-free, and stable enough
//! within one build to compare a fresh read against a stored value from
//! a previous run.

use std::hash::{Hash, Hasher};

pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_content_hashes_the_same() {
        assert_eq!(content_hash(b"hello world"), content_hash(b"hello world"));
    }

    #[test]
    fn different_content_hashes_differently() {
        assert_ne!(content_hash(b"hello world"), content_hash(b"hello there"));
    }

    #[test]
    fn empty_content_is_a_valid_input() {
        // Just needs to not panic; an empty file is a legitimate (if
        // uninteresting) thing to hash.
        content_hash(b"");
    }
}
