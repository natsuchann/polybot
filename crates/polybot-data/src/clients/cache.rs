//! Generic API response cache with configurable TTL.
//!
//! Provides a reusable in-memory cache following the same HashMap + Instant + TTL
//! pattern used by [`super::fred_client::FREDClient`].

use std::collections::HashMap;
use std::time::{Duration, Instant};

use tracing::debug;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A cached entry storing the data alongside its insertion timestamp.
struct CacheEntry<T> {
    data: T,
    fetched_at: Instant,
}

/// Generic in-memory API cache with time-based expiry.
///
/// `T` must be `Clone` so callers can obtain owned copies of cached values
/// when needed (mirrors the `FREDSeries::clone()` pattern in `fred_client`).
pub struct ApiCache<T: Clone> {
    entries: HashMap<String, CacheEntry<T>>,
    ttl: Duration,
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

impl<T: Clone> ApiCache<T> {
    /// Create a new cache with the given TTL in seconds.
    pub fn new(ttl_secs: f64) -> Self {
        Self {
            entries: HashMap::new(),
            ttl: Duration::from_secs_f64(ttl_secs),
        }
    }

    /// Retrieve a cached value by key, returning `None` if absent or expired.
    pub fn get(&self, key: &str) -> Option<&T> {
        let entry = self.entries.get(key)?;
        if entry.fetched_at.elapsed() >= self.ttl {
            return None;
        }
        debug!(key, "cache.hit");
        Some(&entry.data)
    }

    /// Insert (or overwrite) a value under the given key.
    pub fn insert(&mut self, key: String, data: T) {
        self.entries.insert(
            key,
            CacheEntry {
                data,
                fetched_at: Instant::now(),
            },
        );
    }

    /// Remove all entries whose TTL has elapsed.
    pub fn evict_expired(&mut self) {
        self.entries
            .retain(|_, entry| entry.fetched_at.elapsed() < self.ttl);
    }

    /// Number of entries currently stored (including expired ones not yet evicted).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_hit() {
        let mut cache = ApiCache::new(3600.0);
        cache.insert("key1".to_string(), 42_i32);

        let val = cache.get("key1");
        assert!(val.is_some());
        assert_eq!(*val.unwrap(), 42);
    }

    #[test]
    fn test_cache_miss() {
        let cache = ApiCache::<String>::new(3600.0);
        assert!(cache.get("nonexistent").is_none());
    }

    #[test]
    fn test_cache_expiry() {
        // TTL of 0 means everything is immediately expired.
        let mut cache = ApiCache::new(0.0);
        cache.insert("key1".to_string(), "hello".to_string());

        assert!(cache.get("key1").is_none());
    }

    #[test]
    fn test_cache_overwrite() {
        let mut cache = ApiCache::new(3600.0);
        cache.insert("k".to_string(), 1_u64);
        cache.insert("k".to_string(), 2_u64);

        assert_eq!(*cache.get("k").unwrap(), 2);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn test_evict_expired() {
        let mut cache = ApiCache::new(0.0); // everything expires immediately
        cache.insert("a".to_string(), 1);
        cache.insert("b".to_string(), 2);
        cache.insert("c".to_string(), 3);

        assert_eq!(cache.len(), 3);
        cache.evict_expired();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_evict_keeps_fresh() {
        let mut cache = ApiCache::new(3600.0); // long TTL
        cache.insert("fresh".to_string(), 99);

        cache.evict_expired();
        assert_eq!(cache.len(), 1);
        assert_eq!(*cache.get("fresh").unwrap(), 99);
    }

    #[test]
    fn test_clear() {
        let mut cache = ApiCache::new(3600.0);
        cache.insert("a".to_string(), 1);
        cache.insert("b".to_string(), 2);

        assert_eq!(cache.len(), 2);
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_len_and_is_empty() {
        let mut cache = ApiCache::<i32>::new(3600.0);
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);

        cache.insert("x".to_string(), 10);
        assert!(!cache.is_empty());
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn test_multiple_types() {
        // Verify the cache works with different concrete types.
        let mut str_cache = ApiCache::new(60.0);
        str_cache.insert("greeting".to_string(), "hello".to_string());
        assert_eq!(str_cache.get("greeting").unwrap(), "hello");

        let mut vec_cache = ApiCache::new(60.0);
        vec_cache.insert("nums".to_string(), vec![1, 2, 3]);
        assert_eq!(vec_cache.get("nums").unwrap(), &vec![1, 2, 3]);
    }
}
