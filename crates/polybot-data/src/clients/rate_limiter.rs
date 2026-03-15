//! Token-bucket rate limiter for API clients.
//!
//! Provides configurable rate limiting with burst capacity, using tokio for
//! async waiting when tokens are unavailable. Preset constructors are included
//! for the three Polymarket API tiers.

use std::time::Instant;

use tokio::sync::Mutex;

// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

/// Mutable state protected by the async mutex.
struct Bucket {
    tokens: f64,
    last_refill: Instant,
}

// ---------------------------------------------------------------------------
// Rate limiter
// ---------------------------------------------------------------------------

/// A token-bucket rate limiter.
///
/// Tokens are refilled continuously at `rate_per_sec` up to `burst` capacity.
/// Use [`acquire`](Self::acquire) to wait for a token or
/// [`try_acquire`](Self::try_acquire) for a non-blocking check.
pub struct RateLimiter {
    rate_per_sec: f64,
    burst: u32,
    bucket: Mutex<Bucket>,
}

impl RateLimiter {
    /// Create a new rate limiter.
    ///
    /// * `rate_per_sec` -- sustained token refill rate.
    /// * `burst` -- maximum number of tokens the bucket can hold.
    pub fn new(rate_per_sec: f64, burst: u32) -> Self {
        Self {
            rate_per_sec,
            burst,
            bucket: Mutex::new(Bucket {
                tokens: burst as f64,
                last_refill: Instant::now(),
            }),
        }
    }

    // ------------------------------------------------------------------
    // Preset constructors for Polymarket APIs
    // ------------------------------------------------------------------

    /// Polymarket CLOB API: 8 req/s, burst 15.
    pub fn clob() -> Self {
        Self::new(8.0, 15)
    }

    /// Gamma Markets API: 15 req/s, burst 30.
    pub fn gamma() -> Self {
        Self::new(15.0, 30)
    }

    /// Polymarket Data API: 10 req/s, burst 20.
    pub fn data_api() -> Self {
        Self::new(10.0, 20)
    }

    // ------------------------------------------------------------------
    // Token management
    // ------------------------------------------------------------------

    /// Refill tokens based on elapsed time. Returns the updated token count.
    fn refill(bucket: &mut Bucket, rate: f64, burst: u32) {
        let now = Instant::now();
        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            bucket.tokens = (bucket.tokens + elapsed * rate).min(burst as f64);
            bucket.last_refill = now;
        }
    }

    /// Wait until a token is available, then consume it.
    pub async fn acquire(&self) {
        loop {
            let wait_duration = {
                let mut bucket = self.bucket.lock().await;
                Self::refill(&mut bucket, self.rate_per_sec, self.burst);

                if bucket.tokens >= 1.0 {
                    bucket.tokens -= 1.0;
                    return;
                }

                // Calculate how long until the next token arrives.
                let deficit = 1.0 - bucket.tokens;
                std::time::Duration::from_secs_f64(deficit / self.rate_per_sec)
            };

            tokio::time::sleep(wait_duration).await;
        }
    }

    /// Try to consume a token without waiting.
    ///
    /// Returns `true` if a token was consumed, `false` if the bucket is empty.
    pub async fn try_acquire(&self) -> bool {
        let mut bucket = self.bucket.lock().await;
        Self::refill(&mut bucket, self.rate_per_sec, self.burst);

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_burst_capacity() {
        let limiter = RateLimiter::new(10.0, 5);

        // Should be able to acquire `burst` tokens immediately.
        for _ in 0..5 {
            assert!(limiter.try_acquire().await);
        }

        // Bucket should now be empty.
        assert!(!limiter.try_acquire().await);
    }

    #[tokio::test]
    async fn test_try_acquire_success() {
        let limiter = RateLimiter::new(10.0, 3);
        assert!(limiter.try_acquire().await);
    }

    #[tokio::test]
    async fn test_try_acquire_failure_when_empty() {
        let limiter = RateLimiter::new(1.0, 1);

        // Drain the single token.
        assert!(limiter.try_acquire().await);
        // Now should fail.
        assert!(!limiter.try_acquire().await);
    }

    #[tokio::test]
    async fn test_refill_after_time() {
        let limiter = RateLimiter::new(100.0, 5);

        // Drain all tokens.
        for _ in 0..5 {
            assert!(limiter.try_acquire().await);
        }
        assert!(!limiter.try_acquire().await);

        // Wait enough time for at least 1 token to refill (100/s = 10ms per token).
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        assert!(limiter.try_acquire().await);
    }

    #[tokio::test]
    async fn test_acquire_waits_for_token() {
        let limiter = RateLimiter::new(100.0, 1);

        // Drain the single token.
        limiter.acquire().await;

        // Acquire should wait and eventually succeed (high rate so fast refill).
        let start = Instant::now();
        limiter.acquire().await;
        let elapsed = start.elapsed();

        // Should have waited roughly 10ms (1 / 100 per sec).
        assert!(elapsed.as_millis() >= 5);
        assert!(elapsed.as_millis() < 200);
    }

    #[tokio::test]
    async fn test_preset_clob() {
        let limiter = RateLimiter::clob();
        assert!((limiter.rate_per_sec - 8.0).abs() < 1e-9);
        assert_eq!(limiter.burst, 15);

        // Should be able to burst 15 requests.
        for _ in 0..15 {
            assert!(limiter.try_acquire().await);
        }
        assert!(!limiter.try_acquire().await);
    }

    #[tokio::test]
    async fn test_preset_gamma() {
        let limiter = RateLimiter::gamma();
        assert!((limiter.rate_per_sec - 15.0).abs() < 1e-9);
        assert_eq!(limiter.burst, 30);
    }

    #[tokio::test]
    async fn test_preset_data_api() {
        let limiter = RateLimiter::data_api();
        assert!((limiter.rate_per_sec - 10.0).abs() < 1e-9);
        assert_eq!(limiter.burst, 20);
    }

    #[tokio::test]
    async fn test_tokens_capped_at_burst() {
        let limiter = RateLimiter::new(1000.0, 3);

        // Even after waiting, tokens should not exceed burst.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        // Can get 3 (burst) but not 4.
        for _ in 0..3 {
            assert!(limiter.try_acquire().await);
        }
        assert!(!limiter.try_acquire().await);
    }
}
