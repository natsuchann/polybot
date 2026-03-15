//! RSS-based news feed aggregator with caching and rate limiting.
//!
//! Aggregates news items from multiple RSS feeds, provides keyword
//! extraction, and scores relevance against market questions.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Minimum seconds between fetches of the same feed (rate limiting).
const MIN_FETCH_INTERVAL_SECS: f64 = 60.0;

/// Default cache TTL in seconds.
const DEFAULT_CACHE_TTL_SECS: f64 = 300.0;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Configuration for a single RSS feed source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedSource {
    pub name: String,
    pub url: String,
    pub category: String,
}

/// A single news item parsed from an RSS feed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsItem {
    pub title: String,
    pub summary: String,
    pub url: String,
    pub source: String,
    pub published: DateTime<Utc>,
    pub relevance_score: f64,
}

/// A simplified market reference for relevance scoring.
#[derive(Debug, Clone)]
pub struct MarketRef {
    pub question: String,
}

// ---------------------------------------------------------------------------
// Stop words and keyword extraction
// ---------------------------------------------------------------------------

/// Common English stop words to filter out during keyword extraction.
const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "shall", "can", "to",
    "of", "in", "for", "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over", "under", "again",
    "further", "then", "once", "and", "but", "or", "nor", "not", "so", "yet", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "only", "own", "same", "than", "too",
    "very", "just", "because", "about", "this", "that", "these", "those", "it", "its", "he", "she",
    "they", "them", "his", "her", "their", "what", "which", "who", "whom", "when", "where", "why",
    "how", "all", "if",
];

/// Extract meaningful keywords from text, filtering common stop words.
pub fn extract_keywords(text: &str) -> HashSet<String> {
    let stop: HashSet<&str> = STOP_WORDS.iter().copied().collect();
    text.to_lowercase()
        .split_whitespace()
        .filter(|w| w.len() > 2 && !stop.contains(w))
        .map(|w| w.to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// Default feeds
// ---------------------------------------------------------------------------

/// Return the default feed sources (Reuters + AP).
pub fn default_feeds() -> Vec<FeedSource> {
    vec![
        FeedSource {
            name: "Reuters Top News".to_string(),
            url: "https://feeds.reuters.com/reuters/topNews".to_string(),
            category: "general".to_string(),
        },
        FeedSource {
            name: "Reuters Business".to_string(),
            url: "https://feeds.reuters.com/reuters/businessNews".to_string(),
            category: "business".to_string(),
        },
        FeedSource {
            name: "AP Top News".to_string(),
            url: "https://rss.app/feeds/v1.1/ts4Gzy6xdLhSvj3p.xml".to_string(),
            category: "general".to_string(),
        },
        FeedSource {
            name: "Reuters Politics".to_string(),
            url: "https://feeds.reuters.com/Reuters/PoliticsNews".to_string(),
            category: "politics".to_string(),
        },
    ]
}

// ---------------------------------------------------------------------------
// RSS parsing
// ---------------------------------------------------------------------------

/// Parse a single RSS feed URL synchronously using `feed-rs`.
fn parse_feed(url: &str, source: &str) -> Vec<NewsItem> {
    let resp: reqwest::blocking::Response = match reqwest::blocking::get(url) {
        Ok(r) => r,
        Err(e) => {
            warn!(%url, error = %e, "news_feed.fetch_error");
            return Vec::new();
        }
    };
    let body = match resp.bytes() {
        Ok(b) => b,
        Err(e) => {
            warn!(%url, error = %e, "news_feed.fetch_error");
            return Vec::new();
        }
    };

    let feed = match feed_rs::parser::parse(&body[..]) {
        Ok(f) => f,
        Err(e) => {
            warn!(%url, error = %e, "news_feed.parse_error");
            return Vec::new();
        }
    };

    feed.entries
        .iter()
        .take(50)
        .map(|entry| {
            let published = entry.published.or(entry.updated).unwrap_or_else(Utc::now);

            let title = entry
                .title
                .as_ref()
                .map(|t| t.content.clone())
                .unwrap_or_default();

            let summary = entry
                .summary
                .as_ref()
                .map(|s| s.content.clone())
                .unwrap_or_default();

            let link = entry
                .links
                .first()
                .map(|l| l.href.clone())
                .unwrap_or_default();

            NewsItem {
                title,
                summary,
                url: link,
                source: source.to_string(),
                published,
                relevance_score: 0.0,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Aggregator
// ---------------------------------------------------------------------------

/// Aggregates news items from multiple RSS feeds.
///
/// Features:
/// - Category-based filtering
/// - In-memory cache with configurable TTL
/// - Rate-limited fetching (min interval between requests to same feed)
/// - Keyword extraction and relevance scoring against markets
pub struct NewsFeedAggregator {
    feeds: Vec<FeedSource>,
    cache_ttl_secs: f64,
    min_fetch_interval_secs: f64,
    cache: Vec<NewsItem>,
    cache_time: Option<Instant>,
    last_fetch: HashMap<String, Instant>,
}

impl NewsFeedAggregator {
    /// Create a new aggregator with the given feeds (or defaults).
    pub fn new(
        feeds: Option<Vec<FeedSource>>,
        cache_ttl_secs: Option<f64>,
        min_fetch_interval_secs: Option<f64>,
    ) -> Self {
        Self {
            feeds: feeds.unwrap_or_else(default_feeds),
            cache_ttl_secs: cache_ttl_secs.unwrap_or(DEFAULT_CACHE_TTL_SECS),
            min_fetch_interval_secs: min_fetch_interval_secs.unwrap_or(MIN_FETCH_INTERVAL_SECS),
            cache: Vec::new(),
            cache_time: None,
            last_fetch: HashMap::new(),
        }
    }

    /// Check whether the cache is still valid.
    fn is_cache_valid(&self) -> bool {
        if self.cache.is_empty() {
            return false;
        }
        match self.cache_time {
            Some(t) => t.elapsed().as_secs_f64() < self.cache_ttl_secs,
            None => false,
        }
    }

    /// Check whether enough time has elapsed to fetch a given feed.
    fn should_fetch_feed(&self, feed_url: &str) -> bool {
        match self.last_fetch.get(feed_url) {
            Some(t) => t.elapsed().as_secs_f64() >= self.min_fetch_interval_secs,
            None => true,
        }
    }

    /// Fetch latest items from configured feeds, optionally filtered by category.
    ///
    /// Results are cached; repeated calls within the cache TTL return cached items.
    pub async fn fetch_latest(&mut self, categories: Option<&[String]>) -> Result<Vec<NewsItem>> {
        if self.is_cache_valid() {
            let items = if let Some(cats) = categories {
                filter_by_category(&self.cache, cats)
            } else {
                self.cache.clone()
            };
            return Ok(items);
        }

        let selected_feeds = if let Some(cats) = categories {
            let cat_set: HashSet<String> = cats.iter().map(|c| c.to_lowercase()).collect();
            let filtered: Vec<_> = self
                .feeds
                .iter()
                .filter(|f| cat_set.contains(&f.category.to_lowercase()))
                .cloned()
                .collect();
            if filtered.is_empty() {
                self.feeds.clone()
            } else {
                filtered
            }
        } else {
            self.feeds.clone()
        };

        // Rate-limit: only fetch feeds that haven't been fetched recently
        let to_fetch: Vec<_> = selected_feeds
            .iter()
            .filter(|f| self.should_fetch_feed(&f.url))
            .cloned()
            .collect();

        // Fetch in a blocking task for each feed
        let mut all_items: Vec<NewsItem> = Vec::new();
        let now = Instant::now();

        for feed in &to_fetch {
            let url = feed.url.clone();
            let name = feed.name.clone();
            let items = tokio::task::spawn_blocking(move || parse_feed(&url, &name))
                .await
                .unwrap_or_default();
            self.last_fetch.insert(feed.url.clone(), now);
            all_items.extend(items);
        }

        // Merge with cached items from feeds we didn't re-fetch
        if !self.cache.is_empty() && to_fetch.len() != selected_feeds.len() {
            let fetched_sources: HashSet<String> =
                to_fetch.iter().map(|f| f.name.clone()).collect();
            for item in &self.cache {
                if !fetched_sources.contains(&item.source) {
                    all_items.push(item.clone());
                }
            }
        }

        // Sort by published date descending
        all_items.sort_by(|a, b| b.published.cmp(&a.published));

        // Update cache
        self.cache = all_items.clone();
        self.cache_time = Some(now);

        info!(total = all_items.len(), "news_feed.fetched");

        if let Some(cats) = categories {
            Ok(filter_by_category(&all_items, cats))
        } else {
            Ok(all_items)
        }
    }

    /// Filter cached items by keyword relevance to a market question.
    ///
    /// Requires a prior call to `fetch_latest` to populate the cache.
    pub fn get_relevant(&self, market: &MarketRef) -> Vec<NewsItem> {
        score_items(&self.cache, market)
    }

    /// Score and return top relevant items from the given list.
    pub fn score_relevance(&self, items: &[NewsItem], market: &MarketRef) -> Vec<NewsItem> {
        score_items(items, market)
    }
}

// ---------------------------------------------------------------------------
// Scoring helpers
// ---------------------------------------------------------------------------

/// Score items against a market question and return top relevant ones.
fn score_items(items: &[NewsItem], market: &MarketRef) -> Vec<NewsItem> {
    let tokens = extract_keywords(&market.question);
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut scored: Vec<NewsItem> = Vec::new();
    for item in items {
        let combined = format!("{} {}", item.title, item.summary).to_lowercase();
        let overlap: usize = tokens
            .iter()
            .filter(|t| combined.contains(t.as_str()))
            .count();
        if overlap >= 2 {
            let mut item_clone = item.clone();
            item_clone.relevance_score = overlap as f64 / tokens.len().max(1) as f64;
            scored.push(item_clone);
        }
    }

    scored.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(20);
    scored
}

/// Filter items by source category (matching feed name keywords).
fn filter_by_category(items: &[NewsItem], categories: &[String]) -> Vec<NewsItem> {
    let cat_lower: HashSet<String> = categories.iter().map(|c| c.to_lowercase()).collect();
    items
        .iter()
        .filter(|item| {
            let source_lower = item.source.to_lowercase();
            cat_lower.iter().any(|c| source_lower.contains(c.as_str()))
        })
        .cloned()
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_keywords_basic() {
        let kw = extract_keywords("The quick brown fox jumps over the lazy dog");
        assert!(kw.contains("quick"));
        assert!(kw.contains("brown"));
        assert!(kw.contains("fox"));
        assert!(kw.contains("jumps"));
        assert!(kw.contains("lazy"));
        assert!(kw.contains("dog"));
        // Stop words removed
        assert!(!kw.contains("the"));
        assert!(!kw.contains("over"));
    }

    #[test]
    fn test_extract_keywords_empty() {
        let kw = extract_keywords("");
        assert!(kw.is_empty());
    }

    #[test]
    fn test_extract_keywords_only_stop_words() {
        let kw = extract_keywords("the a an is are was to of in for on");
        assert!(kw.is_empty());
    }

    #[test]
    fn test_extract_keywords_short_words_filtered() {
        let kw = extract_keywords("I am a he on it");
        assert!(kw.is_empty());
    }

    #[test]
    fn test_default_feeds_count() {
        let feeds = default_feeds();
        assert_eq!(feeds.len(), 4);
    }

    #[test]
    fn test_default_feeds_categories() {
        let feeds = default_feeds();
        let categories: HashSet<String> = feeds.iter().map(|f| f.category.clone()).collect();
        assert!(categories.contains("general"));
        assert!(categories.contains("business"));
        assert!(categories.contains("politics"));
    }

    #[test]
    fn test_news_item_serialization() {
        let item = NewsItem {
            title: "Breaking News".to_string(),
            summary: "Something happened".to_string(),
            url: "https://example.com/news".to_string(),
            source: "Reuters".to_string(),
            published: Utc::now(),
            relevance_score: 0.75,
        };
        let json_str = serde_json::to_string(&item).unwrap();
        let deserialized: NewsItem = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.title, "Breaking News");
        assert!((deserialized.relevance_score - 0.75).abs() < 1e-9);
    }

    #[test]
    fn test_score_items_relevant() {
        let items = vec![
            NewsItem {
                title: "Bitcoin price surges past records".to_string(),
                summary: "Bitcoin crypto market rally continues".to_string(),
                url: "".to_string(),
                source: "Test".to_string(),
                published: Utc::now(),
                relevance_score: 0.0,
            },
            NewsItem {
                title: "Weather forecast sunny".to_string(),
                summary: "Weather remains pleasant in the region".to_string(),
                url: "".to_string(),
                source: "Test".to_string(),
                published: Utc::now(),
                relevance_score: 0.0,
            },
        ];

        let market = MarketRef {
            question: "Will Bitcoin price reach 100k in crypto market?".to_string(),
        };

        let results = score_items(&items, &market);
        assert_eq!(results.len(), 1);
        assert!(results[0].title.contains("Bitcoin"));
        assert!(results[0].relevance_score > 0.0);
    }

    #[test]
    fn test_score_items_no_match() {
        let items = vec![NewsItem {
            title: "Weather forecast".to_string(),
            summary: "Sunny skies ahead".to_string(),
            url: "".to_string(),
            source: "Test".to_string(),
            published: Utc::now(),
            relevance_score: 0.0,
        }];

        let market = MarketRef {
            question: "Will Bitcoin reach 100k?".to_string(),
        };

        let results = score_items(&items, &market);
        assert!(results.is_empty());
    }

    #[test]
    fn test_score_items_empty_question() {
        let items = vec![NewsItem {
            title: "News".to_string(),
            summary: "Something".to_string(),
            url: "".to_string(),
            source: "Test".to_string(),
            published: Utc::now(),
            relevance_score: 0.0,
        }];

        let market = MarketRef {
            question: "".to_string(),
        };

        let results = score_items(&items, &market);
        assert!(results.is_empty());
    }

    #[test]
    fn test_filter_by_category() {
        let items = vec![
            NewsItem {
                title: "A".to_string(),
                summary: "".to_string(),
                url: "".to_string(),
                source: "Reuters Business".to_string(),
                published: Utc::now(),
                relevance_score: 0.0,
            },
            NewsItem {
                title: "B".to_string(),
                summary: "".to_string(),
                url: "".to_string(),
                source: "Reuters Politics".to_string(),
                published: Utc::now(),
                relevance_score: 0.0,
            },
        ];

        let cats = vec!["business".to_string()];
        let filtered = filter_by_category(&items, &cats);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].title, "A");
    }

    #[test]
    fn test_filter_by_category_no_match() {
        let items = vec![NewsItem {
            title: "A".to_string(),
            summary: "".to_string(),
            url: "".to_string(),
            source: "Reuters Business".to_string(),
            published: Utc::now(),
            relevance_score: 0.0,
        }];

        let cats = vec!["sports".to_string()];
        let filtered = filter_by_category(&items, &cats);
        assert!(filtered.is_empty());
    }

    #[test]
    fn test_aggregator_creation_defaults() {
        let agg = NewsFeedAggregator::new(None, None, None);
        assert_eq!(agg.feeds.len(), 4);
        assert!((agg.cache_ttl_secs - 300.0).abs() < 1e-9);
        assert!((agg.min_fetch_interval_secs - 60.0).abs() < 1e-9);
        assert!(agg.cache.is_empty());
    }

    #[test]
    fn test_aggregator_creation_custom() {
        let feeds = vec![FeedSource {
            name: "Custom".to_string(),
            url: "https://example.com/rss".to_string(),
            category: "test".to_string(),
        }];
        let agg = NewsFeedAggregator::new(Some(feeds), Some(60.0), Some(10.0));
        assert_eq!(agg.feeds.len(), 1);
        assert!((agg.cache_ttl_secs - 60.0).abs() < 1e-9);
        assert!((agg.min_fetch_interval_secs - 10.0).abs() < 1e-9);
    }

    #[test]
    fn test_cache_initially_invalid() {
        let agg = NewsFeedAggregator::new(None, None, None);
        assert!(!agg.is_cache_valid());
    }

    #[test]
    fn test_should_fetch_feed_first_time() {
        let agg = NewsFeedAggregator::new(None, None, None);
        assert!(agg.should_fetch_feed("https://example.com"));
    }

    #[test]
    fn test_score_items_truncated_to_20() {
        let mut items = Vec::new();
        for i in 0..30 {
            items.push(NewsItem {
                title: format!("Bitcoin cryptocurrency market trading update {}", i),
                summary: "Bitcoin crypto market rally trading volume update".to_string(),
                url: "".to_string(),
                source: "Test".to_string(),
                published: Utc::now(),
                relevance_score: 0.0,
            });
        }

        let market = MarketRef {
            question: "Will Bitcoin cryptocurrency market trading reach new highs?".to_string(),
        };

        let results = score_items(&items, &market);
        assert!(results.len() <= 20);
    }

    #[test]
    fn test_feed_source_serialization() {
        let feed = FeedSource {
            name: "Test Feed".to_string(),
            url: "https://example.com/rss".to_string(),
            category: "test".to_string(),
        };
        let json_str = serde_json::to_string(&feed).unwrap();
        let deserialized: FeedSource = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.name, "Test Feed");
    }
}
