pub mod cache;
pub mod rate_limiter;

pub use cache::ApiCache;
pub use rate_limiter::RateLimiter;

pub mod fred_client;
pub mod gamma_api;
pub mod kalshi_client;
pub mod news_feed;
pub mod polymarket_api;
pub mod subgraph_client;

pub use fred_client::{FREDClient, FREDObservation, FREDSeries};
pub use gamma_api::GammaClient;
pub use kalshi_client::{KalshiClient, KalshiMarket, KalshiTrade};
pub use news_feed::NewsFeedAggregator;
pub use polymarket_api::PolymarketClient;
pub use subgraph_client::SubgraphClient;
