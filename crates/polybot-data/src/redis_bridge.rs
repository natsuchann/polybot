//! Redis pub/sub bridge -- publishes market data for Python consumers.

use anyhow::Result;
use redis::AsyncCommands;
use serde::Serialize;
use tracing::{info, warn};

/// Redis channel names matching the Python bridge expectations.
pub mod channels {
    pub const ORDERBOOK: &str = "polybot:orderbook";
    pub const TRADES: &str = "polybot:trades";
    pub const PRICES: &str = "polybot:prices";
    pub const BINANCE: &str = "polybot:binance";
    pub const ORDERS: &str = "polybot:orders";
}

/// Publishes market data to Redis for Python strategy consumers.
pub struct RedisPublisher {
    #[allow(dead_code)]
    client: redis::Client,
    conn: redis::aio::MultiplexedConnection,
}

impl RedisPublisher {
    pub async fn new(redis_url: &str) -> Result<Self> {
        let client = redis::Client::open(redis_url)?;
        let conn = client.get_multiplexed_async_connection().await?;
        info!("Redis publisher connected to {}", redis_url);
        Ok(Self { client, conn })
    }

    /// Publish a serializable message to a channel.
    pub async fn publish<T: Serialize>(&mut self, channel: &str, data: &T) -> Result<()> {
        let payload = serde_json::to_string(data)?;
        self.conn.publish::<_, _, ()>(channel, &payload).await?;
        Ok(())
    }

    /// Publish orderbook update.
    pub async fn publish_orderbook(&mut self, data: &impl Serialize) -> Result<()> {
        self.publish(channels::ORDERBOOK, data).await
    }

    /// Publish trade.
    pub async fn publish_trade(&mut self, data: &impl Serialize) -> Result<()> {
        self.publish(channels::TRADES, data).await
    }

    /// Publish price update.
    pub async fn publish_price(&mut self, data: &impl Serialize) -> Result<()> {
        self.publish(channels::PRICES, data).await
    }

    /// Publish Binance ticker update.
    pub async fn publish_binance(&mut self, data: &impl Serialize) -> Result<()> {
        self.publish(channels::BINANCE, data).await
    }
}

/// Subscribes to the orders channel to receive trading decisions from Python.
pub struct OrderSubscriber {
    pubsub: redis::aio::PubSub,
}

impl OrderSubscriber {
    pub async fn new(redis_url: &str) -> Result<Self> {
        let client = redis::Client::open(redis_url)?;
        let mut pubsub = client.get_async_pubsub().await?;
        pubsub.subscribe(channels::ORDERS).await?;
        info!("Redis order subscriber connected");
        Ok(Self { pubsub })
    }

    /// Wait for the next order message from Python.
    pub async fn next_order(&mut self) -> Result<String> {
        use futures_util::StreamExt;
        let msg = self.pubsub.on_message().next().await;
        match msg {
            Some(msg) => {
                let payload: String = msg.get_payload()?;
                Ok(payload)
            }
            None => {
                warn!("Redis subscription stream ended");
                anyhow::bail!("Subscription stream ended")
            }
        }
    }
}
