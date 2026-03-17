//! Redis pub/sub bridge for event dispatch.
//!
//! Ported from `python/bridge.py`. Subscribes to Redis channels carrying
//! market data from the Rust data pipeline and dispatches messages to
//! registered handlers. Also publishes orders back to the execution engine.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use redis::AsyncCommands;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

/// Default channels the bridge subscribes to.
pub const CHANNEL_ORDERBOOK: &str = "polymarket:orderbook";
pub const CHANNEL_TRADES: &str = "polymarket:trades";
pub const CHANNEL_PRICES: &str = "polymarket:prices";
pub const CHANNEL_FILLS: &str = "polymarket:fills";

/// Channel for publishing orders to the execution engine.
pub const CHANNEL_ORDERS: &str = "bot:orders";
/// Channel for publishing cancel-all commands.
pub const CHANNEL_CANCEL_ALL: &str = "bot:cancel_all";

/// A handler function that processes a raw JSON string from a Redis channel.
pub type HandlerFn = Box<dyn Fn(String) + Send + Sync>;

/// Order payload published to Redis for the execution engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderPayload {
    pub id: String,
    pub market_id: String,
    pub side: String,
    pub price: String,
    pub quantity: String,
    pub order_type: String,
    pub strategy: String,
    pub timestamp: String,
}

/// Cancel-all payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CancelAllPayload {
    pub action: String,
}

// ---------------------------------------------------------------------------
// RedisBridge
// ---------------------------------------------------------------------------

/// Redis pub/sub bridge between the data pipeline and the bot.
///
/// Subscribes to configurable channels and dispatches messages to registered
/// handler closures. Also provides methods to publish orders and cancel-all
/// commands back to the execution engine.
pub struct RedisBridge {
    redis_url: String,
    client: redis::Client,
    handlers: Arc<RwLock<HashMap<String, Vec<HandlerFn>>>>,
}

impl RedisBridge {
    /// Create a new bridge targeting the given Redis URL.
    pub fn new(redis_url: &str) -> Result<Self> {
        let client = redis::Client::open(redis_url)
            .with_context(|| format!("failed to create Redis client for {}", redis_url))?;
        Ok(Self {
            redis_url: redis_url.to_string(),
            client,
            handlers: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Register a handler for a specific channel.
    ///
    /// Multiple handlers can be registered for the same channel.
    pub async fn on(&self, channel: &str, handler: impl Fn(String) + Send + Sync + 'static) {
        let mut handlers = self.handlers.write().await;
        handlers
            .entry(channel.to_string())
            .or_default()
            .push(Box::new(handler));
        debug!(channel = channel, "bridge.handler_registered");
    }

    /// Subscribe to the given channels and dispatch messages to handlers.
    ///
    /// Automatically reconnects with exponential backoff (up to 5 attempts)
    /// if the connection drops. Only returns when max retries are exhausted.
    pub async fn subscribe(&self, channels: &[String]) -> Result<()> {
        let max_retries = 5u32;
        let mut attempt = 0u32;

        loop {
            match self.subscribe_once(channels).await {
                Ok(()) => {
                    // Connection closed cleanly — reconnect
                    warn!("bridge.connection_closed, reconnecting");
                }
                Err(e) => {
                    warn!(error = %e, "bridge.connection_error");
                }
            }

            attempt += 1;
            if attempt > max_retries {
                return Err(anyhow::anyhow!(
                    "Redis bridge exhausted {} reconnect attempts",
                    max_retries
                ));
            }

            let delay = std::time::Duration::from_millis(1000 * 2u64.pow(attempt - 1));
            info!(
                attempt,
                max = max_retries,
                delay_ms = delay.as_millis() as u64,
                "bridge.reconnecting"
            );
            tokio::time::sleep(delay).await;

            // Reset attempts on successful reconnect
            if self.subscribe_once(channels).await.is_ok() {
                attempt = 0;
            }
        }
    }

    /// Single subscribe session — runs until disconnection.
    async fn subscribe_once(&self, channels: &[String]) -> Result<()> {
        let mut pubsub = self
            .client
            .get_async_pubsub()
            .await
            .context("failed to get Redis pubsub connection")?;

        for channel in channels {
            pubsub
                .subscribe(channel)
                .await
                .with_context(|| format!("failed to subscribe to {}", channel))?;
        }

        info!(channels = ?channels, "bridge.subscribed");

        use futures_util::StreamExt;
        let mut msg_stream = pubsub.on_message();

        while let Some(msg) = msg_stream.next().await {
            let channel: String = msg.get_channel_name().to_string();
            let payload: String = match msg.get_payload() {
                Ok(p) => p,
                Err(e) => {
                    warn!(error = %e, "bridge.payload_decode_error");
                    continue;
                }
            };

            let handlers = self.handlers.read().await;
            if let Some(channel_handlers) = handlers.get(&channel) {
                for handler in channel_handlers {
                    handler(payload.clone());
                }
            }
        }

        Ok(())
    }

    /// Publish an order to the execution engine via Redis.
    pub async fn publish_order(&self, order: &OrderPayload) -> Result<()> {
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .context("failed to get Redis connection for publish")?;

        let payload = serde_json::to_string(order).context("failed to serialize order")?;

        conn.publish::<_, _, ()>(CHANNEL_ORDERS, &payload)
            .await
            .context("failed to publish order to Redis")?;

        debug!(order_id = %order.id, "bridge.order_published");
        Ok(())
    }

    /// Publish a cancel-all command to the execution engine.
    pub async fn publish_cancel_all(&self) -> Result<()> {
        let mut conn = self
            .client
            .get_multiplexed_async_connection()
            .await
            .context("failed to get Redis connection for cancel_all")?;

        let payload = serde_json::to_string(&CancelAllPayload {
            action: "cancel_all".to_string(),
        })
        .context("failed to serialize cancel_all")?;

        conn.publish::<_, _, ()>(CHANNEL_CANCEL_ALL, &payload)
            .await
            .context("failed to publish cancel_all to Redis")?;

        info!("bridge.cancel_all_published");
        Ok(())
    }

    /// Get the Redis URL this bridge is configured for.
    pub fn redis_url(&self) -> &str {
        &self.redis_url
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channel_constants() {
        assert_eq!(CHANNEL_ORDERBOOK, "polymarket:orderbook");
        assert_eq!(CHANNEL_TRADES, "polymarket:trades");
        assert_eq!(CHANNEL_PRICES, "polymarket:prices");
        assert_eq!(CHANNEL_FILLS, "polymarket:fills");
        assert_eq!(CHANNEL_ORDERS, "bot:orders");
        assert_eq!(CHANNEL_CANCEL_ALL, "bot:cancel_all");
    }

    #[test]
    fn test_order_payload_serialization() {
        let order = OrderPayload {
            id: "uuid-123".to_string(),
            market_id: "mkt-1".to_string(),
            side: "buy".to_string(),
            price: "0.50".to_string(),
            quantity: "10".to_string(),
            order_type: "limit".to_string(),
            strategy: "sub_dollar".to_string(),
            timestamp: "2025-01-01T00:00:00Z".to_string(),
        };

        let json = serde_json::to_string(&order).unwrap();
        let back: OrderPayload = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, "uuid-123");
        assert_eq!(back.market_id, "mkt-1");
        assert_eq!(back.side, "buy");
        assert_eq!(back.price, "0.50");
    }

    #[test]
    fn test_cancel_all_payload_serialization() {
        let payload = CancelAllPayload {
            action: "cancel_all".to_string(),
        };
        let json = serde_json::to_string(&payload).unwrap();
        let back: CancelAllPayload = serde_json::from_str(&json).unwrap();
        assert_eq!(back.action, "cancel_all");
    }

    #[test]
    fn test_order_payload_deserialization() {
        let json = r#"{
            "id": "abc-123",
            "market_id": "mkt-2",
            "side": "sell",
            "price": "0.75",
            "quantity": "5",
            "order_type": "market",
            "strategy": "longshot_bias",
            "timestamp": "2025-06-15T12:00:00Z"
        }"#;
        let order: OrderPayload = serde_json::from_str(json).unwrap();
        assert_eq!(order.side, "sell");
        assert_eq!(order.strategy, "longshot_bias");
    }

    #[test]
    fn test_bridge_new_valid_url() {
        let bridge = RedisBridge::new("redis://127.0.0.1:6379");
        assert!(bridge.is_ok());
    }

    #[test]
    fn test_bridge_redis_url() {
        let bridge = RedisBridge::new("redis://localhost:6379").unwrap();
        assert_eq!(bridge.redis_url(), "redis://localhost:6379");
    }

    #[tokio::test]
    async fn test_register_handler() {
        let bridge = RedisBridge::new("redis://127.0.0.1:6379").unwrap();
        let received = Arc::new(std::sync::Mutex::new(Vec::new()));

        let rx = received.clone();
        bridge
            .on("test_channel", move |msg: String| {
                rx.lock().unwrap().push(msg);
            })
            .await;

        let handlers = bridge.handlers.read().await;
        assert!(handlers.contains_key("test_channel"));
        assert_eq!(handlers["test_channel"].len(), 1);
    }

    #[tokio::test]
    async fn test_register_multiple_handlers() {
        let bridge = RedisBridge::new("redis://127.0.0.1:6379").unwrap();

        bridge.on("channel_a", |_msg: String| {}).await;
        bridge.on("channel_a", |_msg: String| {}).await;
        bridge.on("channel_b", |_msg: String| {}).await;

        let handlers = bridge.handlers.read().await;
        assert_eq!(handlers["channel_a"].len(), 2);
        assert_eq!(handlers["channel_b"].len(), 1);
    }

    #[test]
    fn test_bridge_new_invalid_url() {
        // redis::Client::open accepts most strings, so test it doesn't panic
        let _ = RedisBridge::new("not-a-url");
    }

    #[test]
    fn test_order_payload_roundtrip() {
        let order = OrderPayload {
            id: "test-id".to_string(),
            market_id: "test-market".to_string(),
            side: "buy".to_string(),
            price: "0.65".to_string(),
            quantity: "25".to_string(),
            order_type: "limit".to_string(),
            strategy: "correlation".to_string(),
            timestamp: "2025-03-15T00:00:00Z".to_string(),
        };

        let serialized = serde_json::to_string(&order).unwrap();
        let deserialized: OrderPayload = serde_json::from_str(&serialized).unwrap();

        assert_eq!(order.id, deserialized.id);
        assert_eq!(order.market_id, deserialized.market_id);
        assert_eq!(order.side, deserialized.side);
        assert_eq!(order.price, deserialized.price);
        assert_eq!(order.quantity, deserialized.quantity);
        assert_eq!(order.strategy, deserialized.strategy);
    }
}
