use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::{debug, error, info, warn};

use polybot_core::types::{Orderbook, OrderbookLevel};

const POLYMARKET_WS_URL: &str = "wss://ws-subscriptions-clob.polymarket.com/ws/market";

/// Maximum consecutive reconnection attempts before giving up.
const MAX_RECONNECT_ATTEMPTS: u32 = 10;

/// Base delay between reconnection attempts (doubles each attempt).
const RECONNECT_BASE_DELAY_MS: u64 = 1000;

// --- Wire-format types for Polymarket WebSocket messages ---

/// Subscription request sent to the Polymarket WebSocket.
#[derive(Debug, Serialize)]
struct SubscribeMessage {
    #[serde(rename = "type")]
    msg_type: String,
    channel: String,
    assets_id: String,
}

/// A price level received from the Polymarket WebSocket.
#[derive(Debug, Clone, Deserialize)]
pub struct WsLevel {
    pub price: String,
    pub size: String,
}

/// An orderbook snapshot or delta from the Polymarket WebSocket.
#[derive(Debug, Clone, Deserialize)]
pub struct WsOrderbookUpdate {
    pub market: Option<String>,
    pub asset_id: Option<String>,
    pub bids: Option<Vec<WsLevel>>,
    pub asks: Option<Vec<WsLevel>>,
    pub timestamp: Option<u64>,
}

/// A trade event from the Polymarket WebSocket.
#[derive(Debug, Clone, Deserialize)]
pub struct WsTradeUpdate {
    pub market: Option<String>,
    pub asset_id: Option<String>,
    pub side: Option<String>,
    pub price: Option<String>,
    pub size: Option<String>,
    pub timestamp: Option<u64>,
}

/// An order status update from the Polymarket WebSocket.
#[derive(Debug, Clone, Deserialize)]
pub struct WsOrderStatusUpdate {
    pub order_id: Option<String>,
    pub status: Option<String>,
    pub filled_qty: Option<String>,
    pub remaining_qty: Option<String>,
    pub price: Option<String>,
    pub timestamp: Option<u64>,
}

/// Top-level envelope for incoming Polymarket WebSocket messages.
#[derive(Debug, Clone, Deserialize)]
pub struct WsEnvelope {
    #[serde(rename = "type")]
    pub msg_type: Option<String>,
    pub channel: Option<String>,
    // Orderbook fields (flattened)
    pub market: Option<String>,
    pub asset_id: Option<String>,
    pub bids: Option<Vec<WsLevel>>,
    pub asks: Option<Vec<WsLevel>>,
    // Trade fields
    pub side: Option<String>,
    pub price: Option<String>,
    pub size: Option<String>,
    pub timestamp: Option<u64>,
    // Order status fields
    pub order_id: Option<String>,
    pub status: Option<String>,
    pub filled_qty: Option<String>,
    pub remaining_qty: Option<String>,
}

/// Parsed message variants from the Polymarket WebSocket.
#[derive(Debug, Clone)]
pub enum PolymarketMessage {
    OrderbookUpdate(WsOrderbookUpdate),
    TradeUpdate(WsTradeUpdate),
    OrderStatusUpdate(WsOrderStatusUpdate),
    Unknown(String),
}

/// WebSocket client for Polymarket's CLOB.
pub struct PolymarketWsClient {
    url: String,
    stream: Option<WebSocketStream<MaybeTlsStream<TcpStream>>>,
    /// Token IDs subscribed to (for auto-resubscribe on reconnect).
    subscribed_tokens: Vec<String>,
}

impl Default for PolymarketWsClient {
    fn default() -> Self {
        Self::new()
    }
}

impl PolymarketWsClient {
    /// Create a new client targeting the default Polymarket WebSocket endpoint.
    pub fn new() -> Self {
        Self {
            url: POLYMARKET_WS_URL.to_string(),
            stream: None,
            subscribed_tokens: Vec::new(),
        }
    }

    /// Create a client with a custom endpoint URL.
    pub fn with_url(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            stream: None,
            subscribed_tokens: Vec::new(),
        }
    }

    /// Establish the WebSocket connection.
    pub async fn connect(&mut self) -> Result<()> {
        info!(url = %self.url, "connecting to Polymarket WebSocket");
        let (ws_stream, _response) = connect_async(&self.url)
            .await
            .context("failed to connect to Polymarket WebSocket")?;
        self.stream = Some(ws_stream);
        info!("polymarket websocket connected");
        Ok(())
    }

    /// Establish the WebSocket connection with automatic retry and exponential backoff.
    pub async fn connect_with_retry(&mut self) -> Result<()> {
        let mut attempt = 0u32;
        loop {
            match self.connect().await {
                Ok(()) => return Ok(()),
                Err(e) => {
                    attempt += 1;
                    if attempt > MAX_RECONNECT_ATTEMPTS {
                        return Err(e).context(format!(
                            "failed to connect after {MAX_RECONNECT_ATTEMPTS} attempts"
                        ));
                    }
                    let delay =
                        (RECONNECT_BASE_DELAY_MS * 2u64.pow((attempt - 1).min(5))).min(30_000);
                    warn!(
                        attempt,
                        max = MAX_RECONNECT_ATTEMPTS,
                        delay_ms = delay,
                        error = %e,
                        "connection failed, retrying"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                }
            }
        }
    }

    /// Subscribe to order book updates for a given token (asset) ID.
    pub async fn subscribe_orderbook(&mut self, token_id: &str) -> Result<()> {
        let stream = self
            .stream
            .as_mut()
            .context("not connected -- call connect() first")?;

        let sub = SubscribeMessage {
            msg_type: "subscribe".to_string(),
            channel: "market".to_string(),
            assets_id: token_id.to_string(),
        };
        let payload = serde_json::to_string(&sub)?;
        info!(token_id, "subscribing to Polymarket orderbook");
        stream.send(Message::Text(payload.into())).await?;
        if !self.subscribed_tokens.contains(&token_id.to_string()) {
            self.subscribed_tokens.push(token_id.to_string());
        }
        Ok(())
    }

    /// Subscribe to user order status updates.
    pub async fn subscribe_user_orders(&mut self, api_key: &str) -> Result<()> {
        let stream = self.stream.as_mut().context("not connected")?;
        let sub = serde_json::json!({
            "type": "subscribe",
            "channel": "user",
            "auth": api_key,
        });
        let payload = serde_json::to_string(&sub)?;
        info!(channel = "user", "subscribing to user order updates");
        stream.send(Message::Text(payload.into())).await?;
        Ok(())
    }

    /// Read the next message from the WebSocket stream and parse it.
    pub async fn next_message(&mut self) -> Result<Option<PolymarketMessage>> {
        let stream = self
            .stream
            .as_mut()
            .context("not connected -- call connect() first")?;

        loop {
            match stream.next().await {
                Some(Ok(Message::Text(text))) => {
                    let text_str: &str = &text;
                    debug!(raw = text_str, "received polymarket message");
                    match serde_json::from_str::<WsEnvelope>(text_str) {
                        Ok(env) => return Ok(Some(Self::classify_message(env, text_str))),
                        Err(e) => {
                            warn!(error = %e, raw = text_str, "failed to parse polymarket message");
                            return Ok(Some(PolymarketMessage::Unknown(text.to_string())));
                        }
                    }
                }
                Some(Ok(Message::Ping(data))) => {
                    // Respond to pings to keep the connection alive.
                    stream.send(Message::Pong(data)).await?;
                }
                Some(Ok(Message::Pong(_))) => {
                    // Ignore pong frames.
                    continue;
                }
                Some(Ok(Message::Close(frame))) => {
                    info!(?frame, "polymarket websocket closed by server");
                    self.stream = None;
                    return Ok(None);
                }
                Some(Ok(_)) => {
                    // Binary or other frame types -- skip.
                    continue;
                }
                Some(Err(e)) => {
                    error!(error = %e, "polymarket websocket error");
                    self.stream = None;
                    return Err(e).context("polymarket websocket error");
                }
                None => {
                    info!("polymarket websocket stream ended");
                    self.stream = None;
                    return Ok(None);
                }
            }
        }
    }

    /// Read the next message with automatic reconnection on disconnect.
    ///
    /// If the connection drops, attempts to reconnect with exponential backoff
    /// and resubscribes to all previously subscribed tokens. Returns `Ok(None)`
    /// only if reconnection fails after all attempts.
    pub async fn next_message_with_reconnect(&mut self) -> Result<Option<PolymarketMessage>> {
        match self.next_message().await {
            Ok(Some(msg)) => Ok(Some(msg)),
            Ok(None) | Err(_) => {
                // Connection dropped — attempt reconnect
                warn!("polymarket websocket disconnected, attempting reconnect");
                match self.connect_with_retry().await {
                    Ok(()) => {
                        // Resubscribe to all tokens
                        let tokens = self.subscribed_tokens.clone();
                        for token_id in &tokens {
                            if let Err(e) = self.subscribe_orderbook(token_id).await {
                                warn!(token_id, error = %e, "failed to resubscribe after reconnect");
                            }
                        }
                        info!(
                            n_tokens = tokens.len(),
                            "polymarket websocket reconnected and resubscribed"
                        );
                        // Try reading the next message on the new connection
                        self.next_message().await
                    }
                    Err(e) => {
                        error!(error = %e, "polymarket websocket reconnect failed");
                        Ok(None)
                    }
                }
            }
        }
    }

    /// Classify an envelope into a typed message variant.
    fn classify_message(env: WsEnvelope, raw: &str) -> PolymarketMessage {
        // If we have bids or asks, treat it as an orderbook update.
        if env.bids.is_some() || env.asks.is_some() {
            return PolymarketMessage::OrderbookUpdate(WsOrderbookUpdate {
                market: env.market.clone(),
                asset_id: env.asset_id.clone(),
                bids: env.bids,
                asks: env.asks,
                timestamp: env.timestamp,
            });
        }
        // If we have price + size, treat it as a trade.
        if env.price.is_some() && env.size.is_some() {
            return PolymarketMessage::TradeUpdate(WsTradeUpdate {
                market: env.market,
                asset_id: env.asset_id,
                side: env.side,
                price: env.price,
                size: env.size,
                timestamp: env.timestamp,
            });
        }
        // If we have an order_id or an explicit order_status type, treat as order status.
        if env.order_id.is_some() || env.msg_type.as_deref() == Some("order_status") {
            return PolymarketMessage::OrderStatusUpdate(WsOrderStatusUpdate {
                order_id: env.order_id,
                status: env.status,
                filled_qty: env.filled_qty,
                remaining_qty: env.remaining_qty,
                price: env.price,
                timestamp: env.timestamp,
            });
        }
        PolymarketMessage::Unknown(raw.to_string())
    }

    /// Returns true if the underlying WebSocket is currently connected.
    pub fn is_connected(&self) -> bool {
        self.stream.is_some()
    }

    /// Disconnect from the WebSocket, if connected.
    pub async fn disconnect(&mut self) -> Result<()> {
        if let Some(mut stream) = self.stream.take() {
            stream.close(None).await?;
            info!("polymarket websocket disconnected");
        }
        Ok(())
    }
}

/// Convert a wire-format [`WsLevel`] vec into `OrderbookLevel` vec.
///
/// Returns `None` if any price or size string fails to parse as `Decimal`.
fn parse_levels(levels: &[WsLevel]) -> Option<Vec<OrderbookLevel>> {
    use rust_decimal::Decimal;
    use std::str::FromStr;

    levels
        .iter()
        .map(|l| {
            let price = Decimal::from_str(&l.price).ok()?;
            let quantity = Decimal::from_str(&l.size).ok()?;
            Some(OrderbookLevel { price, quantity })
        })
        .collect()
}

/// Convert a wire-format orderbook update into the core `Orderbook` type.
///
/// Returns `None` if parsing any price/quantity fails.
pub fn ws_orderbook_to_core(update: &WsOrderbookUpdate) -> Option<Orderbook> {
    use chrono::Utc;

    let market_id = update
        .asset_id
        .as_deref()
        .or(update.market.as_deref())
        .unwrap_or("unknown")
        .to_string();

    let bids = update
        .bids
        .as_deref()
        .map(parse_levels)
        .unwrap_or(Some(vec![]))?;
    let asks = update
        .asks
        .as_deref()
        .map(parse_levels)
        .unwrap_or(Some(vec![]))?;

    Some(Orderbook {
        market_id,
        bids,
        asks,
        timestamp: Utc::now(),
    })
}

// ---------------------------------------------------------------------------
// Local orderbook reconstruction
// ---------------------------------------------------------------------------

use std::collections::VecDeque;

/// Number of discrete price levels (0.01 to 0.99 inclusive).
const PRICE_LEVELS: usize = 99;

/// Stack-allocated local orderbook with 99 price levels (0.01 to 0.99).
/// Enables O(1) price lookups without heap allocation.
pub struct LocalOrderbook {
    /// Bid quantities at each price level (index 0 = price 0.01, index 98 = price 0.99)
    bids: [f64; PRICE_LEVELS],
    /// Ask quantities at each price level
    asks: [f64; PRICE_LEVELS],
    /// Timestamp of last update
    last_update: u64,
    /// Market/token ID
    token_id: String,
}

impl LocalOrderbook {
    /// Create a new orderbook initialized with zeros.
    pub fn new(token_id: String) -> Self {
        Self {
            bids: [0.0; PRICE_LEVELS],
            asks: [0.0; PRICE_LEVELS],
            last_update: 0,
            token_id,
        }
    }

    /// Convert a price (0.01..=0.99) to an array index (0..=98).
    /// Returns `None` if the price is out of range.
    pub fn price_to_index(price: f64) -> Option<usize> {
        // Round to nearest cent to avoid floating-point drift.
        let idx = (price * 100.0).round() as i64 - 1;
        if idx >= 0 && (idx as usize) < PRICE_LEVELS {
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Convert an array index (0..=98) back to a price.
    pub fn index_to_price(index: usize) -> f64 {
        (index as f64 + 1.0) / 100.0
    }

    /// Set bid quantity at the given price level.
    pub fn update_bid(&mut self, price: f64, quantity: f64) {
        if let Some(idx) = Self::price_to_index(price) {
            self.bids[idx] = quantity;
        }
    }

    /// Set ask quantity at the given price level.
    pub fn update_ask(&mut self, price: f64, quantity: f64) {
        if let Some(idx) = Self::price_to_index(price) {
            self.asks[idx] = quantity;
        }
    }

    /// Apply an orderbook delta: a set of (price, quantity) updates for both sides.
    pub fn apply_delta(&mut self, bids: &[(f64, f64)], asks: &[(f64, f64)]) {
        for &(price, qty) in bids {
            self.update_bid(price, qty);
        }
        for &(price, qty) in asks {
            self.update_ask(price, qty);
        }
    }

    /// Return the highest non-zero bid as (price, quantity), or `None`.
    pub fn best_bid(&self) -> Option<(f64, f64)> {
        for idx in (0..PRICE_LEVELS).rev() {
            if self.bids[idx] > 0.0 {
                return Some((Self::index_to_price(idx), self.bids[idx]));
            }
        }
        None
    }

    /// Return the lowest non-zero ask as (price, quantity), or `None`.
    pub fn best_ask(&self) -> Option<(f64, f64)> {
        for idx in 0..PRICE_LEVELS {
            if self.asks[idx] > 0.0 {
                return Some((Self::index_to_price(idx), self.asks[idx]));
            }
        }
        None
    }

    /// Mid-price: (best_bid + best_ask) / 2.
    pub fn mid_price(&self) -> Option<f64> {
        let (bid, _) = self.best_bid()?;
        let (ask, _) = self.best_ask()?;
        Some((bid + ask) / 2.0)
    }

    /// Spread: best_ask - best_bid.
    pub fn spread(&self) -> Option<f64> {
        let (bid, _) = self.best_bid()?;
        let (ask, _) = self.best_ask()?;
        Some(ask - bid)
    }

    /// Return (bid_qty, ask_qty) at the given price level.
    pub fn depth_at(&self, price: f64) -> (f64, f64) {
        match Self::price_to_index(price) {
            Some(idx) => (self.bids[idx], self.asks[idx]),
            None => (0.0, 0.0),
        }
    }

    /// Sum of the top N bid levels (by price, descending).
    pub fn total_bid_depth(&self, levels: usize) -> f64 {
        let mut total = 0.0;
        let mut count = 0;
        for idx in (0..PRICE_LEVELS).rev() {
            if self.bids[idx] > 0.0 {
                total += self.bids[idx];
                count += 1;
                if count >= levels {
                    break;
                }
            }
        }
        total
    }

    /// Sum of the top N ask levels (by price, ascending).
    pub fn total_ask_depth(&self, levels: usize) -> f64 {
        let mut total = 0.0;
        let mut count = 0;
        for idx in 0..PRICE_LEVELS {
            if self.asks[idx] > 0.0 {
                total += self.asks[idx];
                count += 1;
                if count >= levels {
                    break;
                }
            }
        }
        total
    }

    /// Reset all levels to zero.
    pub fn clear(&mut self) {
        self.bids = [0.0; PRICE_LEVELS];
        self.asks = [0.0; PRICE_LEVELS];
        self.last_update = 0;
    }

    /// Get the timestamp of the last update.
    pub fn last_update(&self) -> u64 {
        self.last_update
    }

    /// Set the timestamp of the last update.
    pub fn set_last_update(&mut self, ts: u64) {
        self.last_update = ts;
    }

    /// Get the token ID.
    pub fn token_id(&self) -> &str {
        &self.token_id
    }
}

// ---------------------------------------------------------------------------
// Reconnection buffer
// ---------------------------------------------------------------------------

/// Buffer for queuing messages during WebSocket reconnection.
/// Prevents data loss when the connection drops briefly.
pub struct ReconnectBuffer {
    buffer: VecDeque<String>,
    max_size: usize,
    dropped: u64,
}

impl ReconnectBuffer {
    /// Create a new buffer with the given maximum size (default 10,000).
    pub fn new(max_size: usize) -> Self {
        Self {
            buffer: VecDeque::with_capacity(max_size.min(1024)),
            max_size,
            dropped: 0,
        }
    }

    /// Push a message into the buffer. If full, drop the oldest message.
    pub fn push(&mut self, msg: String) {
        if self.buffer.len() >= self.max_size {
            self.buffer.pop_front();
            self.dropped += 1;
        }
        self.buffer.push_back(msg);
    }

    /// Drain all buffered messages and return them.
    pub fn drain(&mut self) -> Vec<String> {
        self.buffer.drain(..).collect()
    }

    /// Number of messages currently buffered.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Number of messages that were dropped due to buffer overflow.
    pub fn dropped_count(&self) -> u64 {
        self.dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // ========================================================================
    // WsEnvelope deserialization tests
    // ========================================================================

    #[test]
    fn test_parse_orderbook_snapshot_json() {
        let json = r#"{
            "type": "book",
            "channel": "market",
            "market": "0xcondition",
            "asset_id": "0xtoken123",
            "bids": [
                {"price": "0.55", "size": "100"},
                {"price": "0.54", "size": "200"}
            ],
            "asks": [
                {"price": "0.56", "size": "150"},
                {"price": "0.57", "size": "50"}
            ],
            "timestamp": 1700000000
        }"#;

        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        assert_eq!(env.msg_type.as_deref(), Some("book"));
        assert_eq!(env.channel.as_deref(), Some("market"));
        assert_eq!(env.asset_id.as_deref(), Some("0xtoken123"));
        assert!(env.bids.is_some());
        assert!(env.asks.is_some());

        let bids = env.bids.as_ref().unwrap();
        assert_eq!(bids.len(), 2);
        assert_eq!(bids[0].price, "0.55");
        assert_eq!(bids[0].size, "100");
        assert_eq!(bids[1].price, "0.54");
        assert_eq!(bids[1].size, "200");

        let asks = env.asks.as_ref().unwrap();
        assert_eq!(asks.len(), 2);
        assert_eq!(asks[0].price, "0.56");
        assert_eq!(asks[0].size, "150");
    }

    #[test]
    fn test_parse_trade_json() {
        let json = r#"{
            "type": "last_trade_price",
            "market": "0xcondition",
            "asset_id": "0xtoken123",
            "side": "BUY",
            "price": "0.62",
            "size": "75",
            "timestamp": 1700000001
        }"#;

        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        assert_eq!(env.msg_type.as_deref(), Some("last_trade_price"));
        assert_eq!(env.price.as_deref(), Some("0.62"));
        assert_eq!(env.size.as_deref(), Some("75"));
        assert_eq!(env.side.as_deref(), Some("BUY"));
    }

    #[test]
    fn test_parse_minimal_json() {
        let json = r#"{}"#;
        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        assert!(env.msg_type.is_none());
        assert!(env.bids.is_none());
        assert!(env.asks.is_none());
        assert!(env.price.is_none());
        assert!(env.size.is_none());
    }

    #[test]
    fn test_parse_empty_bids_and_asks() {
        let json = r#"{
            "bids": [],
            "asks": []
        }"#;

        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        assert_eq!(env.bids.as_ref().unwrap().len(), 0);
        assert_eq!(env.asks.as_ref().unwrap().len(), 0);
    }

    // ========================================================================
    // classify_message tests
    // ========================================================================

    #[test]
    fn test_classify_orderbook_with_bids_only() {
        let env = WsEnvelope {
            msg_type: Some("book".into()),
            channel: Some("market".into()),
            market: Some("0xm".into()),
            asset_id: Some("0xa".into()),
            bids: Some(vec![WsLevel {
                price: "0.50".into(),
                size: "100".into(),
            }]),
            asks: None,
            side: None,
            price: None,
            size: None,
            timestamp: Some(123),
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        match msg {
            PolymarketMessage::OrderbookUpdate(update) => {
                assert_eq!(update.asset_id.as_deref(), Some("0xa"));
                assert!(update.bids.is_some());
                assert!(update.asks.is_none());
            }
            _ => panic!("expected OrderbookUpdate"),
        }
    }

    #[test]
    fn test_classify_orderbook_with_asks_only() {
        let env = WsEnvelope {
            msg_type: None,
            channel: None,
            market: Some("0xm".into()),
            asset_id: None,
            bids: None,
            asks: Some(vec![]),
            side: None,
            price: None,
            size: None,
            timestamp: None,
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        match msg {
            PolymarketMessage::OrderbookUpdate(update) => {
                assert_eq!(update.market.as_deref(), Some("0xm"));
                assert!(update.asks.is_some());
            }
            _ => panic!("expected OrderbookUpdate"),
        }
    }

    #[test]
    fn test_classify_trade_update() {
        let env = WsEnvelope {
            msg_type: Some("last_trade_price".into()),
            channel: None,
            market: Some("0xm".into()),
            asset_id: Some("0xa".into()),
            bids: None,
            asks: None,
            side: Some("SELL".into()),
            price: Some("0.72".into()),
            size: Some("30".into()),
            timestamp: Some(999),
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "raw text");
        match msg {
            PolymarketMessage::TradeUpdate(trade) => {
                assert_eq!(trade.price.as_deref(), Some("0.72"));
                assert_eq!(trade.size.as_deref(), Some("30"));
                assert_eq!(trade.side.as_deref(), Some("SELL"));
                assert_eq!(trade.market.as_deref(), Some("0xm"));
            }
            _ => panic!("expected TradeUpdate"),
        }
    }

    #[test]
    fn test_classify_unknown_when_no_bids_asks_price_size() {
        let env = WsEnvelope {
            msg_type: Some("subscribe_ack".into()),
            channel: Some("market".into()),
            market: None,
            asset_id: None,
            bids: None,
            asks: None,
            side: None,
            price: None,
            size: None,
            timestamp: None,
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let raw = r#"{"type":"subscribe_ack"}"#;
        let msg = PolymarketWsClient::classify_message(env, raw);
        match msg {
            PolymarketMessage::Unknown(text) => {
                assert_eq!(text, raw);
            }
            _ => panic!("expected Unknown"),
        }
    }

    #[test]
    fn test_classify_trade_wins_over_unknown_when_price_and_size_present() {
        // price + size present but no bids/asks => trade
        let env = WsEnvelope {
            msg_type: None,
            channel: None,
            market: None,
            asset_id: None,
            bids: None,
            asks: None,
            side: None,
            price: Some("0.10".into()),
            size: Some("5".into()),
            timestamp: None,
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        assert!(matches!(msg, PolymarketMessage::TradeUpdate(_)));
    }

    #[test]
    fn test_classify_orderbook_wins_when_both_bids_and_price_present() {
        // bids/asks take priority over price/size in classification
        let env = WsEnvelope {
            msg_type: None,
            channel: None,
            market: None,
            asset_id: None,
            bids: Some(vec![]),
            asks: None,
            side: None,
            price: Some("0.50".into()),
            size: Some("10".into()),
            timestamp: None,
            order_id: None,
            status: None,
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        assert!(matches!(msg, PolymarketMessage::OrderbookUpdate(_)));
    }

    // ========================================================================
    // parse_levels tests
    // ========================================================================

    #[test]
    fn test_parse_levels_basic() {
        let levels = vec![
            WsLevel {
                price: "0.55".into(),
                size: "100".into(),
            },
            WsLevel {
                price: "0.60".into(),
                size: "200".into(),
            },
        ];

        let result = parse_levels(&levels).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].price, dec!(0.55));
        assert_eq!(result[0].quantity, dec!(100));
        assert_eq!(result[1].price, dec!(0.60));
        assert_eq!(result[1].quantity, dec!(200));
    }

    #[test]
    fn test_parse_levels_empty() {
        let levels: Vec<WsLevel> = vec![];
        let result = parse_levels(&levels).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_parse_levels_invalid_price_returns_none() {
        let levels = vec![WsLevel {
            price: "not_decimal".into(),
            size: "100".into(),
        }];

        assert!(parse_levels(&levels).is_none());
    }

    #[test]
    fn test_parse_levels_invalid_size_returns_none() {
        let levels = vec![WsLevel {
            price: "0.50".into(),
            size: "abc".into(),
        }];

        assert!(parse_levels(&levels).is_none());
    }

    #[test]
    fn test_parse_levels_zero_price() {
        let levels = vec![WsLevel {
            price: "0".into(),
            size: "100".into(),
        }];

        let result = parse_levels(&levels).unwrap();
        assert_eq!(result[0].price, dec!(0));
        assert_eq!(result[0].quantity, dec!(100));
    }

    #[test]
    fn test_parse_levels_zero_size() {
        let levels = vec![WsLevel {
            price: "0.50".into(),
            size: "0".into(),
        }];

        let result = parse_levels(&levels).unwrap();
        assert_eq!(result[0].quantity, dec!(0));
    }

    #[test]
    fn test_parse_levels_high_precision() {
        let levels = vec![WsLevel {
            price: "0.123456789".into(),
            size: "99999999.99".into(),
        }];

        let result = parse_levels(&levels).unwrap();
        assert_eq!(result[0].price, dec!(0.123456789));
        assert_eq!(result[0].quantity, dec!(99999999.99));
    }

    // ========================================================================
    // ws_orderbook_to_core tests
    // ========================================================================

    #[test]
    fn test_ws_orderbook_to_core_full() {
        let update = WsOrderbookUpdate {
            market: Some("0xcondition".into()),
            asset_id: Some("0xtoken".into()),
            bids: Some(vec![
                WsLevel {
                    price: "0.45".into(),
                    size: "500".into(),
                },
                WsLevel {
                    price: "0.44".into(),
                    size: "300".into(),
                },
            ]),
            asks: Some(vec![WsLevel {
                price: "0.46".into(),
                size: "400".into(),
            }]),
            timestamp: Some(1700000000),
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        // asset_id takes priority over market
        assert_eq!(ob.market_id, "0xtoken");
        assert_eq!(ob.bids.len(), 2);
        assert_eq!(ob.bids[0].price, dec!(0.45));
        assert_eq!(ob.bids[0].quantity, dec!(500));
        assert_eq!(ob.bids[1].price, dec!(0.44));
        assert_eq!(ob.asks.len(), 1);
        assert_eq!(ob.asks[0].price, dec!(0.46));
    }

    #[test]
    fn test_ws_orderbook_to_core_uses_market_if_no_asset_id() {
        let update = WsOrderbookUpdate {
            market: Some("0xfallback_market".into()),
            asset_id: None,
            bids: Some(vec![]),
            asks: Some(vec![]),
            timestamp: None,
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        assert_eq!(ob.market_id, "0xfallback_market");
    }

    #[test]
    fn test_ws_orderbook_to_core_defaults_to_unknown() {
        let update = WsOrderbookUpdate {
            market: None,
            asset_id: None,
            bids: Some(vec![]),
            asks: Some(vec![]),
            timestamp: None,
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        assert_eq!(ob.market_id, "unknown");
    }

    #[test]
    fn test_ws_orderbook_to_core_no_bids_defaults_empty() {
        let update = WsOrderbookUpdate {
            market: Some("0xm".into()),
            asset_id: None,
            bids: None,
            asks: Some(vec![WsLevel {
                price: "0.50".into(),
                size: "10".into(),
            }]),
            timestamp: None,
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        assert!(ob.bids.is_empty());
        assert_eq!(ob.asks.len(), 1);
    }

    #[test]
    fn test_ws_orderbook_to_core_no_asks_defaults_empty() {
        let update = WsOrderbookUpdate {
            market: Some("0xm".into()),
            asset_id: None,
            bids: Some(vec![WsLevel {
                price: "0.40".into(),
                size: "20".into(),
            }]),
            asks: None,
            timestamp: None,
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        assert_eq!(ob.bids.len(), 1);
        assert!(ob.asks.is_empty());
    }

    #[test]
    fn test_ws_orderbook_to_core_invalid_level_returns_none() {
        let update = WsOrderbookUpdate {
            market: Some("0xm".into()),
            asset_id: None,
            bids: Some(vec![WsLevel {
                price: "invalid".into(),
                size: "100".into(),
            }]),
            asks: Some(vec![]),
            timestamp: None,
        };

        assert!(ws_orderbook_to_core(&update).is_none());
    }

    #[test]
    fn test_ws_orderbook_to_core_invalid_ask_returns_none() {
        let update = WsOrderbookUpdate {
            market: Some("0xm".into()),
            asset_id: None,
            bids: Some(vec![]),
            asks: Some(vec![WsLevel {
                price: "0.50".into(),
                size: "not_a_number".into(),
            }]),
            timestamp: None,
        };

        assert!(ws_orderbook_to_core(&update).is_none());
    }

    #[test]
    fn test_ws_orderbook_to_core_empty_book() {
        let update = WsOrderbookUpdate {
            market: Some("0xm".into()),
            asset_id: None,
            bids: Some(vec![]),
            asks: Some(vec![]),
            timestamp: None,
        };

        let ob = ws_orderbook_to_core(&update).unwrap();
        assert!(ob.bids.is_empty());
        assert!(ob.asks.is_empty());
    }

    // ========================================================================
    // End-to-end: JSON -> classify -> core conversion
    // ========================================================================

    #[test]
    fn test_roundtrip_orderbook_json_to_core() {
        let json = r#"{
            "type": "book",
            "asset_id": "0xroundtrip",
            "bids": [{"price": "0.70", "size": "1000"}],
            "asks": [{"price": "0.71", "size": "800"}],
            "timestamp": 1700000000
        }"#;

        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        let msg = PolymarketWsClient::classify_message(env, json);

        match msg {
            PolymarketMessage::OrderbookUpdate(update) => {
                let ob = ws_orderbook_to_core(&update).unwrap();
                assert_eq!(ob.market_id, "0xroundtrip");
                assert_eq!(ob.bids.len(), 1);
                assert_eq!(ob.bids[0].price, dec!(0.70));
                assert_eq!(ob.bids[0].quantity, dec!(1000));
                assert_eq!(ob.asks.len(), 1);
                assert_eq!(ob.asks[0].price, dec!(0.71));
                assert_eq!(ob.asks[0].quantity, dec!(800));
            }
            _ => panic!("expected OrderbookUpdate"),
        }
    }

    // ========================================================================
    // Order status classification tests
    // ========================================================================

    #[test]
    fn test_classify_order_status_by_order_id() {
        let env = WsEnvelope {
            msg_type: None,
            channel: None,
            market: None,
            asset_id: None,
            bids: None,
            asks: None,
            side: None,
            price: Some("0.55".into()),
            size: None,
            timestamp: Some(1700000000),
            order_id: Some("order-abc-123".into()),
            status: Some("FILLED".into()),
            filled_qty: Some("10".into()),
            remaining_qty: Some("0".into()),
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        match msg {
            PolymarketMessage::OrderStatusUpdate(update) => {
                assert_eq!(update.order_id.as_deref(), Some("order-abc-123"));
                assert_eq!(update.status.as_deref(), Some("FILLED"));
                assert_eq!(update.filled_qty.as_deref(), Some("10"));
                assert_eq!(update.remaining_qty.as_deref(), Some("0"));
                assert_eq!(update.price.as_deref(), Some("0.55"));
            }
            _ => panic!("expected OrderStatusUpdate"),
        }
    }

    #[test]
    fn test_classify_order_status_by_msg_type() {
        let env = WsEnvelope {
            msg_type: Some("order_status".into()),
            channel: None,
            market: None,
            asset_id: None,
            bids: None,
            asks: None,
            side: None,
            price: None,
            size: None,
            timestamp: None,
            order_id: None,
            status: Some("CANCELLED".into()),
            filled_qty: None,
            remaining_qty: None,
        };

        let msg = PolymarketWsClient::classify_message(env, "{}");
        match msg {
            PolymarketMessage::OrderStatusUpdate(update) => {
                assert_eq!(update.status.as_deref(), Some("CANCELLED"));
                assert!(update.order_id.is_none());
            }
            _ => panic!("expected OrderStatusUpdate"),
        }
    }

    #[test]
    fn test_parse_order_status_json() {
        let json = r#"{
            "type": "order_status",
            "order_id": "xyz-789",
            "status": "PARTIAL_FILL",
            "filled_qty": "5",
            "remaining_qty": "15",
            "price": "0.42",
            "timestamp": 1700000002
        }"#;

        let env: WsEnvelope = serde_json::from_str(json).unwrap();
        assert_eq!(env.order_id.as_deref(), Some("xyz-789"));
        assert_eq!(env.status.as_deref(), Some("PARTIAL_FILL"));
        assert_eq!(env.filled_qty.as_deref(), Some("5"));
        assert_eq!(env.remaining_qty.as_deref(), Some("15"));

        let msg = PolymarketWsClient::classify_message(env, json);
        assert!(matches!(msg, PolymarketMessage::OrderStatusUpdate(_)));
    }

    // ====================================================================
    // LocalOrderbook tests
    // ====================================================================

    #[test]
    fn test_local_ob_new_is_empty() {
        let ob = LocalOrderbook::new("token-1".into());
        assert_eq!(ob.token_id(), "token-1");
        assert!(ob.best_bid().is_none());
        assert!(ob.best_ask().is_none());
        assert!(ob.mid_price().is_none());
        assert!(ob.spread().is_none());
    }

    #[test]
    fn test_local_ob_price_to_index_valid() {
        assert_eq!(LocalOrderbook::price_to_index(0.01), Some(0));
        assert_eq!(LocalOrderbook::price_to_index(0.50), Some(49));
        assert_eq!(LocalOrderbook::price_to_index(0.99), Some(98));
    }

    #[test]
    fn test_local_ob_price_to_index_out_of_range() {
        assert_eq!(LocalOrderbook::price_to_index(0.0), None);
        assert_eq!(LocalOrderbook::price_to_index(1.0), None);
        assert_eq!(LocalOrderbook::price_to_index(-0.5), None);
        assert_eq!(LocalOrderbook::price_to_index(1.5), None);
    }

    #[test]
    fn test_local_ob_index_to_price_roundtrip() {
        for i in 0..99 {
            let price = LocalOrderbook::index_to_price(i);
            let idx = LocalOrderbook::price_to_index(price).unwrap();
            assert_eq!(idx, i, "roundtrip failed for index {i}");
        }
    }

    #[test]
    fn test_local_ob_update_bid_and_ask() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.50, 100.0);
        ob.update_ask(0.55, 200.0);

        assert_eq!(ob.depth_at(0.50), (100.0, 0.0));
        assert_eq!(ob.depth_at(0.55), (0.0, 200.0));
    }

    #[test]
    fn test_local_ob_best_bid_ask() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.40, 10.0);
        ob.update_bid(0.45, 20.0);
        ob.update_ask(0.55, 30.0);
        ob.update_ask(0.60, 40.0);

        assert_eq!(ob.best_bid(), Some((0.45, 20.0)));
        assert_eq!(ob.best_ask(), Some((0.55, 30.0)));
    }

    #[test]
    fn test_local_ob_mid_price() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.40, 10.0);
        ob.update_ask(0.60, 10.0);

        let mid = ob.mid_price().unwrap();
        assert!((mid - 0.50).abs() < 1e-9);
    }

    #[test]
    fn test_local_ob_spread() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.48, 10.0);
        ob.update_ask(0.52, 10.0);

        let spread = ob.spread().unwrap();
        assert!((spread - 0.04).abs() < 1e-9);
    }

    #[test]
    fn test_local_ob_depth_at_empty() {
        let ob = LocalOrderbook::new("t".into());
        assert_eq!(ob.depth_at(0.50), (0.0, 0.0));
    }

    #[test]
    fn test_local_ob_depth_at_out_of_range() {
        let ob = LocalOrderbook::new("t".into());
        assert_eq!(ob.depth_at(0.0), (0.0, 0.0));
        assert_eq!(ob.depth_at(1.0), (0.0, 0.0));
    }

    #[test]
    fn test_local_ob_apply_delta() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.apply_delta(
            &[(0.45, 100.0), (0.44, 200.0)],
            &[(0.55, 150.0), (0.56, 50.0)],
        );

        assert_eq!(ob.best_bid(), Some((0.45, 100.0)));
        assert_eq!(ob.best_ask(), Some((0.55, 150.0)));
        assert_eq!(ob.depth_at(0.44), (200.0, 0.0));
        assert_eq!(ob.depth_at(0.56), (0.0, 50.0));
    }

    #[test]
    fn test_local_ob_apply_delta_overwrite() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.50, 100.0);
        // Delta sets quantity to zero — level removed.
        ob.apply_delta(&[(0.50, 0.0)], &[]);

        assert!(ob.best_bid().is_none());
    }

    #[test]
    fn test_local_ob_total_bid_depth() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.40, 100.0);
        ob.update_bid(0.45, 200.0);
        ob.update_bid(0.50, 300.0);

        // Top 2 bid levels (by price descending): 0.50=300 + 0.45=200 = 500
        assert!((ob.total_bid_depth(2) - 500.0).abs() < 1e-9);
        // All levels
        assert!((ob.total_bid_depth(10) - 600.0).abs() < 1e-9);
    }

    #[test]
    fn test_local_ob_total_ask_depth() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_ask(0.55, 100.0);
        ob.update_ask(0.60, 200.0);
        ob.update_ask(0.65, 300.0);

        // Top 2 ask levels (by price ascending): 0.55=100 + 0.60=200 = 300
        assert!((ob.total_ask_depth(2) - 300.0).abs() < 1e-9);
        // All levels
        assert!((ob.total_ask_depth(10) - 600.0).abs() < 1e-9);
    }

    #[test]
    fn test_local_ob_total_depth_empty() {
        let ob = LocalOrderbook::new("t".into());
        assert!((ob.total_bid_depth(5)).abs() < 1e-9);
        assert!((ob.total_ask_depth(5)).abs() < 1e-9);
    }

    #[test]
    fn test_local_ob_clear() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.50, 100.0);
        ob.update_ask(0.55, 200.0);
        ob.set_last_update(42);

        ob.clear();

        assert!(ob.best_bid().is_none());
        assert!(ob.best_ask().is_none());
        assert_eq!(ob.last_update(), 0);
    }

    #[test]
    fn test_local_ob_last_update() {
        let mut ob = LocalOrderbook::new("t".into());
        assert_eq!(ob.last_update(), 0);
        ob.set_last_update(12345);
        assert_eq!(ob.last_update(), 12345);
    }

    #[test]
    fn test_local_ob_update_out_of_range_ignored() {
        let mut ob = LocalOrderbook::new("t".into());
        // These should be silently ignored, not panic.
        ob.update_bid(0.0, 100.0);
        ob.update_ask(1.0, 100.0);
        ob.update_bid(-0.5, 100.0);
        ob.update_ask(2.0, 100.0);
        assert!(ob.best_bid().is_none());
        assert!(ob.best_ask().is_none());
    }

    #[test]
    fn test_local_ob_single_level_spread_zero() {
        let mut ob = LocalOrderbook::new("t".into());
        ob.update_bid(0.50, 10.0);
        ob.update_ask(0.50, 10.0);
        let spread = ob.spread().unwrap();
        assert!((spread).abs() < 1e-9);
    }

    // ====================================================================
    // ReconnectBuffer tests
    // ====================================================================

    #[test]
    fn test_reconnect_buffer_new_is_empty() {
        let buf = ReconnectBuffer::new(100);
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.dropped_count(), 0);
    }

    #[test]
    fn test_reconnect_buffer_push_and_drain() {
        let mut buf = ReconnectBuffer::new(10);
        buf.push("a".into());
        buf.push("b".into());
        buf.push("c".into());

        assert_eq!(buf.len(), 3);
        assert!(!buf.is_empty());

        let msgs = buf.drain();
        assert_eq!(msgs, vec!["a", "b", "c"]);
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
    }

    #[test]
    fn test_reconnect_buffer_drops_oldest_on_overflow() {
        let mut buf = ReconnectBuffer::new(3);
        buf.push("1".into());
        buf.push("2".into());
        buf.push("3".into());
        // Buffer is now full; pushing another should drop "1".
        buf.push("4".into());

        assert_eq!(buf.len(), 3);
        assert_eq!(buf.dropped_count(), 1);

        let msgs = buf.drain();
        assert_eq!(msgs, vec!["2", "3", "4"]);
    }

    #[test]
    fn test_reconnect_buffer_dropped_count_accumulates() {
        let mut buf = ReconnectBuffer::new(1);
        buf.push("a".into());
        buf.push("b".into());
        buf.push("c".into());

        assert_eq!(buf.len(), 1);
        assert_eq!(buf.dropped_count(), 2);

        let msgs = buf.drain();
        assert_eq!(msgs, vec!["c"]);
    }

    #[test]
    fn test_reconnect_buffer_drain_then_reuse() {
        let mut buf = ReconnectBuffer::new(5);
        buf.push("x".into());
        let _ = buf.drain();
        assert!(buf.is_empty());

        buf.push("y".into());
        assert_eq!(buf.len(), 1);
        assert_eq!(buf.drain(), vec!["y"]);
    }
}
