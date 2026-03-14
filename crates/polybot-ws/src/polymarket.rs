use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::{debug, error, info, warn};

use polybot_core::types::{Orderbook, OrderbookLevel, Trade};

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
}

/// Parsed message variants from the Polymarket WebSocket.
#[derive(Debug, Clone)]
pub enum PolymarketMessage {
    OrderbookUpdate(WsOrderbookUpdate),
    TradeUpdate(WsTradeUpdate),
    Unknown(String),
}

/// WebSocket client for Polymarket's CLOB.
pub struct PolymarketWsClient {
    url: String,
    stream: Option<WebSocketStream<MaybeTlsStream<TcpStream>>>,
}

impl PolymarketWsClient {
    /// Create a new client targeting the default Polymarket WebSocket endpoint.
    pub fn new() -> Self {
        Self {
            url: POLYMARKET_WS_URL.to_string(),
            stream: None,
        }
    }

    /// Create a client with a custom endpoint URL.
    pub fn with_url(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            stream: None,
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
                    let delay = RECONNECT_BASE_DELAY_MS * 2u64.pow(attempt - 1);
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

/// Convert a wire-format orderbook update into the core `Orderbook` type.
///
/// Returns `None` if parsing any price/quantity fails.
pub fn ws_orderbook_to_core(update: &WsOrderbookUpdate) -> Option<Orderbook> {
    use chrono::Utc;
    use rust_decimal::Decimal;
    use std::str::FromStr;

    let market_id = update
        .asset_id
        .as_deref()
        .or(update.market.as_deref())
        .unwrap_or("unknown")
        .to_string();

    let parse_levels = |levels: &[WsLevel]| -> Option<Vec<OrderbookLevel>> {
        levels
            .iter()
            .map(|l| {
                let price = Decimal::from_str(&l.price).ok()?;
                let quantity = Decimal::from_str(&l.size).ok()?;
                Some(OrderbookLevel { price, quantity })
            })
            .collect()
    };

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
