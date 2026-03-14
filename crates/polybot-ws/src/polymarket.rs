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
}
