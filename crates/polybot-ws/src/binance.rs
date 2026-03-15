use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::{debug, error, info, warn};

const BINANCE_WS_URL: &str = "wss://stream.binance.com:9443/ws";

/// Maximum consecutive reconnection attempts before giving up.
const MAX_RECONNECT_ATTEMPTS: u32 = 10;

/// Base delay between reconnection attempts (doubles each attempt).
const RECONNECT_BASE_DELAY_MS: u64 = 1000;

/// Default symbols to subscribe to.
pub const DEFAULT_SYMBOLS: &[&str] = &["btcusdt", "ethusdt", "solusdt"];

/// Ticker data from a Binance WebSocket stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickerUpdate {
    /// Trading pair symbol (e.g. "BTCUSDT").
    pub symbol: String,
    /// Current best bid price.
    pub bid_price: String,
    /// Current best ask price.
    pub ask_price: String,
    /// Last traded price.
    pub last_price: String,
    /// 24h volume.
    pub volume: String,
    /// Event timestamp (ms).
    pub event_time: u64,
}

/// Raw 24hr ticker event from Binance WebSocket.
/// Field names match Binance's wire format.
#[derive(Debug, Clone, Deserialize)]
struct RawBinanceTicker {
    /// Event type (always "24hrTicker") -- kept for deserialization.
    #[serde(rename = "e")]
    #[allow(dead_code)]
    event_type: String,
    /// Event time (ms since epoch)
    #[serde(rename = "E")]
    pub event_time: u64,
    /// Symbol (e.g. "BTCUSDT")
    #[serde(rename = "s")]
    pub symbol: String,
    /// Best bid price
    #[serde(rename = "b")]
    pub bid_price: String,
    /// Best ask price
    #[serde(rename = "a")]
    pub ask_price: String,
    /// Last price
    #[serde(rename = "c")]
    pub last_price: String,
    /// Total traded quote asset volume
    #[serde(rename = "q")]
    pub volume: String,
}

impl From<RawBinanceTicker> for TickerUpdate {
    fn from(raw: RawBinanceTicker) -> Self {
        Self {
            symbol: raw.symbol,
            bid_price: raw.bid_price,
            ask_price: raw.ask_price,
            last_price: raw.last_price,
            volume: raw.volume,
            event_time: raw.event_time,
        }
    }
}

/// Binance combined-stream subscription request.
#[derive(Debug, Serialize)]
struct BinanceSubscribe {
    method: String,
    params: Vec<String>,
    id: u64,
}

/// Parsed message variants from the Binance WebSocket.
#[derive(Debug, Clone)]
pub enum BinanceMessage {
    Ticker(TickerUpdate),
    Unknown(String),
}

/// WebSocket client for Binance market data.
pub struct BinanceWsClient {
    url: String,
    stream: Option<WebSocketStream<MaybeTlsStream<TcpStream>>>,
    request_id: u64,
}

impl Default for BinanceWsClient {
    fn default() -> Self {
        Self::new()
    }
}

impl BinanceWsClient {
    /// Create a new client targeting the default Binance WebSocket endpoint.
    pub fn new() -> Self {
        Self {
            url: BINANCE_WS_URL.to_string(),
            stream: None,
            request_id: 0,
        }
    }

    /// Create a client with a custom endpoint URL.
    pub fn with_url(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            stream: None,
            request_id: 0,
        }
    }

    /// Build the URL for a single stream (e.g. "btcusdt@ticker").
    fn stream_url(&self, stream_name: &str) -> String {
        format!("{}/{}", self.url, stream_name)
    }

    /// Establish the WebSocket connection to a single stream.
    pub async fn connect(&mut self, stream_name: &str) -> Result<()> {
        let url = self.stream_url(stream_name);
        info!(url = %url, "connecting to Binance WebSocket");
        let (ws_stream, _response) = connect_async(&url)
            .await
            .context("failed to connect to Binance WebSocket")?;
        self.stream = Some(ws_stream);
        info!("binance websocket connected");
        Ok(())
    }

    /// Connect to the base endpoint (no specific stream in URL).
    /// Use `subscribe_ticker` afterwards to subscribe via the JSON API.
    pub async fn connect_base(&mut self) -> Result<()> {
        info!(url = %self.url, "connecting to Binance WebSocket (base)");
        let (ws_stream, _response) = connect_async(&self.url)
            .await
            .context("failed to connect to Binance WebSocket")?;
        self.stream = Some(ws_stream);
        info!("binance websocket connected (base)");
        Ok(())
    }

    /// Connect with automatic retry and exponential backoff.
    pub async fn connect_with_retry(&mut self, stream_name: &str) -> Result<()> {
        let mut attempt = 0u32;
        loop {
            match self.connect(stream_name).await {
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

    /// Subscribe to ticker updates for one or more symbols via the JSON API.
    ///
    /// Symbols should be lowercase (e.g. "btcusdt", "ethusdt", "solusdt").
    /// This sends a SUBSCRIBE message over the existing connection.
    pub async fn subscribe_ticker(&mut self, symbols: &[&str]) -> Result<()> {
        let stream = self
            .stream
            .as_mut()
            .context("not connected -- call connect_base() first")?;

        self.request_id += 1;
        let params: Vec<String> = symbols.iter().map(|s| format!("{s}@ticker")).collect();
        let sub = BinanceSubscribe {
            method: "SUBSCRIBE".to_string(),
            params,
            id: self.request_id,
        };
        let payload = serde_json::to_string(&sub)?;
        info!(?symbols, "subscribing to Binance tickers");
        stream.send(Message::Text(payload.into())).await?;
        Ok(())
    }

    /// Read the next message from the WebSocket stream and parse it.
    pub async fn next_message(&mut self) -> Result<Option<BinanceMessage>> {
        let stream = self
            .stream
            .as_mut()
            .context("not connected -- call connect() or connect_base() first")?;

        loop {
            match stream.next().await {
                Some(Ok(Message::Text(text))) => {
                    let text_str: &str = &text;
                    debug!(raw = text_str, "received binance message");
                    // Try to parse as a 24hr ticker.
                    match serde_json::from_str::<RawBinanceTicker>(text_str) {
                        Ok(raw) => {
                            return Ok(Some(BinanceMessage::Ticker(raw.into())));
                        }
                        Err(_) => {
                            // Could be a subscription confirmation or other message.
                            debug!(raw = text_str, "non-ticker binance message");
                            return Ok(Some(BinanceMessage::Unknown(text.to_string())));
                        }
                    }
                }
                Some(Ok(Message::Ping(data))) => {
                    stream.send(Message::Pong(data)).await?;
                }
                Some(Ok(Message::Pong(_))) => {
                    continue;
                }
                Some(Ok(Message::Close(frame))) => {
                    info!(?frame, "binance websocket closed by server");
                    self.stream = None;
                    return Ok(None);
                }
                Some(Ok(_)) => {
                    continue;
                }
                Some(Err(e)) => {
                    error!(error = %e, "binance websocket error");
                    self.stream = None;
                    return Err(e).context("binance websocket error");
                }
                None => {
                    info!("binance websocket stream ended");
                    self.stream = None;
                    return Ok(None);
                }
            }
        }
    }

    /// Returns true if the underlying WebSocket is currently connected.
    pub fn is_connected(&self) -> bool {
        self.stream.is_some()
    }

    /// Disconnect from the WebSocket, if connected.
    pub async fn disconnect(&mut self) -> Result<()> {
        if let Some(mut stream) = self.stream.take() {
            stream.close(None).await?;
            info!("binance websocket disconnected");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ========================================================================
    // RawBinanceTicker deserialization tests
    // ========================================================================

    #[test]
    fn test_parse_raw_ticker_full() {
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000000000,
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        assert_eq!(raw.event_type, "24hrTicker");
        assert_eq!(raw.event_time, 1700000000000);
        assert_eq!(raw.symbol, "BTCUSDT");
        assert_eq!(raw.bid_price, "43250.10");
        assert_eq!(raw.ask_price, "43251.50");
        assert_eq!(raw.last_price, "43250.75");
        assert_eq!(raw.volume, "1234567890.50");
    }

    #[test]
    fn test_parse_raw_ticker_ethusdt() {
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000001000,
            "s": "ETHUSDT",
            "b": "2250.10",
            "a": "2250.90",
            "c": "2250.50",
            "q": "98765432.10"
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        assert_eq!(raw.symbol, "ETHUSDT");
        assert_eq!(raw.last_price, "2250.50");
    }

    #[test]
    fn test_parse_raw_ticker_solusdt() {
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000002000,
            "s": "SOLUSDT",
            "b": "105.20",
            "a": "105.30",
            "c": "105.25",
            "q": "55555555.00"
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        assert_eq!(raw.symbol, "SOLUSDT");
        assert_eq!(raw.bid_price, "105.20");
        assert_eq!(raw.ask_price, "105.30");
    }

    #[test]
    fn test_parse_raw_ticker_missing_field_fails() {
        // Missing "c" (last_price)
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000000000,
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "q": "1234567890.50"
        }"#;

        let result = serde_json::from_str::<RawBinanceTicker>(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_raw_ticker_empty_json_fails() {
        let result = serde_json::from_str::<RawBinanceTicker>("{}");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_raw_ticker_wrong_event_type_string() {
        // Parser should still succeed -- event_type is just a string field.
        let json = r#"{
            "e": "aggTrade",
            "E": 1700000000000,
            "s": "BTCUSDT",
            "b": "0",
            "a": "0",
            "c": "0",
            "q": "0"
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        assert_eq!(raw.event_type, "aggTrade");
    }

    // ========================================================================
    // RawBinanceTicker -> TickerUpdate conversion
    // ========================================================================

    #[test]
    fn test_raw_to_ticker_conversion() {
        let raw = RawBinanceTicker {
            event_type: "24hrTicker".into(),
            event_time: 1700000000000,
            symbol: "BTCUSDT".into(),
            bid_price: "43250.10".into(),
            ask_price: "43251.50".into(),
            last_price: "43250.75".into(),
            volume: "1234567890.50".into(),
        };

        let ticker: TickerUpdate = raw.into();
        assert_eq!(ticker.symbol, "BTCUSDT");
        assert_eq!(ticker.bid_price, "43250.10");
        assert_eq!(ticker.ask_price, "43251.50");
        assert_eq!(ticker.last_price, "43250.75");
        assert_eq!(ticker.volume, "1234567890.50");
        assert_eq!(ticker.event_time, 1700000000000);
    }

    #[test]
    fn test_raw_to_ticker_preserves_all_fields() {
        let raw = RawBinanceTicker {
            event_type: "24hrTicker".into(),
            event_time: 42,
            symbol: "X".into(),
            bid_price: "1".into(),
            ask_price: "2".into(),
            last_price: "3".into(),
            volume: "4".into(),
        };

        let ticker: TickerUpdate = raw.into();
        assert_eq!(ticker.symbol, "X");
        assert_eq!(ticker.bid_price, "1");
        assert_eq!(ticker.ask_price, "2");
        assert_eq!(ticker.last_price, "3");
        assert_eq!(ticker.volume, "4");
        assert_eq!(ticker.event_time, 42);
    }

    // ========================================================================
    // TickerUpdate serialization round-trip
    // ========================================================================

    #[test]
    fn test_ticker_serialize_deserialize_roundtrip() {
        let ticker = TickerUpdate {
            symbol: "SOLUSDT".into(),
            bid_price: "105.20".into(),
            ask_price: "105.30".into(),
            last_price: "105.25".into(),
            volume: "55555555.00".into(),
            event_time: 1700000000000,
        };

        let json = serde_json::to_string(&ticker).unwrap();
        let restored: TickerUpdate = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.symbol, "SOLUSDT");
        assert_eq!(restored.bid_price, "105.20");
        assert_eq!(restored.last_price, "105.25");
        assert_eq!(restored.event_time, 1700000000000);
    }

    // ========================================================================
    // BinanceMessage classification via JSON parsing
    // ========================================================================

    #[test]
    fn test_valid_ticker_json_parses_as_ticker() {
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000000000,
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        }"#;

        match serde_json::from_str::<RawBinanceTicker>(json) {
            Ok(raw) => {
                let msg = BinanceMessage::Ticker(raw.into());
                match msg {
                    BinanceMessage::Ticker(t) => assert_eq!(t.symbol, "BTCUSDT"),
                    _ => panic!("expected Ticker"),
                }
            }
            Err(_) => panic!("should parse successfully"),
        }
    }

    #[test]
    fn test_non_ticker_json_falls_through() {
        // Subscription confirmation from Binance
        let json = r#"{"result": null, "id": 1}"#;

        let result = serde_json::from_str::<RawBinanceTicker>(json);
        assert!(result.is_err());
        // In the real client this becomes BinanceMessage::Unknown
    }

    // ========================================================================
    // Edge cases
    // ========================================================================

    #[test]
    fn test_zero_values_parse() {
        let json = r#"{
            "e": "24hrTicker",
            "E": 0,
            "s": "TESTUSDT",
            "b": "0.00000000",
            "a": "0.00000000",
            "c": "0.00000000",
            "q": "0.00000000"
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        let ticker: TickerUpdate = raw.into();
        assert_eq!(ticker.bid_price, "0.00000000");
        assert_eq!(ticker.ask_price, "0.00000000");
        assert_eq!(ticker.last_price, "0.00000000");
        assert_eq!(ticker.volume, "0.00000000");
        assert_eq!(ticker.event_time, 0);
    }

    #[test]
    fn test_extra_fields_ignored() {
        // Binance messages often contain extra fields we don't map
        let json = r#"{
            "e": "24hrTicker",
            "E": 1700000000000,
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50",
            "p": "-100.00",
            "P": "-0.23",
            "w": "43300.00",
            "x": "43350.75",
            "Q": "0.01",
            "B": "10.50",
            "o": "43350.75",
            "h": "43500.00",
            "l": "43100.00",
            "v": "28960.12",
            "O": 0,
            "C": 86399999,
            "F": 1000000,
            "L": 1100000,
            "n": 100000
        }"#;

        let raw: RawBinanceTicker = serde_json::from_str(json).unwrap();
        assert_eq!(raw.symbol, "BTCUSDT");
        assert_eq!(raw.bid_price, "43250.10");
    }

    #[test]
    fn test_default_symbols_constant() {
        assert!(DEFAULT_SYMBOLS.contains(&"btcusdt"));
        assert!(DEFAULT_SYMBOLS.contains(&"ethusdt"));
        assert!(DEFAULT_SYMBOLS.contains(&"solusdt"));
        assert_eq!(DEFAULT_SYMBOLS.len(), 3);
    }

    #[test]
    fn test_client_not_connected_by_default() {
        let client = BinanceWsClient::new();
        assert!(!client.is_connected());
    }

    #[test]
    fn test_client_with_custom_url() {
        let client = BinanceWsClient::with_url("wss://custom.endpoint/ws");
        assert!(!client.is_connected());
        assert_eq!(client.url, "wss://custom.endpoint/ws");
    }
}
