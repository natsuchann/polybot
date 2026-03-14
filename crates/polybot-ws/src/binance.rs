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
