use anyhow::Result;
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::info;

const BINANCE_WS_URL: &str = "wss://stream.binance.com:9443/ws";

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

/// WebSocket client for Binance market data.
pub struct BinanceWsClient {
    url: String,
    stream: Option<WebSocketStream<MaybeTlsStream<TcpStream>>>,
}

impl BinanceWsClient {
    /// Create a new client targeting the default Binance WebSocket endpoint.
    pub fn new() -> Self {
        Self {
            url: BINANCE_WS_URL.to_string(),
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
        info!(url = %self.url, "connecting to Binance WebSocket");
        let (ws_stream, _response) = connect_async(&self.url).await?;
        self.stream = Some(ws_stream);
        info!("binance websocket connected");
        Ok(())
    }

    /// Subscribe to ticker updates for a symbol (e.g. "btcusdt", "ethusdt", "solusdt").
    ///
    /// Subscribes to BTC, ETH, and SOL by default when called with the
    /// corresponding lowercase symbol.
    pub async fn subscribe_ticker(&mut self, _symbol: &str) -> Result<TickerUpdate> {
        todo!("implement Binance ticker subscription and parsing")
    }
}
