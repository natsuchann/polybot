use anyhow::Result;
use serde_json::Value;

use polybot_core::types::Trade;

/// Normalize a raw Polymarket WebSocket trade message into a [`Trade`].
///
/// The incoming JSON is expected to have fields: `market`, `side`, `price`,
/// `size`, and `timestamp`.
pub fn normalize_polymarket_trade(_raw: &Value) -> Result<Trade> {
    todo!("parse Polymarket trade JSON into Trade struct")
}

/// Normalize a raw Binance ticker message into a human-readable summary.
///
/// Returns `(symbol, last_price, bid, ask, volume)`.
pub fn normalize_binance_ticker(_raw: &Value) -> Result<(String, String, String, String, String)> {
    todo!("parse Binance ticker JSON into tuple")
}
