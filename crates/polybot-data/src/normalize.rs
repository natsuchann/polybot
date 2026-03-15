use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde_json::Value;
use std::str::FromStr;
use uuid::Uuid;

use polybot_core::types::{FeeCategory, OrderSide, Trade};

/// Normalize a raw Polymarket WebSocket trade message into a [`Trade`].
///
/// The incoming JSON is expected to have fields: `market`, `side`, `price`,
/// `size`, and `timestamp`.
pub fn normalize_polymarket_trade(raw: &Value) -> Result<Trade> {
    let market_id = raw
        .get("market")
        .or_else(|| raw.get("asset_id"))
        .and_then(|v| v.as_str())
        .context("missing 'market' or 'asset_id' field")?
        .to_string();

    let side_str = raw
        .get("side")
        .and_then(|v| v.as_str())
        .context("missing 'side' field")?;

    let side = match side_str.to_uppercase().as_str() {
        "BUY" => OrderSide::Buy,
        "SELL" => OrderSide::Sell,
        other => anyhow::bail!("unknown side: {}", other),
    };

    let price_str = raw
        .get("price")
        .and_then(|v| v.as_str())
        .context("missing 'price' field")?;
    let price = Decimal::from_str(price_str).context("invalid price decimal")?;

    let size_str = raw
        .get("size")
        .and_then(|v| v.as_str())
        .context("missing 'size' field")?;
    let quantity = Decimal::from_str(size_str).context("invalid size decimal")?;

    let fee = polybot_core::types::calculate_fee(price, quantity);

    let timestamp: DateTime<Utc> = if let Some(ts) = raw.get("timestamp").and_then(|v| v.as_u64()) {
        DateTime::from_timestamp_millis(ts as i64).unwrap_or_else(Utc::now)
    } else {
        Utc::now()
    };

    Ok(Trade {
        id: Uuid::new_v4(),
        market_id,
        side,
        price,
        quantity,
        fee,
        timestamp,
    })
}

/// Normalize a raw Polymarket WebSocket trade with a specific fee category.
///
/// Same as [`normalize_polymarket_trade`] but uses the provided fee category
/// to compute the correct fee (crypto, sports, or fee-free).
pub fn normalize_polymarket_trade_with_category(
    raw: &Value,
    fee_category: FeeCategory,
) -> Result<Trade> {
    let market_id = raw
        .get("market")
        .or_else(|| raw.get("asset_id"))
        .and_then(|v| v.as_str())
        .context("missing 'market' or 'asset_id' field")?
        .to_string();

    let side_str = raw
        .get("side")
        .and_then(|v| v.as_str())
        .context("missing 'side' field")?;

    let side = match side_str.to_uppercase().as_str() {
        "BUY" => OrderSide::Buy,
        "SELL" => OrderSide::Sell,
        other => anyhow::bail!("unknown side: {}", other),
    };

    let price_str = raw
        .get("price")
        .and_then(|v| v.as_str())
        .context("missing 'price' field")?;
    let price = Decimal::from_str(price_str).context("invalid price decimal")?;

    let size_str = raw
        .get("size")
        .and_then(|v| v.as_str())
        .context("missing 'size' field")?;
    let quantity = Decimal::from_str(size_str).context("invalid size decimal")?;

    let fee = polybot_core::types::calculate_fee_for_category(price, quantity, fee_category);

    let timestamp: DateTime<Utc> =
        if let Some(ts) = raw.get("timestamp").and_then(|v| v.as_u64()) {
            DateTime::from_timestamp_millis(ts as i64).unwrap_or_else(Utc::now)
        } else {
            Utc::now()
        };

    Ok(Trade {
        id: Uuid::new_v4(),
        market_id,
        side,
        price,
        quantity,
        fee,
        timestamp,
    })
}

/// Normalize a raw Binance ticker message into a human-readable summary.
///
/// Returns `(symbol, last_price, bid, ask, volume)`.
pub fn normalize_binance_ticker(raw: &Value) -> Result<(String, String, String, String, String)> {
    let symbol = raw
        .get("s")
        .and_then(|v| v.as_str())
        .context("missing 's' (symbol) field")?
        .to_string();

    let last_price = raw
        .get("c")
        .and_then(|v| v.as_str())
        .context("missing 'c' (last price) field")?
        .to_string();

    let bid = raw
        .get("b")
        .and_then(|v| v.as_str())
        .context("missing 'b' (bid price) field")?
        .to_string();

    let ask = raw
        .get("a")
        .and_then(|v| v.as_str())
        .context("missing 'a' (ask price) field")?
        .to_string();

    let volume = raw
        .get("q")
        .and_then(|v| v.as_str())
        .context("missing 'q' (volume) field")?
        .to_string();

    Ok((symbol, last_price, bid, ask, volume))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use serde_json::json;

    // ========================================================================
    // normalize_polymarket_trade tests
    // ========================================================================

    #[test]
    fn test_normalize_polymarket_trade_basic() {
        let raw = json!({
            "market": "0xabc123",
            "side": "BUY",
            "price": "0.65",
            "size": "50",
            "timestamp": 1700000000000u64
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.market_id, "0xabc123");
        assert_eq!(trade.side, OrderSide::Buy);
        assert_eq!(trade.price, dec!(0.65));
        assert_eq!(trade.quantity, dec!(50));
        // fee = 50 * 0.25 * (0.65 * 0.35)^2 = 50 * 0.25 * 0.05175625 = 0.646953125
        assert_eq!(trade.fee, dec!(0.646953125));
    }

    #[test]
    fn test_normalize_polymarket_trade_sell_side() {
        let raw = json!({
            "market": "0xdef456",
            "side": "SELL",
            "price": "0.30",
            "size": "100",
            "timestamp": 1700000000000u64
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.side, OrderSide::Sell);
        assert_eq!(trade.price, dec!(0.30));
        assert_eq!(trade.quantity, dec!(100));
    }

    #[test]
    fn test_normalize_polymarket_trade_uses_asset_id_fallback() {
        let raw = json!({
            "asset_id": "0xfallback",
            "side": "BUY",
            "price": "0.50",
            "size": "10"
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.market_id, "0xfallback");
    }

    #[test]
    fn test_normalize_polymarket_trade_lowercase_side() {
        let raw = json!({
            "market": "0x123",
            "side": "buy",
            "price": "0.50",
            "size": "10"
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.side, OrderSide::Buy);
    }

    #[test]
    fn test_normalize_polymarket_trade_missing_market() {
        let raw = json!({
            "side": "BUY",
            "price": "0.50",
            "size": "10"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("missing 'market' or 'asset_id'")
        );
    }

    #[test]
    fn test_normalize_polymarket_trade_missing_side() {
        let raw = json!({
            "market": "0x123",
            "price": "0.50",
            "size": "10"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("missing 'side'"));
    }

    #[test]
    fn test_normalize_polymarket_trade_missing_price() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "size": "10"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
    }

    #[test]
    fn test_normalize_polymarket_trade_missing_size() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "price": "0.50"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
    }

    #[test]
    fn test_normalize_polymarket_trade_invalid_side() {
        let raw = json!({
            "market": "0x123",
            "side": "HOLD",
            "price": "0.50",
            "size": "10"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("unknown side"));
    }

    #[test]
    fn test_normalize_polymarket_trade_invalid_price() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "price": "not_a_number",
            "size": "10"
        });

        let result = normalize_polymarket_trade(&raw);
        assert!(result.is_err());
    }

    #[test]
    fn test_normalize_polymarket_trade_zero_price() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "price": "0.0",
            "size": "100"
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.price, dec!(0.0));
        assert_eq!(trade.fee, dec!(0.0));
    }

    #[test]
    fn test_normalize_polymarket_trade_price_at_one() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "price": "1.0",
            "size": "100"
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        assert_eq!(trade.price, dec!(1.0));
        assert_eq!(trade.fee, dec!(0.0));
    }

    #[test]
    fn test_normalize_polymarket_trade_no_timestamp_defaults_to_now() {
        let raw = json!({
            "market": "0x123",
            "side": "BUY",
            "price": "0.50",
            "size": "10"
        });

        let trade = normalize_polymarket_trade(&raw).unwrap();
        // Timestamp should be close to now (within 5 seconds).
        let elapsed = Utc::now() - trade.timestamp;
        assert!(elapsed.num_seconds() < 5);
    }

    // ========================================================================
    // normalize_binance_ticker tests
    // ========================================================================

    #[test]
    fn test_normalize_binance_ticker_basic() {
        let raw = json!({
            "e": "24hrTicker",
            "E": 1700000000000u64,
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        });

        let (symbol, last, bid, ask, vol) = normalize_binance_ticker(&raw).unwrap();
        assert_eq!(symbol, "BTCUSDT");
        assert_eq!(last, "43250.75");
        assert_eq!(bid, "43250.10");
        assert_eq!(ask, "43251.50");
        assert_eq!(vol, "1234567890.50");
    }

    #[test]
    fn test_normalize_binance_ticker_ethusdt() {
        let raw = json!({
            "e": "24hrTicker",
            "E": 1700000000000u64,
            "s": "ETHUSDT",
            "b": "2250.10",
            "a": "2250.90",
            "c": "2250.50",
            "q": "98765432.10"
        });

        let (symbol, last, bid, ask, vol) = normalize_binance_ticker(&raw).unwrap();
        assert_eq!(symbol, "ETHUSDT");
        assert_eq!(last, "2250.50");
        assert_eq!(bid, "2250.10");
        assert_eq!(ask, "2250.90");
        assert_eq!(vol, "98765432.10");
    }

    #[test]
    fn test_normalize_binance_ticker_missing_symbol() {
        let raw = json!({
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("symbol"));
    }

    #[test]
    fn test_normalize_binance_ticker_missing_last_price() {
        let raw = json!({
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "q": "1234567890.50"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("last price"));
    }

    #[test]
    fn test_normalize_binance_ticker_missing_bid() {
        let raw = json!({
            "s": "BTCUSDT",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("bid"));
    }

    #[test]
    fn test_normalize_binance_ticker_missing_ask() {
        let raw = json!({
            "s": "BTCUSDT",
            "b": "43250.10",
            "c": "43250.75",
            "q": "1234567890.50"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("ask"));
    }

    #[test]
    fn test_normalize_binance_ticker_missing_volume() {
        let raw = json!({
            "s": "BTCUSDT",
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("volume"));
    }

    #[test]
    fn test_normalize_binance_ticker_empty_json() {
        let raw = json!({});

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
    }

    #[test]
    fn test_normalize_binance_ticker_wrong_types() {
        // Numeric values instead of strings
        let raw = json!({
            "s": 12345,
            "b": "43250.10",
            "a": "43251.50",
            "c": "43250.75",
            "q": "1234567890.50"
        });

        let result = normalize_binance_ticker(&raw);
        assert!(result.is_err());
    }
}
