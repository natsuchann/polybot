use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Represents a prediction market or asset pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Market {
    pub id: String,
    pub condition_id: String,
    pub question: String,
    pub outcome_yes_token: String,
    pub outcome_no_token: String,
    pub active: bool,
}

/// Side of an order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderSide {
    Buy,
    Sell,
}

/// Type of order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderType {
    Limit,
    Market,
    /// Fill-or-Kill: execute entirely or not at all.
    #[serde(rename = "FOK")]
    Fok,
}

/// Lifecycle status of an order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderStatus {
    Pending,
    Open,
    PartiallyFilled,
    Filled,
    Cancelled,
    Rejected,
}

/// An order to be placed or already live.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Order {
    pub id: Uuid,
    pub market_id: String,
    pub side: OrderSide,
    pub order_type: OrderType,
    pub price: Decimal,
    pub quantity: Decimal,
    pub status: OrderStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// A single executed trade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trade {
    pub id: Uuid,
    pub market_id: String,
    pub side: OrderSide,
    pub price: Decimal,
    pub quantity: Decimal,
    pub fee: Decimal,
    pub timestamp: DateTime<Utc>,
}

/// Current position in a market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    pub market_id: String,
    pub side: OrderSide,
    pub quantity: Decimal,
    pub avg_entry_price: Decimal,
    pub unrealized_pnl: Decimal,
    pub realized_pnl: Decimal,
}

/// A single price level in the order book.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderbookLevel {
    pub price: Decimal,
    pub quantity: Decimal,
}

/// Snapshot of an order book for a given market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Orderbook {
    pub market_id: String,
    pub bids: Vec<OrderbookLevel>,
    pub asks: Vec<OrderbookLevel>,
    pub timestamp: DateTime<Utc>,
}

/// Calculate the fee for a trade on Polymarket.
///
/// Formula: `fee = quantity * 0.25 * p * (1.0 - p)^2`
/// where `p` is the price expressed as a probability (0..1).
pub fn calculate_fee(price: Decimal, quantity: Decimal) -> Decimal {
    let one = Decimal::ONE;
    let quarter = Decimal::new(25, 2); // 0.25
    let complement = one - price; // (1 - p)
    let complement_sq = complement * complement; // (1 - p)^2

    quantity * quarter * price * complement_sq
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_fee_at_half() {
        // At p=0.5: fee = qty * 0.25 * 0.5 * 0.25 = qty * 0.03125
        let fee = calculate_fee(dec!(0.5), dec!(100));
        assert_eq!(fee, dec!(3.125));
    }

    #[test]
    fn test_fee_at_zero() {
        let fee = calculate_fee(dec!(0.0), dec!(100));
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_fee_at_one() {
        let fee = calculate_fee(dec!(1.0), dec!(100));
        assert_eq!(fee, dec!(0.0));
    }

    // ====================================================================
    // Negative prices (should compute without panicking)
    // ====================================================================

    #[test]
    fn test_fee_negative_price() {
        // fee = 100 * 0.25 * (-0.1) * (1.1)^2 = 100 * 0.25 * -0.1 * 1.21 = -3.025
        let fee = calculate_fee(dec!(-0.1), dec!(100));
        assert_eq!(fee, dec!(-3.025));
    }

    // ====================================================================
    // Extreme quantities
    // ====================================================================

    #[test]
    fn test_fee_very_large_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(1000000));
        // = 1_000_000 * 0.25 * 0.5 * 0.25 = 31250
        assert_eq!(fee, dec!(31250));
    }

    #[test]
    fn test_fee_very_small_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0.001));
        // = 0.001 * 0.25 * 0.5 * 0.25 = 0.00003125
        assert_eq!(fee, dec!(0.00003125));
    }

    #[test]
    fn test_fee_zero_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0));
        assert_eq!(fee, dec!(0));
    }

    // ====================================================================
    // Edge case prices
    // ====================================================================

    #[test]
    fn test_fee_price_near_zero() {
        // p=0.01: fee = 100 * 0.25 * 0.01 * 0.9801 = 0.245025
        let fee = calculate_fee(dec!(0.01), dec!(100));
        assert_eq!(fee, dec!(0.245025));
    }

    #[test]
    fn test_fee_price_near_one() {
        // p=0.99: fee = 100 * 0.25 * 0.99 * 0.0001 = 0.002475
        let fee = calculate_fee(dec!(0.99), dec!(100));
        assert_eq!(fee, dec!(0.002475));
    }

    #[test]
    fn test_fee_at_quarter() {
        // p=0.25: fee = 100 * 0.25 * 0.25 * 0.5625 = 3.515625
        let fee = calculate_fee(dec!(0.25), dec!(100));
        assert_eq!(fee, dec!(3.515625));
    }

    #[test]
    fn test_fee_at_three_quarters() {
        // p=0.75: fee = 100 * 0.25 * 0.75 * 0.0625 = 1.171875
        let fee = calculate_fee(dec!(0.75), dec!(100));
        assert_eq!(fee, dec!(1.171875));
    }

    #[test]
    fn test_fee_nonneg_for_valid_prices() {
        for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100] {
            let price = Decimal::new(p, 2);
            let fee = calculate_fee(price, dec!(100));
            assert!(
                fee >= dec!(0),
                "fee should be >= 0 for price={}, got {}",
                price,
                fee
            );
        }
    }
}
