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

/// A tracked position in a market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    pub market_id: String,
    pub side: OrderSide,
    pub quantity: Decimal,
    pub avg_entry_price: Decimal,
    pub unrealized_pnl: Decimal,
    pub realized_pnl: Decimal,
}

/// A single price level in an orderbook.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderbookLevel {
    pub price: Decimal,
    pub quantity: Decimal,
}

/// A full orderbook snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Orderbook {
    pub market_id: String,
    pub bids: Vec<OrderbookLevel>,
    pub asks: Vec<OrderbookLevel>,
    pub timestamp: DateTime<Utc>,
}

/// A completed trade record.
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

/// Market fee category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeeCategory {
    /// Crypto markets: fee = qty * p * 0.25 * (p*(1-p))^2, rebate=20%.
    Crypto,
    /// Sports markets: fee = qty * p * 0.0175 * p*(1-p), rebate=25%.
    Sports,
    /// No fees (politics, economics, pop culture, etc.).
    #[default]
    FeeFree,
}

impl FeeCategory {
    /// Determine fee category from a market category string.
    pub fn from_category_str(category: &str) -> Self {
        let cat = category.to_lowercase();
        if cat.contains("crypto")
            || cat.contains("bitcoin")
            || cat.contains("ethereum")
            || cat.contains("btc")
            || cat.contains("eth")
        {
            FeeCategory::Crypto
        } else if cat.contains("sport")
            || cat.contains("nba")
            || cat.contains("nfl")
            || cat.contains("soccer")
            || cat.contains("football")
            || cat.contains("baseball")
            || cat.contains("hockey")
            || cat.contains("mma")
            || cat.contains("tennis")
            || cat.contains("golf")
        {
            FeeCategory::Sports
        } else {
            FeeCategory::FeeFree
        }
    }
}

/// Calculate the taker fee for a trade on Polymarket (crypto markets).
///
/// Formula (per Polymarket docs):
/// `fee = quantity * price * fee_rate * (p * (1 - p))^exponent`
///
/// For crypto markets (fee_rate=0.25, exponent=2):
/// `fee = quantity * p * 0.25 * (p * (1 - p))²`
///
/// Max effective rate is 1.56% at p=0.50 (fee / trade_value).
pub fn calculate_fee(price: Decimal, quantity: Decimal) -> Decimal {
    calculate_fee_for_category(price, quantity, FeeCategory::Crypto)
}

/// Calculate the taker fee for a trade with a specific fee category.
///
/// - Crypto: `fee = quantity * p * 0.25 * (p * (1 - p))²`
/// - Sports: `fee = quantity * p * 0.0175 * p * (1 - p)`
/// - FeeFree: `0`
pub fn calculate_fee_for_category(
    price: Decimal,
    quantity: Decimal,
    category: FeeCategory,
) -> Decimal {
    match category {
        FeeCategory::FeeFree => Decimal::ZERO,
        FeeCategory::Crypto => {
            let quarter = Decimal::new(25, 2); // 0.25
            let complement = Decimal::ONE - price;
            let p_times_comp = price * complement;
            let squared = p_times_comp * p_times_comp;
            quantity * price * quarter * squared
        }
        FeeCategory::Sports => {
            // 0.0175 = 175/10000
            let fee_rate = Decimal::new(175, 4); // 0.0175
            let complement = Decimal::ONE - price;
            let p_times_comp = price * complement;
            quantity * price * fee_rate * p_times_comp
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // --- FeeCategory ---

    #[test]
    fn test_fee_category_from_crypto() {
        assert_eq!(
            FeeCategory::from_category_str("Crypto"),
            FeeCategory::Crypto
        );
        assert_eq!(
            FeeCategory::from_category_str("Bitcoin Price"),
            FeeCategory::Crypto
        );
    }

    #[test]
    fn test_fee_category_from_sports() {
        assert_eq!(
            FeeCategory::from_category_str("Sports"),
            FeeCategory::Sports
        );
        assert_eq!(FeeCategory::from_category_str("NBA"), FeeCategory::Sports);
    }

    #[test]
    fn test_fee_category_from_fee_free() {
        assert_eq!(
            FeeCategory::from_category_str("Politics"),
            FeeCategory::FeeFree
        );
        assert_eq!(
            FeeCategory::from_category_str("Economics"),
            FeeCategory::FeeFree
        );
        assert_eq!(FeeCategory::from_category_str(""), FeeCategory::FeeFree);
    }

    #[test]
    fn test_fee_category_default() {
        assert_eq!(FeeCategory::default(), FeeCategory::FeeFree);
    }

    // --- calculate_fee (crypto default) ---
    // Formula: fee = qty * p * 0.25 * (p*(1-p))^2

    #[test]
    fn test_fee_at_half() {
        // fee = 100 * 0.5 * 0.25 * (0.25)^2 = 0.78125
        let fee = calculate_fee(dec!(0.5), dec!(100));
        assert_eq!(fee, dec!(0.78125));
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

    #[test]
    fn test_fee_negative_price() {
        // p=-0.1: fee = 100 * (-0.1) * 0.25 * ((-0.1)*1.1)^2 = -0.03025
        let fee = calculate_fee(dec!(-0.1), dec!(100));
        assert_eq!(fee, dec!(-0.03025));
    }

    #[test]
    fn test_fee_very_large_quantity() {
        // fee = 1000000 * 0.5 * 0.25 * 0.0625 = 7812.5
        let fee = calculate_fee(dec!(0.5), dec!(1000000));
        assert_eq!(fee, dec!(7812.5));
    }

    #[test]
    fn test_fee_very_small_quantity() {
        // fee = 0.001 * 0.5 * 0.25 * 0.0625 = 0.0000078125
        let fee = calculate_fee(dec!(0.5), dec!(0.001));
        assert_eq!(fee, dec!(0.0000078125));
    }

    #[test]
    fn test_fee_zero_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0));
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_fee_price_near_zero() {
        // fee = 100 * 0.01 * 0.25 * (0.0099)^2 = 0.0000245025
        let fee = calculate_fee(dec!(0.01), dec!(100));
        assert_eq!(fee, dec!(0.0000245025));
    }

    #[test]
    fn test_fee_price_near_one() {
        // fee = 100 * 0.99 * 0.25 * (0.0099)^2 = 0.0024257475
        let fee = calculate_fee(dec!(0.99), dec!(100));
        assert_eq!(fee, dec!(0.0024257475));
    }

    #[test]
    fn test_fee_at_quarter() {
        // fee = 100 * 0.25 * 0.25 * (0.1875)^2 = 0.2197265625
        let fee = calculate_fee(dec!(0.25), dec!(100));
        assert_eq!(fee, dec!(0.2197265625));
    }

    #[test]
    fn test_fee_at_three_quarters() {
        // fee = 100 * 0.75 * 0.25 * (0.1875)^2 = 0.6591796875
        let fee = calculate_fee(dec!(0.75), dec!(100));
        assert_eq!(fee, dec!(0.6591796875));
    }

    #[test]
    fn test_fee_not_symmetric() {
        // With the price factor, fee(0.25) < fee(0.75)
        let fee_25 = calculate_fee(dec!(0.25), dec!(100));
        let fee_75 = calculate_fee(dec!(0.75), dec!(100));
        assert!(fee_25 < fee_75, "fee at 0.25 should be less than at 0.75");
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

    // --- calculate_fee_for_category ---

    #[test]
    fn test_sports_fee_at_half() {
        // fee = 100 * 0.5 * 0.0175 * (0.5*0.5) = 0.21875
        let fee = calculate_fee_for_category(dec!(0.5), dec!(100), FeeCategory::Sports);
        assert_eq!(fee, dec!(0.21875));
    }

    #[test]
    fn test_sports_fee_at_quarter() {
        // fee = 100 * 0.25 * 0.0175 * (0.25*0.75) = 0.08203125
        let fee = calculate_fee_for_category(dec!(0.25), dec!(100), FeeCategory::Sports);
        assert_eq!(fee, dec!(0.08203125));
    }

    #[test]
    fn test_fee_free_is_zero() {
        let fee = calculate_fee_for_category(dec!(0.5), dec!(100), FeeCategory::FeeFree);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_crypto_matches_default() {
        let default = calculate_fee(dec!(0.5), dec!(100));
        let explicit = calculate_fee_for_category(dec!(0.5), dec!(100), FeeCategory::Crypto);
        assert_eq!(default, explicit);
    }

    #[test]
    fn test_crypto_more_than_sports() {
        let crypto = calculate_fee_for_category(dec!(0.5), dec!(100), FeeCategory::Crypto);
        let sports = calculate_fee_for_category(dec!(0.5), dec!(100), FeeCategory::Sports);
        assert!(crypto > sports);
    }

    // --- Edge cases for extreme prices ---

    #[test]
    fn test_fee_extreme_low_price_0001() {
        // fee = 100 * 0.001 * 0.25 * (0.001 * 0.999)^2
        let fee = calculate_fee(dec!(0.001), dec!(100));
        assert!(fee > dec!(0));
        assert!(fee < dec!(0.001), "fee at p=0.001 should be negligible");
    }

    #[test]
    fn test_fee_extreme_high_price_0999() {
        // fee = 100 * 0.999 * 0.25 * (0.999 * 0.001)^2
        let fee = calculate_fee(dec!(0.999), dec!(100));
        assert!(fee > dec!(0));
        assert!(fee < dec!(0.001), "fee at p=0.999 should be negligible");
    }

    #[test]
    fn test_fee_max_effective_rate_at_half() {
        // At p=0.50, effective rate = fee / (price * qty) should be ~1.5625%
        let qty = dec!(100);
        let price = dec!(0.50);
        let fee = calculate_fee(price, qty);
        let trade_value = price * qty; // 50
        let effective_rate = fee / trade_value;
        // 0.78125 / 50 = 0.015625
        assert_eq!(effective_rate, dec!(0.015625));
    }

    #[test]
    fn test_sports_fee_at_extreme_low() {
        let fee = calculate_fee_for_category(dec!(0.001), dec!(100), FeeCategory::Sports);
        assert!(fee > dec!(0));
        assert!(fee < dec!(0.01));
    }

    #[test]
    fn test_sports_fee_at_extreme_high() {
        let fee = calculate_fee_for_category(dec!(0.999), dec!(100), FeeCategory::Sports);
        assert!(fee > dec!(0));
        assert!(fee < dec!(0.01));
    }

    #[test]
    fn test_fee_free_always_zero_any_price() {
        for p in [1, 50, 99, 100] {
            let price = Decimal::new(p, 2);
            let fee = calculate_fee_for_category(price, dec!(1000), FeeCategory::FeeFree);
            assert_eq!(fee, dec!(0), "FeeFree should always be 0 at price={price}");
        }
    }

    #[test]
    fn test_fee_category_case_insensitive() {
        assert_eq!(
            FeeCategory::from_category_str("CRYPTO"),
            FeeCategory::Crypto
        );
        assert_eq!(
            FeeCategory::from_category_str("crypto"),
            FeeCategory::Crypto
        );
        assert_eq!(
            FeeCategory::from_category_str("SPORTS"),
            FeeCategory::Sports
        );
        assert_eq!(
            FeeCategory::from_category_str("sPorTs"),
            FeeCategory::Sports
        );
    }

    #[test]
    fn test_fee_category_compound_strings() {
        assert_eq!(
            FeeCategory::from_category_str("Ethereum DeFi"),
            FeeCategory::Crypto
        );
        assert_eq!(
            FeeCategory::from_category_str("NFL Playoffs"),
            FeeCategory::Sports
        );
        assert_eq!(
            FeeCategory::from_category_str("MMA Fight Night"),
            FeeCategory::Sports
        );
        assert_eq!(
            FeeCategory::from_category_str("US Presidential Election"),
            FeeCategory::FeeFree
        );
    }
}
