//! Per-market fee models for Polymarket backtesting.
//!
//! Polymarket charges different fees depending on market category:
//!
//! | Category | fee_rate | exponent | maker_rebate |
//! |----------|----------|----------|-------------|
//! | Crypto   | 0.25     | 2        | 20%         |
//! | Sports   | 0.0175   | 1        | 25%         |
//! | FeeFree  | 0        | —        | 0%          |
//!
//! Fee formula (per Polymarket docs):
//! `fee = quantity * price * fee_rate * (p * (1 - p))^exponent`

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Fee parameters
// ---------------------------------------------------------------------------

/// Concrete fee parameters for a market category.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeeParams {
    /// Multiplicative rate (e.g. 0.25 for crypto).
    pub fee_rate: f64,
    /// Exponent on the p*(1-p) term (2 for crypto, 1 for sports).
    /// Full formula: `fee = qty * p * fee_rate * (p*(1-p))^exponent`
    pub exponent: u32,
    /// Fraction of the taker fee rebated to the maker (0.20 = 20%).
    pub maker_rebate_rate: f64,
}

impl FeeParams {
    /// Crypto market fee parameters (fee_rate=0.25, exponent=2, rebate=20%).
    /// Formula: `fee = qty * p * 0.25 * (p*(1-p))^2`
    pub const CRYPTO: Self = Self {
        fee_rate: 0.25,
        exponent: 2,
        maker_rebate_rate: 0.20,
    };

    /// Sports market fee parameters (fee_rate=0.0175, exponent=1, rebate=25%).
    pub const SPORTS: Self = Self {
        fee_rate: 0.0175,
        exponent: 1,
        maker_rebate_rate: 0.25,
    };

    /// Fee-free market parameters.
    pub const FEE_FREE: Self = Self {
        fee_rate: 0.0,
        exponent: 1,
        maker_rebate_rate: 0.0,
    };
}

// ---------------------------------------------------------------------------
// Fee model enum
// ---------------------------------------------------------------------------

/// Fee model variant used in backtesting and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum FeeModel {
    /// Crypto markets: fee_rate=0.25, exponent=2, maker rebate=20%.
    /// Max effective rate is 1.56% at p=0.50 (fee/trade_value).
    #[default]
    Crypto,
    /// Sports markets: fee_rate=0.0175, exponent=1, maker rebate=25%.
    /// Max effective rate is 0.44% at p=0.50.
    Sports,
    /// No fees (politics, economics, pop culture, etc.).
    FeeFree,
    /// Flat fee in basis points (for testing/custom use).
    FlatBps(u32),
}

impl FeeModel {
    /// Return the concrete fee parameters for this model.
    pub fn params(&self) -> FeeParams {
        match self {
            FeeModel::Crypto => FeeParams::CRYPTO,
            FeeModel::Sports => FeeParams::SPORTS,
            FeeModel::FeeFree => FeeParams::FEE_FREE,
            FeeModel::FlatBps(_) => FeeParams::FEE_FREE, // FlatBps uses its own calc
        }
    }

    /// Determine the fee model from a market category string.
    ///
    /// Categories are matched case-insensitively:
    /// - "Crypto", "Bitcoin", "Ethereum" → Crypto
    /// - "Sports", "NBA", "NFL", "Soccer", "Football", "Baseball", "Hockey" → Sports
    /// - Everything else (Politics, Economics, Pop Culture, etc.) → FeeFree
    pub fn from_category(category: &str) -> Self {
        let cat = category.to_lowercase();
        if cat.contains("crypto")
            || cat.contains("bitcoin")
            || cat.contains("ethereum")
            || cat.contains("btc")
            || cat.contains("eth")
        {
            FeeModel::Crypto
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
            FeeModel::Sports
        } else {
            FeeModel::FeeFree
        }
    }

    /// Determine the fee model from a `fee_rate_bps` value (from Gamma API).
    ///
    /// - 0 bps → FeeFree
    /// - 1-10 bps → Sports (Polymarket uses ~1.75 bps for sports)
    /// - >10 bps → Crypto (Polymarket uses 25 bps for crypto)
    pub fn from_fee_rate_bps(bps: i64) -> Self {
        if bps <= 0 {
            FeeModel::FeeFree
        } else if bps <= 10 {
            FeeModel::Sports
        } else {
            FeeModel::Crypto
        }
    }

    /// Returns true if this fee model charges no fees.
    pub fn is_fee_free(&self) -> bool {
        matches!(self, FeeModel::FeeFree | FeeModel::FlatBps(0))
    }
}

// ---------------------------------------------------------------------------
// Scalar fee computation (f64, for backtest inner loop)
// ---------------------------------------------------------------------------

/// Compute taker fee using f64 with explicit fee parameters.
///
/// `fee = quantity * price * fee_rate * (price * (1 - price))^exponent`
#[inline]
pub fn scalar_fee_with_params(price: f64, quantity: f64, params: &FeeParams) -> f64 {
    if params.fee_rate == 0.0 {
        return 0.0;
    }
    let p_comp = price * (1.0 - price);
    let base = match params.exponent {
        1 => p_comp,
        2 => p_comp * p_comp,
        n => p_comp.powi(n as i32),
    };
    quantity * price * params.fee_rate * base
}

/// Compute taker fee for crypto markets (legacy convenience function).
///
/// `fee = quantity * price * 0.25 * (price * (1 - price))^2`
#[inline]
pub fn scalar_fee(price: f64, quantity: f64) -> f64 {
    scalar_fee_with_params(price, quantity, &FeeParams::CRYPTO)
}

/// Compute maker rebate: `rebate = taker_fee * rebate_rate`.
#[inline]
pub fn maker_rebate(taker_fee: f64, params: &FeeParams) -> f64 {
    taker_fee * params.maker_rebate_rate
}

/// Compute fee according to the selected [`FeeModel`].
pub fn compute_fee(model: &FeeModel, price: f64, quantity: f64) -> f64 {
    match model {
        FeeModel::Crypto => scalar_fee_with_params(price, quantity, &FeeParams::CRYPTO),
        FeeModel::Sports => scalar_fee_with_params(price, quantity, &FeeParams::SPORTS),
        FeeModel::FeeFree => 0.0,
        FeeModel::FlatBps(bps) => {
            let rate = *bps as f64 / 10_000.0;
            price * quantity * rate
        }
    }
}

// ---------------------------------------------------------------------------
// Decimal-based fee model (for execution precision)
// ---------------------------------------------------------------------------

use rust_decimal::Decimal;

/// Polymarket fee calculator using Decimal (for execution-layer precision).
///
/// Supports per-market fee parameters via `calculate_fee_with_params`.
///
/// Formula: `fee = qty * price * fee_rate * (p * (1 - p))^exponent`
#[derive(Debug, Clone)]
pub struct PolymarketFeeModel;

impl PolymarketFeeModel {
    /// Calculate the taker fee with explicit parameters.
    ///
    /// If `maker` is `true` the fee is zero.
    pub fn calculate_fee_with_params(
        price: Decimal,
        quantity: Decimal,
        maker: bool,
        params: &FeeParams,
    ) -> Decimal {
        if maker || params.fee_rate == 0.0 {
            return Decimal::ZERO;
        }

        let fee_rate = Decimal::try_from(params.fee_rate).unwrap_or(Decimal::ZERO);
        let complement = Decimal::ONE - price;
        let p_times_comp = price * complement;

        let base = match params.exponent {
            1 => p_times_comp,
            2 => p_times_comp * p_times_comp,
            _ => {
                let mut result = Decimal::ONE;
                for _ in 0..params.exponent {
                    result *= p_times_comp;
                }
                result
            }
        };

        let fee = quantity * price * fee_rate * base;
        fee.round_dp(6)
    }

    /// Calculate the taker fee for crypto markets (legacy default).
    ///
    /// If `maker` is `true` the fee is zero.
    pub fn calculate_fee(price: Decimal, quantity: Decimal, maker: bool) -> Decimal {
        Self::calculate_fee_with_params(price, quantity, maker, &FeeParams::CRYPTO)
    }

    /// Maker rebate with explicit rebate rate.
    pub fn maker_rebate_with_rate(counterparty_fee: Decimal, rebate_rate: f64) -> Decimal {
        let rate = Decimal::try_from(rebate_rate).unwrap_or(Decimal::ZERO);
        let rebate = counterparty_fee * rate;
        rebate.round_dp(6)
    }

    /// 20% of the taker fee (crypto default).
    pub fn maker_rebate(counterparty_fee: Decimal) -> Decimal {
        Self::maker_rebate_with_rate(counterparty_fee, 0.20)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // --- FeeModel::from_category ---

    #[test]
    fn test_from_category_crypto() {
        assert_eq!(FeeModel::from_category("Crypto"), FeeModel::Crypto);
        assert_eq!(FeeModel::from_category("Bitcoin Price"), FeeModel::Crypto);
        assert_eq!(FeeModel::from_category("Ethereum"), FeeModel::Crypto);
    }

    #[test]
    fn test_from_category_sports() {
        assert_eq!(FeeModel::from_category("Sports"), FeeModel::Sports);
        assert_eq!(FeeModel::from_category("NBA"), FeeModel::Sports);
        assert_eq!(FeeModel::from_category("NFL Playoffs"), FeeModel::Sports);
        assert_eq!(FeeModel::from_category("Soccer"), FeeModel::Sports);
        assert_eq!(FeeModel::from_category("MMA"), FeeModel::Sports);
    }

    #[test]
    fn test_from_category_fee_free() {
        assert_eq!(FeeModel::from_category("Politics"), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_category("Economics"), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_category("Pop Culture"), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_category("World Events"), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_category(""), FeeModel::FeeFree);
    }

    #[test]
    fn test_from_category_case_insensitive() {
        assert_eq!(FeeModel::from_category("CRYPTO"), FeeModel::Crypto);
        assert_eq!(FeeModel::from_category("sports"), FeeModel::Sports);
        assert_eq!(FeeModel::from_category("POLITICS"), FeeModel::FeeFree);
    }

    #[test]
    fn test_from_fee_rate_bps() {
        assert_eq!(FeeModel::from_fee_rate_bps(0), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_fee_rate_bps(-1), FeeModel::FeeFree);
        assert_eq!(FeeModel::from_fee_rate_bps(2), FeeModel::Sports);
        assert_eq!(FeeModel::from_fee_rate_bps(10), FeeModel::Sports);
        assert_eq!(FeeModel::from_fee_rate_bps(25), FeeModel::Crypto);
        assert_eq!(FeeModel::from_fee_rate_bps(100), FeeModel::Crypto);
    }

    #[test]
    fn test_is_fee_free() {
        assert!(FeeModel::FeeFree.is_fee_free());
        assert!(FeeModel::FlatBps(0).is_fee_free());
        assert!(!FeeModel::Crypto.is_fee_free());
        assert!(!FeeModel::Sports.is_fee_free());
        assert!(!FeeModel::FlatBps(10).is_fee_free());
    }

    // --- FeeParams ---

    #[test]
    fn test_fee_params_constants() {
        assert_eq!(FeeParams::CRYPTO.fee_rate, 0.25);
        assert_eq!(FeeParams::CRYPTO.exponent, 2);
        assert_eq!(FeeParams::CRYPTO.maker_rebate_rate, 0.20);

        assert_eq!(FeeParams::SPORTS.fee_rate, 0.0175);
        assert_eq!(FeeParams::SPORTS.exponent, 1);
        assert_eq!(FeeParams::SPORTS.maker_rebate_rate, 0.25);

        assert_eq!(FeeParams::FEE_FREE.fee_rate, 0.0);
    }

    // --- scalar_fee (crypto, legacy) ---
    // Formula: fee = qty * p * 0.25 * (p*(1-p))^2

    #[test]
    fn test_scalar_fee_at_half() {
        // fee = 100 * 0.5 * 0.25 * (0.25)^2 = 0.78125
        let fee = scalar_fee(0.5, 100.0);
        assert!((fee - 0.78125).abs() < 1e-10);
    }

    #[test]
    fn test_scalar_fee_at_zero() {
        assert_eq!(scalar_fee(0.0, 100.0), 0.0);
    }

    #[test]
    fn test_scalar_fee_at_one() {
        assert!((scalar_fee(1.0, 100.0)).abs() < 1e-15);
    }

    // --- scalar_fee_with_params ---

    #[test]
    fn test_sports_fee_at_half() {
        // fee = 100 * 0.5 * 0.0175 * (0.5*0.5) = 0.21875
        let fee = scalar_fee_with_params(0.5, 100.0, &FeeParams::SPORTS);
        assert!((fee - 0.21875).abs() < 1e-10);
    }

    #[test]
    fn test_sports_fee_at_quarter() {
        // fee = 100 * 0.25 * 0.0175 * (0.25*0.75) = 0.08203125
        let fee = scalar_fee_with_params(0.25, 100.0, &FeeParams::SPORTS);
        assert!((fee - 0.08203125).abs() < 1e-10);
    }

    #[test]
    fn test_fee_free_params() {
        let fee = scalar_fee_with_params(0.5, 100.0, &FeeParams::FEE_FREE);
        assert_eq!(fee, 0.0);
    }

    #[test]
    fn test_crypto_fee_matches_scalar_fee() {
        let f1 = scalar_fee(0.5, 100.0);
        let f2 = scalar_fee_with_params(0.5, 100.0, &FeeParams::CRYPTO);
        assert!((f1 - f2).abs() < 1e-15);
    }

    // --- maker_rebate ---

    #[test]
    fn test_maker_rebate_crypto() {
        // 20% of 0.78125 = 0.15625
        let rebate = maker_rebate(0.78125, &FeeParams::CRYPTO);
        assert!((rebate - 0.15625).abs() < 1e-10);
    }

    #[test]
    fn test_maker_rebate_sports() {
        // 25% of 0.21875 = 0.05468750
        let rebate = maker_rebate(0.21875, &FeeParams::SPORTS);
        assert!((rebate - 0.0546875).abs() < 1e-10);
    }

    // --- compute_fee ---

    #[test]
    fn test_compute_fee_crypto() {
        let fee = compute_fee(&FeeModel::Crypto, 0.5, 100.0);
        assert!((fee - 0.78125).abs() < 1e-10);
    }

    #[test]
    fn test_compute_fee_sports() {
        let fee = compute_fee(&FeeModel::Sports, 0.5, 100.0);
        assert!((fee - 0.21875).abs() < 1e-10);
    }

    #[test]
    fn test_compute_fee_fee_free() {
        let fee = compute_fee(&FeeModel::FeeFree, 0.5, 100.0);
        assert_eq!(fee, 0.0);
    }

    #[test]
    fn test_compute_fee_flat_bps() {
        // 200 bps = 2%
        let fee = compute_fee(&FeeModel::FlatBps(200), 0.5, 100.0);
        assert!((fee - 1.0).abs() < 1e-10); // 0.5 * 100 * 0.02
    }

    #[test]
    fn test_compute_fee_zero_bps() {
        let fee = compute_fee(&FeeModel::FlatBps(0), 0.5, 100.0);
        assert_eq!(fee, 0.0);
    }

    #[test]
    fn test_fee_model_default() {
        assert_eq!(FeeModel::default(), FeeModel::Crypto);
    }

    // --- PolymarketFeeModel (Decimal) ---

    #[test]
    fn test_decimal_taker_fee_at_half() {
        // fee = 100 * 0.5 * 0.25 * 0.0625 = 0.78125
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.5), dec!(100), false);
        assert_eq!(fee, dec!(0.78125));
    }

    #[test]
    fn test_decimal_taker_fee_at_zero() {
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.0), dec!(100), false);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_decimal_taker_fee_at_one() {
        let fee = PolymarketFeeModel::calculate_fee(dec!(1.0), dec!(100), false);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_decimal_maker_fee_is_zero() {
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.5), dec!(100), true);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_decimal_maker_rebate() {
        // 20% of 0.78125 = 0.156250
        let rebate = PolymarketFeeModel::maker_rebate(dec!(0.78125));
        assert_eq!(rebate, dec!(0.15625));
    }

    #[test]
    fn test_decimal_sports_fee() {
        // fee = 100 * 0.5 * 0.0175 * (0.5*0.5) = 0.21875
        let fee = PolymarketFeeModel::calculate_fee_with_params(
            dec!(0.5),
            dec!(100),
            false,
            &FeeParams::SPORTS,
        );
        assert_eq!(fee, dec!(0.21875));
    }

    #[test]
    fn test_decimal_sports_maker_rebate() {
        // 25% of 0.21875 = 0.054688 (rounded to 6dp)
        let rebate = PolymarketFeeModel::maker_rebate_with_rate(dec!(0.21875), 0.25);
        assert_eq!(rebate, dec!(0.054688));
    }

    #[test]
    fn test_decimal_fee_free() {
        let fee = PolymarketFeeModel::calculate_fee_with_params(
            dec!(0.5),
            dec!(100),
            false,
            &FeeParams::FEE_FREE,
        );
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_fee_near_zero_price() {
        // fee = 100 * 0.01 * 0.25 * (0.0099)^2 = 0.0000245025 → rounds to 0.000025
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.01), dec!(100), false);
        assert_eq!(fee, dec!(0.000025));
    }

    #[test]
    fn test_fee_near_one_price() {
        // fee = 100 * 0.99 * 0.25 * (0.0099)^2 = 0.002426 (rounded)
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.99), dec!(100), false);
        assert_eq!(fee, dec!(0.002426));
    }

    #[test]
    fn test_fee_at_quarter() {
        // fee = 100 * 0.25 * 0.25 * (0.1875)^2 = 0.219727 (rounded)
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.25), dec!(100), false);
        assert_eq!(fee, dec!(0.219727));
    }

    #[test]
    fn test_fee_at_three_quarters() {
        // fee = 100 * 0.75 * 0.25 * (0.1875)^2 = 0.65918 (rounded)
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.75), dec!(100), false);
        assert_eq!(fee, dec!(0.65918));
    }

    #[test]
    fn test_fee_zero_quantity() {
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.5), dec!(0), false);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_fee_large_quantity() {
        // fee = 1000000 * 0.5 * 0.25 * 0.0625 = 7812.5
        let fee = PolymarketFeeModel::calculate_fee(dec!(0.5), dec!(1000000), false);
        assert_eq!(fee, dec!(7812.5));
    }

    #[test]
    fn test_rebate_zero() {
        let rebate = PolymarketFeeModel::maker_rebate(dec!(0));
        assert_eq!(rebate, dec!(0));
    }

    #[test]
    fn test_fee_nonneg_for_valid_prices() {
        for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100] {
            let price = Decimal::new(p, 2);
            let fee = PolymarketFeeModel::calculate_fee(price, dec!(100), false);
            assert!(
                fee >= dec!(0),
                "fee should be >= 0 for price={price}, got {fee}"
            );
        }
    }

    // --- Mixed-market backtest scenario ---

    #[test]
    fn test_mixed_market_fees() {
        let price = 0.5;
        let qty = 100.0;

        let crypto_fee = compute_fee(&FeeModel::Crypto, price, qty);
        let sports_fee = compute_fee(&FeeModel::Sports, price, qty);
        let free_fee = compute_fee(&FeeModel::FeeFree, price, qty);

        // Crypto > Sports > FeeFree
        assert!(crypto_fee > sports_fee);
        assert!(sports_fee > free_fee);
        assert_eq!(free_fee, 0.0);

        // Verify magnitudes with corrected formula
        assert!((crypto_fee - 0.78125).abs() < 1e-10);
        assert!((sports_fee - 0.21875).abs() < 1e-10);
    }

    #[test]
    fn test_fee_not_symmetric() {
        // With the price factor, fees are NOT symmetric: fee(0.25) < fee(0.75)
        let fee_25 = scalar_fee_with_params(0.25, 100.0, &FeeParams::SPORTS);
        let fee_75 = scalar_fee_with_params(0.75, 100.0, &FeeParams::SPORTS);
        assert!(fee_25 < fee_75, "fee at 0.25 should be less than at 0.75");
    }
}
