use rust_decimal::Decimal;

/// Calculate the trading fee for a Polymarket order.
///
/// # Formula
///
/// ```text
/// fee = quantity * fee_rate * (p * (1 - p))^exponent
/// ```
///
/// For crypto markets (fee_rate=0.25, exponent=2):
/// `fee = quantity * 0.25 * p² * (1 - p)²`
/// Max effective rate is 1.56% at p=0.50.
///
/// For sports markets (fee_rate=0.0175, exponent=1):
/// `fee = quantity * 0.0175 * p * (1 - p)`
/// Max effective rate is 0.4375% at p=0.50.
///
/// # Arguments
///
/// * `price` - The order price as a probability (0..1).
/// * `quantity` - The order size in shares.
/// * `fee_rate_bps` - Fee rate in basis points (100 = 1x, 50 = 0.5x, etc.).
/// * `exponent` - Exponent on the p*(1-p) term (2 for crypto, 1 for sports).
pub fn calculate_fee(
    price: Decimal,
    quantity: Decimal,
    fee_rate_bps: u32,
    exponent: u32,
) -> Decimal {
    if fee_rate_bps == 0 {
        return Decimal::ZERO;
    }

    let quarter = Decimal::new(25, 2); // 0.25
    let complement = Decimal::ONE - price;
    let p_times_comp = price * complement; // p * (1 - p)

    let base = match exponent {
        1 => p_times_comp,
        2 => p_times_comp * p_times_comp,
        _ => {
            let mut result = Decimal::ONE;
            for _ in 0..exponent {
                result *= p_times_comp;
            }
            result
        }
    };

    let base_fee = quantity * quarter * base;

    // Scale by the fee rate (100 = 1x multiplier, 50 = 0.5x, etc.).
    let rate_multiplier = Decimal::new(fee_rate_bps as i64, 2); // 100 -> 1.00

    base_fee * rate_multiplier
}

/// Calculate the trading fee with default crypto parameters (exponent=2).
///
/// Convenience wrapper for backward compatibility.
pub fn calculate_fee_crypto(price: Decimal, quantity: Decimal, fee_rate_bps: u32) -> Decimal {
    calculate_fee(price, quantity, fee_rate_bps, 2)
}

/// Calculate the trading fee with sports parameters (exponent=1).
pub fn calculate_fee_sports(price: Decimal, quantity: Decimal, fee_rate_bps: u32) -> Decimal {
    calculate_fee(price, quantity, fee_rate_bps, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // ========================================================================
    // Core fee tests (crypto, exponent=2)
    // ========================================================================

    #[test]
    fn test_standard_fee() {
        // p=0.5, qty=100, rate=100bps (1x), exponent=2
        // fee = 100 * 0.25 * (0.5*0.5)^2 * 1.00 = 1.5625
        let fee = calculate_fee(dec!(0.5), dec!(100), 100, 2);
        assert_eq!(fee, dec!(1.5625));
    }

    #[test]
    fn test_zero_price() {
        let fee = calculate_fee(dec!(0.0), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_one_price() {
        let fee = calculate_fee(dec!(1.0), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_half_rate() {
        let fee = calculate_fee(dec!(0.5), dec!(100), 50, 2);
        assert_eq!(fee, dec!(0.78125));
    }

    // ========================================================================
    // Sports fee tests (exponent=1)
    // ========================================================================

    #[test]
    fn test_sports_fee_at_half() {
        // p=0.5, qty=100, rate=100bps (1x), exponent=1
        // fee = 100 * 0.25 * (0.5*0.5)^1 * 1.00 = 100 * 0.25 * 0.25 = 6.25
        // Wait, the formula uses fee_rate=0.25 as the base, then multiplied by rate_multiplier.
        // For sports, the actual fee_rate should be 0.0175, but this function uses 0.25 * bps/100.
        // So for sports: fee_rate_bps would need to be 7 (0.0175 / 0.25 * 100 = 7)
        let fee = calculate_fee(dec!(0.5), dec!(100), 7, 1);
        // fee = 100 * 0.25 * 0.25 * 0.07 = 0.4375
        assert_eq!(fee, dec!(0.4375));
    }

    #[test]
    fn test_sports_convenience() {
        let fee = calculate_fee_sports(dec!(0.5), dec!(100), 7);
        assert_eq!(fee, dec!(0.4375));
    }

    #[test]
    fn test_crypto_convenience() {
        let fee = calculate_fee_crypto(dec!(0.5), dec!(100), 100);
        assert_eq!(fee, dec!(1.5625));
    }

    // ========================================================================
    // Zero bps (fee waiver)
    // ========================================================================

    #[test]
    fn test_zero_bps_fee() {
        let fee = calculate_fee(dec!(0.5), dec!(100), 0, 2);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_zero_bps_with_large_quantity() {
        let fee = calculate_fee(dec!(0.7), dec!(1000000), 0, 2);
        assert_eq!(fee, dec!(0));
    }

    // ========================================================================
    // Negative price handling
    // ========================================================================

    #[test]
    fn test_negative_price() {
        let fee = calculate_fee(dec!(-0.1), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.3025));
    }

    #[test]
    fn test_negative_price_minus_one() {
        let fee = calculate_fee(dec!(-1.0), dec!(100), 100, 2);
        assert_eq!(fee, dec!(100.0));
    }

    // ========================================================================
    // Extreme quantities
    // ========================================================================

    #[test]
    fn test_very_large_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(1000000), 100, 2);
        assert_eq!(fee, dec!(15625));
    }

    #[test]
    fn test_very_small_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0.001), 100, 2);
        assert_eq!(fee, dec!(0.000015625));
    }

    #[test]
    fn test_zero_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0), 100, 2);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_one_share() {
        let fee = calculate_fee(dec!(0.5), dec!(1), 100, 2);
        assert_eq!(fee, dec!(0.015625));
    }

    // ========================================================================
    // Edge case prices
    // ========================================================================

    #[test]
    fn test_price_near_zero() {
        let fee = calculate_fee(dec!(0.01), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.00245025));
    }

    #[test]
    fn test_price_near_one() {
        let fee = calculate_fee(dec!(0.99), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.00245025));
    }

    #[test]
    fn test_price_quarter() {
        let fee = calculate_fee(dec!(0.25), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.87890625));
    }

    #[test]
    fn test_price_three_quarters() {
        let fee = calculate_fee(dec!(0.75), dec!(100), 100, 2);
        assert_eq!(fee, dec!(0.87890625));
    }

    // ========================================================================
    // Fee symmetry
    // ========================================================================

    #[test]
    fn test_fee_symmetric() {
        let fee_25 = calculate_fee(dec!(0.25), dec!(100), 100, 2);
        let fee_75 = calculate_fee(dec!(0.75), dec!(100), 100, 2);
        assert_eq!(fee_25, fee_75);
    }

    #[test]
    fn test_fee_always_nonneg_for_valid_prices() {
        for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100] {
            let price = Decimal::new(p, 2);
            let fee = calculate_fee(price, dec!(100), 100, 2);
            assert!(
                fee >= dec!(0),
                "fee should be >= 0 for price={}, got {}",
                price,
                fee
            );
        }
    }

    // ========================================================================
    // Various bps rates
    // ========================================================================

    #[test]
    fn test_200_bps_double_rate() {
        let fee = calculate_fee(dec!(0.5), dec!(100), 200, 2);
        assert_eq!(fee, dec!(3.125));
    }

    #[test]
    fn test_10_bps_low_rate() {
        let fee = calculate_fee(dec!(0.5), dec!(100), 10, 2);
        assert_eq!(fee, dec!(0.15625));
    }

    #[test]
    fn test_1_bps_minimal_rate() {
        let fee = calculate_fee(dec!(0.5), dec!(100), 1, 2);
        assert_eq!(fee, dec!(0.015625));
    }
}
