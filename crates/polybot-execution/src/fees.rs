use rust_decimal::Decimal;

/// Calculate the trading fee for a Polymarket order.
///
/// # Formula
///
/// ```text
/// fee = quantity * 0.25 * p * (1 - p)^2
/// ```
///
/// where `p` is the price (probability between 0 and 1) and `fee_rate_bps`
/// can scale the base rate (100 = 1x, 50 = 0.5x, etc.).
///
/// # Arguments
///
/// * `price` - The order price as a probability (0..1).
/// * `quantity` - The order size in shares.
/// * `fee_rate_bps` - Fee rate in basis points (100 = standard rate).
pub fn calculate_fee(price: Decimal, quantity: Decimal, fee_rate_bps: u32) -> Decimal {
    let one = Decimal::ONE;
    let quarter = Decimal::new(25, 2); // 0.25
    let complement = one - price;
    let complement_sq = complement * complement;

    let base_fee = quantity * quarter * price * complement_sq;

    // Scale by the fee rate (100 = 1x multiplier, 50 = 0.5x, etc.).
    let rate_multiplier = Decimal::new(fee_rate_bps as i64, 2); // 100 -> 1.00

    base_fee * rate_multiplier
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // ========================================================================
    // Existing tests
    // ========================================================================

    #[test]
    fn test_standard_fee() {
        // p=0.5, qty=100, rate=100bps (1x)
        // fee = 100 * 0.25 * 0.5 * 0.25 * 1.00 = 3.125
        let fee = calculate_fee(dec!(0.5), dec!(100), 100);
        assert_eq!(fee, dec!(3.125));
    }

    #[test]
    fn test_zero_price() {
        let fee = calculate_fee(dec!(0.0), dec!(100), 100);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_one_price() {
        // (1 - 1)^2 = 0, so fee is zero
        let fee = calculate_fee(dec!(1.0), dec!(100), 100);
        assert_eq!(fee, dec!(0.0));
    }

    #[test]
    fn test_half_rate() {
        // Same as standard but with 50bps (0.5x)
        let fee = calculate_fee(dec!(0.5), dec!(100), 50);
        assert_eq!(fee, dec!(1.5625));
    }

    // ========================================================================
    // Negative price handling
    // ========================================================================

    #[test]
    fn test_negative_price() {
        // Negative prices are not valid probabilities, but the formula should
        // compute without panicking. Callers are responsible for validation.
        // fee = qty * 0.25 * (-0.1) * (1 - (-0.1))^2 = qty * 0.25 * (-0.1) * 1.21
        let fee = calculate_fee(dec!(-0.1), dec!(100), 100);
        // = 100 * 0.25 * -0.1 * 1.21 * 1.0 = -3.025
        assert_eq!(fee, dec!(-3.025));
    }

    #[test]
    fn test_negative_price_minus_one() {
        // fee = qty * 0.25 * (-1) * (1-(-1))^2 = qty * 0.25 * -1 * 4
        let fee = calculate_fee(dec!(-1.0), dec!(100), 100);
        // = 100 * 0.25 * -1 * 4 * 1.0 = -100
        assert_eq!(fee, dec!(-100.0));
    }

    // ========================================================================
    // Extreme quantities
    // ========================================================================

    #[test]
    fn test_very_large_quantity() {
        // 1 million shares at p=0.5
        let fee = calculate_fee(dec!(0.5), dec!(1000000), 100);
        // = 1_000_000 * 0.25 * 0.5 * 0.25 * 1.0 = 31250
        assert_eq!(fee, dec!(31250));
    }

    #[test]
    fn test_very_small_quantity() {
        // 0.001 shares at p=0.5
        let fee = calculate_fee(dec!(0.5), dec!(0.001), 100);
        // = 0.001 * 0.25 * 0.5 * 0.25 * 1.0 = 0.00003125
        assert_eq!(fee, dec!(0.00003125));
    }

    #[test]
    fn test_zero_quantity() {
        let fee = calculate_fee(dec!(0.5), dec!(0), 100);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_one_share() {
        let fee = calculate_fee(dec!(0.5), dec!(1), 100);
        // = 1 * 0.25 * 0.5 * 0.25 * 1.0 = 0.03125
        assert_eq!(fee, dec!(0.03125));
    }

    // ========================================================================
    // Zero bps (fee waiver)
    // ========================================================================

    #[test]
    fn test_zero_bps_fee() {
        // 0 bps = 0x multiplier = no fee
        let fee = calculate_fee(dec!(0.5), dec!(100), 0);
        assert_eq!(fee, dec!(0));
    }

    #[test]
    fn test_zero_bps_with_large_quantity() {
        let fee = calculate_fee(dec!(0.7), dec!(1000000), 0);
        assert_eq!(fee, dec!(0));
    }

    // ========================================================================
    // Edge case prices
    // ========================================================================

    #[test]
    fn test_price_near_zero() {
        // p=0.01: fee = 100 * 0.25 * 0.01 * (0.99)^2 * 1.0
        // = 100 * 0.25 * 0.01 * 0.9801 = 0.245025
        let fee = calculate_fee(dec!(0.01), dec!(100), 100);
        assert_eq!(fee, dec!(0.245025));
    }

    #[test]
    fn test_price_near_one() {
        // p=0.99: fee = 100 * 0.25 * 0.99 * (0.01)^2 * 1.0
        // = 100 * 0.25 * 0.99 * 0.0001 = 0.002475
        let fee = calculate_fee(dec!(0.99), dec!(100), 100);
        assert_eq!(fee, dec!(0.002475));
    }

    #[test]
    fn test_price_quarter() {
        // p=0.25: fee = 100 * 0.25 * 0.25 * (0.75)^2 * 1.0
        // = 100 * 0.25 * 0.25 * 0.5625 = 3.515625
        let fee = calculate_fee(dec!(0.25), dec!(100), 100);
        assert_eq!(fee, dec!(3.515625));
    }

    #[test]
    fn test_price_three_quarters() {
        // p=0.75: fee = 100 * 0.25 * 0.75 * (0.25)^2 * 1.0
        // = 100 * 0.25 * 0.75 * 0.0625 = 1.171875
        let fee = calculate_fee(dec!(0.75), dec!(100), 100);
        assert_eq!(fee, dec!(1.171875));
    }

    // ========================================================================
    // Fee symmetry and properties
    // ========================================================================

    #[test]
    fn test_fee_not_symmetric() {
        // The formula f(p) = p * (1-p)^2 is NOT symmetric around 0.5.
        // f(0.25) = 0.25 * 0.75^2 = 0.140625
        // f(0.75) = 0.75 * 0.25^2 = 0.046875
        let fee_25 = calculate_fee(dec!(0.25), dec!(100), 100);
        let fee_75 = calculate_fee(dec!(0.75), dec!(100), 100);
        assert_ne!(fee_25, fee_75);
        // Lower-priced outcomes have higher fees
        assert!(fee_25 > fee_75);
    }

    #[test]
    fn test_fee_always_nonneg_for_valid_prices() {
        // For any p in [0, 1], fee should be >= 0
        for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100] {
            let price = Decimal::new(p, 2);
            let fee = calculate_fee(price, dec!(100), 100);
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
        // 200 bps = 2x multiplier
        let fee = calculate_fee(dec!(0.5), dec!(100), 200);
        // = 3.125 * 2.0 = 6.25
        assert_eq!(fee, dec!(6.25));
    }

    #[test]
    fn test_10_bps_low_rate() {
        // 10 bps = 0.1x multiplier
        let fee = calculate_fee(dec!(0.5), dec!(100), 10);
        // = 3.125 * 0.1 = 0.3125
        assert_eq!(fee, dec!(0.3125));
    }

    #[test]
    fn test_1_bps_minimal_rate() {
        // 1 bps = 0.01x multiplier
        let fee = calculate_fee(dec!(0.5), dec!(100), 1);
        // = 3.125 * 0.01 = 0.03125
        assert_eq!(fee, dec!(0.03125));
    }
}
