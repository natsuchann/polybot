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

    #[test]
    fn test_standard_fee() {
        // p=0.5, qty=100, rate=100bps (1x)
        // fee = 100 * 0.25 * 0.5 * 0.25 = 3.125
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
}
