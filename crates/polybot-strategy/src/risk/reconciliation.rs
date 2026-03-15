//! Position reconciliation -- compares local state vs API positions.
//!
//! Port of `python/risk/reconciliation.py`.

use std::collections::{BTreeSet, HashMap};

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// A single mismatch between local and API position state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Discrepancy {
    pub market_id: String,
    pub local_qty: Decimal,
    pub api_qty: Decimal,
    pub difference: Decimal,
}

/// Full result of a reconciliation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationResult {
    pub discrepancies: Vec<Discrepancy>,
    pub matched: u32,
    pub local_only: u32,
    pub api_only: u32,
}

impl ReconciliationResult {
    /// Returns `true` if there are no discrepancies.
    pub fn is_clean(&self) -> bool {
        self.discrepancies.is_empty()
    }
}

/// Compares local position state vs what the Polymarket API reports.
#[derive(Debug, Default)]
pub struct PositionReconciler;

impl PositionReconciler {
    pub fn new() -> Self {
        Self
    }

    /// Compare `local_positions` and `api_positions` and return discrepancies.
    ///
    /// Both maps are keyed by `market_id` with quantity as a signed `Decimal`.
    pub fn reconcile(
        &self,
        local_positions: &HashMap<String, Decimal>,
        api_positions: &HashMap<String, Decimal>,
    ) -> ReconciliationResult {
        // Collect all market IDs from both sides, sorted for deterministic output.
        let all_markets: BTreeSet<&String> =
            local_positions.keys().chain(api_positions.keys()).collect();

        let mut discrepancies = Vec::new();
        let mut matched: u32 = 0;
        let mut local_only: u32 = 0;
        let mut api_only: u32 = 0;

        for market_id in &all_markets {
            let local_qty = local_positions
                .get(*market_id)
                .copied()
                .unwrap_or(Decimal::ZERO);
            let api_qty = api_positions
                .get(*market_id)
                .copied()
                .unwrap_or(Decimal::ZERO);
            let diff = local_qty - api_qty;

            let in_local = local_positions.contains_key(*market_id);
            let in_api = api_positions.contains_key(*market_id);

            if diff != Decimal::ZERO {
                discrepancies.push(Discrepancy {
                    market_id: (*market_id).clone(),
                    local_qty,
                    api_qty,
                    difference: diff,
                });

                if in_local && !in_api {
                    local_only += 1;
                    warn!(
                        market_id = market_id.as_str(),
                        local_qty = %local_qty,
                        "reconciliation.local_only"
                    );
                } else if in_api && !in_local {
                    api_only += 1;
                    warn!(
                        market_id = market_id.as_str(),
                        api_qty = %api_qty,
                        "reconciliation.api_only"
                    );
                } else {
                    warn!(
                        market_id = market_id.as_str(),
                        local_qty = %local_qty,
                        api_qty = %api_qty,
                        difference = %diff,
                        "reconciliation.quantity_mismatch"
                    );
                }
            } else {
                matched += 1;
            }
        }

        let result = ReconciliationResult {
            discrepancies,
            matched,
            local_only,
            api_only,
        };

        info!(
            matched = result.matched,
            discrepancies = result.discrepancies.len(),
            local_only = result.local_only,
            api_only = result.api_only,
            "reconciliation.complete"
        );

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn reconciler() -> PositionReconciler {
        PositionReconciler::new()
    }

    // --- Matching ---

    #[test]
    fn test_perfect_match() {
        let local: HashMap<String, Decimal> =
            [("mkt-1".into(), dec!(100)), ("mkt-2".into(), dec!(50))]
                .into_iter()
                .collect();
        let api = local.clone();
        let result = reconciler().reconcile(&local, &api);
        assert!(result.is_clean());
        assert_eq!(result.matched, 2);
        assert_eq!(result.discrepancies.len(), 0);
    }

    #[test]
    fn test_empty_both_sides() {
        let result = reconciler().reconcile(&HashMap::new(), &HashMap::new());
        assert!(result.is_clean());
        assert_eq!(result.matched, 0);
    }

    #[test]
    fn test_single_market_match() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(10))].into_iter().collect();
        let api = local.clone();
        let result = reconciler().reconcile(&local, &api);
        assert!(result.is_clean());
        assert_eq!(result.matched, 1);
    }

    // --- Quantity mismatches ---

    #[test]
    fn test_quantity_mismatch_detected() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(100))].into_iter().collect();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(80))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        assert!(!result.is_clean());
        assert_eq!(result.discrepancies.len(), 1);
        let d = &result.discrepancies[0];
        assert_eq!(d.market_id, "mkt-1");
        assert_eq!(d.local_qty, dec!(100));
        assert_eq!(d.api_qty, dec!(80));
        assert_eq!(d.difference, dec!(20));
    }

    #[test]
    fn test_negative_difference() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(30))].into_iter().collect();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(50))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        let d = &result.discrepancies[0];
        assert_eq!(d.difference, dec!(-20));
    }

    #[test]
    fn test_multiple_mismatches() {
        let local: HashMap<String, Decimal> =
            [("mkt-1".into(), dec!(100)), ("mkt-2".into(), dec!(50))]
                .into_iter()
                .collect();
        let api: HashMap<String, Decimal> =
            [("mkt-1".into(), dec!(90)), ("mkt-2".into(), dec!(60))]
                .into_iter()
                .collect();
        let result = reconciler().reconcile(&local, &api);
        assert_eq!(result.discrepancies.len(), 2);
        assert_eq!(result.matched, 0);
    }

    // --- Missing positions ---

    #[test]
    fn test_local_only_position() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(100))].into_iter().collect();
        let api: HashMap<String, Decimal> = HashMap::new();
        let result = reconciler().reconcile(&local, &api);
        assert_eq!(result.discrepancies.len(), 1);
        assert_eq!(result.local_only, 1);
        let d = &result.discrepancies[0];
        assert_eq!(d.market_id, "mkt-1");
        assert_eq!(d.local_qty, dec!(100));
        assert_eq!(d.api_qty, dec!(0));
    }

    #[test]
    fn test_api_only_position() {
        let local: HashMap<String, Decimal> = HashMap::new();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(75))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        assert_eq!(result.discrepancies.len(), 1);
        assert_eq!(result.api_only, 1);
        let d = &result.discrepancies[0];
        assert_eq!(d.market_id, "mkt-1");
        assert_eq!(d.local_qty, dec!(0));
        assert_eq!(d.api_qty, dec!(75));
    }

    #[test]
    fn test_mixed_match_and_discrepancy() {
        let local: HashMap<String, Decimal> = [
            ("mkt-1".into(), dec!(100)), // match
            ("mkt-2".into(), dec!(50)),  // mismatch
            ("mkt-3".into(), dec!(25)),  // local only
        ]
        .into_iter()
        .collect();
        let api: HashMap<String, Decimal> = [
            ("mkt-1".into(), dec!(100)), // match
            ("mkt-2".into(), dec!(60)),  // mismatch
            ("mkt-4".into(), dec!(30)),  // api only
        ]
        .into_iter()
        .collect();
        let result = reconciler().reconcile(&local, &api);
        assert_eq!(result.matched, 1);
        assert_eq!(result.local_only, 1);
        assert_eq!(result.api_only, 1);
        assert_eq!(result.discrepancies.len(), 3); // mkt-2, mkt-3, mkt-4
    }

    // --- Edge cases ---

    #[test]
    fn test_zero_quantity_treated_as_match() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(0))].into_iter().collect();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(0))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        assert!(result.is_clean());
    }

    #[test]
    fn test_negative_quantities() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(-50))].into_iter().collect();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(-50))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        assert!(result.is_clean());
    }

    #[test]
    fn test_negative_quantity_mismatch() {
        let local: HashMap<String, Decimal> = [("mkt-1".into(), dec!(-50))].into_iter().collect();
        let api: HashMap<String, Decimal> = [("mkt-1".into(), dec!(-30))].into_iter().collect();
        let result = reconciler().reconcile(&local, &api);
        let d = &result.discrepancies[0];
        assert_eq!(d.difference, dec!(-20));
    }

    #[test]
    fn test_is_clean_true() {
        let result = ReconciliationResult {
            discrepancies: vec![],
            matched: 3,
            local_only: 0,
            api_only: 0,
        };
        assert!(result.is_clean());
    }

    #[test]
    fn test_is_clean_false() {
        let result = ReconciliationResult {
            discrepancies: vec![Discrepancy {
                market_id: "x".to_string(),
                local_qty: dec!(1),
                api_qty: dec!(2),
                difference: dec!(-1),
            }],
            matched: 0,
            local_only: 0,
            api_only: 0,
        };
        assert!(!result.is_clean());
    }
}
