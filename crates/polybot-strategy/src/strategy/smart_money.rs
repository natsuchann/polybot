//! On-chain wallet tracking (smart money) strategy.
//!
//! Tracks known profitable wallets on Polymarket and mirrors their positions
//! when consensus among smart wallets exceeds a configurable threshold.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::{ConfidenceLevel, Market, Signal, SignalDirection};

// ---------------------------------------------------------------------------
// Config & types
// ---------------------------------------------------------------------------

/// Configuration for the smart money strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartMoneyConfig {
    /// Minimum lifetime PnL for a wallet to be considered "smart".
    pub min_wallet_pnl: f64,
    /// Minimum trade size to track.
    pub min_trade_size: Decimal,
    /// Fraction of smart wallets that must agree (0.0 to 1.0).
    pub consensus_threshold: f64,
    /// Hours after which a trade is considered stale.
    pub staleness_hours: u64,
}

impl Default for SmartMoneyConfig {
    fn default() -> Self {
        Self {
            min_wallet_pnl: 10_000.0,
            min_trade_size: Decimal::new(50, 0),
            consensus_threshold: 0.6,
            staleness_hours: 24,
        }
    }
}

/// Profile of a tracked wallet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletProfile {
    pub address: String,
    pub total_pnl: f64,
    pub win_rate: f64,
    pub avg_trade_size: Decimal,
    pub last_active: DateTime<Utc>,
    #[serde(default)]
    pub specialty_categories: Vec<String>,
}

/// A single on-chain trade observed from a tracked wallet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletTrade {
    pub wallet: String,
    pub market_id: String,
    /// "yes" or "no".
    pub side: String,
    pub size: Decimal,
    pub price: Decimal,
    pub timestamp: DateTime<Utc>,
}

/// Aggregated consensus signal from multiple smart wallets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusSignal {
    pub market_id: String,
    /// "long" or "short".
    pub direction: String,
    /// Strength of consensus in [0.0, 1.0].
    pub strength: f64,
    pub participating_wallets: Vec<String>,
    pub total_volume: Decimal,
}

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------

/// Smart money wallet tracking strategy.
///
/// Targets 50-200 bps by mirroring positions of historically profitable
/// on-chain wallets when their consensus exceeds the threshold.
#[derive(Debug)]
pub struct SmartMoneyStrategy {
    pub config: SmartMoneyConfig,
    wallets: HashMap<String, WalletProfile>,
    recent_trades: Vec<WalletTrade>,
}

impl SmartMoneyStrategy {
    pub fn new(config: SmartMoneyConfig) -> Self {
        Self {
            config,
            wallets: HashMap::new(),
            recent_trades: Vec::new(),
        }
    }

    /// Register a wallet profile for tracking.
    ///
    /// Only wallets meeting the minimum PnL threshold are accepted.
    pub fn register_wallet(&mut self, profile: WalletProfile) {
        if profile.total_pnl < self.config.min_wallet_pnl {
            return;
        }

        info!(
            address = profile.address.as_str(),
            pnl = profile.total_pnl,
            win_rate = profile.win_rate,
            "smart_money.wallet_registered"
        );

        self.wallets.insert(profile.address.clone(), profile);
    }

    /// Ingest a trade from the on-chain feed.
    ///
    /// Only trades from registered wallets that meet minimum size are stored.
    pub fn ingest_trade(&mut self, trade: WalletTrade) {
        // Only track trades from registered wallets.
        if !self.wallets.contains_key(&trade.wallet) {
            return;
        }

        // Skip trades below minimum size.
        if trade.size < self.config.min_trade_size {
            return;
        }

        info!(
            wallet = trade.wallet.as_str(),
            market = trade.market_id.as_str(),
            side = trade.side.as_str(),
            size = %trade.size,
            "smart_money.trade_ingested"
        );

        // Update wallet last_active.
        if let Some(wallet) = self.wallets.get_mut(&trade.wallet) {
            wallet.last_active = trade.timestamp;
        }

        self.recent_trades.push(trade);
    }

    /// Compute consensus among smart wallets for a given market.
    ///
    /// Aggregates recent trades by direction and returns a consensus signal
    /// if the threshold is met.
    pub fn compute_consensus(&self, market_id: &str) -> Option<ConsensusSignal> {
        let market_trades: Vec<&WalletTrade> = self
            .recent_trades
            .iter()
            .filter(|t| t.market_id == market_id)
            .collect();

        if market_trades.is_empty() {
            return None;
        }

        // Aggregate by direction.
        let mut yes_wallets: Vec<String> = Vec::new();
        let mut no_wallets: Vec<String> = Vec::new();
        let mut yes_volume = Decimal::ZERO;
        let mut no_volume = Decimal::ZERO;

        for trade in &market_trades {
            if trade.side == "yes" {
                if !yes_wallets.contains(&trade.wallet) {
                    yes_wallets.push(trade.wallet.clone());
                }
                yes_volume += trade.size;
            } else {
                if !no_wallets.contains(&trade.wallet) {
                    no_wallets.push(trade.wallet.clone());
                }
                no_volume += trade.size;
            }
        }

        let total_unique_wallets = {
            let mut all: Vec<&String> = market_trades.iter().map(|t| &t.wallet).collect();
            all.sort();
            all.dedup();
            all.len()
        };

        if total_unique_wallets == 0 {
            return None;
        }

        // Determine majority direction.
        let (direction, participating, volume) = if yes_wallets.len() >= no_wallets.len() {
            ("long".to_string(), yes_wallets, yes_volume)
        } else {
            ("short".to_string(), no_wallets, no_volume)
        };

        let strength = participating.len() as f64 / total_unique_wallets as f64;

        if strength < self.config.consensus_threshold {
            return None;
        }

        info!(
            market_id = market_id,
            direction = direction.as_str(),
            strength = strength,
            wallets = participating.len(),
            volume = %volume,
            "smart_money.consensus"
        );

        Some(ConsensusSignal {
            market_id: market_id.to_string(),
            direction,
            strength,
            participating_wallets: participating,
            total_volume: volume,
        })
    }

    /// Generate a trading signal when smart money consensus is strong.
    pub fn generate_signal(&self, market: &Market) -> Option<Signal> {
        let consensus = self.compute_consensus(&market.market_id)?;

        let direction = if consensus.direction == "long" {
            SignalDirection::Long
        } else {
            SignalDirection::Short
        };

        let confidence = if consensus.strength >= 0.9 {
            ConfidenceLevel::VeryHigh
        } else if consensus.strength >= 0.75 {
            ConfidenceLevel::High
        } else {
            ConfidenceLevel::Medium
        };

        let price = Decimal::try_from(market.yes_price).unwrap_or(Decimal::ZERO);

        // Scale quantity by consensus strength.
        let base_quantity = Decimal::new(25, 0);
        let strength_dec = Decimal::try_from(consensus.strength).unwrap_or(Decimal::ONE);
        let quantity = (base_quantity * strength_dec).round_dp(0);

        let mut metadata = HashMap::new();
        metadata.insert(
            "consensus_strength".to_string(),
            serde_json::json!(consensus.strength),
        );
        metadata.insert(
            "wallet_count".to_string(),
            serde_json::json!(consensus.participating_wallets.len()),
        );
        metadata.insert(
            "total_volume".to_string(),
            serde_json::json!(consensus.total_volume.to_string()),
        );

        Some(Signal {
            direction,
            strength: consensus.strength,
            price,
            quantity,
            market_id: market.market_id.clone(),
            strategy: "smart_money".to_string(),
            confidence,
            metadata,
            timestamp: Utc::now(),
        })
    }

    /// Remove trades older than the staleness cutoff.
    pub fn prune_stale_trades(&mut self, cutoff: DateTime<Utc>) {
        let before = self.recent_trades.len();
        self.recent_trades.retain(|t| t.timestamp >= cutoff);
        let pruned = before - self.recent_trades.len();

        if pruned > 0 {
            info!(
                pruned = pruned,
                remaining = self.recent_trades.len(),
                "smart_money.pruned_stale"
            );
        }
    }

    /// Number of registered wallets.
    pub fn wallet_count(&self) -> usize {
        self.wallets.len()
    }

    /// Number of recent trades in the buffer.
    pub fn trade_count(&self) -> usize {
        self.recent_trades.len()
    }
}

impl Default for SmartMoneyStrategy {
    fn default() -> Self {
        Self::new(SmartMoneyConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use rust_decimal_macros::dec;

    fn make_wallet(address: &str, pnl: f64, win_rate: f64) -> WalletProfile {
        WalletProfile {
            address: address.to_string(),
            total_pnl: pnl,
            win_rate,
            avg_trade_size: dec!(100),
            last_active: Utc::now(),
            specialty_categories: vec![],
        }
    }

    fn make_trade(wallet: &str, market_id: &str, side: &str, size: Decimal) -> WalletTrade {
        WalletTrade {
            wallet: wallet.to_string(),
            market_id: market_id.to_string(),
            side: side.to_string(),
            size,
            price: dec!(0.50),
            timestamp: Utc::now(),
        }
    }

    fn make_market(market_id: &str, yes_price: f64) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: format!("Will {} happen?", market_id),
            yes_price,
            no_price: 1.0 - yes_price,
            volume: 10000.0,
            liquidity: 5000.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    // --- Wallet registration ---

    #[test]
    fn test_register_wallet_above_threshold() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xabc", 50000.0, 0.65));
        assert_eq!(strat.wallet_count(), 1);
    }

    #[test]
    fn test_reject_wallet_below_threshold() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xpoor", 500.0, 0.45));
        assert_eq!(strat.wallet_count(), 0);
    }

    #[test]
    fn test_register_multiple_wallets() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));
        strat.register_wallet(make_wallet("0xc", 15000.0, 0.55));
        assert_eq!(strat.wallet_count(), 3);
    }

    // --- Trade ingestion ---

    #[test]
    fn test_ingest_trade_from_registered_wallet() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xabc", 50000.0, 0.65));
        strat.ingest_trade(make_trade("0xabc", "mkt-1", "yes", dec!(100)));
        assert_eq!(strat.trade_count(), 1);
    }

    #[test]
    fn test_ignore_trade_from_unregistered_wallet() {
        let mut strat = SmartMoneyStrategy::default();
        strat.ingest_trade(make_trade("0xunknown", "mkt-1", "yes", dec!(100)));
        assert_eq!(strat.trade_count(), 0);
    }

    #[test]
    fn test_ignore_trade_below_min_size() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xabc", 50000.0, 0.65));
        strat.ingest_trade(make_trade("0xabc", "mkt-1", "yes", dec!(10))); // below 50 min
        assert_eq!(strat.trade_count(), 0);
    }

    // --- Consensus ---

    #[test]
    fn test_consensus_with_majority() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));
        strat.register_wallet(make_wallet("0xc", 15000.0, 0.55));

        strat.ingest_trade(make_trade("0xa", "mkt-1", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xb", "mkt-1", "yes", dec!(200)));
        strat.ingest_trade(make_trade("0xc", "mkt-1", "no", dec!(50)));

        let consensus = strat.compute_consensus("mkt-1");
        assert!(consensus.is_some());
        let cs = consensus.unwrap();
        assert_eq!(cs.direction, "long");
        assert!((cs.strength - 0.6666).abs() < 0.01);
        assert_eq!(cs.participating_wallets.len(), 2);
    }

    #[test]
    fn test_no_consensus_below_threshold() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));
        strat.register_wallet(make_wallet("0xc", 15000.0, 0.55));
        strat.register_wallet(make_wallet("0xd", 25000.0, 0.65));

        strat.ingest_trade(make_trade("0xa", "mkt-2", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xb", "mkt-2", "no", dec!(100)));
        strat.ingest_trade(make_trade("0xc", "mkt-2", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xd", "mkt-2", "no", dec!(100)));

        // 50/50 split, below 0.6 threshold.
        let consensus = strat.compute_consensus("mkt-2");
        assert!(consensus.is_none());
    }

    #[test]
    fn test_no_consensus_for_unknown_market() {
        let strat = SmartMoneyStrategy::default();
        let consensus = strat.compute_consensus("nonexistent");
        assert!(consensus.is_none());
    }

    #[test]
    fn test_consensus_volume_aggregation() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));

        strat.ingest_trade(make_trade("0xa", "mkt-3", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xa", "mkt-3", "yes", dec!(200)));
        strat.ingest_trade(make_trade("0xb", "mkt-3", "yes", dec!(150)));

        let consensus = strat.compute_consensus("mkt-3");
        assert!(consensus.is_some());
        let cs = consensus.unwrap();
        assert_eq!(cs.total_volume, dec!(450));
    }

    // --- Signal generation ---

    #[test]
    fn test_generate_signal_with_consensus() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));

        strat.ingest_trade(make_trade("0xa", "mkt-4", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xb", "mkt-4", "yes", dec!(200)));

        let market = make_market("mkt-4", 0.55);
        let signal = strat.generate_signal(&market);
        assert!(signal.is_some());
        let sig = signal.unwrap();
        assert_eq!(sig.direction, SignalDirection::Long);
        assert_eq!(sig.strategy, "smart_money");
        assert!(sig.strength >= 0.6);
    }

    #[test]
    fn test_no_signal_without_consensus() {
        let strat = SmartMoneyStrategy::default();
        let market = make_market("mkt-5", 0.50);
        let signal = strat.generate_signal(&market);
        assert!(signal.is_none());
    }

    #[test]
    fn test_signal_short_direction() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.register_wallet(make_wallet("0xb", 30000.0, 0.70));

        strat.ingest_trade(make_trade("0xa", "mkt-6", "no", dec!(100)));
        strat.ingest_trade(make_trade("0xb", "mkt-6", "no", dec!(200)));

        let market = make_market("mkt-6", 0.55);
        let signal = strat.generate_signal(&market);
        assert!(signal.is_some());
        assert_eq!(signal.unwrap().direction, SignalDirection::Short);
    }

    // --- Pruning ---

    #[test]
    fn test_prune_stale_trades() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));

        // Add an old trade.
        let mut old_trade = make_trade("0xa", "mkt-7", "yes", dec!(100));
        old_trade.timestamp = Utc::now() - Duration::hours(48);
        strat.recent_trades.push(old_trade);

        // Add a recent trade.
        strat.ingest_trade(make_trade("0xa", "mkt-8", "yes", dec!(100)));

        assert_eq!(strat.trade_count(), 2);

        let cutoff = Utc::now() - Duration::hours(24);
        strat.prune_stale_trades(cutoff);

        assert_eq!(strat.trade_count(), 1);
    }

    #[test]
    fn test_prune_keeps_all_recent() {
        let mut strat = SmartMoneyStrategy::default();
        strat.register_wallet(make_wallet("0xa", 20000.0, 0.60));
        strat.ingest_trade(make_trade("0xa", "mkt-9", "yes", dec!(100)));
        strat.ingest_trade(make_trade("0xa", "mkt-10", "no", dec!(200)));

        let cutoff = Utc::now() - Duration::hours(24);
        strat.prune_stale_trades(cutoff);

        assert_eq!(strat.trade_count(), 2);
    }
}
