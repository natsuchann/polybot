//! Shadow strategy tournament system.
//!
//! Paper-trades N strategies simultaneously, ranks them by Elo rating,
//! and promotes the highest-rated strategy above a threshold as champion.
//! This enables data-driven strategy selection without risking capital.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the tournament system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TournamentConfig {
    /// Number of trades required before evaluation (default 100).
    #[serde(default = "default_evaluation_window")]
    pub evaluation_window: usize,
    /// Elo rating threshold for promotion to champion (default 1600).
    #[serde(default = "default_promotion_threshold")]
    pub promotion_threshold: f64,
    /// Starting Elo rating for new strategies (default 1500).
    #[serde(default = "default_initial_elo")]
    pub initial_elo: f64,
    /// Elo K-factor controlling rating volatility (default 32).
    #[serde(default = "default_k_factor")]
    pub k_factor: f64,
}

fn default_evaluation_window() -> usize {
    100
}
fn default_promotion_threshold() -> f64 {
    1600.0
}
fn default_initial_elo() -> f64 {
    1500.0
}
fn default_k_factor() -> f64 {
    32.0
}

impl Default for TournamentConfig {
    fn default() -> Self {
        Self {
            evaluation_window: default_evaluation_window(),
            promotion_threshold: default_promotion_threshold(),
            initial_elo: default_initial_elo(),
            k_factor: default_k_factor(),
        }
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A paper trade recorded for tournament evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaperTrade {
    pub market_id: String,
    pub direction: String,
    pub entry_price: f64,
    pub exit_price: f64,
    pub pnl: f64,
    pub timestamp: DateTime<Utc>,
}

/// A strategy entry in the tournament with its performance record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyEntry {
    pub name: String,
    pub elo: f64,
    pub wins: u32,
    pub losses: u32,
    pub draws: u32,
    pub total_pnl: f64,
    pub sharpe: f64,
    pub trades: Vec<PaperTrade>,
    pub is_champion: bool,
}

impl StrategyEntry {
    /// Create a new strategy entry with initial Elo rating.
    fn new(name: &str, initial_elo: f64) -> Self {
        Self {
            name: name.to_string(),
            elo: initial_elo,
            wins: 0,
            losses: 0,
            draws: 0,
            total_pnl: 0.0,
            sharpe: 0.0,
            trades: Vec::new(),
            is_champion: false,
        }
    }

    /// Calculate the Sharpe ratio from recorded trades.
    fn calculate_sharpe(&self) -> f64 {
        if self.trades.is_empty() {
            return 0.0;
        }

        let pnls: Vec<f64> = self.trades.iter().map(|t| t.pnl).collect();
        let n = pnls.len() as f64;
        let mean = pnls.iter().sum::<f64>() / n;

        if n < 2.0 {
            return 0.0;
        }

        let variance = pnls.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
        let std_dev = variance.sqrt();

        if std_dev < 1e-10 {
            // Zero variance: all trades identical. Return large value based on mean sign.
            return if mean > 0.0 {
                100.0
            } else if mean < 0.0 {
                -100.0
            } else {
                0.0
            };
        }

        mean / std_dev
    }
}

// ---------------------------------------------------------------------------
// Tournament
// ---------------------------------------------------------------------------

/// Manages a tournament of paper-trading strategies.
///
/// Strategies are ranked by Elo rating. After each evaluation round, pairwise
/// comparisons update ratings. The highest-rated strategy above the promotion
/// threshold becomes the champion — the strategy used for live/paper trading.
pub struct Tournament {
    pub config: TournamentConfig,
    pub strategies: HashMap<String, StrategyEntry>,
    pub champion: Option<String>,
}

impl Tournament {
    /// Create a new tournament with the given configuration.
    pub fn new(config: TournamentConfig) -> Self {
        Self {
            config,
            strategies: HashMap::new(),
            champion: None,
        }
    }

    /// Register a strategy with the initial Elo rating.
    pub fn register_strategy(&mut self, name: &str) {
        let entry = StrategyEntry::new(name, self.config.initial_elo);
        self.strategies.insert(name.to_string(), entry);
        info!(
            strategy = name,
            elo = self.config.initial_elo,
            "tournament.strategy_registered"
        );
    }

    /// Record a paper trade result for a strategy.
    pub fn record_trade(&mut self, strategy: &str, trade: PaperTrade) {
        if let Some(entry) = self.strategies.get_mut(strategy) {
            entry.total_pnl += trade.pnl;
            entry.trades.push(trade);
            entry.sharpe = entry.calculate_sharpe();
        }
    }

    /// Evaluate all strategies by pairwise Elo comparison.
    ///
    /// Each pair of strategies is compared based on their recent Sharpe ratio.
    /// Elo ratings are updated accordingly.
    pub fn evaluate(&mut self) {
        let names: Vec<String> = self.strategies.keys().cloned().collect();

        // Collect sharpe ratios before mutable borrow
        let sharpes: HashMap<String, f64> = self
            .strategies
            .iter()
            .map(|(name, entry)| (name.clone(), entry.calculate_sharpe()))
            .collect();

        // Pairwise comparison
        for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let name_a = &names[i];
                let name_b = &names[j];

                let sharpe_a = sharpes[name_a];
                let sharpe_b = sharpes[name_b];

                let rating_a = self.strategies[name_a].elo;
                let rating_b = self.strategies[name_b].elo;

                let expected_a = Self::elo_expected(rating_a, rating_b);
                let expected_b = 1.0 - expected_a;

                // Determine actual outcome based on Sharpe comparison
                let (actual_a, actual_b) = if (sharpe_a - sharpe_b).abs() < 1e-6 {
                    (0.5, 0.5) // draw
                } else if sharpe_a > sharpe_b {
                    (1.0, 0.0) // A wins
                } else {
                    (0.0, 1.0) // B wins
                };

                let new_rating_a =
                    Self::elo_update(rating_a, expected_a, actual_a, self.config.k_factor);
                let new_rating_b =
                    Self::elo_update(rating_b, expected_b, actual_b, self.config.k_factor);

                // Update entries
                if let Some(entry_a) = self.strategies.get_mut(name_a) {
                    entry_a.elo = new_rating_a;
                    if actual_a > 0.5 {
                        entry_a.wins += 1;
                    } else if actual_a < 0.5 {
                        entry_a.losses += 1;
                    } else {
                        entry_a.draws += 1;
                    }
                }
                if let Some(entry_b) = self.strategies.get_mut(name_b) {
                    entry_b.elo = new_rating_b;
                    if actual_b > 0.5 {
                        entry_b.wins += 1;
                    } else if actual_b < 0.5 {
                        entry_b.losses += 1;
                    } else {
                        entry_b.draws += 1;
                    }
                }
            }
        }
    }

    /// Promote the highest-rated strategy above the promotion threshold.
    ///
    /// Returns `Some(name)` if a champion was promoted, `None` if no strategy
    /// meets the threshold.
    pub fn promote_champion(&mut self) -> Option<String> {
        // Clear current champion
        for entry in self.strategies.values_mut() {
            entry.is_champion = false;
        }

        // Find the strategy with the highest Elo above the threshold
        let best = self
            .strategies
            .iter()
            .filter(|(_, entry)| entry.elo >= self.config.promotion_threshold)
            .max_by(|a, b| {
                a.1.elo
                    .partial_cmp(&b.1.elo)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        if let Some((name, _)) = best {
            let name = name.clone();
            if let Some(entry) = self.strategies.get_mut(&name) {
                entry.is_champion = true;
            }
            self.champion = Some(name.clone());
            info!(champion = %name, "tournament.champion_promoted");
            Some(name)
        } else {
            self.champion = None;
            None
        }
    }

    /// Return strategies sorted by Elo rating (descending).
    pub fn rankings(&self) -> Vec<&StrategyEntry> {
        let mut entries: Vec<&StrategyEntry> = self.strategies.values().collect();
        entries.sort_by(|a, b| {
            b.elo
                .partial_cmp(&a.elo)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        entries
    }

    /// Calculate the expected score for player A.
    ///
    /// `E(A) = 1 / (1 + 10^((Rb - Ra) / 400))`
    pub fn elo_expected(rating_a: f64, rating_b: f64) -> f64 {
        1.0 / (1.0 + 10.0_f64.powf((rating_b - rating_a) / 400.0))
    }

    /// Update an Elo rating given the expected and actual score.
    ///
    /// `R' = R + K * (actual - expected)`
    pub fn elo_update(rating: f64, expected: f64, actual: f64, k: f64) -> f64 {
        rating + k * (actual - expected)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn make_trade(pnl: f64) -> PaperTrade {
        PaperTrade {
            market_id: "mkt-1".to_string(),
            direction: "long".to_string(),
            entry_price: 0.50,
            exit_price: if pnl > 0.0 { 0.60 } else { 0.40 },
            pnl,
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn test_tournament_config_defaults() {
        let config = TournamentConfig::default();
        assert_eq!(config.evaluation_window, 100);
        assert_eq!(config.promotion_threshold, 1600.0);
        assert_eq!(config.initial_elo, 1500.0);
        assert_eq!(config.k_factor, 32.0);
    }

    #[test]
    fn test_register_strategy() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("strat_a");

        assert_eq!(tournament.strategies.len(), 1);
        assert_eq!(tournament.strategies["strat_a"].elo, 1500.0);
        assert_eq!(tournament.strategies["strat_a"].wins, 0);
        assert!(!tournament.strategies["strat_a"].is_champion);
    }

    #[test]
    fn test_register_multiple_strategies() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("strat_a");
        tournament.register_strategy("strat_b");
        tournament.register_strategy("strat_c");

        assert_eq!(tournament.strategies.len(), 3);
    }

    #[test]
    fn test_record_trade() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("strat_a");

        let trade = make_trade(10.0);
        tournament.record_trade("strat_a", trade);

        assert_eq!(tournament.strategies["strat_a"].trades.len(), 1);
        assert!((tournament.strategies["strat_a"].total_pnl - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_record_trade_nonexistent_strategy() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        // Should not panic for unknown strategy
        tournament.record_trade("nonexistent", make_trade(10.0));
        assert!(tournament.strategies.is_empty());
    }

    #[test]
    fn test_elo_expected_equal_ratings() {
        let expected = Tournament::elo_expected(1500.0, 1500.0);
        assert!(
            (expected - 0.5).abs() < 1e-6,
            "expected 0.5, got {}",
            expected
        );
    }

    #[test]
    fn test_elo_expected_higher_rating() {
        let expected = Tournament::elo_expected(1600.0, 1400.0);
        assert!(
            expected > 0.5,
            "higher-rated player should have > 0.5 expected score"
        );
        assert!(expected < 1.0);
    }

    #[test]
    fn test_elo_expected_lower_rating() {
        let expected = Tournament::elo_expected(1400.0, 1600.0);
        assert!(
            expected < 0.5,
            "lower-rated player should have < 0.5 expected score"
        );
        assert!(expected > 0.0);
    }

    #[test]
    fn test_elo_expected_symmetry() {
        let ea = Tournament::elo_expected(1500.0, 1600.0);
        let eb = Tournament::elo_expected(1600.0, 1500.0);
        assert!(
            (ea + eb - 1.0).abs() < 1e-6,
            "expected scores should sum to 1.0"
        );
    }

    #[test]
    fn test_elo_update_win() {
        let rating = 1500.0;
        let expected = 0.5;
        let actual = 1.0;
        let k = 32.0;
        let new_rating = Tournament::elo_update(rating, expected, actual, k);
        assert_eq!(new_rating, 1516.0); // 1500 + 32 * (1.0 - 0.5) = 1516
    }

    #[test]
    fn test_elo_update_loss() {
        let rating = 1500.0;
        let expected = 0.5;
        let actual = 0.0;
        let k = 32.0;
        let new_rating = Tournament::elo_update(rating, expected, actual, k);
        assert_eq!(new_rating, 1484.0); // 1500 + 32 * (0.0 - 0.5) = 1484
    }

    #[test]
    fn test_elo_update_draw() {
        let rating = 1500.0;
        let expected = 0.5;
        let actual = 0.5;
        let k = 32.0;
        let new_rating = Tournament::elo_update(rating, expected, actual, k);
        assert_eq!(new_rating, 1500.0); // no change
    }

    #[test]
    fn test_evaluate_two_strategies() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("winner");
        tournament.register_strategy("loser");

        // Give the winner positive trades
        for _ in 0..10 {
            tournament.record_trade("winner", make_trade(10.0));
        }
        // Give the loser negative trades
        for _ in 0..10 {
            tournament.record_trade("loser", make_trade(-10.0));
        }

        tournament.evaluate();

        assert!(
            tournament.strategies["winner"].elo > tournament.strategies["loser"].elo,
            "winner should have higher Elo"
        );
    }

    #[test]
    fn test_promote_champion_above_threshold() {
        let config = TournamentConfig {
            promotion_threshold: 1500.0, // low threshold for testing
            ..TournamentConfig::default()
        };
        let mut tournament = Tournament::new(config);
        tournament.register_strategy("good_strat");

        // Give it winning trades and evaluate to raise Elo
        tournament.register_strategy("bad_strat");
        for _ in 0..10 {
            tournament.record_trade("good_strat", make_trade(20.0));
            tournament.record_trade("bad_strat", make_trade(-20.0));
        }
        tournament.evaluate();

        let champion = tournament.promote_champion();
        assert!(champion.is_some());
        assert_eq!(champion.unwrap(), "good_strat");
        assert!(tournament.strategies["good_strat"].is_champion);
        assert!(!tournament.strategies["bad_strat"].is_champion);
    }

    #[test]
    fn test_promote_champion_below_threshold() {
        let config = TournamentConfig {
            promotion_threshold: 2000.0, // very high threshold
            initial_elo: 1500.0,
            ..TournamentConfig::default()
        };
        let mut tournament = Tournament::new(config);
        tournament.register_strategy("strat_a");

        let champion = tournament.promote_champion();
        assert!(champion.is_none());
    }

    #[test]
    fn test_rankings_order() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("alpha");
        tournament.register_strategy("beta");
        tournament.register_strategy("gamma");

        // Manually set different Elo ratings
        tournament.strategies.get_mut("alpha").unwrap().elo = 1600.0;
        tournament.strategies.get_mut("beta").unwrap().elo = 1400.0;
        tournament.strategies.get_mut("gamma").unwrap().elo = 1550.0;

        let rankings = tournament.rankings();
        assert_eq!(rankings[0].name, "alpha");
        assert_eq!(rankings[1].name, "gamma");
        assert_eq!(rankings[2].name, "beta");
    }

    #[test]
    fn test_sharpe_ratio_calculation() {
        let mut entry = StrategyEntry::new("test", 1500.0);

        // Consistent positive returns -> high Sharpe
        for _ in 0..20 {
            entry.trades.push(make_trade(10.0));
        }

        let sharpe = entry.calculate_sharpe();
        assert!(
            sharpe > 0.0,
            "sharpe should be positive for consistent gains"
        );
    }

    #[test]
    fn test_sharpe_ratio_empty_trades() {
        let entry = StrategyEntry::new("test", 1500.0);
        assert_eq!(entry.calculate_sharpe(), 0.0);
    }

    #[test]
    fn test_sharpe_ratio_single_trade() {
        let mut entry = StrategyEntry::new("test", 1500.0);
        entry.trades.push(make_trade(10.0));
        assert_eq!(entry.calculate_sharpe(), 0.0); // not enough data
    }

    #[test]
    fn test_paper_trade_serialization() {
        let trade = PaperTrade {
            market_id: "mkt-1".to_string(),
            direction: "long".to_string(),
            entry_price: 0.50,
            exit_price: 0.60,
            pnl: 10.0,
            timestamp: Utc::now(),
        };
        let json = serde_json::to_string(&trade).unwrap();
        let back: PaperTrade = serde_json::from_str(&json).unwrap();
        assert_eq!(back.market_id, "mkt-1");
        assert_eq!(back.pnl, 10.0);
    }

    #[test]
    fn test_evaluate_preserves_total_elo() {
        let mut tournament = Tournament::new(TournamentConfig::default());
        tournament.register_strategy("a");
        tournament.register_strategy("b");

        // Give different trades
        tournament.record_trade("a", make_trade(10.0));
        tournament.record_trade("a", make_trade(5.0));
        tournament.record_trade("b", make_trade(-10.0));
        tournament.record_trade("b", make_trade(-5.0));

        let total_before: f64 = tournament.strategies.values().map(|e| e.elo).sum();
        tournament.evaluate();
        let total_after: f64 = tournament.strategies.values().map(|e| e.elo).sum();

        assert!(
            (total_before - total_after).abs() < 0.01,
            "total Elo should be conserved: before={}, after={}",
            total_before,
            total_after,
        );
    }
}
