//! Signal-based backtesting engine with P&L and equity tracking.
//!
//! Port of the Python `backtest/engine.py` module.  Uses f64 for the
//! inner simulation loop and converts to Decimal only for final results.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::info;

use crate::fees::{FeeModel, compute_fee};
use crate::metrics::{
    BacktestMetrics, calmar_ratio, max_drawdown, profit_factor, sharpe_ratio, sortino_ratio,
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for a backtest run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    /// Starting capital.
    pub initial_capital: f64,
    /// Fee model to apply.
    pub fee_model: FeeModel,
    /// Slippage in basis points (applied as price impact).
    pub slippage_bps: u32,
    /// Strategy name tag.
    pub strategy_name: String,
    /// Maximum position size per market (quantity).
    pub max_position_per_market: f64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            initial_capital: 10_000.0,
            fee_model: FeeModel::Crypto,
            slippage_bps: 0,
            strategy_name: "backtest".to_string(),
            max_position_per_market: 200.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Signal / price data
// ---------------------------------------------------------------------------

/// A single trading signal to process in the backtest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestSignal {
    /// Market identifier.
    pub market_id: String,
    /// "buy" or "sell".
    pub side: SignalSide,
    /// Intended execution price (0..1 for prediction markets).
    pub price: f64,
    /// Quantity of contracts.
    pub quantity: f64,
    /// Resolution outcome (1.0 = YES won, 0.0 = NO won).
    /// Only needed for final P&L calculation.
    pub resolution: f64,
    /// Per-signal fee model override. If `Some`, uses this instead of the
    /// engine-level `BacktestConfig::fee_model`. This allows mixed-market
    /// backtests where crypto and fee-free markets coexist.
    #[serde(default)]
    pub fee_model_override: Option<FeeModel>,
    /// How this trade exits (default: hold to resolution).
    #[serde(default = "default_trade_mode")]
    pub trade_mode: TradeMode,
    /// Exit price for pre-resolution exits (used only when trade_mode = PreResolutionExit).
    #[serde(default)]
    pub exit_price: Option<f64>,
    /// Entry timestamp in milliseconds (for tracking hold duration).
    #[serde(default)]
    pub entry_timestamp_ms: Option<i64>,
    /// Exit timestamp in milliseconds (for tracking hold duration).
    #[serde(default)]
    pub exit_timestamp_ms: Option<i64>,
}

fn default_trade_mode() -> TradeMode {
    TradeMode::HoldToResolution
}

/// Side of a backtest signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SignalSide {
    Buy,
    Sell,
}

/// How a trade exits: hold until market resolves, or exit at an intermediate price.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TradeMode {
    /// Existing behavior: P&L = resolution - entry (hold until 0 or 1).
    HoldToResolution,
    /// New: P&L = exit_price - entry (sell position before resolution).
    PreResolutionExit,
}

/// Historical price point for equity curve construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PricePoint {
    pub market_id: String,
    pub price: f64,
    pub timestamp_ms: i64,
}

// ---------------------------------------------------------------------------
// Trade result
// ---------------------------------------------------------------------------

/// Result of a single processed trade in the backtest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeResult {
    pub market_id: String,
    pub side: SignalSide,
    pub price: f64,
    pub quantity: f64,
    pub fee: f64,
    pub slippage: f64,
    pub pnl: f64,
}

// ---------------------------------------------------------------------------
// Portfolio tracker
// ---------------------------------------------------------------------------

/// Tracks positions and computes P&L for the backtest.
#[derive(Debug, Clone)]
pub struct PortfolioTracker {
    initial_capital: f64,
    equity: f64,
    peak_equity: f64,
    trades: Vec<TradeResult>,
    equity_curve: Vec<f64>,
    returns: Vec<f64>,
}

impl PortfolioTracker {
    /// Create a new tracker with the given starting capital.
    pub fn new(initial_capital: f64) -> Self {
        Self {
            initial_capital,
            equity: initial_capital,
            peak_equity: initial_capital,
            trades: Vec::new(),
            equity_curve: vec![initial_capital],
            returns: Vec::new(),
        }
    }

    /// Process a single trade signal and update the portfolio.
    pub fn process_trade(
        &mut self,
        signal: &BacktestSignal,
        fee_model: &FeeModel,
        slippage_bps: u32,
    ) -> TradeResult {
        // Apply slippage
        let slippage_frac = slippage_bps as f64 / 10_000.0;
        let exec_price = match signal.side {
            SignalSide::Buy => signal.price * (1.0 + slippage_frac),
            SignalSide::Sell => signal.price * (1.0 - slippage_frac),
        };

        // Use per-signal fee override if present, else engine-level model
        let effective_model = signal.fee_model_override.as_ref().unwrap_or(fee_model);
        let fee = compute_fee(effective_model, exec_price, signal.quantity);
        let slippage_cost = (exec_price - signal.price).abs() * signal.quantity;

        // Calculate P&L based on trade mode
        let pnl = match signal.trade_mode {
            TradeMode::HoldToResolution => {
                // Buy: pnl = resolution * quantity - price * quantity - fee
                // Sell: pnl = price * quantity - resolution * quantity - fee
                match signal.side {
                    SignalSide::Buy => {
                        signal.resolution * signal.quantity - exec_price * signal.quantity - fee
                    }
                    SignalSide::Sell => {
                        exec_price * signal.quantity - signal.resolution * signal.quantity - fee
                    }
                }
            }
            TradeMode::PreResolutionExit => {
                // Exit at market price before resolution
                let exit_p = signal.exit_price.unwrap_or(signal.resolution);
                let exit_fee = compute_fee(effective_model, exit_p, signal.quantity);
                match signal.side {
                    SignalSide::Buy => {
                        exit_p * signal.quantity - exec_price * signal.quantity - fee - exit_fee
                    }
                    SignalSide::Sell => {
                        exec_price * signal.quantity - exit_p * signal.quantity - fee - exit_fee
                    }
                }
            }
        };

        // Update equity
        let prev_equity = self.equity;
        self.equity += pnl;
        if self.equity > self.peak_equity {
            self.peak_equity = self.equity;
        }

        // Record return
        let ret = if prev_equity != 0.0 {
            pnl / prev_equity
        } else {
            0.0
        };
        self.returns.push(ret);
        self.equity_curve.push(self.equity);

        let trade = TradeResult {
            market_id: signal.market_id.clone(),
            side: signal.side,
            price: exec_price,
            quantity: signal.quantity,
            fee,
            slippage: slippage_cost,
            pnl,
        };
        self.trades.push(trade.clone());
        trade
    }

    /// Initial capital the portfolio started with.
    pub fn initial_capital(&self) -> f64 {
        self.initial_capital
    }

    /// Current equity.
    pub fn equity(&self) -> f64 {
        self.equity
    }

    /// Equity curve (including initial).
    pub fn equity_curve(&self) -> &[f64] {
        &self.equity_curve
    }

    /// Per-period returns.
    pub fn returns(&self) -> &[f64] {
        &self.returns
    }

    /// All processed trades.
    pub fn trades(&self) -> &[TradeResult] {
        &self.trades
    }
}

// ---------------------------------------------------------------------------
// Backtest result
// ---------------------------------------------------------------------------

/// Full result from a backtest run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestRunResult {
    pub strategy: String,
    pub pnl: f64,
    pub total_fees: f64,
    pub n_trades: usize,
    pub n_wins: usize,
    pub sharpe: f64,
    pub sortino: f64,
    pub max_drawdown: f64,
    pub win_rate: f64,
    pub profit_factor: f64,
    pub calmar: f64,
    pub equity_curve: Vec<f64>,
    pub returns: Vec<f64>,
    pub trades: Vec<TradeResult>,
    pub metrics: BacktestMetrics,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Signal-based backtesting engine.
///
/// Iterates over signals, applies fees and slippage, tracks positions
/// through a [`PortfolioTracker`], and produces a full
/// [`BacktestRunResult`].
#[derive(Debug, Clone)]
pub struct BacktestEngine {
    config: BacktestConfig,
}

impl BacktestEngine {
    /// Create a new engine with the given configuration.
    pub fn new(config: BacktestConfig) -> Self {
        Self { config }
    }

    /// Create an engine with default configuration.
    pub fn with_defaults() -> Self {
        Self {
            config: BacktestConfig::default(),
        }
    }

    /// Run the backtest over a sequence of signals.
    pub fn run(&self, signals: &[BacktestSignal]) -> BacktestRunResult {
        let mut tracker = PortfolioTracker::new(self.config.initial_capital);

        for signal in signals {
            tracker.process_trade(signal, &self.config.fee_model, self.config.slippage_bps);
        }

        self.build_result(&tracker)
    }

    /// Run the backtest, filtering signals by price data availability.
    ///
    /// Only processes signals whose `market_id` appears in the prices map.
    pub fn run_with_prices(
        &self,
        signals: &[BacktestSignal],
        prices: &HashMap<String, Vec<PricePoint>>,
    ) -> BacktestRunResult {
        let mut tracker = PortfolioTracker::new(self.config.initial_capital);

        for signal in signals {
            // Only trade if we have price data for this market
            if prices.contains_key(&signal.market_id) {
                tracker.process_trade(signal, &self.config.fee_model, self.config.slippage_bps);
            }
        }

        self.build_result(&tracker)
    }

    /// Build the final result from the tracker state.
    fn build_result(&self, tracker: &PortfolioTracker) -> BacktestRunResult {
        let returns = tracker.returns();
        let equity_curve = tracker.equity_curve();
        let trades = tracker.trades();

        let total_pnl: f64 = trades.iter().map(|t| t.pnl).sum();
        let total_fees: f64 = trades.iter().map(|t| t.fee).sum();
        let n_trades = trades.len();
        let n_wins = trades.iter().filter(|t| t.pnl > 0.0).count();

        let wr = if n_trades > 0 {
            n_wins as f64 / n_trades as f64
        } else {
            0.0
        };

        let pnls: Vec<f64> = trades.iter().map(|t| t.pnl).collect();
        let pf = profit_factor(&pnls);

        let sharpe_val = sharpe_ratio(returns, 0.0, 252);
        let sortino_val = sortino_ratio(returns, 0.0, 252);
        let dd = max_drawdown(equity_curve);
        let calmar_val = calmar_ratio(returns, equity_curve, 252);

        let metrics = BacktestMetrics::compute(returns, equity_curve, 1, 252);

        info!(
            strategy = %self.config.strategy_name,
            n_trades,
            pnl = format!("{:.4}", total_pnl),
            sharpe = format!("{:.4}", sharpe_val),
            "backtest.complete"
        );

        BacktestRunResult {
            strategy: self.config.strategy_name.clone(),
            pnl: total_pnl,
            total_fees,
            n_trades,
            n_wins,
            sharpe: sharpe_val,
            sortino: sortino_val,
            max_drawdown: dd,
            win_rate: wr,
            profit_factor: pf,
            calmar: calmar_val,
            equity_curve: equity_curve.to_vec(),
            returns: returns.to_vec(),
            trades: trades.to_vec(),
            metrics,
            metadata: HashMap::new(),
        }
    }

    /// Access the current configuration.
    pub fn config(&self) -> &BacktestConfig {
        &self.config
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert an equity curve to period returns.
pub fn equity_to_returns(curve: &[f64]) -> Vec<f64> {
    if curve.len() < 2 {
        return Vec::new();
    }
    curve
        .windows(2)
        .map(|w| {
            if w[0] == 0.0 {
                0.0
            } else {
                (w[1] - w[0]) / w[0]
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn buy_signal(market_id: &str, price: f64, qty: f64, resolution: f64) -> BacktestSignal {
        BacktestSignal {
            market_id: market_id.to_string(),
            side: SignalSide::Buy,
            price,
            quantity: qty,
            resolution,
            fee_model_override: None,
            trade_mode: TradeMode::HoldToResolution,
            exit_price: None,
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        }
    }

    fn sell_signal(market_id: &str, price: f64, qty: f64, resolution: f64) -> BacktestSignal {
        BacktestSignal {
            market_id: market_id.to_string(),
            side: SignalSide::Sell,
            price,
            quantity: qty,
            resolution,
            fee_model_override: None,
            trade_mode: TradeMode::HoldToResolution,
            exit_price: None,
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        }
    }

    // --- BacktestConfig ---

    #[test]
    fn test_config_default() {
        let cfg = BacktestConfig::default();
        assert_eq!(cfg.initial_capital, 10_000.0);
        assert_eq!(cfg.fee_model, FeeModel::Crypto);
        assert_eq!(cfg.slippage_bps, 0);
    }

    // --- PortfolioTracker ---

    #[test]
    fn test_tracker_initial_state() {
        let tracker = PortfolioTracker::new(10_000.0);
        assert_eq!(tracker.equity(), 10_000.0);
        assert_eq!(tracker.equity_curve().len(), 1);
        assert!(tracker.returns().is_empty());
        assert!(tracker.trades().is_empty());
    }

    #[test]
    fn test_tracker_single_winning_buy() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = buy_signal("m1", 0.4, 10.0, 1.0);
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);

        // pnl = 1.0 * 10 - 0.4 * 10 - 0 = 6.0
        assert!((trade.pnl - 6.0).abs() < 1e-10);
        assert_eq!(tracker.equity_curve().len(), 2);
    }

    #[test]
    fn test_tracker_single_losing_buy() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = buy_signal("m1", 0.7, 10.0, 0.0);
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);

        // pnl = 0 * 10 - 0.7 * 10 - 0 = -7.0
        assert!((trade.pnl - (-7.0)).abs() < 1e-10);
    }

    #[test]
    fn test_tracker_sell_trade() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = sell_signal("m1", 0.6, 10.0, 0.0);
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);

        // pnl = 0.6 * 10 - 0.0 * 10 - 0 = 6.0
        assert!((trade.pnl - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_tracker_with_polymarket_fees() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = buy_signal("m1", 0.5, 100.0, 1.0);
        let trade = tracker.process_trade(&signal, &FeeModel::Crypto, 0);

        // fee = 100 * 0.5 * 0.25 * (0.5 * 0.5)^2 = 0.78125
        assert!((trade.fee - 0.78125).abs() < 1e-10);
        // pnl = 100 * 1.0 - 100 * 0.5 - 0.78125 = 49.21875
        assert!((trade.pnl - 49.21875).abs() < 1e-10);
    }

    #[test]
    fn test_tracker_with_slippage() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = buy_signal("m1", 0.5, 100.0, 1.0);
        // 100 bps = 1% slippage
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 100);

        // exec_price = 0.5 * 1.01 = 0.505
        assert!((trade.price - 0.505).abs() < 1e-10);
        // pnl = 100 - 50.5 - 0 = 49.5
        assert!((trade.pnl - 49.5).abs() < 1e-10);
    }

    // --- BacktestEngine ---

    #[test]
    fn test_engine_no_signals() {
        let engine = BacktestEngine::with_defaults();
        let result = engine.run(&[]);
        assert_eq!(result.n_trades, 0);
        assert_eq!(result.pnl, 0.0);
        assert_eq!(result.equity_curve.len(), 1);
    }

    #[test]
    fn test_engine_multiple_trades() {
        let config = BacktestConfig {
            initial_capital: 10_000.0,
            fee_model: FeeModel::FeeFree,
            slippage_bps: 0,
            strategy_name: "test".to_string(),
            max_position_per_market: 100.0,
        };
        let engine = BacktestEngine::new(config);
        let signals = vec![
            buy_signal("m1", 0.4, 10.0, 1.0), // pnl = +6.0
            buy_signal("m2", 0.6, 10.0, 0.0), // pnl = -6.0
            buy_signal("m3", 0.3, 10.0, 1.0), // pnl = +7.0
        ];
        let result = engine.run(&signals);

        assert_eq!(result.n_trades, 3);
        assert_eq!(result.n_wins, 2);
        assert!((result.pnl - 7.0).abs() < 1e-10);
        assert_eq!(result.equity_curve.len(), 4);
    }

    #[test]
    fn test_engine_with_fees() {
        let config = BacktestConfig {
            fee_model: FeeModel::Crypto,
            ..BacktestConfig::default()
        };
        let engine = BacktestEngine::new(config);
        let signals = vec![buy_signal("m1", 0.5, 100.0, 1.0)];
        let result = engine.run(&signals);

        assert!(result.total_fees > 0.0);
        assert!(result.pnl < 50.0); // Fees reduce PnL
    }

    #[test]
    fn test_engine_strategy_name() {
        let config = BacktestConfig {
            strategy_name: "my_strategy".to_string(),
            ..BacktestConfig::default()
        };
        let engine = BacktestEngine::new(config);
        let result = engine.run(&[]);
        assert_eq!(result.strategy, "my_strategy");
    }

    #[test]
    fn test_engine_metrics_computed() {
        let config = BacktestConfig {
            fee_model: FeeModel::FeeFree,
            ..BacktestConfig::default()
        };
        let engine = BacktestEngine::new(config);
        let signals: Vec<BacktestSignal> = (0..20)
            .map(|i| {
                let resolution = if i % 3 == 0 { 0.0 } else { 1.0 };
                buy_signal(&format!("m{i}"), 0.5, 10.0, resolution)
            })
            .collect();
        let result = engine.run(&signals);

        assert!(result.sharpe.is_finite());
        assert!(result.sortino.is_finite());
        assert!(result.max_drawdown >= 0.0);
        assert!(result.win_rate >= 0.0);
    }

    #[test]
    fn test_engine_per_signal_fee_override() {
        let config = BacktestConfig {
            fee_model: FeeModel::Crypto, // default: crypto fees
            ..BacktestConfig::default()
        };
        let engine = BacktestEngine::new(config);

        let signals = vec![
            // This signal uses the engine default (Crypto fees)
            buy_signal("crypto-m1", 0.5, 100.0, 1.0),
            // This signal overrides to FeeFree
            BacktestSignal {
                market_id: "politics-m2".to_string(),
                side: SignalSide::Buy,
                price: 0.5,
                quantity: 100.0,
                resolution: 1.0,
                fee_model_override: Some(FeeModel::FeeFree),
                trade_mode: TradeMode::HoldToResolution,
                exit_price: None,
                entry_timestamp_ms: None,
                exit_timestamp_ms: None,
            },
        ];
        let result = engine.run(&signals);

        assert_eq!(result.n_trades, 2);
        // Crypto trade pays fees, politics doesn't
        let crypto_trade = &result.trades[0];
        let politics_trade = &result.trades[1];
        assert!(crypto_trade.fee > 0.0);
        assert_eq!(politics_trade.fee, 0.0);
        // Politics PnL should be higher (no fee drag)
        assert!(politics_trade.pnl > crypto_trade.pnl);
    }

    #[test]
    fn test_engine_run_with_prices() {
        let config = BacktestConfig {
            fee_model: FeeModel::FeeFree,
            ..BacktestConfig::default()
        };
        let engine = BacktestEngine::new(config);

        let signals = vec![
            buy_signal("m1", 0.5, 10.0, 1.0),
            buy_signal("m2", 0.5, 10.0, 1.0), // no price data
        ];

        let mut prices = HashMap::new();
        prices.insert(
            "m1".to_string(),
            vec![PricePoint {
                market_id: "m1".to_string(),
                price: 0.5,
                timestamp_ms: 0,
            }],
        );

        let result = engine.run_with_prices(&signals, &prices);
        assert_eq!(result.n_trades, 1); // m2 filtered out
    }

    // --- PreResolutionExit ---

    #[test]
    fn test_pre_resolution_exit_buy_profit() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = BacktestSignal {
            market_id: "m1".to_string(),
            side: SignalSide::Buy,
            price: 0.40,
            quantity: 10.0,
            resolution: 0.0, // doesn't matter — we exit early
            fee_model_override: None,
            trade_mode: TradeMode::PreResolutionExit,
            exit_price: Some(0.60),
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        };
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);
        // pnl = (0.60 - 0.40) * 10 - 0 - 0 = 2.0
        assert!((trade.pnl - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_pre_resolution_exit_buy_loss() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = BacktestSignal {
            market_id: "m1".to_string(),
            side: SignalSide::Buy,
            price: 0.50,
            quantity: 10.0,
            resolution: 1.0,
            fee_model_override: None,
            trade_mode: TradeMode::PreResolutionExit,
            exit_price: Some(0.30),
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        };
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);
        // pnl = (0.30 - 0.50) * 10 = -2.0
        assert!((trade.pnl - (-2.0)).abs() < 1e-10);
    }

    #[test]
    fn test_pre_resolution_exit_sell_profit() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = BacktestSignal {
            market_id: "m1".to_string(),
            side: SignalSide::Sell,
            price: 0.60,
            quantity: 10.0,
            resolution: 1.0,
            fee_model_override: None,
            trade_mode: TradeMode::PreResolutionExit,
            exit_price: Some(0.40),
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        };
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);
        // pnl = (0.60 - 0.40) * 10 = 2.0
        assert!((trade.pnl - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_pre_resolution_exit_with_fees() {
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = BacktestSignal {
            market_id: "m1".to_string(),
            side: SignalSide::Buy,
            price: 0.40,
            quantity: 100.0,
            resolution: 0.0,
            fee_model_override: None,
            trade_mode: TradeMode::PreResolutionExit,
            exit_price: Some(0.60),
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        };
        let trade = tracker.process_trade(&signal, &FeeModel::Crypto, 0);
        // Gross PnL = (0.60 - 0.40) * 100 = 20.0
        // Entry fee = 100 * 0.40 * 0.25 * (0.4*0.6)^2 = 40 * 0.25 * 0.0576 = 0.576
        // Exit fee = 100 * 0.60 * 0.25 * (0.6*0.4)^2 = 60 * 0.25 * 0.0576 = 0.864
        // Net PnL = 20.0 - 0.576 - 0.864 = 18.56
        assert!(trade.pnl > 0.0);
        assert!(trade.pnl < 20.0); // fees reduce it
        assert!((trade.pnl - 18.56).abs() < 1e-10);
    }

    #[test]
    fn test_pre_resolution_exit_fallback_to_resolution() {
        // When exit_price is None, falls back to resolution value
        let mut tracker = PortfolioTracker::new(10_000.0);
        let signal = BacktestSignal {
            market_id: "m1".to_string(),
            side: SignalSide::Buy,
            price: 0.40,
            quantity: 10.0,
            resolution: 1.0,
            fee_model_override: None,
            trade_mode: TradeMode::PreResolutionExit,
            exit_price: None, // falls back to resolution=1.0
            entry_timestamp_ms: None,
            exit_timestamp_ms: None,
        };
        let trade = tracker.process_trade(&signal, &FeeModel::FeeFree, 0);
        // With FeeFree: exit_fee = 0, so pnl = (1.0 - 0.4) * 10 - 0 - 0 = 6.0
        assert!((trade.pnl - 6.0).abs() < 1e-10);
    }

    // --- equity_to_returns ---

    #[test]
    fn test_equity_to_returns_empty() {
        assert!(equity_to_returns(&[]).is_empty());
    }

    #[test]
    fn test_equity_to_returns_single() {
        assert!(equity_to_returns(&[100.0]).is_empty());
    }

    #[test]
    fn test_equity_to_returns_known() {
        let curve = vec![100.0, 110.0, 99.0, 110.0];
        let returns = equity_to_returns(&curve);
        assert_eq!(returns.len(), 3);
        assert!((returns[0] - 0.1).abs() < 1e-10);
        assert!((returns[1] - (-0.1)).abs() < 1e-10);
        assert!((returns[2] - (11.0 / 99.0)).abs() < 1e-10);
    }

    #[test]
    fn test_equity_to_returns_zero_equity() {
        let curve = vec![100.0, 0.0, 50.0];
        let returns = equity_to_returns(&curve);
        assert_eq!(returns[1], 0.0); // division by zero handled
    }
}
