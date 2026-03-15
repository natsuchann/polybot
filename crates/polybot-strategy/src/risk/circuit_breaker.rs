//! Circuit breaker -- halts trading after consecutive losses or drawdown.
//!
//! Port of `python/risk/circuit_breaker.py`.

use rust_decimal::Decimal;
use tracing::{error, info, warn};

use crate::models::CircuitAction;

/// Thresholds for the circuit breaker.
#[derive(Debug, Clone)]
pub struct CircuitBreakerConfig {
    pub max_consecutive_losses: u32,
    pub daily_loss_limit: Decimal,
    pub weekly_loss_limit: Decimal,
    pub pause_after_losses: u32,
    pub halt_after_losses: u32,
    pub shutdown_daily_limit: Decimal,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            max_consecutive_losses: 5,
            daily_loss_limit: Decimal::new(-500, 0),
            weekly_loss_limit: Decimal::new(-2000, 0),
            pause_after_losses: 3,
            halt_after_losses: 5,
            shutdown_daily_limit: Decimal::new(-1000, 0),
        }
    }
}

/// Tracks consecutive losses, daily P&L, and weekly P&L.
///
/// After each trade result the [`check`](CircuitBreaker::check) method returns
/// one of:
///
/// * `Continue` -- keep trading
/// * `Pause` -- pause briefly (e.g. skip next round)
/// * `Halt` -- stop for the day
/// * `Shutdown` -- kill all activity immediately
#[derive(Debug)]
pub struct CircuitBreaker {
    config: CircuitBreakerConfig,
    consecutive_losses: u32,
    daily_pnl: Decimal,
    weekly_pnl: Decimal,
    total_trades: u32,
    halted: bool,
}

impl CircuitBreaker {
    /// Create a new circuit breaker with the given configuration.
    pub fn new(config: CircuitBreakerConfig) -> Self {
        Self {
            config,
            consecutive_losses: 0,
            daily_pnl: Decimal::ZERO,
            weekly_pnl: Decimal::ZERO,
            total_trades: 0,
            halted: false,
        }
    }

    /// Record a trade result and return the appropriate action.
    pub fn check(&mut self, trade_pnl: Decimal) -> CircuitAction {
        if self.halted {
            return CircuitAction::Halt;
        }

        self.total_trades += 1;
        self.daily_pnl += trade_pnl;
        self.weekly_pnl += trade_pnl;

        if trade_pnl < Decimal::ZERO {
            self.consecutive_losses += 1;
        } else {
            self.consecutive_losses = 0;
        }

        let action = self.evaluate();

        info!(
            pnl = %trade_pnl,
            daily = %self.daily_pnl,
            weekly = %self.weekly_pnl,
            consec_losses = self.consecutive_losses,
            action = ?action,
            "circuit_breaker.check"
        );

        action
    }

    /// Immediately enter HALT state regardless of current metrics.
    pub fn force_halt(&mut self, reason: &str) {
        self.halted = true;
        error!(
            reason = reason,
            daily_pnl = %self.daily_pnl,
            weekly_pnl = %self.weekly_pnl,
            consec_losses = self.consecutive_losses,
            "circuit_breaker.force_halt"
        );
    }

    /// Return `true` if the circuit breaker has been force-halted.
    pub fn is_halted(&self) -> bool {
        self.halted
    }

    /// Reset all counters (e.g. at the start of a new day).
    pub fn reset(&mut self) {
        self.consecutive_losses = 0;
        self.daily_pnl = Decimal::ZERO;
        self.total_trades = 0;
        self.halted = false;
        info!("circuit_breaker.reset");
    }

    /// Reset the weekly P&L counter.
    pub fn reset_weekly(&mut self) {
        self.weekly_pnl = Decimal::ZERO;
        info!("circuit_breaker.reset_weekly");
    }

    /// Current daily P&L.
    pub fn daily_pnl(&self) -> Decimal {
        self.daily_pnl
    }

    /// Current weekly P&L.
    pub fn weekly_pnl(&self) -> Decimal {
        self.weekly_pnl
    }

    /// Current count of consecutive losses.
    pub fn consecutive_losses(&self) -> u32 {
        self.consecutive_losses
    }

    // ------------------------------------------------------------------
    // Internal evaluation
    // ------------------------------------------------------------------

    fn evaluate(&self) -> CircuitAction {
        let cfg = &self.config;

        // Shutdown conditions
        if self.daily_pnl <= cfg.shutdown_daily_limit {
            error!(
                reason = "daily_loss_limit_exceeded",
                daily_pnl = %self.daily_pnl,
                "circuit_breaker.shutdown"
            );
            return CircuitAction::Shutdown;
        }

        if self.weekly_pnl <= cfg.weekly_loss_limit {
            error!(
                reason = "weekly_loss_limit_exceeded",
                weekly_pnl = %self.weekly_pnl,
                "circuit_breaker.shutdown"
            );
            return CircuitAction::Shutdown;
        }

        // Halt conditions
        if self.consecutive_losses >= cfg.halt_after_losses {
            warn!(
                reason = "consecutive_losses",
                count = self.consecutive_losses,
                "circuit_breaker.halt"
            );
            return CircuitAction::Halt;
        }

        if self.daily_pnl <= cfg.daily_loss_limit {
            warn!(
                reason = "daily_loss_limit",
                daily_pnl = %self.daily_pnl,
                "circuit_breaker.halt"
            );
            return CircuitAction::Halt;
        }

        // Pause conditions
        if self.consecutive_losses >= cfg.pause_after_losses {
            info!(
                reason = "consecutive_losses",
                count = self.consecutive_losses,
                "circuit_breaker.pause"
            );
            return CircuitAction::Pause;
        }

        CircuitAction::Continue
    }
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new(CircuitBreakerConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn test_config() -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            pause_after_losses: 3,
            halt_after_losses: 5,
            daily_loss_limit: dec!(-150),
            shutdown_daily_limit: dec!(-500),
            ..Default::default()
        }
    }

    #[test]
    fn test_continue_on_win() {
        let mut cb = CircuitBreaker::new(test_config());
        let result = cb.check(dec!(10));
        assert_eq!(result, CircuitAction::Continue);
    }

    #[test]
    fn test_pause_on_consecutive_losses() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.check(dec!(-5));
        cb.check(dec!(-5));
        let result = cb.check(dec!(-5));
        assert_eq!(result, CircuitAction::Pause);
    }

    #[test]
    fn test_reset_consecutive_on_win() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.check(dec!(-5));
        cb.check(dec!(-5));
        cb.check(dec!(10)); // Win resets counter
        let result = cb.check(dec!(-5));
        assert_eq!(result, CircuitAction::Continue);
    }

    #[test]
    fn test_halt_on_daily_loss() {
        let mut cb = CircuitBreaker::new(test_config());
        let result = cb.check(dec!(-160));
        assert_eq!(result, CircuitAction::Halt);
    }

    #[test]
    fn test_shutdown_on_extreme_loss() {
        let mut cb = CircuitBreaker::new(test_config());
        let result = cb.check(dec!(-600));
        assert_eq!(result, CircuitAction::Shutdown);
    }

    #[test]
    fn test_halt_on_consecutive_losses() {
        let mut cb = CircuitBreaker::new(test_config());
        for _ in 0..4 {
            cb.check(dec!(-1));
        }
        let result = cb.check(dec!(-1)); // 5th loss
        assert_eq!(result, CircuitAction::Halt);
    }

    #[test]
    fn test_force_halt_sticks() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.force_halt("manual test");
        assert!(cb.is_halted());
        // Even a win should still return Halt
        let result = cb.check(dec!(100));
        assert_eq!(result, CircuitAction::Halt);
    }

    #[test]
    fn test_reset_clears_halt() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.force_halt("test");
        assert!(cb.is_halted());
        cb.reset();
        assert!(!cb.is_halted());
        let result = cb.check(dec!(10));
        assert_eq!(result, CircuitAction::Continue);
    }

    #[test]
    fn test_daily_pnl_tracking() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.check(dec!(10));
        cb.check(dec!(-5));
        cb.check(dec!(20));
        assert_eq!(cb.daily_pnl(), dec!(25));
    }

    #[test]
    fn test_weekly_pnl_tracking() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.check(dec!(10));
        cb.check(dec!(-5));
        assert_eq!(cb.weekly_pnl(), dec!(5));
    }

    #[test]
    fn test_weekly_reset() {
        let mut cb = CircuitBreaker::new(test_config());
        cb.check(dec!(-30));
        cb.reset_weekly();
        assert_eq!(cb.weekly_pnl(), dec!(0));
        // Daily pnl should not be reset
        assert_eq!(cb.daily_pnl(), dec!(-30));
    }

    #[test]
    fn test_weekly_shutdown() {
        let config = CircuitBreakerConfig {
            weekly_loss_limit: dec!(-100),
            shutdown_daily_limit: dec!(-5000), // high so daily doesn't trigger
            ..test_config()
        };
        let mut cb = CircuitBreaker::new(config);
        // Accumulate weekly losses across multiple trades
        cb.check(dec!(-40));
        cb.check(dec!(-40));
        let result = cb.check(dec!(-30)); // total = -110 <= -100
        assert_eq!(result, CircuitAction::Shutdown);
    }

    #[test]
    fn test_default_config() {
        let cfg = CircuitBreakerConfig::default();
        assert_eq!(cfg.max_consecutive_losses, 5);
        assert_eq!(cfg.daily_loss_limit, dec!(-500));
        assert_eq!(cfg.weekly_loss_limit, dec!(-2000));
        assert_eq!(cfg.pause_after_losses, 3);
        assert_eq!(cfg.halt_after_losses, 5);
        assert_eq!(cfg.shutdown_daily_limit, dec!(-1000));
    }
}
