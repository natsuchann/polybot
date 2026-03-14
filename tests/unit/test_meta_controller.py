"""Tests for the meta-controller — capital allocation across strategies.

Expands coverage to include allocation normalization, >5 strategies,
edge cases, and explicit metric overrides.
"""

from __future__ import annotations

from python.strategy.meta_controller import MetaController

# ===========================================================================
# Tests — Basic allocation
# ===========================================================================


class TestBasicAllocation:
    def test_no_history_zero_allocation(self) -> None:
        """With no performance history, all allocations should be zero."""
        mc = MetaController()
        alloc = mc.allocate()
        assert alloc == {}

    def test_too_few_observations_zero(self) -> None:
        """With fewer than 5 observations, allocation should be zero."""
        mc = MetaController()
        for pnl in [1.0, 2.0, -1.0]:  # Only 3 observations
            mc.update_performance("strat_a", pnl)
        alloc = mc.allocate()
        assert alloc.get("strat_a", 0.0) == 0.0

    def test_positive_pnl_gets_allocation(self) -> None:
        """A strategy with positive edge should receive capital."""
        mc = MetaController()
        for _ in range(20):
            mc.update_performance("winner", 2.0)
            mc.update_performance("winner", -0.5)
        alloc = mc.allocate()
        assert alloc["winner"] > 0

    def test_always_losing_zero_allocation(self) -> None:
        """A strategy that always loses should get zero allocation."""
        mc = MetaController()
        for _ in range(20):
            mc.update_performance("loser", -1.0)
        alloc = mc.allocate()
        assert alloc["loser"] == 0.0


# ===========================================================================
# Tests — Allocation normalization
# ===========================================================================


class TestAllocationNormalization:
    def test_allocations_sum_to_at_most_one(self) -> None:
        """Total allocation across all strategies should not exceed 1.0."""
        mc = MetaController()
        for name in ["a", "b", "c"]:
            for _ in range(30):
                mc.update_performance(name, 5.0)
                mc.update_performance(name, -1.0)
        alloc = mc.allocate()
        total = sum(alloc.values())
        assert total <= 1.0 + 1e-6

    def test_per_strategy_cap_respected(self) -> None:
        """No strategy should exceed max_allocation."""
        mc = MetaController(max_allocation=0.30)
        for _ in range(50):
            mc.update_performance("dominant", 10.0)
            mc.update_performance("dominant", -0.1)
        alloc = mc.allocate()
        assert alloc["dominant"] <= 0.30

    def test_normalization_with_two_strong_strategies(self) -> None:
        mc = MetaController(max_allocation=0.40)
        for _ in range(50):
            mc.update_performance("a", 3.0)
            mc.update_performance("a", -1.0)
            mc.update_performance("b", 3.0)
            mc.update_performance("b", -1.0)
        alloc = mc.allocate()
        # Both should get allocation, sum <= 1.0
        assert alloc["a"] > 0
        assert alloc["b"] > 0
        assert sum(alloc.values()) <= 1.0 + 1e-6


# ===========================================================================
# Tests — >5 strategies
# ===========================================================================


class TestManyStrategies:
    def test_six_strategies(self) -> None:
        mc = MetaController(max_allocation=0.25)
        strats = ["sub_dollar", "correlation", "market_maker", "late_window", "ai_arb", "info_arb"]
        for name in strats:
            for _ in range(20):
                mc.update_performance(name, 2.0)
                mc.update_performance(name, -0.8)
        alloc = mc.allocate()
        assert len(alloc) == 6
        assert sum(alloc.values()) <= 1.0 + 1e-6
        for name in strats:
            assert alloc[name] <= 0.25

    def test_ten_strategies(self) -> None:
        mc = MetaController(max_allocation=0.20)
        strats = [f"strat_{i}" for i in range(10)]
        for name in strats:
            for _ in range(15):
                mc.update_performance(name, 1.5)
                mc.update_performance(name, -0.5)
        alloc = mc.allocate()
        assert len(alloc) == 10
        total = sum(alloc.values())
        assert total <= 1.0 + 1e-6

    def test_mixed_quality_strategies(self) -> None:
        """Some strategies win, some lose. Only winners should get capital."""
        mc = MetaController()
        # Winners
        for _ in range(30):
            mc.update_performance("winner_1", 3.0)
            mc.update_performance("winner_1", -1.0)
            mc.update_performance("winner_2", 2.0)
            mc.update_performance("winner_2", -0.5)
        # Losers
        for _ in range(30):
            mc.update_performance("loser_1", -2.0)
            mc.update_performance("loser_2", -1.5)
            mc.update_performance("loser_3", -3.0)
        # Breakeven
        for _ in range(30):
            mc.update_performance("breakeven", 1.0)
            mc.update_performance("breakeven", -1.0)

        alloc = mc.allocate()
        assert alloc["winner_1"] > 0
        assert alloc["winner_2"] > 0
        assert alloc["loser_1"] == 0.0
        assert alloc["loser_2"] == 0.0
        assert alloc["loser_3"] == 0.0


# ===========================================================================
# Tests — Explicit metrics override
# ===========================================================================


class TestExplicitMetrics:
    def test_override_with_metrics_dict(self) -> None:
        mc = MetaController()
        metrics = {
            "alpha": {"win_rate": 0.65, "avg_win": 2.5, "avg_loss": 1.0},
            "beta": {"win_rate": 0.40, "avg_win": 1.0, "avg_loss": 1.5},
        }
        alloc = mc.allocate(strategy_metrics=metrics)
        assert alloc["alpha"] > 0
        # beta has negative edge: 0.40*1.0/1.5 - 0.60 < 0
        assert alloc["beta"] == 0.0

    def test_override_replaces_history(self) -> None:
        """Explicit metrics should override trailing history."""
        mc = MetaController()
        # Build up history suggesting strat is bad
        for _ in range(20):
            mc.update_performance("strat", -2.0)

        # Override with positive metrics
        metrics = {"strat": {"win_rate": 0.70, "avg_win": 3.0, "avg_loss": 1.0}}
        alloc = mc.allocate(strategy_metrics=metrics)
        assert alloc["strat"] > 0


# ===========================================================================
# Tests — Rolling window behavior
# ===========================================================================


class TestRollingWindow:
    def test_window_truncation(self) -> None:
        mc = MetaController(window=10)
        for i in range(20):
            mc.update_performance("strat", float(i))
        assert len(mc._history["strat"]) == 10
        # Should keep the last 10 entries
        assert mc._history["strat"][0] == 10.0
        assert mc._history["strat"][-1] == 19.0

    def test_window_exactly_at_limit(self) -> None:
        mc = MetaController(window=5)
        for i in range(5):
            mc.update_performance("strat", float(i))
        assert len(mc._history["strat"]) == 5


# ===========================================================================
# Tests — _half_kelly internals
# ===========================================================================


class TestHalfKelly:
    def test_positive_edge(self) -> None:
        """60% win rate, 2:1 reward:risk → positive kelly."""
        frac = MetaController._half_kelly(0.6, 2.0, 1.0)
        assert frac > 0
        # Full Kelly = (0.6*2 - 0.4)/2 = 0.4, half = 0.2
        assert abs(frac - 0.2) < 0.01

    def test_negative_edge(self) -> None:
        """30% win rate, 1:1 → negative edge → zero."""
        frac = MetaController._half_kelly(0.3, 1.0, 1.0)
        assert frac == 0.0

    def test_zero_win_rate(self) -> None:
        assert MetaController._half_kelly(0.0, 1.0, 1.0) == 0.0

    def test_zero_avg_win(self) -> None:
        assert MetaController._half_kelly(0.6, 0.0, 1.0) == 0.0

    def test_zero_avg_loss(self) -> None:
        assert MetaController._half_kelly(0.6, 1.0, 0.0) == 0.0

    def test_breakeven_zero_kelly(self) -> None:
        """50% win rate, 1:1 → Kelly = 0, half = 0."""
        frac = MetaController._half_kelly(0.5, 1.0, 1.0)
        assert frac == 0.0

    def test_high_win_rate_high_kelly(self) -> None:
        """90% win rate, 2:1 → large positive kelly."""
        frac = MetaController._half_kelly(0.9, 2.0, 1.0)
        assert frac > 0.3
