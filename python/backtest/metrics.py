"""Performance metrics for backtesting and strategy evaluation.

Provides both numpy-based functions (original API) and Polars-native
versions for use inside the vectorized backtest engine.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl

    from python.models import Trade

# ---------------------------------------------------------------------------
# Basic ratios (numpy / list-based — original API preserved)
# ---------------------------------------------------------------------------


def sharpe_ratio(returns: Sequence[float], risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualised Sharpe ratio."""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns, dtype=np.float64)
    excess = arr - risk_free / periods
    mu = float(np.mean(excess))
    sigma = float(np.std(excess, ddof=1))
    if sigma == 0:
        return 0.0
    return mu / sigma * math.sqrt(periods)


def sortino_ratio(returns: Sequence[float], risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualised Sortino ratio (downside deviation only)."""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns, dtype=np.float64)
    excess = arr - risk_free / periods
    mu = float(np.mean(excess))
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf") if mu > 0 else 0.0
    dd = float(np.std(downside, ddof=1))
    if dd == 0:
        return 0.0
    return mu / dd * math.sqrt(periods)


def max_drawdown(equity_curve: Sequence[float]) -> float:
    """Maximum drawdown as a positive fraction (0-1)."""
    if len(equity_curve) < 2:
        return 0.0
    peak = equity_curve[0]
    worst = 0.0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak != 0 else 0.0
        if dd > worst:
            worst = dd
    return worst


def win_rate(trades: Sequence[Trade]) -> float:
    """Fraction of trades with positive P&L (price > avg_entry approximation)."""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if float(t.price) > 0)
    return wins / len(trades)


def profit_factor(trades: Sequence[Trade]) -> float:
    """Gross profit / gross loss."""
    gross_profit = sum(
        float(t.price * t.quantity) for t in trades if float(t.price * t.quantity) > 0
    )
    gross_loss = abs(
        sum(float(t.price * t.quantity) for t in trades if float(t.price * t.quantity) < 0)
    )
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def calmar_ratio(
    returns: Sequence[float], equity_curve: Sequence[float], periods: int = 252
) -> float:
    """Annualised return / max drawdown."""
    if len(returns) < 2:
        return 0.0
    annual_ret = float(np.mean(returns)) * periods
    dd = max_drawdown(equity_curve)
    if dd == 0:
        return float("inf") if annual_ret > 0 else 0.0
    return annual_ret / dd


# ---------------------------------------------------------------------------
# Polars-native metric functions — operate on Series directly
# ---------------------------------------------------------------------------


def sharpe_ratio_pl(
    returns: pl.Series,
    risk_free: float = 0.0,
    periods: int = 252,
) -> float:
    """Annualised Sharpe ratio from a Polars Series of returns."""
    if returns.len() < 2:
        return 0.0
    excess = returns - risk_free / periods
    mu = excess.mean()
    sigma = excess.std()
    if mu is None or sigma is None or sigma == 0:
        return 0.0
    return float(mu) / float(sigma) * math.sqrt(periods)


def sortino_ratio_pl(
    returns: pl.Series,
    risk_free: float = 0.0,
    periods: int = 252,
) -> float:
    """Annualised Sortino ratio from a Polars Series of returns."""
    if returns.len() < 2:
        return 0.0
    excess = returns - risk_free / periods
    mu = excess.mean()
    if mu is None:
        return 0.0
    downside = excess.filter(excess < 0)
    if downside.len() == 0:
        return float("inf") if float(mu) > 0 else 0.0
    dd = downside.std()
    if dd is None or dd == 0:
        return 0.0
    return float(mu) / float(dd) * math.sqrt(periods)


def max_drawdown_pl(equity: pl.Series) -> float:
    """Maximum drawdown from a Polars Series equity curve.

    Uses vectorized cumulative max for speed.
    """
    if equity.len() < 2:
        return 0.0
    peak = equity.cum_max()
    drawdown = (peak - equity) / peak
    result = drawdown.max()
    return float(result) if result is not None else 0.0


def win_rate_pl(pnl: pl.Series) -> float:
    """Win rate from a Polars Series of per-trade P&L."""
    if pnl.len() == 0:
        return 0.0
    n_wins = pnl.filter(pnl > 0).len()
    return n_wins / pnl.len()


def profit_factor_pl(pnl: pl.Series) -> float:
    """Profit factor from a Polars Series of per-trade P&L."""
    gross_profit = pnl.filter(pnl > 0).sum()
    gross_loss = abs(pnl.filter(pnl < 0).sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return float(gross_profit) / float(gross_loss)


def calmar_ratio_pl(
    returns: pl.Series,
    equity: pl.Series,
    periods: int = 252,
) -> float:
    """Calmar ratio from Polars Series."""
    if returns.len() < 2:
        return 0.0
    mu = returns.mean()
    if mu is None:
        return 0.0
    annual_ret = float(mu) * periods
    dd = max_drawdown_pl(equity)
    if dd == 0:
        return float("inf") if annual_ret > 0 else 0.0
    return annual_ret / dd


# ---------------------------------------------------------------------------
# Advanced metrics (kept from original)
# ---------------------------------------------------------------------------


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_returns: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Adjusts the observed Sharpe for the number of trials (strategies
    tested), non-normal returns, and sample length.

    Returns probability that the observed Sharpe is genuine.
    """
    from scipy import stats  # type: ignore[import-untyped]

    if n_trials <= 0 or n_returns <= 0:
        return 0.0

    # Expected maximum Sharpe under the null (multiple testing)
    euler_mascheroni = 0.5772156649
    expected_max_sharpe = (1 - euler_mascheroni) * stats.norm.ppf(
        1 - 1 / n_trials
    ) + euler_mascheroni * stats.norm.ppf(1 - 1 / (n_trials * math.e))

    # Standard error of the Sharpe estimate corrected for skew/kurtosis
    se = math.sqrt(
        (1 - skewness * observed_sharpe + (kurtosis - 1) / 4 * observed_sharpe**2) / n_returns
    )
    if se == 0:
        return 0.0

    test_stat = (observed_sharpe - expected_max_sharpe) / se
    return float(stats.norm.cdf(test_stat))


def cpcv_sharpe(
    returns: np.ndarray,
    n_groups: int = 6,
    n_test: int = 2,
) -> float:
    """Combinatorial Purged Cross-Validation Sharpe estimate.

    Splits the return series into *n_groups* contiguous blocks, uses
    every combination of *n_test* blocks as test sets (the rest as
    training), and reports the median Sharpe across all folds.
    """
    if len(returns) < n_groups:
        return 0.0

    block_size = len(returns) // n_groups
    blocks = [returns[i * block_size : (i + 1) * block_size] for i in range(n_groups)]

    sharpes: list[float] = []
    for test_indices in combinations(range(n_groups), n_test):
        test_returns = np.concatenate([blocks[i] for i in test_indices])
        if len(test_returns) < 2:
            continue
        s = sharpe_ratio(test_returns.tolist())
        sharpes.append(s)

    if not sharpes:
        return 0.0
    return float(np.median(sharpes))
