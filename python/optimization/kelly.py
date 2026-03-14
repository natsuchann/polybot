"""Kelly criterion sizing functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = structlog.get_logger()


def half_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Compute the half-Kelly fraction.

    f* = 0.5 * kelly_full
    kelly_full = (p * b - q) / b
    where b = avg_win / avg_loss, p = win_rate, q = 1 - p.

    Returns 0 if the edge is non-positive.
    """
    if avg_win <= 0 or avg_loss <= 0 or win_rate <= 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1.0 - win_rate
    kelly = (win_rate * b - q) / b
    return max(0.0, kelly / 2.0)


def dynamic_kelly(recent_trades: Sequence[float], window: int = 100) -> float:
    """Compute a half-Kelly fraction from the most recent *window* trade
    P&L values.  Automatically derives win_rate, avg_win, avg_loss.
    """
    trades = list(recent_trades[-window:])
    if len(trades) < 5:
        return 0.0

    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]

    win_rate_ = len(wins) / len(trades)
    avg_win_ = sum(wins) / len(wins) if wins else 0.0
    avg_loss_ = abs(sum(losses) / len(losses)) if losses else 1.0

    frac = half_kelly(win_rate_, avg_win_, avg_loss_)
    logger.debug(
        "kelly.dynamic",
        window=len(trades),
        win_rate=round(win_rate_, 4),
        fraction=round(frac, 4),
    )
    return frac


def bayesian_kelly(
    trades: Sequence[float],
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> float:
    """Bayesian half-Kelly using a Beta-Binomial posterior for win rate.

    The posterior mean of win_rate is used:
        E[p] = (alpha + wins) / (alpha + beta + n)

    This naturally incorporates uncertainty from small samples.
    """
    trade_list = list(trades)
    if not trade_list:
        return 0.0

    wins = [t for t in trade_list if t > 0]
    losses = [t for t in trade_list if t <= 0]

    n_wins = len(wins)
    n = len(trade_list)

    # Posterior mean
    posterior_wr = (prior_alpha + n_wins) / (prior_alpha + prior_beta + n)

    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(losses) / len(losses)) if losses else 1.0

    frac = half_kelly(posterior_wr, avg_win, avg_loss)
    logger.debug(
        "kelly.bayesian",
        n=n,
        posterior_wr=round(posterior_wr, 4),
        fraction=round(frac, 4),
    )
    return frac
