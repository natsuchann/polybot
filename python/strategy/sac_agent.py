"""SAC meta-controller — reinforcement-learning agent for strategy allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pathlib import Path

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class Action(BaseModel):
    """Output of the SAC agent."""

    strategy_indices: list[int] = Field(default_factory=list)
    allocations: list[float] = Field(default_factory=list)


class SACConfig(BaseModel):
    n_strategies: int = 5
    state_dim: int = 8
    learning_rate: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 256
    buffer_size: int = 100_000
    total_timesteps: int = 50_000
    drawdown_penalty: float = 2.0


# ---------------------------------------------------------------------------
# Custom Gymnasium environment
# ---------------------------------------------------------------------------


def _make_env(config: SACConfig) -> Any:
    """Build a PolymarketEnv gymnasium environment."""
    import gymnasium as gym
    from gymnasium import spaces

    class PolymarketEnv(gym.Env):
        """Custom environment for the SAC meta-controller.

        State (8 features):
            OBI, VPIN, Kyle's lambda, time-to-expiry, momentum,
            volatility, correlation, sentiment.

        Action:
            MultiDiscrete strategy selection + Box allocation percentages.
            Flattened to a single Box for SAC compatibility.

        Reward:
            Differential Sharpe Ratio + drawdown penalty.
        """

        metadata = {"render_modes": []}

        def __init__(self) -> None:
            super().__init__()
            self.state_dim = config.state_dim
            self.n_strategies = config.n_strategies

            # Observation: 8 continuous features
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
            )
            # Action: n_strategies allocation weights in [0, 1]
            self.action_space = spaces.Box(
                low=0.0, high=1.0, shape=(self.n_strategies,), dtype=np.float32
            )

            self._state = np.zeros(self.state_dim, dtype=np.float32)
            self._step_count = 0
            self._prev_sharpe_num = 0.0
            self._prev_sharpe_den = 1.0
            self._cumulative_return = 0.0
            self._peak = 0.0
            self._data: np.ndarray | None = None
            self._max_steps = 1000

        def set_data(self, data: np.ndarray) -> None:
            """Provide historical feature matrix (T x state_dim)."""
            self._data = data
            self._max_steps = len(data) - 1

        def reset(
            self, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[np.ndarray, dict]:
            super().reset(seed=seed)
            self._step_count = 0
            self._prev_sharpe_num = 0.0
            self._prev_sharpe_den = 1.0
            self._cumulative_return = 0.0
            self._peak = 0.0

            if self._data is not None and len(self._data) > 0:
                self._state = self._data[0].astype(np.float32)
            else:
                self._state = np.zeros(self.state_dim, dtype=np.float32)
            return self._state.copy(), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
            self._step_count += 1

            # Normalise allocations to sum to 1
            alloc = np.clip(action, 0, 1)
            total = alloc.sum()
            if total > 0:
                alloc = alloc / total

            # Simulate a return from the allocation (dot product with next state as proxy)
            if self._data is not None and self._step_count < len(self._data):
                next_features = self._data[self._step_count].astype(np.float32)
            else:
                next_features = (
                    self._state + np.random.randn(self.state_dim).astype(np.float32) * 0.01
                )

            # Proxy portfolio return: weighted sum of feature changes
            ret = (
                float(
                    np.dot(
                        alloc[: min(len(alloc), self.state_dim)],
                        (next_features - self._state)[: len(alloc)],
                    )
                )
                * 0.01
            )
            self._cumulative_return += ret
            self._peak = max(self._peak, self._cumulative_return)

            # Differential Sharpe Ratio update
            delta_a = ret - self._prev_sharpe_num
            delta_b = ret**2 - self._prev_sharpe_den
            eta = 0.01
            self._prev_sharpe_num += eta * delta_a
            self._prev_sharpe_den += eta * delta_b

            denom = self._prev_sharpe_den - self._prev_sharpe_num**2
            if denom > 1e-8:
                dsr = (delta_a * self._prev_sharpe_den - 0.5 * self._prev_sharpe_num * delta_b) / (
                    denom**1.5
                )
            else:
                dsr = 0.0

            # Drawdown penalty
            drawdown = self._peak - self._cumulative_return
            reward = float(dsr) - config.drawdown_penalty * drawdown

            self._state = next_features
            terminated = self._step_count >= self._max_steps
            return self._state.copy(), reward, terminated, False, {"return": ret}

    return PolymarketEnv()


# ---------------------------------------------------------------------------
# SAC Meta-Controller
# ---------------------------------------------------------------------------


class SACMetaController:
    """Soft Actor-Critic meta-controller that learns to allocate capital
    across trading strategies.
    """

    def __init__(self, config: SACConfig | None = None) -> None:
        self.config = config or SACConfig()
        self._model: Any | None = None
        self._env: Any | None = None

    def train(self, data: np.ndarray) -> dict[str, Any]:
        """Train the SAC agent on historical feature data.

        Args:
            data: ndarray of shape (T, state_dim).

        Returns:
            Training metrics dict.
        """
        from stable_baselines3 import SAC

        self._env = _make_env(self.config)
        self._env.set_data(data)

        self._model = SAC(
            "MlpPolicy",
            self._env,
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            batch_size=self.config.batch_size,
            buffer_size=self.config.buffer_size,
            verbose=0,
        )
        self._model.learn(total_timesteps=self.config.total_timesteps)

        logger.info("sac.train_complete", timesteps=self.config.total_timesteps)
        return {"timesteps": self.config.total_timesteps, "status": "complete"}

    def predict(self, state: np.ndarray) -> Action:
        """Given the current state, return strategy allocations."""
        if self._model is None:
            logger.warning("sac.no_model")
            # Uniform allocation as fallback
            n = self.config.n_strategies
            return Action(
                strategy_indices=list(range(n)),
                allocations=[1.0 / n] * n,
            )

        raw_action, _ = self._model.predict(state, deterministic=True)
        alloc = np.clip(raw_action, 0, 1)
        total = alloc.sum()
        if total > 0:
            alloc = alloc / total

        return Action(
            strategy_indices=list(range(len(alloc))),
            allocations=[float(a) for a in alloc],
        )

    def save(self, path: str | Path) -> None:
        if self._model is None:
            raise RuntimeError("No trained model to save")
        self._model.save(str(path))
        logger.info("sac.saved", path=str(path))

    def load(self, path: str | Path) -> None:
        from stable_baselines3 import SAC

        if self._env is None:
            self._env = _make_env(self.config)
        self._model = SAC.load(str(path), env=self._env)
        logger.info("sac.loaded", path=str(path))
