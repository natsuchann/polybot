"""Tests for the SAC RL meta-controller agent."""

from __future__ import annotations

import numpy as np
import pytest

from python.strategy.sac_agent import Action, SACConfig, SACMetaController, _make_env


# ===========================================================================
# Tests — SACConfig
# ===========================================================================


class TestSACConfig:
    def test_default_config(self) -> None:
        cfg = SACConfig()
        assert cfg.n_strategies == 5
        assert cfg.state_dim == 8
        assert cfg.learning_rate == 3e-4
        assert cfg.gamma == 0.99
        assert cfg.batch_size == 256
        assert cfg.buffer_size == 100_000
        assert cfg.total_timesteps == 50_000
        assert cfg.drawdown_penalty == 2.0

    def test_custom_config(self) -> None:
        cfg = SACConfig(n_strategies=3, state_dim=4, learning_rate=1e-3)
        assert cfg.n_strategies == 3
        assert cfg.state_dim == 4
        assert cfg.learning_rate == 1e-3


# ===========================================================================
# Tests — Action model
# ===========================================================================


class TestAction:
    def test_empty_action(self) -> None:
        action = Action()
        assert action.strategy_indices == []
        assert action.allocations == []

    def test_action_with_data(self) -> None:
        action = Action(
            strategy_indices=[0, 1, 2],
            allocations=[0.5, 0.3, 0.2],
        )
        assert len(action.strategy_indices) == 3
        assert abs(sum(action.allocations) - 1.0) < 1e-6


# ===========================================================================
# Tests — PolymarketEnv (via _make_env)
# ===========================================================================


class TestPolymarketEnv:
    def test_env_creation(self) -> None:
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        assert env.observation_space.shape == (4,)
        assert env.action_space.shape == (3,)

    def test_env_reset(self) -> None:
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        obs, info = env.reset()
        assert obs.shape == (4,)
        assert isinstance(info, dict)

    def test_env_reset_with_data(self) -> None:
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        data = np.random.randn(100, 4).astype(np.float32)
        env.set_data(data)
        obs, _ = env.reset()
        np.testing.assert_array_almost_equal(obs, data[0])

    def test_env_step(self) -> None:
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        data = np.random.randn(50, 4).astype(np.float32)
        env.set_data(data)
        env.reset()

        action = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (4,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert truncated is False
        assert "return" in info

    def test_env_terminates(self) -> None:
        cfg = SACConfig(n_strategies=2, state_dim=3)
        env = _make_env(cfg)
        data = np.random.randn(10, 3).astype(np.float32)
        env.set_data(data)
        env.reset()

        terminated = False
        for _ in range(20):
            action = np.array([0.5, 0.5], dtype=np.float32)
            _, _, terminated, _, _ = env.step(action)
            if terminated:
                break
        assert terminated

    def test_env_allocation_normalization(self) -> None:
        """Actions should be normalized to sum to 1."""
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        data = np.random.randn(10, 4).astype(np.float32)
        env.set_data(data)
        env.reset()

        # Non-normalized action
        action = np.array([2.0, 3.0, 5.0], dtype=np.float32)
        obs, reward, _, _, _ = env.step(action)
        # Should still work (clips and normalizes internally)
        assert obs.shape == (4,)

    def test_env_zero_action(self) -> None:
        """Zero action should not cause division by zero."""
        cfg = SACConfig(n_strategies=3, state_dim=4)
        env = _make_env(cfg)
        data = np.random.randn(10, 4).astype(np.float32)
        env.set_data(data)
        env.reset()

        action = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        obs, reward, _, _, _ = env.step(action)
        assert obs.shape == (4,)
        assert np.isfinite(reward)


# ===========================================================================
# Tests — SACMetaController
# ===========================================================================


class TestSACMetaController:
    def test_predict_without_model_uniform(self) -> None:
        """Without a trained model, predict should return uniform allocation."""
        controller = SACMetaController(SACConfig(n_strategies=4))
        state = np.zeros(8, dtype=np.float32)
        action = controller.predict(state)

        assert len(action.allocations) == 4
        assert len(action.strategy_indices) == 4
        expected = 1.0 / 4
        for alloc in action.allocations:
            assert abs(alloc - expected) < 1e-6

    def test_predict_allocations_sum_to_one(self) -> None:
        """Allocations should always sum to 1.0."""
        controller = SACMetaController(SACConfig(n_strategies=5))
        state = np.random.randn(8).astype(np.float32)
        action = controller.predict(state)
        assert abs(sum(action.allocations) - 1.0) < 1e-6

    def test_strategy_indices_sequential(self) -> None:
        """Strategy indices should be sequential from 0."""
        controller = SACMetaController(SACConfig(n_strategies=3))
        state = np.zeros(8, dtype=np.float32)
        action = controller.predict(state)
        assert action.strategy_indices == [0, 1, 2]

    def test_save_without_model_raises(self) -> None:
        """Saving without a trained model should raise RuntimeError."""
        controller = SACMetaController()
        with pytest.raises(RuntimeError, match="No trained model"):
            controller.save("test_model")

    def test_train_returns_metrics(self) -> None:
        """Training should return a metrics dict with status=complete."""
        cfg = SACConfig(
            n_strategies=2,
            state_dim=3,
            total_timesteps=100,
            batch_size=32,
            buffer_size=200,
        )
        controller = SACMetaController(cfg)
        data = np.random.randn(50, 3).astype(np.float32)
        metrics = controller.train(data)

        assert metrics["status"] == "complete"
        assert metrics["timesteps"] == 100

    def test_predict_after_train(self) -> None:
        """After training, predict should return valid allocations."""
        cfg = SACConfig(
            n_strategies=2,
            state_dim=3,
            total_timesteps=100,
            batch_size=32,
            buffer_size=200,
        )
        controller = SACMetaController(cfg)
        data = np.random.randn(50, 3).astype(np.float32)
        controller.train(data)

        state = np.random.randn(3).astype(np.float32)
        action = controller.predict(state)
        assert len(action.allocations) == 2
        assert all(0 <= a <= 1 for a in action.allocations)
        assert abs(sum(action.allocations) - 1.0) < 1e-6

    def test_save_and_load(self, tmp_path: str) -> None:
        """Model should be saveable and loadable."""
        import tempfile
        from pathlib import Path

        cfg = SACConfig(
            n_strategies=2,
            state_dim=3,
            total_timesteps=100,
            batch_size=32,
            buffer_size=200,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_sac_model"

            # Train and save
            controller1 = SACMetaController(cfg)
            data = np.random.randn(50, 3).astype(np.float32)
            controller1.train(data)
            controller1.save(model_path)

            # Load into fresh controller
            controller2 = SACMetaController(cfg)
            controller2.load(model_path)

            # Both should produce same predictions (deterministic)
            state = np.zeros(3, dtype=np.float32)
            action1 = controller1.predict(state)
            action2 = controller2.predict(state)
            np.testing.assert_array_almost_equal(
                action1.allocations,
                action2.allocations,
                decimal=4,
            )

    def test_config_propagates_to_env(self) -> None:
        """Config should be reflected in the environment dimensions."""
        cfg = SACConfig(n_strategies=7, state_dim=12)
        controller = SACMetaController(cfg)
        state = np.zeros(12, dtype=np.float32)
        action = controller.predict(state)
        assert len(action.allocations) == 7
        assert len(action.strategy_indices) == 7
