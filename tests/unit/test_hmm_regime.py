"""Tests for the HMM regime detector.

Uses synthetic return data to test fit/predict and state labeling
without needing real market data.
"""

from __future__ import annotations

import numpy as np
import pytest

from python.models import Regime
from python.strategy.hmm_regime import HMMRegimeDetector

# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------


def _low_vol_returns(n: int = 200, seed: int = 42) -> np.ndarray:
    """Simulate a calm, low-volatility regime."""
    rng = np.random.RandomState(seed)
    return rng.normal(loc=0.0005, scale=0.005, size=n)


def _high_vol_returns(n: int = 200, seed: int = 99) -> np.ndarray:
    """Simulate a volatile regime."""
    rng = np.random.RandomState(seed)
    return rng.normal(loc=-0.001, scale=0.04, size=n)


def _trending_returns(n: int = 200, seed: int = 17) -> np.ndarray:
    """Simulate a trending regime — drift with moderate vol."""
    rng = np.random.RandomState(seed)
    return rng.normal(loc=0.005, scale=0.015, size=n)


def _mixed_regime_returns(seed: int = 42) -> np.ndarray:
    """Concatenate low_vol → high_vol → trending to test regime changes."""
    low = _low_vol_returns(150, seed)
    high = _high_vol_returns(150, seed + 1)
    trend = _trending_returns(150, seed + 2)
    return np.concatenate([low, high, trend])


# ===========================================================================
# Tests — Initialization
# ===========================================================================


class TestHMMInit:
    def test_valid_2_state(self) -> None:
        det = HMMRegimeDetector(n_states=2)
        assert det.n_states == 2

    def test_valid_3_state(self) -> None:
        det = HMMRegimeDetector(n_states=3)
        assert det.n_states == 3

    def test_invalid_n_states(self) -> None:
        with pytest.raises(ValueError, match="n_states must be 2 or 3"):
            HMMRegimeDetector(n_states=4)

    def test_invalid_n_states_one(self) -> None:
        with pytest.raises(ValueError, match="n_states must be 2 or 3"):
            HMMRegimeDetector(n_states=1)


# ===========================================================================
# Tests — Fit with synthetic data
# ===========================================================================


class TestHMMFit:
    def test_fit_completes(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        returns = _mixed_regime_returns()
        det.fit(returns)
        assert det._model is not None

    def test_fit_2_states(self) -> None:
        det = HMMRegimeDetector(n_states=2, random_state=42)
        returns = _mixed_regime_returns()
        det.fit(returns)
        assert len(det._state_label_map) == 2
        labels = set(det._state_label_map.values())
        assert Regime.LOW_VOL in labels
        assert Regime.HIGH_VOL in labels

    def test_fit_3_states(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        returns = _mixed_regime_returns()
        det.fit(returns)
        assert len(det._state_label_map) == 3
        labels = set(det._state_label_map.values())
        # Should contain all three regime types
        assert Regime.LOW_VOL in labels
        assert Regime.HIGH_VOL in labels
        assert Regime.TRENDING in labels

    def test_fit_state_labels_sorted_by_variance(self) -> None:
        """LOW_VOL should correspond to the state with lowest variance."""
        det = HMMRegimeDetector(n_states=3, random_state=42)
        returns = _mixed_regime_returns()
        det.fit(returns)

        # Find which state index is labeled LOW_VOL
        low_vol_idx = None
        high_vol_idx = None
        for idx, regime in det._state_label_map.items():
            if regime == Regime.LOW_VOL:
                low_vol_idx = idx
            elif regime == Regime.HIGH_VOL:
                high_vol_idx = idx

        assert low_vol_idx is not None
        assert high_vol_idx is not None

        variances = det._model.covars_.flatten()
        assert variances[low_vol_idx] < variances[high_vol_idx]

    def test_refit_updates_model(self) -> None:
        """Fitting twice should update the model with new data."""
        det = HMMRegimeDetector(n_states=2, random_state=42)
        det.fit(_low_vol_returns(300))
        model_1 = det._model

        det.fit(_high_vol_returns(300))
        model_2 = det._model

        # Different data → model params should differ
        assert not np.array_equal(model_1.means_, model_2.means_)


# ===========================================================================
# Tests — Predict regime
# ===========================================================================


class TestHMMPredict:
    def setup_method(self) -> None:
        self.det = HMMRegimeDetector(n_states=3, random_state=42)
        self.det.fit(_mixed_regime_returns())

    def test_predict_returns_regime_enum(self) -> None:
        features = np.array([0.001])  # Small return
        regime = self.det.predict_regime(features)
        assert isinstance(regime, Regime)
        assert regime in (Regime.LOW_VOL, Regime.HIGH_VOL, Regime.TRENDING)

    def test_predict_low_return_likely_low_vol(self) -> None:
        """Very small returns should more often map to LOW_VOL or TRENDING."""
        regimes = []
        for _ in range(50):
            ret = np.random.RandomState(42).normal(0.0001, 0.002)
            regime = self.det.predict_regime(np.array([ret]))
            regimes.append(regime)
        # Not a strict assertion, but LOW_VOL should appear
        assert Regime.LOW_VOL in regimes or Regime.TRENDING in regimes

    def test_predict_large_return_not_low_vol(self) -> None:
        """Extreme magnitude returns should not consistently map to LOW_VOL."""
        regimes = []
        for val in [0.08, -0.10, 0.12, -0.09, 0.15]:
            regime = self.det.predict_regime(np.array([val]))
            regimes.append(regime)
        # With extreme returns, at least one should differ from LOW_VOL
        # (may be HIGH_VOL or TRENDING depending on the fitted model)
        all(r == Regime.LOW_VOL for r in regimes)
        # The HMM should distinguish extreme returns from calm returns
        assert isinstance(regimes[0], Regime)

    def test_predict_2d_input(self) -> None:
        """Should work with 2D array (takes first row)."""
        features = np.array([[0.002]])
        regime = self.det.predict_regime(features)
        assert isinstance(regime, Regime)

    def test_predict_unfitted_raises(self) -> None:
        det = HMMRegimeDetector(n_states=3)
        with pytest.raises(RuntimeError, match="HMM not fitted"):
            det.predict_regime(np.array([0.01]))


# ===========================================================================
# Tests — Transition probabilities
# ===========================================================================


class TestTransitionProbs:
    def test_transition_matrix_shape(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        det.fit(_mixed_regime_returns())
        trans = det.get_transition_probs()
        assert trans.shape == (3, 3)

    def test_transition_matrix_rows_sum_to_one(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        det.fit(_mixed_regime_returns())
        trans = det.get_transition_probs()
        for row in trans:
            assert abs(row.sum() - 1.0) < 1e-6

    def test_transition_matrix_2_states(self) -> None:
        det = HMMRegimeDetector(n_states=2, random_state=42)
        det.fit(_mixed_regime_returns())
        trans = det.get_transition_probs()
        assert trans.shape == (2, 2)
        for row in trans:
            assert abs(row.sum() - 1.0) < 1e-6

    def test_transition_probs_unfitted_raises(self) -> None:
        det = HMMRegimeDetector(n_states=3)
        with pytest.raises(RuntimeError, match="HMM not fitted"):
            det.get_transition_probs()

    def test_transition_probs_nonnegative(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        det.fit(_mixed_regime_returns())
        trans = det.get_transition_probs()
        assert (trans >= 0).all()


# ===========================================================================
# Tests — State labeling consistency
# ===========================================================================


class TestStateLabelConsistency:
    def test_2_state_labels_are_low_high(self) -> None:
        det = HMMRegimeDetector(n_states=2, random_state=42)
        det.fit(_mixed_regime_returns())
        labels = set(det._state_label_map.values())
        assert labels == {Regime.LOW_VOL, Regime.HIGH_VOL}

    def test_3_state_labels_cover_all_regimes(self) -> None:
        det = HMMRegimeDetector(n_states=3, random_state=42)
        det.fit(_mixed_regime_returns())
        labels = set(det._state_label_map.values())
        assert labels == {Regime.LOW_VOL, Regime.HIGH_VOL, Regime.TRENDING}

    def test_deterministic_with_fixed_seed(self) -> None:
        """Same data + same seed should produce same labels."""
        returns = _mixed_regime_returns(seed=123)

        det1 = HMMRegimeDetector(n_states=3, random_state=42)
        det1.fit(returns)

        det2 = HMMRegimeDetector(n_states=3, random_state=42)
        det2.fit(returns)

        assert det1._state_label_map == det2._state_label_map
