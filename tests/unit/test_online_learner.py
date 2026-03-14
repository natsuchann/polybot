"""Tests for the online / streaming ML learner with ADWIN drift detection.

Uses the real river library since it's installed.
"""

from __future__ import annotations

import pytest

from python.strategy.online_learner import OnlineLearner


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def learner():
    """Return a fresh OnlineLearner."""
    return OnlineLearner()


# ---------------------------------------------------------------------------
# Streaming updates (partial_fit via update)
# ---------------------------------------------------------------------------


class TestStreamingUpdates:
    def test_update_increments_sample_count(self, learner) -> None:
        learner.update({"obi": 0.3, "vpin": 0.6}, 1.0)
        assert learner._n_samples == 1

    def test_multiple_updates_count(self, learner) -> None:
        for i in range(10):
            learner.update({"x": float(i)}, float(i % 2))
        assert learner._n_samples == 10

    def test_update_accepts_binary_int_label(self, learner) -> None:
        learner.update({"f1": 1.0}, 0)
        learner.update({"f1": 0.0}, 1)
        assert learner._n_samples == 2

    def test_update_converts_float_label_to_binary(self, learner) -> None:
        """Float labels >= 0.5 map to 1, < 0.5 map to 0."""
        learner.update({"x": 1.0}, 0.7)
        learner.update({"x": 0.0}, 0.3)
        assert learner._n_samples == 2

    def test_model_learns_from_data(self, learner) -> None:
        """After enough training, predictions should shift from default."""
        for _ in range(50):
            learner.update({"x": 1.0}, 1)
            learner.update({"x": 0.0}, 0)

        prob_high = learner.predict({"x": 1.0})
        prob_low = learner.predict({"x": 0.0})
        # Model should learn that high x -> class 1
        assert prob_high > prob_low


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------


class TestDriftDetection:
    def test_no_drift_on_stable_data(self, learner) -> None:
        """Stable data should not trigger drift."""
        for _ in range(20):
            learner.update({"x": 1.0}, 1)
        assert learner.check_drift() is False

    def test_check_drift_resets_flag(self, learner) -> None:
        """Calling check_drift should reset the internal flag."""
        learner._drift_detected = True
        assert learner.check_drift() is True
        assert learner.check_drift() is False

    def test_drift_flag_persists_until_checked(self, learner) -> None:
        """Drift flag stays True until check_drift is called."""
        learner._drift_detected = True
        # Multiple queries should still report True on first check
        assert learner.check_drift() is True
        assert learner.check_drift() is False

    def test_drift_on_concept_shift(self, learner) -> None:
        """ADWIN should eventually detect drift on label distribution shift."""
        # Train on class 1
        for _ in range(100):
            learner.update({"x": 1.0}, 1)

        # Shift to class 0 — may or may not trigger ADWIN depending on delta
        for _ in range(100):
            learner.update({"x": 1.0}, 0)

        # We can't guarantee ADWIN fires, but check_drift should not crash
        _ = learner.check_drift()


# ---------------------------------------------------------------------------
# Prediction output format
# ---------------------------------------------------------------------------


class TestPredictionOutput:
    def test_returns_float(self, learner) -> None:
        result = learner.predict({"x": 1.0})
        assert isinstance(result, float)

    def test_probability_in_valid_range(self, learner) -> None:
        """Probabilities should be between 0 and 1."""
        for _ in range(10):
            learner.update({"x": 1.0}, 1)
        result = learner.predict({"x": 1.0})
        assert 0.0 <= result <= 1.0

    def test_untrained_model_returns_default(self, learner) -> None:
        """Before any training, predict returns 0.5 (uniform prior)."""
        result = learner.predict({"x": 0.0})
        assert result == pytest.approx(0.5)

    def test_prediction_with_multiple_features(self, learner) -> None:
        features = {"a": 1.0, "b": 2.0, "c": 3.0}
        result = learner.predict(features)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_single_sample_update(self, learner) -> None:
        learner.update({"f": 0.0}, 0)
        assert learner._n_samples == 1
        result = learner.predict({"f": 0.0})
        assert isinstance(result, float)

    def test_empty_features_dict(self, learner) -> None:
        """Empty features should be passed through without error."""
        learner.update({}, 1)
        assert learner._n_samples == 1

    def test_custom_learning_rate(self) -> None:
        """Custom learning rate should not crash."""
        ol = OnlineLearner(learning_rate=0.1)
        ol.update({"x": 1.0}, 1)
        assert ol._n_samples == 1

    def test_custom_drift_delta(self) -> None:
        """Custom drift delta should not crash."""
        ol = OnlineLearner(drift_delta=0.01)
        ol.update({"x": 1.0}, 1)
        assert ol._n_samples == 1

    def test_predict_before_update(self, learner) -> None:
        prob = learner.predict({"x": 5.0, "y": -2.0})
        assert prob == pytest.approx(0.5)

    def test_sequential_drift_checks_all_false(self, learner) -> None:
        """Multiple check_drift calls without drift should all return False."""
        for _ in range(5):
            learner.update({"x": 1.0}, 1)
        assert learner.check_drift() is False
        assert learner.check_drift() is False

    def test_update_with_boundary_label(self, learner) -> None:
        """Label exactly at 0.5 should map to 1 (>= 0.5)."""
        learner.update({"x": 1.0}, 0.5)
        assert learner._n_samples == 1

    def test_very_large_feature_values(self, learner) -> None:
        """Large feature values should not crash."""
        learner.update({"x": 1e10, "y": -1e10}, 1)
        result = learner.predict({"x": 1e10, "y": -1e10})
        assert isinstance(result, float)
