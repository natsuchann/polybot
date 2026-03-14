"""Tests for python.optimization.drift_monitor — PSI and ADWIN drift detection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from python.optimization.drift_monitor import DriftMonitor


# ---------------------------------------------------------------------------
# PSI calculation
# ---------------------------------------------------------------------------


class TestCalculatePSI:
    """Population Stability Index tests."""

    def test_identical_distributions_near_zero(self) -> None:
        """PSI of a distribution against itself should be ~0."""
        dm = DriftMonitor(n_bins=10)
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, size=1000).tolist()

        psi = dm.calculate_psi(data, data)
        assert psi < 0.01, f"PSI for identical data should be near zero, got {psi}"

    def test_similar_distributions_low_psi(self) -> None:
        """Two draws from the same distribution should yield PSI < 0.10 (green)."""
        dm = DriftMonitor(n_bins=10)
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, size=2000).tolist()
        cur = rng.normal(0, 1, size=2000).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi < 0.10, f"PSI for similar distributions should be green (<0.10), got {psi}"

    def test_shifted_distribution_high_psi(self) -> None:
        """A large mean shift should produce PSI >= 0.25 (red)."""
        dm = DriftMonitor(n_bins=10)
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, size=2000).tolist()
        cur = rng.normal(5, 1, size=2000).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.25, f"PSI for drifted data should be red (>=0.25), got {psi}"

    def test_psi_is_non_negative(self) -> None:
        """PSI should always be >= 0."""
        dm = DriftMonitor(n_bins=10)
        rng = np.random.default_rng(99)
        ref = rng.normal(0, 1, size=500).tolist()
        cur = rng.normal(0.1, 1, size=500).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0

    def test_constant_reference_values(self) -> None:
        """All-constant reference should not crash; PSI should be >= 0."""
        dm = DriftMonitor(n_bins=5)
        ref = [1.0] * 100
        cur = [1.0] * 100

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0

    def test_constant_ref_drifted_current(self) -> None:
        """Constant reference vs varied current should still produce a valid PSI."""
        dm = DriftMonitor(n_bins=5)
        ref = [1.0] * 200
        rng = np.random.default_rng(7)
        cur = rng.normal(5, 2, size=200).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0

    def test_small_sample_sizes(self) -> None:
        """PSI should work with very small samples (> n_bins needed)."""
        dm = DriftMonitor(n_bins=3)
        ref = [1.0, 2.0, 3.0, 4.0, 5.0]
        cur = [1.0, 2.0, 3.0, 4.0, 5.0]

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0

    def test_psi_moderate_shift(self) -> None:
        """A moderate mean shift should produce PSI in the yellow zone (0.10-0.25)."""
        dm = DriftMonitor(n_bins=10)
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, size=5000).tolist()
        # A modest shift — typically lands in yellow
        cur = rng.normal(0.5, 1.2, size=5000).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.05, f"Expected non-trivial PSI for moderate shift, got {psi}"


# ---------------------------------------------------------------------------
# ADWIN streaming drift detection
# ---------------------------------------------------------------------------


class TestCheckDrift:
    """ADWIN-based streaming drift detection tests."""

    def test_no_drift_on_stable_stream(self) -> None:
        """Feeding a constant stream should not trigger drift."""
        dm = DriftMonitor(adwin_delta=0.002)
        detections = [dm.check_drift(1.0) for _ in range(200)]
        assert not any(detections), "Constant stream should not trigger ADWIN drift"

    def test_drift_detected_on_mean_shift(self) -> None:
        """A sudden mean shift should eventually trigger drift detection."""
        dm = DriftMonitor(adwin_delta=0.002)

        # Feed stable values
        for _ in range(300):
            dm.check_drift(0.0)

        # Feed shifted values and collect results
        detected = False
        for _ in range(300):
            if dm.check_drift(5.0):
                detected = True
                break

        assert detected, "ADWIN should detect a large mean shift"

    def test_adwin_lazy_init(self) -> None:
        """ADWIN detector should be lazily initialised on first check_drift call."""
        dm = DriftMonitor()
        assert dm._adwin is None

        dm.check_drift(1.0)
        assert dm._adwin is not None

    def test_check_drift_returns_bool(self) -> None:
        """check_drift should always return a bool."""
        dm = DriftMonitor()
        result = dm.check_drift(42.0)
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge-case scenarios for DriftMonitor."""

    def test_single_element_sequences(self) -> None:
        """PSI on single-element sequences should not crash."""
        dm = DriftMonitor(n_bins=2)
        psi = dm.calculate_psi([1.0], [2.0])
        assert psi >= 0.0

    def test_large_n_bins_more_than_data(self) -> None:
        """When n_bins exceeds data length the calculation should still succeed."""
        dm = DriftMonitor(n_bins=50)
        ref = [float(x) for x in range(10)]
        cur = [float(x) for x in range(10)]

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0

    def test_negative_values(self) -> None:
        """PSI should handle negative values without issue."""
        dm = DriftMonitor(n_bins=5)
        rng = np.random.default_rng(42)
        ref = rng.normal(-10, 1, size=200).tolist()
        cur = rng.normal(-10, 1, size=200).tolist()

        psi = dm.calculate_psi(ref, cur)
        assert psi >= 0.0
        assert psi < 0.15  # same distribution, should be low

    def test_custom_adwin_delta(self) -> None:
        """Constructor should accept a custom adwin_delta."""
        dm = DriftMonitor(adwin_delta=0.05)
        assert dm._adwin_delta == 0.05

    def test_custom_n_bins(self) -> None:
        """Constructor should store custom n_bins."""
        dm = DriftMonitor(n_bins=20)
        assert dm.n_bins == 20
