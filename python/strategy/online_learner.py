"""Online / streaming ML learner with ADWIN drift detection."""

from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger()


class OnlineLearner:
    """Streaming machine-learning classifier backed by the *river* library.

    Uses a logistic-regression model wrapped with standard scaling for
    real-time feature updates, and ADWIN for concept-drift detection.
    """

    def __init__(self, learning_rate: float = 0.01, drift_delta: float = 0.002) -> None:
        from river import drift, linear_model, optim, preprocessing  # type: ignore[import-untyped]

        self._scaler = preprocessing.StandardScaler()
        self._model: Any = linear_model.LogisticRegression(optimizer=optim.SGD(learning_rate))
        self._pipeline: Any = self._scaler | self._model
        self._drift_detector: Any = drift.ADWIN(delta=drift_delta)
        self._n_samples: int = 0
        self._drift_detected: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, features: dict[str, float], label: float) -> None:
        """Incrementally train on one observation.

        Args:
            features: Feature dict, e.g. ``{"obi": 0.3, "vpin": 0.6}``.
            label: Binary label (0 or 1) or continuous target.
        """
        y = int(label >= 0.5) if not isinstance(label, int) else label
        self._pipeline.learn_one(features, y)
        self._n_samples += 1

        # Feed prediction error into the drift detector
        pred = self._pipeline.predict_proba_one(features).get(1, 0.5)
        error = abs(pred - label)
        self._drift_detector.update(error)

        if self._drift_detector.drift_detected:
            self._drift_detected = True
            logger.warning(
                "online_learner.drift",
                n_samples=self._n_samples,
            )

    def predict(self, features: dict[str, float]) -> float:
        """Return P(label=1) for the given features."""
        proba = self._pipeline.predict_proba_one(features)
        return proba.get(1, 0.5)

    def check_drift(self) -> bool:
        """Return ``True`` if concept drift was detected since last check, then reset."""
        if self._drift_detected:
            self._drift_detected = False
            return True
        return False
