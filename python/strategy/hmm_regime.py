"""Hidden Markov Model regime detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import structlog

from python.models import Regime

logger = structlog.get_logger()

# Map state index -> regime label (ordered by ascending variance heuristic)
_REGIME_MAP: dict[int, Regime] = {
    0: Regime.LOW_VOL,
    1: Regime.HIGH_VOL,
    2: Regime.TRENDING,
}


class HMMRegimeDetector:
    """2-3 state Gaussian HMM for market-regime detection.

    States are labelled after fitting by sorting on the estimated means/
    variances: the state with the lowest variance becomes ``low_vol``,
    highest becomes ``high_vol``, and (if 3 states) the remaining one is
    ``trending``.

    The model is re-estimated daily by calling ``fit`` with the latest
    return series.
    """

    def __init__(self, n_states: int = 3, random_state: int = 42) -> None:
        if n_states not in (2, 3):
            raise ValueError("n_states must be 2 or 3")
        self.n_states = n_states
        self.random_state = random_state
        self._model: Any | None = None
        self._state_label_map: dict[int, Regime] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray) -> None:
        """Fit (or refit) the HMM on a 1-D array of returns.

        Args:
            returns: 1-D array of log-returns or simple returns.
        """
        from hmmlearn.hmm import GaussianHMM  # type: ignore[import-untyped]

        X = returns.reshape(-1, 1)  # noqa: N806

        model = GaussianHMM(
            n_components=self.n_states,
            covariance_type="full",
            n_iter=200,
            random_state=self.random_state,
        )
        model.fit(X)
        self._model = model

        # Label states by ascending variance
        variances = model.covars_.flatten()
        sorted_indices = np.argsort(variances)
        self._state_label_map = {}
        for rank, state_idx in enumerate(sorted_indices):
            if self.n_states == 2:
                self._state_label_map[state_idx] = Regime.LOW_VOL if rank == 0 else Regime.HIGH_VOL
            else:
                self._state_label_map[state_idx] = _REGIME_MAP.get(rank, Regime.HIGH_VOL)

        logger.info(
            "hmm.fit",
            n_states=self.n_states,
            means=[float(m) for m in model.means_.flatten()],
            variances=[float(v) for v in variances],
            state_map={str(k): v.value for k, v in self._state_label_map.items()},
        )

    def predict_regime(self, current_features: np.ndarray) -> Regime:
        """Predict the current regime from a single feature vector.

        Args:
            current_features: 1-D array (only the first element is used
                as the "return" observation for the univariate HMM).
        """
        if self._model is None:
            raise RuntimeError("HMM not fitted — call .fit() first")

        obs = (
            np.array([[current_features[0]]])
            if current_features.ndim == 1
            else current_features[:1]
        )
        hidden_state = int(self._model.predict(obs)[0])
        regime = self._state_label_map.get(hidden_state, Regime.HIGH_VOL)

        logger.debug(
            "hmm.predict",
            hidden_state=hidden_state,
            regime=regime.value,
        )
        return regime

    def get_transition_probs(self) -> np.ndarray:
        """Return the fitted transition probability matrix."""
        if self._model is None:
            raise RuntimeError("HMM not fitted — call .fit() first")
        return self._model.transmat_
