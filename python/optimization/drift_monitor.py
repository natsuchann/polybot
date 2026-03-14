"""Concept and data drift monitoring — PSI and ADWIN."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = structlog.get_logger()

_PSI_GREEN = 0.10
_PSI_YELLOW = 0.25


class DriftMonitor:
    """Monitors data and concept drift using PSI and ADWIN.

    * **PSI** (Population Stability Index) compares a reference
      distribution to a current distribution.
    * **ADWIN** (Adaptive Windowing) detects concept drift in a
      streaming fashion.
    """

    def __init__(self, n_bins: int = 10, adwin_delta: float = 0.002) -> None:
        self.n_bins = n_bins
        self._adwin_delta = adwin_delta
        self._adwin: Any | None = None

    def _ensure_adwin(self) -> Any:
        if self._adwin is None:
            from river import drift  # type: ignore[import-untyped]

            self._adwin = drift.ADWIN(delta=self._adwin_delta)
        return self._adwin

    # ------------------------------------------------------------------
    # PSI
    # ------------------------------------------------------------------

    def calculate_psi(
        self,
        reference: Sequence[float],
        current: Sequence[float],
    ) -> float:
        """Compute PSI between *reference* and *current* distributions.

        PSI < 0.10 → no significant shift
        0.10 <= PSI < 0.25 → moderate shift (investigate)
        PSI >= 0.25 → significant shift (retrain)
        """
        ref = np.array(reference, dtype=np.float64)
        cur = np.array(current, dtype=np.float64)

        # Build bins from the reference distribution
        breakpoints = np.percentile(ref, np.linspace(0, 100, self.n_bins + 1))
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

        ref_counts = np.histogram(ref, bins=breakpoints)[0].astype(np.float64)
        cur_counts = np.histogram(cur, bins=breakpoints)[0].astype(np.float64)

        # Proportions (add small epsilon to avoid log(0))
        eps = 1e-8
        ref_prop = ref_counts / ref_counts.sum() + eps
        cur_prop = cur_counts / cur_counts.sum() + eps

        psi = float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))
        psi = max(0.0, psi)

        level = "green"
        if psi >= _PSI_YELLOW:
            level = "red"
        elif psi >= _PSI_GREEN:
            level = "yellow"

        logger.info("drift.psi", psi=round(psi, 6), level=level)
        return psi

    # ------------------------------------------------------------------
    # ADWIN streaming drift
    # ------------------------------------------------------------------

    def check_drift(self, value: float) -> bool:
        """Feed a single value into the ADWIN detector and return
        ``True`` if drift was detected.
        """
        adwin = self._ensure_adwin()
        adwin.update(value)
        detected = adwin.drift_detected

        if detected:
            logger.warning("drift.adwin_detected", value=round(value, 6))

        return detected
