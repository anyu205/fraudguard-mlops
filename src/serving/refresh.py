"""Switch the serving API to a new model version without a restart.

A background thread asks the registry which version holds the alias. When it differs from the
served one, the new model is downloaded and tried out in that thread, off the request path,
and then replaces ``state.serving`` in one assignment. A request reads ``state.serving`` once,
so it never mixes one version's model with another's threshold or label. Any failure leaves
the current model in place and is retried at the next check.

Each uvicorn worker has its own refresher, so with several workers they can differ for up to
one interval.
"""

import logging
import threading
from typing import Any

import numpy as np

from src.features.core import RAW_COLUMNS, build_feature_matrix
from src.serving import metrics
from src.serving.config import Settings
from src.serving.model_loader import load_serving_model, registry_label

logger = logging.getLogger(__name__)


class ModelRefresher:
    """Keeps ``state.serving`` on the version that holds the registry alias."""

    def __init__(self, settings: Settings, state: Any) -> None:
        self._settings = settings
        self._state = state
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="model-refresh", daemon=True
        )

    def check_once(self) -> bool:
        """Switch to the alias's version if it is not the one served.

        Returns:
            True if the model was replaced.
        """
        try:
            label = registry_label(self._settings)
            current = self._state.serving
            if current is not None and current.model_version == label:
                return False
            loaded = load_serving_model(self._settings)
            if loaded is None:
                metrics.record_reload(success=False)
                return False
            # A model that cannot score a row must not replace one that can.
            loaded.model.predict_proba(
                build_feature_matrix(np.zeros((1, len(RAW_COLUMNS))))
            )
        except Exception as exc:  # noqa: BLE001 - keep serving whatever happens
            logger.warning("Model refresh failed, keeping the current model: %s", exc)
            metrics.record_reload(success=False)
            return False

        self._state.serving = loaded
        metrics.set_model(loaded.model_version)
        metrics.record_reload(success=True)
        logger.warning("Now serving %s", loaded.model_version)
        return True

    def _run(self) -> None:
        while not self._stopped.wait(self._settings.model_refresh_seconds):
            self.check_once()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=5.0)
