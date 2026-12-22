"""Run an exported ONNX fraud model with ONNX Runtime."""

import numpy as np
import onnxruntime as ort

THRESHOLD_METADATA_KEY = "decision_threshold"


class OnnxModel:
    """An ONNX classifier with the ``predict_proba`` shape of the model it came from."""

    def __init__(self, model_bytes: bytes) -> None:
        options = ort.SessionOptions()
        # One thread per prediction: requests already run in parallel, and extra threads
        # would only compete for the container's CPU limit.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self.metadata: dict[str, str] = self._session.get_modelmeta().custom_metadata_map

    def predict_proba(self, features: object) -> np.ndarray:
        """Score feature rows.

        Args:
            features: Array-like of shape (n, len(FEATURE_COLUMNS)).

        Returns:
            Shape (n, 2): probabilities of the normal and the fraud class.
        """
        matrix = np.asarray(features, dtype=np.float32)
        return self._session.run(None, {self._input_name: matrix})[0]
