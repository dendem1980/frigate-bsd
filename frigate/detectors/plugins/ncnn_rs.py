"""ncnn-rs detector plugin: the Rust ncnn port behind the `ncnn-rs` type key.

This mirrors the `ncnn` plugin (docker/frigate/ncnn.py contract) but runs the
inference through the native Rust library built in /root/ncnn-rust instead of
the ncnn python wheel. Device selection, fp16 flags, the blob-name parser,
the warm-up probe and the yolo-generic post-processing all live in the Rust
crate; the python side is a thin adapter over frigate_ncnn_py.

The wheel and this backend are kept side by side until parity is proven on
the production cameras: switch `detectors.ncnn.type` from `ncnn` to `ncnn-rs`
to use this one.
"""

import logging
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import BaseDetectorConfig

logger = logging.getLogger(__name__)

DETECTOR_KEY = "ncnn-rs"

try:
    import frigate_ncnn_py
    from frigate_ncnn_py import NcnnDeviceLost
except ImportError:
    frigate_ncnn_py = None  # type: ignore[assignment]

    class NcnnDeviceLost(RuntimeError):
        """Device lost to a GPU reset. ncnn's Vulkan device is a process-wide
        singleton, so only a new process can recover."""


class NcnnRsDetectorConfig(BaseDetectorConfig):
    """ncnn-rs detector running YOLO models on the Vulkan GPU backend."""

    model_config = ConfigDict(title="ncnn-rs")
    type: Literal["ncnn-rs"]
    use_fp16: bool = Field(default=False, title="Enable ncnn fp16 paths")
    device: int | None = Field(
        default=None,
        title="Vulkan device index; defaults to ncnn's highest-scoring GPU",
    )
    num_threads: int = Field(
        default=1,
        ge=1,
        title="OMP worker threads; keep at 1 unless the native build is proven stable",
    )


class NcnnRsDetector(DetectionApi):
    type_key = DETECTOR_KEY

    def __init__(self, detector_config: NcnnRsDetectorConfig):
        super().__init__(detector_config)
        if frigate_ncnn_py is None:
            raise RuntimeError(
                "ncnn-rs: the frigate_ncnn_py native module is not installed. "
                "Build /root/ncnn-rust and copy frigate_ncnn_py.abi3.so into "
                "the frigate venv site-packages (scripts/install_so.sh)."
            )
        param_path = detector_config.model.path
        if not param_path.endswith(".param"):
            raise ValueError("ncnn-rs: model.path must name an ncnn .param file")

        input_dtype = getattr(detector_config.model, "input_dtype", None)
        dtype_value = getattr(input_dtype, "value", input_dtype)
        # The Rust side maps "int" to uint8 input and everything else to
        # float32, matching the wheel plugin's probe dtype exactly.
        self._detector = frigate_ncnn_py.Detector(
            param_path,
            self.width,
            self.height,
            detector_config.use_fp16,
            detector_config.device,
            dtype_value if dtype_value is not None else "int",
            detector_config.num_threads,
        )
        logger.info(
            "ncnn-rs: loaded %s (ncnn %s)",
            param_path,
            frigate_ncnn_py.version(),
        )

    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        # No fallback return: an empty result would leave detection_fps ticking
        # normally while nothing is ever detected. Frigate does not catch
        # NcnnDeviceLost, so the process exits and is restarted with a fresh
        # device.
        return self._detector.detect_raw(np.ascontiguousarray(tensor_input.squeeze(0)))
