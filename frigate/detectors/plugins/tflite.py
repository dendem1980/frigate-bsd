import logging
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import BaseDetectorConfig, ModelTypeEnum
from frigate.util.model import post_process_yolo

from ..detector_utils import tflite_detect_raw, tflite_init

try:
    from tflite_runtime.interpreter import Interpreter
except ModuleNotFoundError:
    from ai_edge_litert.interpreter import Interpreter


logger = logging.getLogger(__name__)

DETECTOR_KEY = "tflite"


class TfliteDetectorConfig(BaseDetectorConfig):
    """TFLite CPU detector (ai-edge-litert / XNNPACK).

    Runs TFLite models on the host CPU. Supports raw-output YOLO models
    (model_type: yolo-generic, same post-processing as the ONNX detector)
    and legacy SSD-style 4-output models.
    """

    model_config = ConfigDict(
        title="TFLite CPU",
    )

    type: Literal[DETECTOR_KEY]
    num_threads: int = Field(
        default=3,
        title="Number of detection threads",
        description="The number of threads used for CPU-based inference.",
    )


class TfliteCpu(DetectionApi):
    type_key = DETECTOR_KEY
    supported_models = [
        ModelTypeEnum.yologeneric,
        ModelTypeEnum.ssd,
    ]

    def __init__(self, detector_config: TfliteDetectorConfig):
        super().__init__(detector_config)

        if detector_config.model is None:
            raise ValueError("tflite detector requires model configuration")
        if detector_config.model.model_type not in self.supported_models:
            raise ValueError(
                f"{detector_config.model.model_type} is not supported by the "
                f"{DETECTOR_KEY} detector (supported: {[m.value for m in self.supported_models]})"
            )

        interpreter = Interpreter(
            model_path=detector_config.model.path,
            num_threads=detector_config.num_threads or 3,
        )
        # sets self.interpreter / self.tensor_input_details / self.tensor_output_details
        tflite_init(self, interpreter)

        input_detail = self.tensor_input_details[0]
        self.model_input_shape = input_detail["shape"]
        self.model_input_dtype = input_detail["dtype"]
        self.model_input_scale, self.model_input_zero_point = input_detail[
            "quantization"
        ]
        logger.info(
            "TFLite CPU detector loaded: %s, model_type=%s, input=%s %s quant=%s, outputs=%s",
            detector_config.model.path,
            detector_config.model.model_type.value,
            self.model_input_shape,
            self.model_input_dtype.__name__,
            self.model_input_scale,
            [(o["shape"], o["dtype"].__name__) for o in self.tensor_output_details],
        )

    def _prepare_input(self, tensor_input: np.ndarray) -> np.ndarray:
        """Adapt the pipeline tensor to the model's input details.

        The pipeline hands NHWC RGB frames (create_tensor_input). Adapt dtype,
        quantization and layout (NCHW vs NHWC) to what the model expects.
        """
        x = tensor_input
        if np.issubdtype(self.model_input_dtype, np.floating):
            if not np.issubdtype(x.dtype, np.floating):
                x = x.astype(np.float32) / 255.0
        elif np.issubdtype(self.model_input_dtype, np.integer):
            if self.model_input_scale:
                # quantized input: q = round(x / scale) + zero_point
                x = np.round(
                    x.astype(np.float32) / self.model_input_scale
                    + self.model_input_zero_point
                ).astype(self.model_input_dtype)
            # scale == 0: model expects raw uint8 0..255, pass through

        # layout adaptation: pipeline may hand NCHW (input_tensor: nchw) or
        # NHWC frames; the model wants whichever its input details say.
        # For H,W > 3 the channel axis uniquely identifies the layout.
        model_nchw = len(self.model_input_shape) == 4 and self.model_input_shape[1] == 3
        model_nhwc = len(self.model_input_shape) == 4 and self.model_input_shape[3] == 3
        x_nchw = x.ndim == 4 and x.shape[1] == 3 and x.shape[3] != 3
        x_nhwc = x.ndim == 4 and x.shape[3] == 3 and x.shape[1] != 3
        if model_nchw and x_nhwc:
            x = np.transpose(x, (0, 3, 1, 2))
        elif model_nhwc and x_nchw:
            x = np.transpose(x, (0, 2, 3, 1))
        return np.ascontiguousarray(x)

    def detect_raw(self, tensor_input: np.ndarray):
        if self.detector_config.model.model_type == ModelTypeEnum.yologeneric:
            x = self._prepare_input(tensor_input)
            self.interpreter.set_tensor(self.tensor_input_details[0]["index"], x)
            self.interpreter.invoke()
            output = self.interpreter.tensor(self.tensor_output_details[0]["index"])()

            # ONNX raw output is [1,C,anchors]; TFLite conversion may return
            # [1,C,anchors] or transposed [1,anchors,C]. Normalize to the
            # former for post_process_yolo (C ~ 4+num_classes, always small).
            if output.ndim == 3 and output.shape[-1] < 256 and output.shape[-2] >= 256:
                output = np.transpose(output, (0, 2, 1))

            return post_process_yolo([output], self.width, self.height)

        # SSD-style 4-output models: legacy tflite path
        return tflite_detect_raw(self, tensor_input)