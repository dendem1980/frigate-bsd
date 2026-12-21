import os, sys, types
os.environ["NCNN_FORCE_CPU"] = "1"

# --- Stub the frigate plumbing so the plugin module imports without cv2/onnxruntime ---
def mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    if "." in name:
        parent, child = name.rsplit(".", 1)
        if parent in sys.modules:
            setattr(sys.modules[parent], child, m)
    return m

# frigate package tree
mod("frigate")
det = mod("frigate.detectors")
mod("frigate.util")

# DetectionApi stub: mirrors real __init__ (sets height/width from model config)
dapi = mod("frigate.detectors.detection_api")
class DetectionApi:
    def __init__(self, detector_config):
        self.height = detector_config.model.height
        self.width = detector_config.model.width
dapi.DetectionApi = DetectionApi

# detector_config stub: BaseDetectorConfig base + enums referenced at import
dconf = mod("frigate.detectors.detector_config")
class _Base:  # plain base; plugin subclasses it and adds pydantic-style fields
    pass
dconf.BaseDetectorConfig = _Base

# util.model stub: post_process_yolo returns input unchanged (we only test wiring)
umodel = mod("frigate.util.model")
def post_process_yolo(output, width, height):
    import numpy as np
    return np.asarray(output[0])
umodel.post_process_yolo = post_process_yolo

# --- pydantic stub: enough for class-body execution (Field/ConfigDict/PrivateAttr) ---
pyd = mod("pydantic")
def Field(default=None, **kw): return default
pyd.Field = Field
class ConfigDict(dict):
    def __init__(self, **kw): super().__init__(**kw)
pyd.ConfigDict = ConfigDict
class BaseModel:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)
pyd.BaseModel = BaseModel
pyd_fields = mod("pydantic.fields")
pyd_fields.PrivateAttr = lambda **kw: None

# --- Load the plugin module from the repo ---
import importlib.util
spec = importlib.util.spec_from_file_location(
    "ncnn_plugin",
    "/root/frigate-bsd/frigate/frigate/detectors/plugins/ncnn.py",
)
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
print("plugin imported, DETECTOR_KEY =", plugin.DETECTOR_KEY)

# --- Mock detector config matching what the plugin reads ---
class MockModel:
    path = "/root/models/yolov9t-640.ncnn.param"
    height = 640
    width = 640
    input_dtype = None  # -> float32 path
class MockConfig:
    model = MockModel()
    device = None
    use_fp16 = False

import numpy as np
det_obj = plugin.NcnnDetector(MockConfig())
print("detector built, input_blob =", det_obj.input_name,
      "output_blob =", det_obj.output_name,
      "vulkan =", det_obj.net.opt.use_vulkan_compute,
      "input_dtype =", det_obj.input_dtype)

# --- Run one inference through detect_raw ---
tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
out = det_obj.detect_raw(tensor)
print("detect_raw ok, output shape =", out.shape, "dtype =", out.dtype)
print("SMOKE TEST PASSED")
