# Модели детекторов (/usr/local/share/frigate/models)

## YOLOv9 COCO-80 (illuni, 640 static)
- `yolov9{t,s,m,c}-640-ov.onnx` — OpenVINO-совместимые, static [1,3,640,640].
- `yolov9t-640.onnx`, `yolov9t.onnx` — ORT.
- labelmap: `labelmap.txt` (COCO-80).

## YOLOv9 COCO-80 (illuni v11, dynamic)
- `yolov9{t,s,m,c}-dyn.onnx` — динамические оси ['batch',3,'height','width'];
  работают на любом разрешении (320/640/…), output [1,84,anchors] (2100@320, 8400@640).
- Источник: https://huggingface.co/illuni/YOLOv9.onnx_v11
- labelmap: `labelmap.txt` (COCO-80).

## YOLOv9 ncnn (Ultralytics export 640, как в cvandesande/frigate-vulkan)
- `yolov9{t,s,m,c}-640.ncnn.{param,bin}` — источник: https://huggingface.co/illuni/YOLOv9.ncnn
  (метод идентичен scripts/export_ncnn_model.sh из frigate-vulkan: yolo export format=ncnn).
- **Только 640**: при входе 320 график выдаёт фиксированную сетку (84,8400) — мусор.
  Настоящий 320-ncnn требует экспорта из .pt (Ultralytics/torch), которого в jail нет.
- labelmap: `labelmap.txt` (COCO-80).

## YOLOv9 v2.2 320 (dbro, дообучен на surveillance-камерах, 18 классов)
- `yolov9{t,s,m,c}-v22-320.onnx` — static [1,3,320,320], output [1,22,2100] (4+18).
- Источник: https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/tag/v2.2
- labelmap: `dbro-labels18.txt` (labels-coco17plus1.txt: 17 COCO + 1).
- Формат yolo-generic — работает с встроенными onnx/openvino детекторами Frigate 0.18.

## CPU TFLite (frigate default)
- `cpu_model.tflite` — ssdlite_mobiledet_coco_qat_postprocess (google-coral test_data,
  release-frogfish), вход [1,320,320,3] uint8 NHWC, 4 выхода (postprocess встроен).
- Для детекторов типа `cpu`/`*_tfl`. labelmap: `labelmap.txt` (COCO-80).

## Аудио
- `yamnet.onnx`, `audio-labelmap.txt` — существующие.

## YOLOv9 v11 static-320 (для OpenVINO; обход бага conv shape-inference)
- `yolov9{t,s,m,c}-v11-320-static.onnx` — generated из `-dyn.onnx` пакетом onnx 1.24
  (dims входа pinned [1,3,320,320]). OV 2026.1 не компилирует dynamic-вариант
  ("Unexpected operation type in Convolution shape inference factory"), static — да.
