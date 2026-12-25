# Dynamic ONNX export: yolo_nas_s (ultralytics NAS-класс) - УСПЕХ

Дата: 2026-12-25. Машина: .9 (FreeBSD 15.1). ultralytics 8.4.255, torch 2.15.0a0.

## Правильный вход - НЕ YOLO(), а NAS-класс
ultralytics 8.4 НЕ имеет NAS-конверсии в tasks.py: путь YOLO("yolo_nas_s.pt")
падает на generic-ветке "improperly saved" (ckpt.model -> AttributeError:
'YoloNAS_S' object has no attribute 'model'). Правильный загрузчик:
    from ultralytics.models.nas import NAS
    m = NAS("/tmp/dynexport/yolo_nas_s.pt")   # torch_load sg-модели + патчи
    m.export(format="onnx", dynamic=True, simplify=False, imgsz=640)
NAS._load сам патчит forward/fuse/stride/names на sg-объекте - и экспорт даёт
СТАНДАРТНЫЙ raw-формат (не post-NMS (1,300,6) как опасались).

## Цепочка зависимостей sg на FreeBSD (что пришлось сделать)
pip-установка super-gradients 3.7.1 невозможна: пины numpy<=1.23,
onnxruntime==1.15.0, onnx==1.15.0, protobuf==3.20.3, setuptools>=65.5.1
уничтожили бы рабочее окружение (.9: numpy 2.4.6, ort 1.32.0, onnx 1.24.0).
Решение - --no-deps + точечные пакеты + 2 shim/патча:
- pip3 install super-gradients --no-deps
- доустановлены: omegaconf hydra-core boto3 torchmetrics imagesize tensorboard
  onnxslim einops json-tricks termcolor treelib stringcase Deprecated jsonschema
- data-gradients 0.3.2: --no-deps (её зависимость opencv-python не собирается
  на FreeBSD; у нас уже стоит opencv-python-headless 5.0, import cv2 работает)
- SHIM onnxsim: onnx-sim УДАЛЁН с PyPI (нет py3.12-дистрибутива);
  sg импортирует onnxsim на уровне модуля (conversion/, module_interfaces/).
  Создан /usr/local/lib/python3.12/site-packages/onnxsim.py -> обёртка над
  onnxslim.slim с возвратом (model, True) под API sg.
- ПАТЧ sg_trainer_utils.py:18: from torch.utils.tensorboard import SummaryWriter
  обёрнут в try/except (SummaryWriter=None) - tensorboard ставился реальным,
  но патч убирает жёсткую зависимость от training-логгера.
- WARNING sg env_sanity (coverage/sphinx/pip-tools/albumentations not found) -
  не фатальны для load/export.

## Результат
- yolo_nas_s.onnx: 49.3 MB (51680276 b), opset 18, 734 nodes, экспорт 4.2 с.
- IN  images ['batch', 3, 'height', 'width'] FLOAT - DYNAMIC.
- OUT output0 raw-якорный: [1,84,anchors]; NMS=0, QuantLin=0.
  (PyTorch-экспорт: input (1,3,640,640) -> output (1,84,8400).)
- ORT 1.32.0: 5/5 размеров OK: 352x288->(1,84,2079); 320x320->(1,84,2100);
  448x256->(1,84,2352); 704x576->(1,84,8316); 512x288->(1,84,3024).
  Anchors идентичны YOLO11/v9/yolo26 - та же decoder-сетка.
- Sanity bus.jpg: @640 bus 0.970 + 4 person (0.587-0.960) + stop sign 0.281;
  @352x288 bus 0.951 + 5 person (0.267-0.942) + car 0.369.
- Файлы: /tmp/dynexport/yolo_nas_s.onnx; persistence /root/dynmodels/
  (+ yolo_nas_s.pt 83.3 MB - sg-чекпойнт, weights_only-совместим через NAS-класс).

## Вывод
yolo_nas_s dynamic = ЧЕТВЁРТАЯ семейство-модель для frigate 0.18.3 на всех
5 размерах (тип yolo-generic, raw [1,84,anchors]): illuni YOLO11, illuni YOLOv9,
yolo26n (ultralytics), yolo_nas_s (ultralytics NAS).
Отличие от tvt/yolo_nas_onnx (static 320, uint8-вход, NMS-в-графе, [num,7]
под тип yolonas): наш экспорт - dynamic, float /255-вход, raw-выход.

## Итоговый набор dynamic-ONNX (все 5/5 размеров, frigate yolo-generic)
| Модель | Файл | Размер | DYNAMIC | Выход |
|---|---|---|---|---|
| yolo11n_q8  | illuni HF | 10.6 MB | да | [1,84,anchors] |
| yolov9t-dyn | illuni HF | 8.6 MB  | да | [1,84,anchors] |
| yolo26n     | ultralytics export | 9.7 MB | да | [1,84,anchors] |
| yolo_nas_s  | ultralytics NAS export | 51.7 MB | да | [1,84,anchors] |
