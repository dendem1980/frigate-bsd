# Dynamic ONNX export: yolo26n (успех) + yolo_nas_s (в процессе)

Дата: 2026-12-25. Машина: .9 (FreeBSD 15.1, Broadwell 28c).

## Окружение (что поставили для экспорта)
- torch 2.15.0a0 (pkg py312-pytorch, уже был).
- torchvision 0.29.2 - сборка из ports misc/py-torchvision (бинарника нет).
  Зависимости: devel/pybind11 (bare, из ports), devel/ninja (pkg), cmake-core
  (собирался как зависимость). ПORT-баг: clean-фаза падает в devel/libclc
  (.for loop "py312" vs number) - на install не влияет.
- ultralytics 8.4.255 - pip3 install --no-deps (torch/opencv уже системные).
- pip3 на .9 был бит (неполый pip 26.3) -> починен через python3 -m ensurepip (25.0.1).
- py-cpuinfo - pip (в pkg нет); seaborn/wheel - pkg.

## FreeBSD-нюанс ultralytics
ultralytics.utils.get_user_config_dir() кидает ValueError("Unsupported operating
system: FreeBSD") при глубоком импорте (from ultralytics import YOLO).
Обход БЕЗ патча: env YOLO_CONFIG_DIR=<dir> (проверяется первым).
Плюс MPLBACKEND=Agg (headless).

## yolo26n - РЕЗУЛЬТАТ
- Экспорт: YOLO("yolo26n.pt").export(format="onnx", dynamic=True, simplify=False)
  -> yolo26n.onnx, 9.3 MB, opset 18, 649 nodes. Веса: github ultralytics/assets v8.4.0.
- IN  images ['batch', 3, 'height', 'width'] elem FLOAT - DYNAMIC.
- OUT output0 ['batch', 'Concatoutput0_dim_1', 'anchors'] - RAW [1,84,anchors],
  NMS=0, QuantLin=0. Та же схема/имена, что у YOLO11-экспортов (illuni) ->
  формат, который декодирует frigate post_process_yolo (yolo-generic).
- Прогон ORT 1.32.0: 5/5 размеров OK:
  352x288 -> (1,84,2079); 320x320 -> (1,84,2100); 448x256 -> (1,84,2352);
  704x576 -> (1,84,8316); 512x288 -> (1,84,3024).
  Anchors идентичны YOLO11/v9 - та же сетка heads.
- Sanity bus.jpg (ультралитикс-инференс экспорта):
  @640: bus 0.881 + 4 person (0.656-0.872), боксы правдоподобны.
  @352x288 (dynamic): bus 0.800 + 3 person (0.375-0.776).
- Файлы: /tmp/dynexport/yolo26n.onnx; persistence: /root/dynmodels/yolo26n.onnx (+ .pt).

Вывод: yolo26n dynamic = ТРЕТЬЯ семейство-модель, годная для frigate 0.18.3
на всех 5 размерах (yolo-generic), наряду с illuni YOLO11/YOLOv9.
Отличие от onnx-community/yolo26n-ONNX (static 640, end-to-end logits+boxes):
ультралитикс-экспорт даёт raw-якорный формат + dynamic H/W.

## yolo_nas_s - В ПРОЦЕССЕ
ultralytics 8.4 NAS-путь требует пакет super_gradients -> ставится pip
(тяжёлые deps: pytorch-lightning и др.). После установки: повторить экспорт
dynamic=True, проверить формат выхода против frigate yolonas ([num,7]) -
ультралитикс NAS-экспорт исторически даёт (1,300,6) post-NMS, что НЕ совпадает
с парсером frigate yolonas; если так - dynamic NAS годится для ORT-бенча,
но не для frigate без адаптера.

## Статус tflite
Сборка science/py-tensorflow из ports на .9 (фон, /var/tmp/tf_build.log).
После установки: float32-конверты (dynamic-проба + static-набор 5 размеров).
Готовые HF tflite (yolo26n_w8a8 int8) отклонены: их же evaluation показывает
провал AP 0.45->0.11 (quality-gate failed).

## UPDATE 2026-12-25 (позже)
Раздел "yolo_nas_s - В ПРОЦЕССЕ" ЗАКРЫТ УСПЕХОМ: dynamic-экспорт выполнен
через ultralytics.models.nas.NAS (не YOLO()), 5/5 размеров, raw [1,84,anchors],
sanity bus.jpg OK. Детали и полная цепочка sg-зависимостей на FreeBSD:
см. DYN-EXPORT-NAS.md.
