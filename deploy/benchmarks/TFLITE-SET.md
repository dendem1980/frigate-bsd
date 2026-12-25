# TFLite-набор: сборка TF из ports + эмпирические итоги (2026-12-25)

## TF 2.21.0 из ports на .9 - СОБРАН (5 запусков)
science/py-tensorflow, make -DBATCH install. Логи: /var/tmp/tf_build{,2..5}.log.
Что пришлось починить по пути (все - pkg, система):
1. autoconf (executable для openjdk21) - pkg install autoconf (2.73).
2. Цепочка bazel7 -> openjdk21 -> cups -> avahi-app -> g-ir-scanner:
   pkg install bazel7 (7.7.1, 388 MiB, тянет openjdk21/cups/avahi/шрифты).
3. patchelf, xxd - pkg install (leaf BUILD_DEPENDS TF-порта).
4. RUN_DEPENDS НЕ авто-строятся фреймворком (только проверяются):
   pkg install py312-gast py312-google-pasta py312-h5py py312-opt-einsum
   py312-termcolor (5 шт, 8 MiB).Ports в дереве есть (devel/py-gast и др.),
   но make упал на "depends on package: py312-gast - not found".
5. keras 3.15.1 (pkg install py312-keras, 39 MiB): tf.keras - lazy-import
   отдельного пакета keras; в RUN_DEPENDS TF-порта его НЕТ.
Примечание: py312-google-pasta ставит top-level модуль pasta (не google.pasta) -
порт-упаковка; проверка deps проходит по имени пакета.
run4 = полная bazel-компиляция (345k строк); run5 = stage+install по stamp
.build_done (10k строк, минуты). Итог: import tensorflow OK, TF 2.21.0,
/usr/local/lib/python3.12/site-packages/tensorflow/.

## Smoke-тесты конвертера (.9)
- STATIC float32 (Input 288x352x3 -> conv -> gap -> dense): convert OK
  (2308 B), ai-edge-litert 2.5.0 XNNPACK inference OK (out [1,3]).
- DYNAMIC (Input (None,None,3)): **Segmentation fault (core dumped)** прямо в
  TFLiteConverter.convert(). Даже на тривиальной модели. => В этой сборке TF
  dynamic-shape tflite НЕВОЗМОЖЕН. Ответ на "если tflite поддерживает, то
  динамический": НЕ поддерживает -> только статический набор по размерам.

## БЛОКЕР: frigate tflite-backend не ест YOLO
frigate/detectors/detector_utils.py::tflite_detect_raw - ЖЁСТКО 4-выходной
SSD-формат: output[0]=boxes, [1]=class_ids, [2]=scores, [3]=count;
threshold 0.4, max 20 дет/кадр, detections np.zeros((20,6)).
cpu_tfl.py и edgetpu_tfl.py вызывают его без диспетча по model_type (в
отличие от onnx.py plugins, где yolo-generic -> post_process_yolo).
=> YOLO raw [1,84,anchors] в tflite frigate потребляться НЕ БУДЕТ без правки
   исходников frigate. Рабочие tflite-модели для frigate = SSD-стиль 4-выходов
(напр. ssdlite_mobiledet 320 = cpu_model.tflite, RESULTS-CPU-TFL.md).

## Вывод / развилка (решение за пользователем)
1. YOLO->tflite только для ОФЛАЙН-бенча (скорость XNNPACK на Ivy Bridge),
   в frigate не годится.
2. SSD-стиль tflite-набор (ssdlite_mobiledet и пр.) - годится в frigate,
   но другая семья моделей (COCO, mobilenet-backbone).
3. Патч frigate cpu_tfl (yolo-диспетч) - против правила "frigate не трогаем".
4. Отказаться от tflite, жить на ONNX-наборе (уже работает в frigate).
Конверсия YOLO ONNX->TF потребовала бы onnx2tf (pip, тяжёлые deps) + rebuild;
ultralytics TF-экспорт не поддерживает.

## КОРРЕКТИРОВКА (после проверки памяти и jail)
Зачем вообще собирали TF 2.21 на .9: задача "tflite-набор" = конверсия
YOLO ONNX -> TF -> TFLite (onnx2tf требует TF). Раннее решение "сборка TF
из ports на .9, т.к. нет PyPI FreeBSD wheels" было принято БЕЗ проверки,
что стек уже существует в jail 109 (.15):
- jail: py312-tensorflow-2.21.0_4 (pkg) + system TF 2.21.0 (установлен
  ~20 дек), onnx2tf 1.28.8 + tf_keras + onnx_graphsurgeon + sng4onnx (pip);
- рецепт конвертации 12-24 (memory 1190/1193): python3 -m onnx2tf -i X.onnx
  -o ./out в jail + патч allow_pickle + свой calibration npy;
- артефакты yolov9t-320 (saved_model + fp32/fp16/w8/i8 tflite) живы в
  /tmp/conv9/out/ (.15 jail).
Итог: bazel-сборка на .9 была ИЗБЫТОЧНА для самой конвертации (можно было
конвертировать в jail по готовому рецепту). Ценность сборки .9 сейчас:
(1) empirical-ответ dynamic=None H/W -> SEGFAULT конвертера (статический
набор - единственный путь); (2) второй конверсионный узел на 28 ядрах;
(3) воспроизводимый ports-рецепт.
Напоминание: frigate tflite-runtime РАБОТАЛ всегда (cpu_tfl + ai-edge-litert,
ssdlite_mobiledet забенчмаркан в frigate на .15: RESULTS-CPU-TFL.md) - TF
для рантайма frigate никогда не требовался, только для конвертера.
