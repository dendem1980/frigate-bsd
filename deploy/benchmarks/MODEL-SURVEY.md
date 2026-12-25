# Опрос: dynamic-детекторы для frigate 0.18.3 (все 5 размеров)

Дата: 2026-12-25. Задача: найти ONNX-модели, которые
(a) работают на ВСЕХ 5 размерах бенчмарка (352x288, 320x320, 448x256, 704x576, 512x288),
(b) совместимы с frigate 0.18.3 (ModelTypeEnum + формат выхода).

## Требования
- Все 5 размеров кратны 32 (stride YOLO): 352x288, 320x320, 448x256, 704x576, 512x288.
- (a) => вход модели должен быть DYNAMIC (символические height/width), не фиксированный.
- (b) => frigate 0.18.3 ModelTypeEnum: dfine, rfdetr, ssd, yolox, yolonas, yolo-generic.
  - yolo-generic -> post_process_yolo(output[0], w, h) ждёт RAW-выход [1,84,anchors]
    (frigate сам делает decode + NMS).
  - yolonas -> парсит [num,7] (x_min,y_min,x_max,y_max,conf,cls), до 20 (post-NMS).
  - Источники: frigate/frigate/detectors/plugins/onnx.py, frigate/frigate/util/model.py.

## Проверка (скачал + ORT-прогон на .9, все 5 размеров)

| Модель | Источник | Вход | dynamic | Выход | frigate | 5 размеров |
|---|---|---|---|---|---|---|
| yolo11n/s/m/l/x _q8 | illuni/YOLO11.onnx11.q8 | [b,3,h,w] | ДА | [1,84,anchors] raw | yolo-generic | 5/5 |
| yolov9t/s/m/c/e | illuni/YOLOv9.onnx_v11 | [b,3,h,w] | ДА | [1,84,anchors] raw | yolo-generic | 5/5 |
| yolo11s_dynamic_simplify_nms | mzku/yolo11s-coco-onnx-dynamic-simplify-nms | [b,3,h,w] | ДА | [1,300,6] post-NMS | НЕ совм. | 5/5 (ORT) |
| yolo26n | onnx-community/yolo26n-ONNX | [b,3,640,640] | НЕТ (static 640) | logits[300,80]+boxes | - | 0/5 |
| yolov10n | onnx-community/YOLOv10 | [1,3,640,640] | НЕТ (static 640) | [1,300,6] e2e | - | 0/5 |
| yolo_nas_s_320 | tvt/yolo_nas_onnx | [1,3,320,320] | НЕТ (static 320) | [num,7] post-NMS, uint8 | yolonas | только 1 |

Детали прогона (verify5.py, ORT 1.32.0, .9):
- yolo11s_q8: 5/5 OK, out [1,84,{2079,2100,2352,8316,3024}].
- yolov9s:    5/5 OK, те же anchors.
- yolo11s_dyn_nms: 5/5 OK в ORT, но out [1,300,6] - НЕ подходит ни под yolo-generic
  (ждёт raw [1,84,anchors]), ни под yolonas ([num,7]).
- yolo26n / yolov10n: 0/5 - static 640x640, ORT "invalid dimensions" на всех non-640.

## Ответ про dynamic yolo26 / yolo_nas (поиск предыдущего шага)
- Dynamic yolo26: НЕ найден. Все готовые yolo26 ONNX-экспорты (onnx-community,
  Renesas, Arm) - фиксированного размера (640 или спец. int8-разрешения). Dynamic
  требует экспорта через ultralytics (export(format='onnx', dynamic=True)).
- Dynamic yolo_nas: НЕ найден готового. tvt = static 320; репозитории Youunicorn пусты.
  Dynamic требует экспорта через super-gradients/ultralytics.

## Вывод
Для frigate 0.18.3 на всех 5 размерах годятся семейства illuni YOLO11 / YOLOv9
(тип yolo-generic, dynamic, raw-выход [1,84,anchors]). Уже проверены ранее
(yolo11n_q8, yolov9t-Dyn отбенчмаркены на всех 5 размерах); yolo11s/yolov9s
подтверждены 5/5 в этом опросе. Готового dynamic yolo26/yolo_nas нет - нужен
ONNX-экспорт с dynamic=True.

## Нюансы
- yolo11*_q8 (illuni) = dynamic FP32 (НЕ int8: QuantizeLinear=0, веса FLOAT),
  COCO-80 классы, лицензия AGPL-3.0 (Ultralytics).
- yolov9* (illuni) = dynamic FP32, raw-выход.
- Экспорты onnx-community (yolo26/yolov10) - end-to-end (NMS-free), но static 640.
- Размер входа должен быть %32; валидные из бенчмарка: 352x288, 320x320,
  448x256, 512x288, 704x576.
