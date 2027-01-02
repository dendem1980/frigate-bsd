# Деплой Frigate 0.18.3 в jail (FreeBSD 15.1, нативно)

Всё собирано нативно в jail `frigate` (CTID 109, 192.168.0.40) на хосте
`192.168.0.15` (Xeon E5-2620 v2, Ivy Bridge, только AVX). Готовый пакет
`frigate-native-0.18.3.pkg` с .9 **не использовался** (собран под другой ISA);
отсюда взяты только CPU-независимые артефакты: rc.d-скрипты, nginx.conf,
go2rtc.yaml, миграции БД (с исправлением 006), статические заглушки модулей.

## Состав

- `rc.d/frigate`, `rc.d/frigate_go2rtc` — rc.d сервисы (устанавливаются в `/etc/rc.d/`)
- `nginx/nginx.conf` — nginx на порту 8971, `/api/` → 127.0.0.1:5001, `/ws` → websocket-апгрейд для UI, UI из `/usr/local/www/frigate`
- `go2rtc/go2rtc.yaml` — легаси-базовый конфиг go2rtc (api 1984, rtsp 8554,
  webrtc 8555). В актуальной схеме НЕ используется вручную: go2rtc.yaml
  генерируется автоматически из секции `go2rtc:` конфига frigate
  (`bin/frigate-go2rtc-config`, см. раздел про порт `multimedia/frigate`)
- `config/config.yaml.example` — конфиг (детектор ncnn, камера doroga, audio_transcription выключен)
- `migrations/` — миграции БД из pkg (006 исправлена: индекс по `objects`, а не по несуществующему `regions`)
- `ports/` — локальные FreeBSD-порты для зависимостей, отсутствующих в pkg
  (включая `ports/multimedia/frigate-models` — готовые модели, см. ниже)
- `face-daemon/` — внешний демон распознавания лиц и номеров (schema B,
  без изменений в коде Frigate): `frigate_face_daemon.py`, `frigate_faced.rc`,
  `frigate_faced.yaml`, README с описанием пайплайнов
- `scripts/` — скрипты установки, executed inside jail

## Порядок установки (внутри jail)

```sh
# 1. pkg-зависимости + локальные порты (onvif/transformers/sherpa при отсутствии в pkg)
sh scripts/jail_deps_install.sh        # лог: /tmp/deps_install.log
# 2. node22 для сборки UI
sh scripts/jail_install_node.sh
# 3. venv + pip-зависимости (только точные версии) + заглушки
sh scripts/jail_venv_setup.sh          # лог: /tmp/venv_setup.log
# 4. сборка go2rtc (исходники github.com/AlexxIT/go2rtc)
sh scripts/jail_build_go2rtc2.sh       # лог: /tmp/build_go2rtc.log
# 5. сборка веб-UI (node22 + vite, base=/)
sh scripts/jail_build_webui.sh         # лог: /tmp/build_webui.log
# 6. раскладка артефактов + проверка nginx
sh scripts/jail_deploy_services.sh
# 7. запуск
service frigate_go2rtc start
service frigate start
service nginx start
sysrc frigate_enable=YES frigate_go2rtc_enable=YES nginx_enable=YES
```

UI: `http://192.168.0.40:8971`.

## Решения по зависимостям (согласованы с владельцем)

| Модуль | Решение |
|---|---|
| opencv | pkg `opencv-4.14.0_2` (официальный, с contrib face: `cv2.face.FaceDetectorYN` работает; вариант `py312-opencv-python-headless` 5.1.0 удалён, `ONNX: off` в его сборке — только backend ORT, импортёр моделей YuNet от этого не зависит) |
| numpy | pkg 2.4.6 (системный; venv переведён на него без pip: каталог numpy 1.26.4 отключён переименованием, rollback = вернуть имя) |
| py312-ai-edge-litert | pkg (РЕАЛЬНЫЙ, не заглушка): нужен для facenet.tflite в face-пайплайне Frigate и демона |
| pydantic v2 | pkg `py312-pydantic-core` + pip `pydantic==2.14.*` `--no-deps` |
| fastapi/starlette/uvicorn | версии из pkg (0.165/1.10/0.57) |
| norfair, ws4py, titlecase, filterpy, rich, zeep, pywebpush, py-vapid, http-ece | pip (точные версии, чистый Python) |
| onvif-zeep-async | локальный порт `deploy/ports/net/py-onvif-zeep-async` (fallback из `jail_deps_install.sh`) |
| transformers | локальный порт `deploy/ports/misc/py-transformers` (отдельный репозиторий: https://github.com/dendem1980/transformers-freebsd) |
| faster-whisper | локальный порт `deploy/ports/audio/py-faster-whisper` (compat-слой на openai-whisper/torch; отдельный репозиторий: https://github.com/dendem1980/faster-whisper-freebsd) |
| faster-whisper (без torch) | локальный порт `deploy/ports/audio/py-faster-whisper-wcpp` (compat-слой на `whisper-cli` из `audio/whisper.cpp`; см. раздел «Whisper-транскрипция» и `README-whisper-backends.md`) |
| ncnn | системный пакет/сборка из `frigate-vulkan` (без wheel в venv); прод-детектор: `ncnn-rs` (нативный Rust-порт, https://github.com/dendem1980/ncnn-rs , разворачивается из `/root/ncnn-rust`, модуль `frigate_ncnn_py`, type `ncnn-rs` в config.yaml) |
| sherpa_onnx | системный порт/pkg `py312-sherpa-onnx` (без stub) |
| onnxruntime, librosa, soundfile, starlette-context, regex, filelock, matplotlib, pygments, markdown-it-py, httpx, attrs, isodate, lxml, platformdirs, requests-toolbelt, requests-file, packaging, tqdm, huggingface-hub, tokenizers, safetensors, accelerate | pkg |
| tflite_runtime | заглушка (ленивый импорт; реальный runtime — `py312-ai-edge-litert`, см. выше) |
| YAMNet (audio detection) | onnxruntime-primary: `/cpu_audio_model.onnx` (модель из порта `frigate-models`, launcher симлинкует; первоисточник HF `zeropointnine/yamnet-onnx`), fallback tflite; пропатчен `events/audio.py` |
| tensorflow | не ставится (только ленивый импорт в обучении классификаторов) |
| go2rtc | сборка из исходников в jail (`go build`, web UI встроен из `www/`) |
| веб-UI | сборка из `web/` в jail (node22, `vite build --base=/`) |

## Патчи FreeBSD (в vendored `frigate/`)

- `util/services.py` — psutil вместо `/proc/<pid>/stat`; shm-бюджет кадров из RAM при devfs `/dev/shm`
- `api/app.py` — логи из `/var/log/frigate/<service>/current`
- `app.py` — guard `/dev/shm` stopping-marker (devfs не поддерживает touch, EOPNOTSUPP)
- `db/sqlitevecq.py` — проверка `enable_load_extension`
- `events/audio.py` — YAMNet через onnxruntime (primary) с tflite fallback
- `detectors/plugins/ncnn.py` — `NCNN_FORCE_CPU=1` (llvmpipe Vulkan непригоден по скорости); ленивый импорт wheel (OMP #13 при fork)
- `detectors/plugins/ncnn_rs.py` — новый тип детектора `ncnn-rs` (адаптер над `frigate_ncnn_py`)
- `data_processing/common/face/model.py` — `classify()` приводит score к `float`
  (`np.float32` не сериализуется в JSON; иначе `/faces/recognize` и realtime
  face-pайплайн падают с `TypeError: Object of type float32 is not JSON
  serializable` и роняют поток embeddings_maintainer)

## Модельный стек: порт `frigate-models`

Все рабочие модели лежат готовым distfile и ставятся портом
`ports/multimedia/frigate-models` (без pip, без ручных скачиваний):

- `yolo11n_q8.onnx` + `labelmap.txt` — прод-детектор Frigate
  (INT8 YOLO11n, ~35 fps на 352x288 @ E5-2620 v2, 4 потока; вход кратен 32,
  нормализация /255);
- `facedet/` — YuNet ONNX + facenet.tflite + landmarkdet.yaml
  (пайплайн лиц Frigate, читается из `MODEL_CACHE_DIR`);
- `yolov9_license_plate/` — детектор номеров YOLOv9 256px (LPR-демон);
- `paddleocr-onnx/` — PaddleOCR (recognition_v4 + CTC) для распознавания
  символов номера;
- `cpu_audio_model.onnx` — YAMNet для audio detection (frigate ищет модель
  по абсолютному пути `/cpu_audio_model.onnx`; launcher `bin/frigate`
  симлинкует её из `/usr/local/share/frigate-models/`).

sherpa-onnx (~950 МБ) сознательно исключён. Whisper-транскрипция — отдельным
лёгким путём через `whisper.cpp` (см. ниже), без torch и без sherpa-onnx.

## Детектор `ncnn-rs` (нативный Rust-бэкенд, без python ncnn)

Порт `deploy/ports/devel/ncnn-rs` — мост PyO3 (`frigate_ncnn_py.abi3.so`)
к системной shared-библиотеке `misc/ncnn`. Заменяет segfault-prone python
ncnn wheel из frigate-vulkan: ноль pip, ноль статического стека glslang.

- Источник: `dendem1980/ncnn-rs`, ветка `system-ncnn`, пин
  `9f0ca28f2cc358676acd1ff809073e4df6dec03d` (build.rs линкует
  `libncnn.so` вместо приватной статической сборки);
- Зависимости: `misc/ncnn` (в pkg-репозитории latest есть бинарный пакет
  `ncnn-20261020_3`; Vulkan грузится ncnn через dlopen в рантайме,
  `libglslang`/`libSPIRV` — его собственные NEEDED);
- Сборка: `cd deploy/ports/devel/ncnn-rs && make package`
  (крейты вендорятся из `Makefile.crates`, distinfo зафиксирован);
- В кластер frigate-порта включается OPTION `NCNN_RS`
  (RUN_DEPENDS `devel/ncnn-rs`);
- Модель — пара `*.param`/`*.bin` (например
  `yolov9t-640.ncnn.param` из `frigate-models`):

```yaml
detectors:
  ncnn:
    type: ncnn-rs
    num_threads: 1
    # device: 0  # индекс Vulkan-устройства; по умолчанию — GPU с наибольшим r-score

model:
  path: /usr/local/share/frigate/models/yolov9t-640.ncnn.param
  model_type: yolo-generic
  width: 640
  height: 640
  input_tensor: nchw
  input_dtype: float
  input_pixel_format: rgb
  labelmap_path: /usr/local/share/frigate/models/labelmap.txt
```

Проверено на 192.168.0.9 (2027-01-02): shim обнаружил `AMD Radeon Graphics
(RADV VEGA20)` (r-score=72) + llvmpipe; инференс yolov9t-640 вернул
`(20, 6) float32` дважды подряд; `.so` — 462 КБ после strip, NEEDED
`libncnn.so.1`. Известный нюанс: процесс завершается с RC=139 (teardown
Vulkan в ncnn, задокументирован в `scripts/install_so.sh` репозитория) —
на работу детектора не влияет.

## Whisper-транскрипция (audio_transcription)

Frigate 0.18.3 транскрибирует записи через `faster_whisper.WhisperModel`.
Настоящий faster-whisper требует ctranslate2 (нет в ports на FreeBSD),
поэтому пакет `faster_whisper` подменяется compat-адаптером. Два варианта:

| | `py312-faster-whisper` | `py312-faster-whisper-wcpp` |
|---|---|---|
| Backend | openai-whisper (PyTorch) | whisper-cli (ggml, C++) |
| Зависимости | pytorch, numba, llvmlite, tiktoken, tqdm | только `audio/whisper.cpp` |
| RAM (small) | ~0.5 ГБ fp32 | ~2x меньше (q5_1) |
| Модель | .pt чекпойнт (466 МБ) | ggml .bin (488 МБ / q5_1 190 МБ) |
| Русский | да | да (multilingual-модель) |

Рекомендуемый вариант — wcpp (ветка `whisper-cpp` комплекта).
Обоснование выбора backend: `README-whisper-backends.md`.

Установка (jail/система с pkg-репозиториями FreeBSD):

```sh
pkg install -y whisper.cpp                      # whisper-cli + ggml (официальный репо)
# адаптер: собрать порт deploy/ports/audio/py-faster-whisper-wcpp
pkg add py312-faster-whisper-wcpp-1.1.1.pkg
# модели в MODEL_CACHE_DIR/whisper (Frigate скачает сам при local_files_only=false,
# но предзагрузка надёжнее):
whisper.cpp-download-ggml-model.sh tiny         # -> ggml-tiny.bin (нужен common runner'у)
whisper.cpp-download-ggml-model.sh small        # -> ggml-small.bin (постпроцессор записей)
# или квантованная модель (190 МБ вместо 488 МБ, качество то же):
whisper-quantize ggml-small.bin ggml-small-q5_1.bin q5_1
```

Конфиг (важно: `model_size: large` включает whisper-ветку; `small`/`medium`
переключают Frigate на sherpa-onnx — только английский):

```yaml
audio_transcription:
  enabled: true
  model_size: large
  language: ru
  live_enabled: false   # realtime-транскрипция не поддерживается wcpp-адаптером
```

Модели кэшируются в `/config/model_cache/whisper/` (`ggml-tiny.bin`,
`ggml-small*.bin`); адаптер сам скачивает их с HF
(`ggerganov/whisper.cpp`) при первом запуске, если их нет.

Установка на новой системе:

```sh
# 1. distfile (170 МБ) — положить в каталог distfiles портов
#    (sha256 = 3ef8062b81486c5f0601bc0b1704def3a86f47a232ecbdfe69907f833df79774)
cp frigate-models-20270101.tar.gz /usr/ports/distfiles/

# 2. собрать и установить порт
cp -R deploy/ports/multimedia/frigate-models /usr/ports/multimedia/
cd /usr/ports/multimedia/frigate-models && make package install

# 3..symlink'и в рабочие каталоги (полный список — в pkg-message):
ln -sfn /usr/local/share/frigate-models/facedet              /config/model_cache/facedet
ln -sfn /usr/local/share/frigate-models/yolov9_license_plate /config/model_cache/yolov9_license_plate
ln -sfn /usr/local/share/frigate-models/paddleocr-onnx       /config/model_cache/paddleocr-onnx
mkdir -p /usr/local/share/frigate/models
ln -sfn /usr/local/share/frigate-models/yolo11n_q8.onnx  /usr/local/share/frigate/models/yolo11n_q8.onnx
ln -sfn /usr/local/share/frigate-models/labelmap.txt     /usr/local/share/frigate/models/labelmap.txt
```

В `config.yaml` детектор указывает на
`/usr/local/share/frigate/models/yolo11n_q8.onnx` и
`/usr/local/share/frigate/models/labelmap.txt`.

## Порт `multimedia/frigate` (системный python, без venv)

Альтернатива venv-схеме: backend ставится pkg-портом в системный python
(flavor py312) и управляется rc.d. Порт лежит в `deploy/ports/multimedia/frigate`.

Что устанавливает пакет `frigate-0.18.3`:

- `PYTHON_SITELIBDIR/frigate/` — python-пакет (запуск: `python3.12 -m frigate`),
- `share/frigate/migrations/` — DB-миграции (launcher делает этот cwd),
- `share/frigate/{labelmap,audio-labelmap}.txt` — launcher симлинкует их в
  `/labelmap.txt` и `/audio-labelmap.txt` (абсолютные пути frigate),
- `bin/frigate` — launcher (HOME=/config, mkdir /config /media/frigate, cd datadir),
- `bin/frigate-go2rtc-config` — генератор go2rtc.yaml из секции `go2rtc:`
  конфига frigate (нативный аналог docker `create_config.py`),
- `etc/rc.d/frigate` — rc.d скрипт (`frigate_enable="YES"` в rc.conf),
- `etc/frigate/config.yaml.sample` — пример конфига.

Сборка и установка (в jail, дерево портов с наложенными dendem-портами
`net/py-onvif-zeep-async`, `misc/py-transformers`, `devel/py-py3nvml`):

```sh
# distfile тянется с GitHub (dendem1980/frigate-bsd @ a769090ce, 44 МБ)
cd /usr/ports/multimedia/frigate
make package install
# модели — отдельным портом multimedia/frigate-models (см. выше)
service frigate start
```

Данные рантайма: `/config` (config.yaml, frigate.db, model_cache) и
`/media/frigate` (записи, скриншоты). Web UI и nginx — как в venv-схеме выше
(порт ставит только backend).

**REST API**: frigate слушает `127.0.0.1:5001` БЕЗ префикса `/api`
(`/version`, `/events`, `/events/{id}/sub_label`,
`/events/{id}/recognized_license_plate`); websocket — `127.0.0.1:5002`.
nginx-конфиг из кита это учитывает: `location /api/` проксирует на
`http://frigate_api/` со срезом префикса, т.е. `/api/version` снаружи =
`/version` внутри. Для smoke-тестов изнутри jail достаточно заголовков
`remote-user: admin` / `remote-role: admin` (внутренний порт доверенный).

**go2rtc**: есть официальный порт `multimedia/go2rtc` (v1.11.0+, rc.d +
`etc/go2rtc.yaml.sample`). В **quarterly** pkg-репо его НЕТ, в **latest**
есть (проверено: go2rtc 1.11.0_1 ставится в jail 106). Порт frigate тянет
его через OPTION `GO2RTC` (вкл. по умолчанию). Порядок запуска:
`go2rtc` → `frigate` → `frigate_faced`. Живая сборка go2rtc 1.9.14 на .9
остаётся, для новых установок — pkg из latest или сборка из дерева.

**Конфиг go2rtc генерируется автоматически** (нативный аналог docker
`create_config.py`): `bin/frigate-go2rtc-config` (ставится портом frigate)
читает `/config/config.yaml`, берёт секцию `go2rtc:` (стримы, ffmpeg bin,
дефолты api/webrtc), применяет те же security-фильтры источников
(`is_restricted_go2rtc_source`, `apply_go2rtc_ffmpeg_config`, подстановка
`{FRIGATE_*}`) и пишет go2rtc.yaml. Вызовы:

- launcher `bin/frigate` — при каждом старте frigate, с `--restart-go2rtc`
  (если конфиг изменился и go2rtc работает — делает `service go2rtc onerestart`);
- `rc.d/frigate_go2rtc` (kit-вариант, конфиг `/etc/frigate/go2rtc.yaml`) —
  в `start_precmd` перед запуском go2rtc.

Итог: стримы и ffmpeg-путь для go2rtc задаются ТОЛЬКО в `go2rtc:`-секции
конфига frigate; go2rtc.yaml вручную не правится и при изменении конфига
frigate пересоздаётся сам. По умолчанию генератор пишет
`/usr/local/etc/go2rtc.yaml` (путь официального go2rtc-порта), переопределяется
`--out` / `GO2RTC_CONFIG_FILE`.

**Смешение quarterly+latest**: в jail с обоими репо возможен конфликт
`svt-av1-hdr` (latest) vs `svt-av1` (quarterly) — оба кладут
`/usr/local/bin/SvtAv1EncApp`. Рекомендация: использовать один репо
**latest** (как на .9), тогда `go2rtc` и `py312-accelerate` ставятся как pkg.

**py312-ai-edge-litert**: нет ни в quarterly, ни в latest — это локальный
dendem-порт `devel/py-ai-edge-litert` (системный flatbuffers, офлайн
distfile'ы litert-deps/litert-tflite). Копия порта: `deploy/ports/devel/`.
Нужен для TFLite-детекторов (facenet.tflite демона лиц).

## Audio detection (YAMNet)

Включение: в `config.yaml` у камеры `audio.enabled: true` (+ опционально
`listen:` с метками speech/bark, `min_volume`). Модель YAMNet ставится
портом `frigate-models` как `cpu_audio_model.onnx`; launcher `bin/frigate`
симлинкует её в `/cpu_audio_model.onnx` (путь захардкожен в
`events/audio.py`, пропатченном под onnxruntime-backend). Метки:
`/audio-labelmap.txt` (521 класс YAMNet, симлинк делает launcher).

**HF 429 / блокировки**: не зависеть от huggingface.co на этапе установки.
Схема: скачать `yamnet.onnx` (sha256
`1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`,
16 093 603 байт, HF `zeropointnine/yamnet-onnx`) на сборочной машине,
положить в distfile `frigate-models` (уже включён) либо раздать по локальному
HTTP (pkgdist). Прямой fetch из jail к HF нестабилен (429/hangups).

Проверка после рестарта frigate: в логе
`Audio detection backend: onnxruntime (/cpu_audio_model.onnx)`,
`Audio maintainer started for <cam>`, `Audio processor started`; у записи
камеры должен быть audio-трек (`pcm_mulaw` и т.п.).

## Штатное распознавание номеров (нативный LPR, без демона)

Frigate 0.18.3 умеет ALPR сам: YOLOv9-детектор номера + PaddleOCR
(det/class/rec) для текста. Ничего в коде Frigate для этого не менялось;
зависимости уже в порте `multimedia/frigate` (`py312-pyclipper`,
`py312-rapidfuzz`, `py312-shapely`, `py312-onnxruntime`), модели — в порте
`multimedia/frigate-models` (каталоги `paddleocr-onnx/` и
`yolov9_license_plate/`; при установке symlink'аются в
`/config/model_cache`). Скачивание с GitHub/HuggingFace на этапе работы
не требуется.

Включение в `config.yaml` (глобально + на камере):

```yaml
lpr:
  enabled: true
  model_size: small
  detection_threshold: 0.7
  recognition_threshold: 0.7
  min_area: 1000
  format: '[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}\d{2,3}'
  debug_save_plates: false
  replace_rules:
    - pattern: '\s+'
      replacement: ''
    - pattern: 'A'
      replacement: 'А'
    # ... B->В, E->Е, K->К, M->М, H->Н, O->О, P->Р, C->С, T->Т, Y->У, X->Х
    # и при необходимости строчные варианты (полный блок — в
    # config/config.yaml.example)
cameras:
  doroga_lpr:
    type: lpr          # dedicated LPR-камера (secondary pipeline без Frigate+)
    lpr:
      enabled: true
    # по документации Frigate для неё: detect.enabled: false,
    # objects.track: [], motion.mask на область штампа времени
```

Замечания:
- PaddleOCR обучен на латинице/китайском: российский номер он читает
  латинскими двойниками и с пробелом (`A123BC 77`). Поэтому `replace_rules`
  переводят двойники в кириллицу и убирают пробелы, а `format` проверяет уже
  нормализованную строку. Без `replace_rules` кириллический `format` не
  совпадёт с латинским выводом OCR.
- Порт `frigate-models` содержит все 4 ONNX-файла и `ppocr_keys_v1.txt`;
  для dedicated-камеры `license_plate` не добавляется в `objects.track`.
- Отладка кропов: при `debug_save_plates: true` сохраняются только области
  текста в `/media/frigate/clips/lpr/<camera>/<event_id>/`.

Проверка в jail 106 (2027-01-01):
- конфиг принят API (`GET /config`: `lpr.enabled True`, 25 replace_rules,
  `doroga_lpr` enabled); `frigate.embeddings_manager` и
  `frigate.process:doroga_lpr` подняты, модель-раннер LPR загружен;
- прогон штатного пайплайна `LicensePlateProcessingMixin` (те же классы,
  что в работающем Frigate: `_detect_license_plate` ->
  `_process_license_plate` -> `_passes_plate_filters`) на кадрах 2560x1440
  и 1280x720: синтетический номер «А123ВС 77» распознан как `А123ВС77`
  (avg_conf 0.96/0.98) и прошёл `format`; на реальном фото «М556ВХ 159»
  YOLOv9 нашёл номер, OCR уверенно прочитал основную часть `М556ВХ`
  (0.97), но регион `159` остался отдельной группой из-за разной высоты
  боксов текста (порог группировки 75%) — это особенность ракурса/кропа,
  не FreeBSD;
- живое событие `license_plate` в этот прогон не появилось: машин в кадре
  не было (в архиве только `person`).

Взаимодействие с демоном: `frigate_faced` (schema B) и нативный LPR можно
держать одновременно, но они делают разную запись: демон пишет
`recognized_license_plate` в событие `car` на детект-камере, а нативный
dedicated-LPR создаёт отдельные события `license_plate` на `type: lpr`
камере. Если дублирование OCR не нужно — отключить LPR-пайплайн у демона
или `lpr.enabled` у соответствующей камеры.

## Нативное распознавание лиц (без демона)

Frigate 0.18.3 умеет распознавать лица сам: YuNet (детекция лица) +
FaceNet (эмбеддинг) + сопоставление с enrolled-лицами из `FACE_DIR`
(`/media/frigate/clips/faces/<name>/*.webp`). Код не менялся (кроме фикса
`float32` в `classify()`, см. раздел «Патчи FreeBSD»). Зависимости уже в
порте `multimedia/frigate` (`py312-opencv` с `cv2.FaceDetectorYN`,
`ai_edge_litert` для `facenet.tflite`), модели — в порте `frigate-models`
(каталог `facedet/`: `facedet.onnx`, `facenet.tflite`, `landmarkdet.yaml`;
при установке symlink'аются в `/config/model_cache`). Скачивание с
GitHub/HuggingFace на этапе работы не требуется.

Включение в `config.yaml` (глобально + на камере):

```yaml
face_recognition:
  enabled: true
  model_size: small        # small -> FaceNet (facenet.tflite)
  unknown_score: 0.8       # ниже -> sub_label "unknown"
  detection_threshold: 0.7
  blur_confidence_filter: true
cameras:
  doroga:
    face_recognition:
      enabled: true
```

Регистрация и проверка (API, `remote-role: admin`):

```sh
# создать имя и зарегистрировать лицо (несколько фото)
curl -H "remote-user: admin" -H "remote-role: admin" \
  -X POST http://127.0.0.1:5001/faces/<name>/create
curl -H "remote-user: admin" -H "remote-role: admin" \
  -F "file=@photo.jpg" http://127.0.0.1:5001/faces/<name>/register
# распознать лицо на фото
curl -H "remote-user: admin" -H "remote-role: admin" \
  -F "file=@photo.jpg" http://127.0.0.1:5001/faces/recognize
# список enrolled-лиц
curl -H "remote-user: admin" -H "remote-role: admin" http://127.0.0.1:5001/faces
```

Замечания:
- Landmark-детектор: в opencv из ports нет `cv2.face` (opencv-contrib),
  поэтому выравнивание лица делает fallback-класс `YuNetFacemark`
  (5 точек YuNet, центр глаз) — он уже в vendored-коде и работает.
- `facenet.tflite` выполняется через `ai_edge_litert` (порт
  `devel/py-ai-edge-litert` из `deploy/ports/`), не через tflite_runtime.
- первое распознавание после регистрации/старта может вернуть
  «No face was recognized»: эмбеддинги enrolled-лиц строятся в фоне
  (`build()` асинхронный); повторный запрос уже даёт результат.
- проверка в jail 106 (2027-01-01): зачисленное лицо `test_obama`
  распознано (`score 1.0`), чужое лицо (Merkel) — `unknown` (`score 0.0`),
  поток `embeddings_manager` работает без `float32`-ошибок.

Взаимодействие с демоном: нативный face-pайплайн и `frigate_faced`
(schema B) дублируют друг друга. Демон нужен, когда детект-стрим низкого
разрешения (лица ~15 px не распознаются); нативный пайплайн работает по
кадрам детект-стрима. Если оставляют нативный face — отключить у демона
pipeline `face` (или не запускать `frigate_faced`), чтобы не было двойной
записи `sub_label`.

## Face/LPR демон (schema B)

Внешний сервис `frigate_faced` (один демон, две pipeline: `face` и `lpr`)
работает поверх Frigate через REST API и не меняет его код:

- события с детект-стрима → дамон тянет кадры hi-res из архива записей
  (`doroga_lpr`, 2560x1440), кропает объект;
- `face`: YuNet (детекция) + FaceNet (эмбеддинг) → `sub_label` через API;
- `lpr`: YOLOv9 (детекция номера) + PaddleOCR → `recognized_license_plate`
  через API.

Установка: `deploy/face-daemon/` (файл демона, rc.d-скрипт, пример конфига,
README с описанием пайплайнов и API-эндпоинтов). Модели — из порта
`frigate-models` (см. выше).

## Semantic search (0.18, jinav2)

Семантический поиск (`/events/search?search_type=semantic`) требует трёх
компонентов, все — из pkg/ports, без pip:

1. **sqlite-vec** (векторный индекс в SQLite):
   - `pkg install databases/sqlite-ext-vec` → `/usr/local/libexec/sqlite-ext/vec0.so`;
   - frigate ищет расширение по пути `/usr/local/lib/vec0.so`:
     `ln -s /usr/local/libexec/sqlite-ext/vec0.so /usr/local/lib/vec0.so`.
2. **python sqlite3 с `enable_load_extension`**: штатный пакет
   `databases/py-sqlite3` собирает `_sqlite3` без него (CPython 3.12 прячет
   API за макросом `PY_SQLITE_ENABLE_LOAD_EXTENSION`, который FreeBSD-port
   не определяет). Патч: заменить `files/setup.py` порта на
   `deploy/patches/py-sqlite3-setup.py` (добавляет
   `macros.append(('PY_SQLITE_ENABLE_LOAD_EXTENSION', '1'))` в ветку
   успешной ctypes-проверки `sqlite3_load_extension`) +
   `make package && pkg add -f`. Без этого frigate логирует
   «sqlite3 does not support load_extension; disabling sqlite-vec» и
   semantic search не работает.
3. **Токенизатор**: `pkg install misc/py312-transformers` (5.27.0) —
   нужен только `AutoTokenizer` (jinav2 препроцессит кадры вручную).
   В venv не должно быть stub-заглушки `transformers.py`/`transformers/`
   (затеняет настоящий пакет). Лёгкая альтернатива — патч
   `jina_v2_embedding.py` на `tokenizers.Tokenizer.from_file()`
   (py312-tokenizers, без torch-цепочки).

Модели (jinav2; jinav1 НЕ работает с transformers 5.x — `AutoFeatureExtractor`
стал аудио-only, а нативной модели `jina_clip` нет):
`sh deploy/scripts/download_semantic_models.sh /config`
(jina-clip-v2 `model_quantized.onnx` 874 МБ + tokenizer →
`/config/model_cache/jinaai/jina-clip-v2/`).

Конфиг:

```yaml
semantic_search:
  enabled: true
  model: jinav2
  model_size: small   # small = quantized CPU; large = fp16, ~1.7 ГБ
  # reindex: true     # ВКЛЮЧАТЬ ТОЛЬКО ОДИН РАЗ, затем закомментировать!
```

**Важно про `reindex: true`**: при каждом старте frigate выполняет полную
перестройку индекса эмбеддингов (на CPU ~1 час на 1000 событий). Реиндекс
выполняется СИНХРОННО в `EmbeddingMaintainer.__init__` до создания
ZMQ-ответчика (`EmbeddingsResponder`), поэтому во время реиндекса semantic
search недоступен (API возвращает `[]`). После первичной индексации истории
закомментируйте `reindex` и перезапустите frigate.

Проверка: `curl -H "remote-user: admin" -H "remote-role: admin"
"http://127.0.0.1:5001/events/search?query=person&search_type=thumbnail&limit=5"`
(`search_type` принимает `thumbnail` / `description` / `thumbnail,description`;
`[]` возвращается и когда индекс ещё строится, и когда совпадений нет).

## Важно

- `service frigate stop` может зависнуть на SIGTERM — `kill -9 $(cat /var/run/frigate.pid)`.
- `frigate/version.py` генерируется (`VERSION = "0.18.3"`), gitignore-нут.
- PYTHONPATH=/root/frigate-bsd (исходники из git-репо, без pip install самого frigate).
