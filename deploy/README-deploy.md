# Деплой Frigate 0.18.3 в jail (FreeBSD 15.1, нативно)

Всё собирано нативно в jail `frigate` (CTID 109, 192.168.0.40) на хосте
`192.168.0.15` (Xeon E5-2620 v2, Ivy Bridge, только AVX). Готовый пакет
`frigate-native-0.18.3.pkg` с .9 **не использовался** (собран под другой ISA);
отсюда взяты только CPU-независимые артефакты: rc.d-скрипты, nginx.conf,
go2rtc.yaml, миграции БД (с исправлением 006), статические заглушки модулей.

## Состав

- `rc.d/frigate`, `rc.d/frigate_go2rtc` — rc.d сервисы (устанавливаются в `/etc/rc.d/`)
- `nginx/nginx.conf` — nginx на порту 8971, `/api/` → 127.0.0.1:5001, `/ws` → websocket-апгрейд для UI, UI из `/usr/local/www/frigate`
- `go2rtc/go2rtc.yaml` — базовый конфиг go2rtc (api 1984, rtsp 8554, webrtc 8555);
  стримы камер frigate пушит сам через API
- `config/config.yaml.example` — конфиг (детектор ncnn, камера doroga, audio_transcription выключен)
- `migrations/` — миграции БД из pkg (006 исправлена: индекс по `objects`, а не по несуществующему `regions`)
- `ports/` — локальные FreeBSD-порты для зависимостей, отсутствующих в pkg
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
| opencv | pkg `py312-opencv-python-headless` 5.1.0 (native; пин frigate 4.11 — API совместим, проверен импортом) |
| numpy | pkg 2.4.6 (на .9 работает 1.26.4; выбран pkg-вариант осознанно) |
| pydantic v2 | pkg `py312-pydantic-core` + pip `pydantic==2.14.*` `--no-deps` |
| fastapi/starlette/uvicorn | версии из pkg (0.165/1.10/0.57) |
| norfair, ws4py, titlecase, filterpy, rich, zeep, pywebpush, py-vapid, http-ece | pip (точные версии, чистый Python) |
| onvif-zeep-async | локальный порт `deploy/ports/net/py-onvif-zeep-async` (fallback из `jail_deps_install.sh`) |
| transformers | локальный порт `deploy/ports/misc/py-transformers` (отдельный репозиторий: https://github.com/dendem1980/transformers-freebsd) |
| faster-whisper | локальный порт `deploy/ports/audio/py-faster-whisper` (compat-слой на openai-whisper; отдельный репозиторий: https://github.com/dendem1980/faster-whisper-freebsd) |
| ncnn | системный пакет/сборка из `frigate-vulkan` (без wheel в venv); прод-детектор: `ncnn-rs` (нативный Rust-порт, https://github.com/dendem1980/ncnn-rs , разворачивается из `/root/ncnn-rust`, модуль `frigate_ncnn_py`, type `ncnn-rs` в config.yaml) |
| sherpa_onnx | системный порт/pkg `py312-sherpa-onnx` (без stub) |
| onnxruntime, librosa, soundfile, starlette-context, regex, filelock, matplotlib, pygments, markdown-it-py, httpx, attrs, isodate, lxml, platformdirs, requests-toolbelt, requests-file, packaging, tqdm, huggingface-hub, tokenizers, safetensors, accelerate | pkg |
| tflite_runtime, ai_edge_litert | заглушки (ленивые импорты, не нужны для ncnn-пути); реальный fallback-путь: pkg `py312-ai-edge-litert` |
| YAMNet (audio detection) | onnxruntime-primary: `/cpu_audio_model.onnx` (HF `zeropointnine/yamnet-onnx`), fallback tflite; пропатчен `events/audio.py` |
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

## Важно

- `service frigate stop` может зависнуть на SIGTERM — `kill -9 $(cat /var/run/frigate.pid)`.
- `frigate/version.py` генерируется (`VERSION = "0.18.3"`), gitignore-нут.
- PYTHONPATH=/root/frigate-bsd (исходники из git-репо, без pip install самого frigate).
