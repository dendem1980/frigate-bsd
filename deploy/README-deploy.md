# Деплой Frigate 0.18.3 в jail (FreeBSD 15.1, нативно)

Всё собрано нативно в jail `frigate` (CTID 109, 192.168.0.40) на хосте
`192.168.0.15` (Xeon E5-2620 v2, Ivy Bridge, только AVX). Готовый пакет
`frigate-native-0.18.3.pkg` с .9 **не использовался** (собран под другой ISA);
отсюда взяты только CPU-независимые артефакты: rc.d-скрипты, nginx.conf,
go2rtc.yaml, миграции БД (с исправлением 006), статические заглушки модулей.

## Состав

- `rc.d/frigate`, `rc.d/frigate_go2rtc` — rc.d сервисы (устанавливаются в `/etc/rc.d/`)
- `nginx/nginx.conf` — nginx на порту 8971, `/api/` → 127.0.0.1:5001, UI из `/usr/local/www/frigate`
- `go2rtc/go2rtc.yaml` — базовый конфиг go2rtc (api 1984, rtsp 8554, webrtc 8555);
  стримы камер frigate пушит сам через API
- `config/config.yaml.example` — конфиг (детектор ncnn, камера doroga, audio_transcription выключен)
- `migrations/` — миграции БД из pkg (006 исправлена: индекс по `objects`, а не по несуществующему `regions`)
- `scripts/` — скрипты установки, executed inside jail

## Порядок установки (внутри jail)

```sh
# 1. pkg-зависимости (скомпилированные — из pkg latest)
sh scripts/jail_deps_install.sh        # лог: /tmp/deps_install.log
# 2. node22 для сборки UI
sh scripts/jail_install_node.sh
# 3. venv + pip-зависимости + ncnn wheel + заглушки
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

## Поведение скриптов

- Скрипты запускаются из любого каталога: путь к репозиторию определяется по
  расположению скрипта (`REPO_DIR` можно переопределить).
- При ошибке скрипт завершается с ненулевым кодом, печатает хвост своего лога
  в stderr и не маскирует сбой следующими командами.
- Основные параметры переопределяются через окружение: `LOG_FILE`,
  `VENV`, `PYTHON`, `STUBS_DIR`, `SHERPA_WHEEL`, `WHEELS_DIR` (venv);
  `GO2RTC_SRC`, `GO2RTC_BIN` (сборка go2rtc); `WEB_DIR`, `WEB_ROOT`
  (сборка UI); `PORT_DIR`, `INCLUDE_DIR`, `MAKE_JOBS` (сборка OpenCV);
  `MODELS_SRC`, `DESTDIR`, `CONFIG_DIR`, `FRIGATE_MODELS_DIR` (раскладка).
- `jail_deploy_services.sh` проверяет наличие всех исходников до изменений,
  ставит rc.d/sbin/nginx-конфиг, синхронизирует миграции и модели, не
  перезаписывает существующие config.yaml и go2rtc.yaml, затем проверяет
  конфиг nginx (`NGINX_BIN` можно переопределить).
- `jail_venv_setup.sh` устанавливает точные версии Python-пакетов и проверяет
  SHA256 колёс ncnn/sherpa_onnx перед установкой.

## Решения по зависимостям (согласованы с владельцем)

| Модуль | Решение |
|---|---|
| opencv | pkg `py312-opencv-python-headless` 5.1.0 (native; пин frigate 4.11 — API совместим, проверен импортом) |
| numpy | pkg 2.4.6 (на .9 работает 1.26.4; выбран pkg-вариант осознанно) |
| pydantic v2 | pkg `py312-pydantic-core` 2.50.5 + pip `pydantic==2.14.*` `--no-deps` |
| fastapi/starlette/uvicorn | версии из pkg (0.165/1.10/0.57) |
| norfair, ws4py, titlecase, starlette-context, onvif-zeep-async | pip (чистый Python) |
| onnxruntime, librosa, soundfile | pkg (нативно, заглушки не нужны) |
| transformers, tflite_runtime, ai_edge_litert, faster_whisper, sherpa_onnx | заглушки (ленивые импорты, не нужны для ncnn-пути) |
| tensorflow | не ставится (только ленивый импорт в обучении классификаторов) |
| go2rtc | сборка из исходников в jail (`go build`, web UI встроен из `www/`) |
| веб-UI | сборка из `web/` в jail (node22, `vite build --base=/`) |

##_patчи FreeBSD (в vendored `frigate/`)

- `util/services.py` — psutil вместо `/proc/<pid>/stat`
- `api/app.py` — логи из `/var/log/frigate/<service>/current`
- `db/sqlitevecq.py` — проверка `enable_load_extension`
- `detectors/plugins/ncnn.py` — `NCNN_FORCE_CPU=1` (llvmpipe Vulkan непригоден по скорости)

## Важно

- `service frigate stop` может зависнуть на SIGTERM — `kill -9 $(cat /var/run/frigate.pid)`.
- `frigate/version.py` генерируется (`VERSION = "0.18.3"`), gitignore-нут.
- PYTHONPATH=/root/frigate-bsd (исходники из git-репо, без pip install самого frigate).
