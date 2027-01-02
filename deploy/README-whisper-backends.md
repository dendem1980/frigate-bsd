# Whisper-транскрипция во Frigate на FreeBSD: выбор backend

Frigate 0.18.3 transcribes recordings in `frigate/data_processing/post/audio_transcription.py`
через `faster_whisper.WhisperModel("small", download_root=MODEL_CACHE_DIR/whisper)`.
Настоящий `faster-whisper` требует `ctranslate2`, которого нет в ports на FreeBSD,
поэтому backend предоставляется совместимым адаптером (порт `audio/py-faster-whisper*`).

Варианты backend без изменения кода Frigate (адаптер подменяет пакет `faster_whisper`):

## 1. openai-whisper + torch (порт `audio/py-faster-whisper`, backend v1)

- Адаптер вызывает `openai-whisper` (PyTorch): `whisper.load_model("small")`, `.pt`-чекпойнты.
- deps: `py312-openai-whisper` (ports `misc/py-openai-whisper`) -> `pytorch`, `numba`,
  `llvmlite`, `tiktoken`, `tqdm`, `more-itertools`, `numpy`.
- Минусы: torch ~1 ГБ на диске, whisper small fp32 ~0.5 ГБ RAM, медленный CPU-декод.
- Плюс: нулевая доработка, как на .9 (`model_size: large` в конфиге).

## 2. whisper.cpp CLI (порт `audio/py-faster-whisper-wcpp`, backend v2, ветка whisper-cpp)

- Prebuilt pkg в официальном репо: `whisper.cpp-1.9.6` + `ggml-1.3.0` (не строить из ports:
  системный ggml 0.27 не совместим с 1.9.6, `GGML_TYPE_F8_E4M3` unknown).
- Адаптер (~200 строк) запускает `whisper-cli -m <bin> -f <wav> -l <lang> -bs 5 -oj -of <out>`
  и парсит JSON; `download_model()` кладёт ggml `.bin` в `MODEL_CACHE_DIR/whisper`.
- CLI умеет: `-oj/-ojf` JSON, `-l ru`, `-bs N`, `-t N`, встроенный VAD (`--vad`, Silero),
  `-sns` (suppress non-speech tokens).
- Теряется: in-process API; per-segment `no_speech_prob`/`avg_logprob` и
  `info.language_probability` (Frigate их не использует: постпроцессор склеивает
  `segment.text`, language probability только логируется); word timestamps (не используются);
  fp32 -> квантованный ggml (q5, разница качества мала).
- Прибавляется: без torch (только ggml), ~2x меньше RAM, быстрее CPU, русский сохраняется.
- Модель: `ggml-small.bin` 488 МБ (или q5 ~150-200 МБ через `whisper-quantize` из порта).

## 3. sherpa-onnx (дефолтный путь Frigate, НЕ whisper)

- В ports нет (сборка C++ из исходников), модель в коде Frigate - английский streaming
  zipformer: русский теряется. имеет смысл только если whisper не нужен.

## 4. onnxruntime (ORT уже в стеке для YAMNet)

- Модель на HF: `onnx-community/whisper-small` (`encoder_model_int8.onnx` 92 МБ +
  `decoder_model_merged_int8.onnx` 157 МБ, int8-варианты).
- deps уже есть: `py312-onnxruntime`, `py312-tiktoken`, `numpy`.
- Минус: адаптер обязан сам реализовать log-mel frontend и beam-search decoder loop
  (мини-faster-whisper, ~500-800 строк) - риск тонких багов декодирования; выигрыш по
  сравнению с whisper.cpp неочевиден (тот же класс моделей, ORT CPU ~= ggml).
- Плюс: процессорный вызов без subprocess, int8 ONNX из коробки.

## Вывод

Отказ от torch реализуем двумя способами: whisper.cpp CLI (мало кода, upstream-декодер,
русский OK) или ORT-адаптер (больше кода, риск). Рекомендация: whisper.cpp CLI;
ORТ-вариант как эксперимент при желанию in-process декода.

Конфиг Frigate не меняется в любом варианте:

```yaml
audio_transcription:
  enabled: true
  model_size: large   # включает whisper-ветку; small/medium = sherpa-onnx
  language: ru
  live_enabled: false
```