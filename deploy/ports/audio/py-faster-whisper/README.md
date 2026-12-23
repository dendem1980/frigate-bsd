# faster-whisper-freebsd

FreeBSD port for the `faster_whisper` compatibility layer used by `frigate-bsd`.

Upstream `faster-whisper` depends on `ctranslate2`, which is not available on FreeBSD.
This port packages a small adapter that exposes the subset of the `faster_whisper` API
used by Frigate (`WhisperModel`, `BatchedInferencePipeline`, `download_model`,
`decode_audio`, `format_timestamp`) and runs inference via `openai-whisper` (PyTorch).

## Build (offline)

Place the wheel distfile in `DISTDIR`, then:

```sh
make DISTDIR=/path/to/distdir BATCH=yes stage
make DISTDIR=/path/to/distdir BATCH=yes check-plist
make DISTDIR=/path/to/distdir BATCH=yes package
```

## Files

- `Makefile`
- `distinfo`
- `pkg-plist`
- `pkg-descr`
