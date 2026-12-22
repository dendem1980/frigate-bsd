# OpenVINO on FreeBSD — YAMNet fix recipe

Target: OpenVINO 2026.1.2 on FreeBSD (Ivy Bridge, AVX-only), frigate 0.18.3
audio backend. Two root causes were found and fixed **without downgrades**.

## Root cause 1 — dynamic-dim Conv throws in the CPU plugin

The OV CPU plugin's Conv shape-inference factory throws for **any** Conv whose
input has a dynamic dimension. The TF-exported YAMNet graph has a dynamic
`waveform` input, so every downstream Conv is dynamic and compilation fails.

**Fix:** pin `waveform` to a static length of `15600` samples
(frigate `AUDIO_DURATION = 0.975 s` @ 16 kHz). With a static input, shape
inference resolves the whole graph statically.

## Root cause 2 — oneDNN rejects 3D @ 2D MatMul

oneDNN's MatMul kernel throws
`src and weights have inconsistent number of dimensions (3) and (2)`
(src/common/matmul.cpp). YAMNet's RFFT is decomposed by the TF export into a
MatMul of the DFT matrix `[2, 257, 512]` against the signal `[512, N]`.

**Fix:** reshape the DFT matrix to `[514, 512]`, do a plain 2D @ 2D MatMul,
then Reshape the result back to `[2, 257, -1]`. Merging the batch dims is
mathematically identical and oneDNN accepts it.

## Reproduce

```sh
python3 deploy/scripts/yamnet_ov_fix.py \
    /usr/local/share/frigate/models/yamnet.onnx \
    yamnet_ovfix.onnx
```

Requires the `onnx` Python package. The script is idempotent-safe: it no-ops
the RFFT step if the DFT initializer is already absent.

## Verification (measured)

* Reproduced model vs. hand-fixed reference: ORT outputs **maxdiff 0.0**
  on `output_0 (1,521)`, `output_1 (1,1024)`, `output_2 (96,64)`.
* OpenVINO: compiles and runs; ORT-vs-OV max abs diff **2.26e-06**.

## Notes / gotchas

* `g.node.index()` is unsupported on the upb protobuf backend — locate nodes
  by name / enumerate instead.
* Exactly one `-1` is allowed in the Reshape target shape.
* onnxruntime on FreeBSD prints benign warnings:
  `Unsupported platform (freebsd)`, `Unknown CPU vendor`.
* Frigate's audio backend (`frigate/events/audio.py`) uses **ONNX Runtime**,
  not OV; this recipe documents the OV path / capability proof and the same
  workarounds apply to an OV detector model that hits these issues.
