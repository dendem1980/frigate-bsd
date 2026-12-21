# frigate-bsd

FreeBSD 15.1 build/tree for Frigate (native, no Docker) with the
`cvandesande/frigate-vulkan` ncnn/Vulkan detector plugin.

## Layout

- `frigate/` — upstream Frigate v0.18.3 source (vendored, no `.git`)
- `frigate-vulkan/` — upstream cvandesande/frigate-vulkan `main` source (vendored, no `.git`)

## Build environment

- FreeBSD 15.1 jail `frigate`, IP 192.168.0.40, created with Sylve
- pkg repository: `latest`
- ccache directory: `/root/.ccache` (copied from opencode jail on 192.168.0.10)
- CPU: Intel Xeon E5-2620 v2 (AVX, no AVX2) — Vulkan backend tested via Mesa llvmpipe
- Python 3.12 (`python312`, `/usr/local/bin/python3` -> `python3.12`)

## Building ncnn wheel

See `frigate-vulkan/docker/scripts/build_ncnn_wheel_freebsd.sh`.
