#!/usr/bin/env bash
# FreeBSD adaptation of upstream build_ncnn_wheel.sh:
# - uses /tmp/src and /tmp/wheels instead of /src and /wheels
# - does not touch pip/setuptools/wheel (provided via pkg)
# - builds ncnn with Vulkan enabled; uses ccache via CMake launchers
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <ncnn_tag>" >&2
  exit 2
fi

NCNN_TAG="$1"
export CC="${CC:-cc}"
export CXX="${CXX:-c++}"
# ncnn setup.py hardcodes NCNN_VULKAN=ON and appends EXTRA_CMAKE_ARGS (not CMAKE_ARGS).
export EXTRA_CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"

rm -rf /tmp/src /tmp/wheels
mkdir -p /tmp/src /tmp/wheels
git clone --depth 1 --branch "${NCNN_TAG}" --recursive https://github.com/Tencent/ncnn /tmp/src/ncnn
cd /tmp/src/ncnn

if [[ -f setup.py ]]; then
  python3 setup.py bdist_wheel --dist-dir /tmp/wheels
else
  python3 -m pip wheel --no-build-isolation --no-deps . --wheel-dir /tmp/wheels
fi

test -n "$(find /tmp/wheels -maxdepth 1 -name 'ncnn-*.whl' -print -quit)"
ls -lh /tmp/wheels/ncnn-*.whl
