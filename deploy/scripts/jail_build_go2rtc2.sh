#!/bin/sh
# Build go2rtc from source inside the jail and install it atomically.
# Source and output paths can be overridden through the environment.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
GO2RTC_SRC="${GO2RTC_SRC:-/root/go2rtc}"
GO2RTC_BIN="${GO2RTC_BIN:-/usr/local/bin/go2rtc}"
LOG_FILE="${LOG_FILE:-/tmp/build_go2rtc.log}"

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$GO2RTC_BIN")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

TMP_BIN="$GO2RTC_BIN.tmp.$$"
cleanup() {
    rc=$?
    rm -f "$TMP_BIN"
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "go2rtc build completed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap cleanup EXIT

echo "=== REBUILD START $(date) ==="
echo "REPO_DIR=$REPO_DIR"
echo "GO2RTC_SRC=$GO2RTC_SRC"
echo "GO2RTC_BIN=$GO2RTC_BIN"

command -v go >/dev/null || { echo "ERROR: go is not installed" >&2; exit 1; }
[ -d "$GO2RTC_SRC" ] || { echo "ERROR: go2rtc source directory not found: $GO2RTC_SRC" >&2; exit 1; }
[ -f "$GO2RTC_SRC/go.mod" ] || { echo "ERROR: $GO2RTC_SRC/go.mod not found" >&2; exit 1; }

cd "$GO2RTC_SRC"
go version
echo "source revision: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
go build -ldflags="-s -w" -trimpath -o "$TMP_BIN" .
echo "=== build completed $(date) ==="
"$TMP_BIN" --version 2>&1 | head -3
install -m 0755 "$TMP_BIN" "$GO2RTC_BIN"
rm -f "$TMP_BIN"
ls -la "$GO2RTC_BIN"
echo "=== DONE $(date) ==="
