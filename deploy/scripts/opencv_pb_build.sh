#!/bin/sh
# Rebuild py-opencv-python-headless with protobuf support.
# Temporarily hides conflicting protobuf/abseil headers and always restores them.
set -eu

PORT_DIR="${PORT_DIR:-/usr/ports/graphics/py-opencv-python-headless}"
INCLUDE_DIR="${INCLUDE_DIR:-/usr/local/include}"
LOG_FILE="${LOG_FILE:-/tmp/cvbuild2.log}"
MAKE_JOBS="${MAKE_JOBS:-8}"

mkdir -p "$(dirname "$LOG_FILE")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

BACKUP_GOOGLE="$INCLUDE_DIR/google.frigate-build.$$"
BACKUP_ABSL="$INCLUDE_DIR/absl.frigate-build.$$"
hid_google=0
hid_absl=0

restore() {
    rc=$?
    if [ "$hid_google" -eq 1 ]; then
        mv "$BACKUP_GOOGLE" "$INCLUDE_DIR/google"
        hid_google=0
    fi
    if [ "$hid_absl" -eq 1 ]; then
        mv "$BACKUP_ABSL" "$INCLUDE_DIR/absl"
        hid_absl=0
    fi
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "opencv build completed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap restore EXIT

echo "=== START $(date) ==="
echo "PORT_DIR=$PORT_DIR"
echo "INCLUDE_DIR=$INCLUDE_DIR"
echo "MAKE_JOBS=$MAKE_JOBS"

command -v make >/dev/null || { echo "ERROR: make is not installed" >&2; exit 1; }
[ -d "$PORT_DIR" ] || { echo "ERROR: port directory not found: $PORT_DIR" >&2; exit 1; }
[ -f "$PORT_DIR/Makefile" ] || { echo "ERROR: $PORT_DIR/Makefile not found" >&2; exit 1; }
[ -d "$INCLUDE_DIR" ] || { echo "ERROR: include directory not found: $INCLUDE_DIR" >&2; exit 1; }

if [ -e "$BACKUP_GOOGLE" ] || [ -e "$BACKUP_ABSL" ]; then
    echo "ERROR: stale temporary backup found next to $INCLUDE_DIR headers" >&2
    exit 1
fi

if [ -d "$INCLUDE_DIR/google" ]; then
    mv "$INCLUDE_DIR/google" "$BACKUP_GOOGLE"
    hid_google=1
    echo "hid google ($BACKUP_GOOGLE)"
fi
if [ -d "$INCLUDE_DIR/absl" ]; then
    mv "$INCLUDE_DIR/absl" "$BACKUP_ABSL"
    hid_absl=1
    echo "hid absl ($BACKUP_ABSL)"
fi

cd "$PORT_DIR"
make reinstall BATCH=YES DISABLE_VULNERABILITIES=1 MAKE_JOBS_NUMBER="$MAKE_JOBS"
echo "=== DONE $(date) ==="
