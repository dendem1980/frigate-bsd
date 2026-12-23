#!/bin/sh
# Deploy service files, config templates, migrations, and models inside the jail.
# DESTDIR and individual target paths can be overridden for testing or staged installs.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
DEPLOY_DIR="$REPO_DIR/deploy"
ROOT="${DESTDIR:-}"
LOG_FILE="${LOG_FILE:-/tmp/deploy_services.log}"

MODELS_SRC="${MODELS_SRC:-/root/models}"
FRIGATE_MODELS_DIR="${FRIGATE_MODELS_DIR:-${ROOT}/usr/local/share/frigate/models}"
CONFIG_DIR="${CONFIG_DIR:-${ROOT}/config}"
MEDIA_DIR="${MEDIA_DIR:-${ROOT}/media/frigate}"
CACHE_DIR="${CACHE_DIR:-${ROOT}/tmp/cache}"
LOG_DIR="${LOG_DIR:-${ROOT}/var/log/frigate}"
RCD_DIR="${RCD_DIR:-${ROOT}/etc/rc.d}"
SBIN_DIR="${SBIN_DIR:-${ROOT}/usr/local/sbin}"
ETC_FRIGATE_DIR="${ETC_FRIGATE_DIR:-${ROOT}/etc/frigate}"
NGINX_CONF="${NGINX_CONF:-${ROOT}/usr/local/etc/nginx/nginx.conf}"
NGINX_BIN="${NGINX_BIN:-/usr/local/sbin/nginx}"

mkdir -p "$(dirname "$LOG_FILE")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "services deployed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap cleanup EXIT

echo "=== START $(date) ==="
echo "REPO_DIR=$REPO_DIR"
echo "DESTDIR=$ROOT"
echo "MODELS_SRC=$MODELS_SRC"

# Validate all inputs before changing anything.
for src in \
    "$DEPLOY_DIR/etc/rc.d/frigate" \
    "$DEPLOY_DIR/etc/rc.d/frigate_go2rtc" \
    "$DEPLOY_DIR/sbin/frigate_go2rtc_config" \
    "$DEPLOY_DIR/sbin/frigate_go2rtc_run" \
    "$DEPLOY_DIR/usr/local/etc/nginx/nginx.conf" \
    "$DEPLOY_DIR/etc/frigate/go2rtc.yaml" \
    "$DEPLOY_DIR/config/config.yaml" \
    "$DEPLOY_DIR/usr/local/share/frigate/models/labelmap.txt"; do
    [ -f "$src" ] || { echo "ERROR: required deploy file not found: $src" >&2; exit 1; }
done
[ -d "$DEPLOY_DIR/config/migrations" ] || { echo "ERROR: migrations directory not found: $DEPLOY_DIR/config/migrations" >&2; exit 1; }
for src in \
    "$MODELS_SRC/yolov9t-640.ncnn.param" \
    "$MODELS_SRC/yolov9t-640.ncnn.bin" \
    "$MODELS_SRC/yamnet.onnx" \
    "$MODELS_SRC/audio-labelmap.txt"; do
    [ -f "$src" ] || { echo "ERROR: required model file not found: $src" >&2; exit 1; }
done

# Log directories (nginx/frigate/go2rtc write logs there).
mkdir -p "$LOG_DIR/frigate" "$LOG_DIR/go2rtc" "$LOG_DIR/nginx"
# Runtime directories.
mkdir -p "$CONFIG_DIR/migrations" "$MEDIA_DIR" "$CACHE_DIR"
mkdir -p "$FRIGATE_MODELS_DIR" "$RCD_DIR" "$SBIN_DIR" "$ETC_FRIGATE_DIR"
mkdir -p "$(dirname "$NGINX_CONF")"

# Service files.
install -m 0755 "$DEPLOY_DIR/etc/rc.d/frigate" "$RCD_DIR/frigate"
install -m 0755 "$DEPLOY_DIR/etc/rc.d/frigate_go2rtc" "$RCD_DIR/frigate_go2rtc"
install -m 0755 "$DEPLOY_DIR/sbin/frigate_go2rtc_config" "$SBIN_DIR/frigate_go2rtc_config"
install -m 0755 "$DEPLOY_DIR/sbin/frigate_go2rtc_run" "$SBIN_DIR/frigate_go2rtc_run"
install -m 0644 "$DEPLOY_DIR/usr/local/etc/nginx/nginx.conf" "$NGINX_CONF"

# Do not overwrite an existing live config or generated go2rtc config.
if [ ! -e "$ETC_FRIGATE_DIR/go2rtc.yaml" ]; then
    install -m 0644 "$DEPLOY_DIR/etc/frigate/go2rtc.yaml" "$ETC_FRIGATE_DIR/go2rtc.yaml"
else
    echo "keeping existing $ETC_FRIGATE_DIR/go2rtc.yaml"
fi
if [ ! -e "$CONFIG_DIR/config.yaml" ]; then
    install -m 0644 "$DEPLOY_DIR/config/config.yaml" "$CONFIG_DIR/config.yaml"
else
    echo "keeping existing $CONFIG_DIR/config.yaml"
fi

# Database migrations and labelmap.
for src in "$DEPLOY_DIR"/config/migrations/*.py; do
    [ -f "$src" ] || continue
    install -m 0644 "$src" "$CONFIG_DIR/migrations/$(basename "$src")"
done
install -m 0644 "$DEPLOY_DIR/usr/local/share/frigate/models/labelmap.txt" "$FRIGATE_MODELS_DIR/labelmap.txt"

# Models to the standard location.
for name in yolov9t-640.ncnn.param yolov9t-640.ncnn.bin yamnet.onnx audio-labelmap.txt; do
    install -m 0644 "$MODELS_SRC/$name" "$FRIGATE_MODELS_DIR/$name"
done
ls -la "$FRIGATE_MODELS_DIR"

# Nginx config test must fail the deployment on errors.
"$NGINX_BIN" -t -c "$NGINX_CONF"
echo "nginx-test-ok"
echo "=== DONE $(date) ==="
