#!/bin/sh
# Build the Frigate web UI from source inside the jail and deploy atomically.
# Repository, web source, and deploy paths can be overridden through the environment.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
WEB_DIR="${WEB_DIR:-$REPO_DIR/frigate/web}"
WEB_ROOT="${WEB_ROOT:-/usr/local/www/frigate}"
LOG_FILE="${LOG_FILE:-/tmp/build_webui.log}"

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$WEB_ROOT")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

NEW_WEB="$WEB_ROOT.new.$$"
OLD_WEB="$WEB_ROOT.old.$$"
cleanup() {
    rc=$?
    rm -rf "$NEW_WEB"
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "web UI build completed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap cleanup EXIT

echo "=== START $(date) ==="
echo "REPO_DIR=$REPO_DIR"
echo "WEB_DIR=$WEB_DIR"
echo "WEB_ROOT=$WEB_ROOT"

export PATH="/usr/local/bin:/usr/local/sbin:$PATH"
command -v node >/dev/null || { echo "ERROR: node is not installed" >&2; exit 1; }
command -v npm >/dev/null || { echo "ERROR: npm is not installed" >&2; exit 1; }
[ -d "$WEB_DIR" ] || { echo "ERROR: web directory not found: $WEB_DIR" >&2; exit 1; }
[ -f "$WEB_DIR/package.json" ] || { echo "ERROR: $WEB_DIR/package.json not found" >&2; exit 1; }
[ -f "$WEB_DIR/package-lock.json" ] || { echo "ERROR: $WEB_DIR/package-lock.json not found" >&2; exit 1; }

node --version
npm --version
cd "$WEB_DIR"

# Use the lockfile strictly: falling back to npm install would silently change dependencies.
npm ci --no-audit --no-fund
[ -x ./node_modules/.bin/tsc ] || { echo "ERROR: local tsc binary missing after npm ci" >&2; exit 1; }
[ -x ./node_modules/.bin/vite ] || { echo "ERROR: local vite binary missing after npm ci" >&2; exit 1; }

# Build with base=/ so assets resolve at the domain root.
./node_modules/.bin/tsc
./node_modules/.bin/vite build --base=/
[ -f dist/index.html ] || { echo "ERROR: dist/index.html was not produced" >&2; exit 1; }

rm -rf "$NEW_WEB"
mkdir -p "$NEW_WEB"
cp -R dist/. "$NEW_WEB/"

if [ -e "$WEB_ROOT" ]; then
    mv "$WEB_ROOT" "$OLD_WEB"
fi
if ! mv "$NEW_WEB" "$WEB_ROOT"; then
    [ ! -e "$OLD_WEB" ] || mv "$OLD_WEB" "$WEB_ROOT"
    echo "ERROR: failed to install web UI into $WEB_ROOT" >&2
    exit 1
fi
rm -rf "$OLD_WEB"

echo "=== deployed to $WEB_ROOT $(date) ==="
du -sh "$WEB_ROOT"
ls "$WEB_ROOT" | head
echo "=== DONE $(date) ==="
