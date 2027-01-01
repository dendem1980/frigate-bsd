#!/bin/sh
# Frigate launcher installed by multimedia/frigate (system python, no venv).
#
# peewee_migrate Router() resolves "migrations/" relative to the process
# working directory (frigate/app.py), so we cd into the port datadir which
# contains migrations/ before starting frigate.
set -e

FRIGATE_HOME=${FRIGATE_CONFIG:-/config}
export HOME="$FRIGATE_HOME"
export PATH=/sbin:/bin:/usr/sbin:/usr/bin:/usr/local/sbin:/usr/local/bin
export LD_LIBRARY_PATH=%%PREFIX%%/lib
mkdir -p "$FRIGATE_HOME" /media/frigate /var/log/frigate/frigate

# Frigate expects these label maps at fixed absolute paths (upstream docker
# layout); link them from the port datadir if missing.
[ -e /audio-labelmap.txt ] || \
	ln -sf %%PREFIX%%/share/frigate/audio-labelmap.txt /audio-labelmap.txt
[ -e /labelmap.txt ] || \
	ln -sf %%PREFIX%%/share/frigate/labelmap.txt /labelmap.txt

cd %%PREFIX%%/share/frigate
exec %%PYTHON_CMD%% -u -m frigate "$@"
