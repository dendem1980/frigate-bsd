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
export LD_LIBRARY_PATH=/usr/local/lib
mkdir -p "$FRIGATE_HOME" /media/frigate /var/log/frigate/frigate

# Frigate expects these label maps at fixed absolute paths (upstream docker
# layout); link them from the port datadir if missing.
[ -e /audio-labelmap.txt ] || \
	ln -sf /usr/local/share/frigate/audio-labelmap.txt /audio-labelmap.txt
[ -e /labelmap.txt ] || \
	ln -sf /usr/local/share/frigate/labelmap.txt /labelmap.txt

# YAMNet audio-event model (events/audio.py hardcodes /cpu_audio_model.onnx);
# shipped by multimedia/frigate-models as cpu_audio_model.onnx.
if [ ! -e /cpu_audio_model.onnx ] && [ -e /usr/local/share/frigate-models/cpu_audio_model.onnx ]; then
	ln -sf /usr/local/share/frigate-models/cpu_audio_model.onnx /cpu_audio_model.onnx
fi

# Regenerate the go2rtc config from the frigate config (native counterpart of
# docker's create_config.py). If the generated config changed and go2rtc is
# running, the generator restarts it so restream sources stay in sync.
if [ -x /usr/local/bin/frigate-go2rtc-config ]; then
	/usr/local/bin/frigate-go2rtc-config \
		--config "$FRIGATE_HOME/config.yml" --restart-go2rtc || \
		echo "WARNING: go2rtc config generation failed" >&2
fi

cd /usr/local/share/frigate
exec /usr/local/bin/python3.12 -u -m frigate "$@"
