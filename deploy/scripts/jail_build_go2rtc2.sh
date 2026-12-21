#!/bin/sh
set -x
exec >> /tmp/build_go2rtc.log 2>&1
echo "=== REBUILD START $(date) ==="
export PATH=/usr/local/bin:/usr/local/sbin:$PATH
cd /root/go2rtc || exit 1
go build -ldflags="-s -w" -trimpath -o /usr/local/bin/go2rtc .
echo "=== build exit=$? $(date) ==="
/usr/local/bin/go2rtc --version 2>&1 | head -3
ls -la /usr/local/bin/go2rtc
echo "=== DONE $(date) ==="
