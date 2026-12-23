#!/bin/sh
# Build Frigate web UI from source inside the frigate jail
set -x
exec >> /tmp/build_webui.log 2>&1
echo "=== START $(date) ==="
export PATH=/usr/local/bin:/usr/local/sbin:$PATH
command -v node || { echo "NO NODE"; exit 1; }
node --version
cd /root/frigate-bsd/web || exit 1
ls package.json
npm ci --no-audit --no-fund || npm install --no-audit --no-fund || exit 1
# build with base=/ (same as e2e:build) so assets resolve at domain root
npx tsc && npx vite build --base=/ || exit 1
# vite build --base=/ produces dist with asset URLs under /
ls dist | head
mkdir -p /usr/local/www/frigate
rm -rf /usr/local/www/frigate/*
cp -r dist/* /usr/local/www/frigate/
echo "=== deployed to /usr/local/www/frigate $(date) ==="
du -sh /usr/local/www/frigate
echo "=== DONE $(date) ==="
