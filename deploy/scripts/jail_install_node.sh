#!/bin/sh
# Install Node.js 22 and npm from pkg inside the jail.
set -eu

export PATH="/usr/local/bin:/usr/local/sbin:$PATH"

pkg install -y node22 npm-node22

command -v node >/dev/null
command -v npm >/dev/null
command -v npx >/dev/null
node --version
npm --version
npx --version
