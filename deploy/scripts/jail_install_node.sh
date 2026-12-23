#!/bin/sh
set -x
pkg install -y node22 npm-node22
echo "exit=$?"
ls /usr/local/bin/ | grep -E '^node|^npm|^npx'
/usr/local/bin/node --version 2>&1 || true
/usr/local/bin/npm --version 2>&1 || true
