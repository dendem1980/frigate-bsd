#!/bin/sh
cd /usr/ports/graphics/py-opencv-python-headless
if [ -d /usr/local/include/google ] && [ ! -d /usr/local/include/google.hidden ]; then
  mv /usr/local/include/google /usr/local/include/google.hidden
  echo "hid google" >> /tmp/cvbuild2.log
fi
if [ -d /usr/local/include/absl ] && [ ! -d /usr/local/include/absl.hidden ]; then
  mv /usr/local/include/absl /usr/local/include/absl.hidden
  echo "hid absl" >> /tmp/cvbuild2.log
fi
restore() {
  if [ -d /usr/local/include/google.hidden ]; then mv /usr/local/include/google.hidden /usr/local/include/google; echo "restored google" >> /tmp/cvbuild2.log; fi
  if [ -d /usr/local/include/absl.hidden ]; then mv /usr/local/include/absl.hidden /usr/local/include/absl; echo "restored absl" >> /tmp/cvbuild2.log; fi
}
trap restore EXIT
make reinstall BATCH=YES DISABLE_VULNERABILITIES=1 MAKE_JOBS_NUMBER=8 >> /tmp/cvbuild2.log 2>&1
echo "BUILD EXIT: $?" >> /tmp/cvbuild2.log
