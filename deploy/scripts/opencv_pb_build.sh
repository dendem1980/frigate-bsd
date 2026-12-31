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
# The system flatbuffers headers (v12) break opencv's bundled tflite schema
# (expects v9) once WITH_PROTOBUF pulls /usr/local/include into the search
# path ahead of the 3rdparty tree.
if [ -d /usr/local/include/flatbuffers ] && [ ! -d /usr/local/include/flatbuffers.hidden ]; then
  mv /usr/local/include/flatbuffers /usr/local/include/flatbuffers.hidden
  echo "hid flatbuffers" >> /tmp/cvbuild2.log
fi
restore() {
  if [ -d /usr/local/include/google.hidden ]; then mv /usr/local/include/google.hidden /usr/local/include/google; echo "restored google" >> /tmp/cvbuild2.log; fi
  if [ -d /usr/local/include/absl.hidden ]; then mv /usr/local/include/absl.hidden /usr/local/include/absl; echo "restored absl" >> /tmp/cvbuild2.log; fi
  if [ -d /usr/local/include/flatbuffers.hidden ]; then mv /usr/local/include/flatbuffers.hidden /usr/local/include/flatbuffers; echo "restored flatbuffers" >> /tmp/cvbuild2.log; fi
}
trap restore EXIT
make reinstall BATCH=YES DISABLE_VULNERABILITIES=1 MAKE_JOBS_NUMBER=8 >> /tmp/cvbuild2.log 2>&1
echo "BUILD EXIT: $?" >> /tmp/cvbuild2.log
