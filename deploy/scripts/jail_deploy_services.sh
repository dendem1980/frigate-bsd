#!/bin/sh
set -x
# log dirs (nginx/frigate/go2rtc write logs there)
mkdir -p /var/log/frigate/frigate /var/log/frigate/go2rtc /var/log/frigate/nginx
# model files to the standard location
cp -n /root/models/yolov9t-640.ncnn.param /root/models/yolov9t-640.ncnn.bin /root/models/yamnet.onnx /root/models/audio-labelmap.txt /usr/local/share/frigate/models/
ls -la /usr/local/share/frigate/models/
# rc.d scripts executable
chmod +x /etc/rc.d/frigate /etc/rc.d/frigate_go2rtc
# runtime dirs
mkdir -p /config /media/frigate /tmp/cache
# nginx config test
/usr/local/sbin/nginx -t -c /usr/local/etc/nginx/nginx.conf
echo "nginx-test-exit=$?"
