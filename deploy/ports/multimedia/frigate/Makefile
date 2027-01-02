PORTNAME=	frigate
DISTVERSION=	0.18.3
PORTREVISION=	2
CATEGORIES=	multimedia python

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Real-time AI NVR with object detection (backend, system python)
WWW=		https://github.com/dendem1980/frigate-bsd

LICENSE=	AGPLv3
LICENSE_FILE=	${WRKSRC}/LICENSE

RUN_DEPENDS=	ffmpeg:multimedia/ffmpeg \
		nginx:www/nginx \
		lib/libopencv_core.so:graphics/opencv \
		${PYTHON_PKGNAMEPREFIX}numpy>=2.0:math/py-numpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}scipy:science/py-scipy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pillow:graphics/py-pillow@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}av:multimedia/py-av@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}fastapi:www/py-fastapi@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}starlette:www/py-starlette@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}uvicorn:www/py-uvicorn@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}slowapi:www/py-slowapi@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}joserfc:security/py-joserfc@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}cryptography:security/py-cryptography@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}aiohttp:www/py-aiohttp@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}websockets:devel/py-websockets@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}uvloop:devel/py-uvloop@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}httptools:www/py-httptools@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pydantic-core:devel/py-pydantic-core@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pathvalidate:devel/py-pathvalidate@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}markupsafe:textproc/py-markupsafe@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}multipart:devel/py-multipart@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}peewee:databases/py-peewee@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}peewee_migrate:databases/py-peewee_migrate@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}prometheus-client:net-mgmt/py-prometheus-client@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}ciso8601:devel/py-ciso8601@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}rapidfuzz:devel/py-rapidfuzz@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}shapely:devel/py-shapely@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pyclipper:math/py-pyclipper@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pytz:devel/py-pytz@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}psutil:sysutils/py-psutil@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}requests:www/py-requests@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pyyaml:devel/py-pyyaml@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}orjson:devel/py-orjson@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}msgpack:devel/py-msgpack@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pandas:math/py-pandas@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pyzmq:net/py-pyzmq@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}setproctitle:devel/py-setproctitle@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}ruamel.yaml:devel/py-ruamel.yaml@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}tzlocal:devel/py-tzlocal@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}unidecode:converters/py-unidecode@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}click:devel/py-click@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}aiofiles:devel/py-aiofiles@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}onnxruntime:misc/py-onnxruntime@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}librosa:audio/py-librosa@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}soundfile:audio/py-SoundFile@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}paho-mqtt:net/py-paho-mqtt@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}starlette-context:www/py-starlette-context@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}regex:textproc/py-regex@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}filelock:sysutils/py-filelock@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}matplotlib:math/py-matplotlib@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}httpx:www/py-httpx@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}attrs:devel/py-attrs@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}isodate:devel/py-isodate@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}lxml:devel/py-lxml@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}platformdirs:devel/py-platformdirs@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}requests-toolbelt:www/py-requests-toolbelt@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}requests-file:www/py-requests-file@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}packaging:devel/py-packaging@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}tqdm:misc/py-tqdm@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}huggingface-hub:misc/py-huggingface-hub@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}tokenizers:textproc/py-tokenizers@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}safetensors:misc/py-safetensors@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}accelerate:misc/py-accelerate@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}onvif-zeep-async:net/py-onvif-zeep-async@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}transformers:misc/py-transformers@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}ai-edge-litert:devel/py-ai-edge-litert@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}py3nvml:devel/py-py3nvml@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}norfair:math/py-norfair@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}filterpy:math/py-filterpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}rich:textproc/py-rich@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}titlecase:textproc/py-titlecase@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}ws4py:www/py-ws4py@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}http-ece:security/py-http-ece@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}py-vapid:security/py-vapid@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pywebpush:www/py-webpush@${PY_FLAVOR}

OPTIONS_DEFINE=	GO2RTC NCNN_RS
GO2RTC_DESC=	Install go2rtc stream restreamer (strongly recommended)
# go2rtc is in the ports tree (multimedia/go2rtc) but NOT in the quarterly
# pkg repository; latest-repo users get it as a package, quarterly users
# must build it from ports.
GO2RTC_RUN_DEPENDS=	go2rtc:multimedia/go2rtc
NCNN_RS_DESC=	ncnn-rs Rust detector backend (system ncnn via misc/ncnn)
# Plugin type "ncnn-rs" (frigate/detectors/plugins/ncnn_rs.py); replaces the
# segfault-prone python ncnn wheel with a Rust bridge over the shared
# system libncnn.so. Model: *.param/*.bin pair (e.g. frigate-models).
NCNN_RS_RUN_DEPENDS=	ncnn-rs:devel/ncnn-rs

USES=		python
USE_GITHUB=	yes
GH_ACCOUNT=	dendem1980
GH_PROJECT=	frigate-bsd
# Pinned fork snapshot (frigate 0.18.3 + BSD patches). The fork has no tags,
# so the full commit SHA is used for reproducibility.
GH_TAGNAME=	a769090ce89a1172712ca373703a6538849957b9

NO_BUILD=	yes
NO_ARCH=	yes

post-patch:
	@${REINPLACE_CMD} -e "s|%%PREFIX%%|${PREFIX}|g" \
		-e "s|%%PYTHON_CMD%%|${PYTHON_CMD}|g" \
		${FILESDIR}/frigate.sh ${FILESDIR}/frigate.rc \
		${FILESDIR}/frigate-go2rtc-config
# frigate/version.py is generated by the upstream Makefile; create it here
	@${ECHO_CMD} 'VERSION = "${DISTVERSION}"' > ${WRKSRC}/frigate/version.py

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKDIR}/frigate-bsd-* && \
		${COPYTREE_SHARE} frigate ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKDIR}/frigate-bsd-* && ${MKDIR} \
		${STAGEDIR}${PREFIX}/share/frigate && \
		${COPYTREE_SHARE} migrations ${STAGEDIR}${PREFIX}/share/frigate && \
		${INSTALL_DATA} labelmap.txt audio-labelmap.txt \
		${STAGEDIR}${PREFIX}/share/frigate/
	@${MKDIR} ${STAGEDIR}${PREFIX}/etc/frigate
	@${INSTALL_DATA} ${FILESDIR}/config.yaml.sample \
		${STAGEDIR}${PREFIX}/etc/frigate/config.yaml.sample
	@${INSTALL_SCRIPT} ${FILESDIR}/frigate.sh ${STAGEDIR}${PREFIX}/bin/frigate
	@${INSTALL_SCRIPT} ${FILESDIR}/frigate.rc ${STAGEDIR}${PREFIX}/etc/rc.d/frigate
	@${INSTALL_SCRIPT} ${FILESDIR}/frigate-go2rtc-config \
		${STAGEDIR}${PREFIX}/bin/frigate-go2rtc-config

.include <bsd.port.mk>
