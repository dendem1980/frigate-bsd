PORTNAME=	frigate-faced
DISTVERSION=	0.18.3
CATEGORIES=	multimedia python

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Face recognition and license plate daemon for Frigate (schema B)
WWW=		https://github.com/dendem1980/frigate-bsd

LICENSE=	AGPLv3
LICENSE_FILE=	${WRKSRC}/LICENSE

RUN_DEPENDS=	frigate>=0.18.3:multimedia/frigate \
		opencv:graphics/opencv \
		${PYTHON_PKGNAMEPREFIX}numpy>=2.0:math/py-numpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}scipy:math/py-scipy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}onnxruntime:misc/py-onnxruntime@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}joserfc:security/py-joserfc@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}requests:www/py-requests@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}pyyaml:devel/py-pyyaml@${PY_FLAVOR}

USES=		python
USE_GITHUB=	yes
GH_ACCOUNT=	dendem1980
GH_PROJECT=	frigate-bsd
# Same pinned snapshot as multimedia/frigate; the daemon ships inside the
# repo under deploy/face-daemon/.
GH_TAGNAME=	a769090ce89a1172712ca373703a6538849957b9

NO_BUILD=	yes
NO_ARCH=	yes

DAEMONDIR=	${WRKDIR}/frigate-bsd-*/deploy/face-daemon

post-patch:
	@${REINPLACE_CMD} -e "s|%%PREFIX%%|${PREFIX}|g" \
		-e "s|%%PYTHON_CMD%%|${PYTHON_CMD}|g" \
		${FILESDIR}/frigate_faced.rc

do-install:
	@${MKDIR} ${STAGEDIR}${PREFIX}/lib/frigate-faced
	@cd ${DAEMONDIR} && ${INSTALL_DATA} frigate_face_daemon.py \
		${STAGEDIR}${PREFIX}/lib/frigate-faced/
	@cd ${DAEMONDIR} && ${INSTALL_DATA} frigate_faced.yaml \
		${STAGEDIR}${PREFIX}/etc/
	@${INSTALL_SCRIPT} ${FILESDIR}/frigate_faced.rc \
		${STAGEDIR}${PREFIX}/etc/rc.d/frigate_faced

.include <bsd.port.mk>
