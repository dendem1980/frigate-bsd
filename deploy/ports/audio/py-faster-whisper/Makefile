PORTNAME=	faster-whisper
DISTVERSION=	1.1.1
CATEGORIES=	audio python
MASTER_SITES=
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	faster_whisper-${DISTVERSION}-py3-none-any
EXTRACT_SUFX=	.whl

MAINTAINER=	ports@FreeBSD.org
COMMENT=	FreeBSD faster-whisper compatibility layer backed by openai-whisper
WWW=		https://github.com/dendem1980/faster-whisper-freebsd

LICENSE=	MIT

# The adapter runs inference through openai-whisper (PyTorch).
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}openai-whisper>0:misc/py-openai-whisper \
		${PYTHON_PKGNAMEPREFIX}pytorch>0:misc/py-pytorch

USES=		python
NO_BUILD=	yes
NO_ARCH=	yes
NO_WRKSUBDIR=	yes
EXTRACT_ONLY=

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@(cd ${STAGEDIR}${PYTHON_SITELIBDIR} && ${PYTHON_CMD} -m zipfile -e ${DISTDIR}/${DISTFILES} .)

.include <bsd.port.mk>
