PORTNAME=	faster-whisper
DISTVERSION=	1.1.1
CATEGORIES=	audio python
PKGNAMESUFFIX=	-wcpp
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

# No distfile: the adapter source lives in files/src and is installed directly.
MASTER_SITES=
DISTFILES=
EXTRACT_ONLY=

MAINTAINER=	ports@FreeBSD.org
COMMENT=	FreeBSD faster-whisper compatibility layer backed by whisper.cpp CLI
WWW=		https://github.com/dendem1980/faster-whisper-freebsd

LICENSE=	MIT

CONFLICTS_INSTALL=	${PYTHON_PKGNAMEPREFIX}faster-whisper-[0-9]*

# Inference is done by the whisper-cli binary (ggml backend, no Python ML deps).
RUN_DEPENDS=	whisper-cli:audio/whisper.cpp

USES=		python
NO_BUILD=	yes
NO_ARCH=	yes

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}/faster_whisper
	${INSTALL_DATA} ${FILESDIR}/src/faster_whisper/*.py \
		${STAGEDIR}${PYTHON_SITELIBDIR}/faster_whisper/

.include <bsd.port.mk>