PORTNAME=	filterpy
PORTVERSION=	2.0.0
CATEGORIES=	math python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Python filters for estimation, tracking and Kalman filtering
WWW=		https://github.com/rlabbe/filterpy

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/filterpy-${PORTVERSION}.dist-info/licenses/LICENSE

# matplotlib is declared upstream but only used in tests/examples;
# the kalman module imported by norfair/frigate does not need it
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}numpy>=1.19:math/py-numpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}scipy>=1.5:math/py-scipy@${PY_FLAVOR}

MASTER_SITES=	https://files.pythonhosted.org/packages/e0/1e/6e6eee6502254e9e2d9d8677967779542500c00923345acdd806280d51a7/
DISTNAME=	filterpy-${PORTVERSION}-py3-none-any
EXTRACT_SUFX=	.whl

USES=		python
NO_ARCH=	yes
WRKSRC=		${WRKDIR}

do-build:
	@${TRUE}

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKSRC} && ${COPYTREE_SHARE} "filterpy filterpy-${PORTVERSION}.dist-info" \
		${STAGEDIR}${PYTHON_SITELIBDIR}

.include <bsd.port.mk>