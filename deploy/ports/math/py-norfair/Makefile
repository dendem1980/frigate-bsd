PORTNAME=	norfair
PORTVERSION=	2.3.0
CATEGORIES=	math python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Lightweight Python library for real-time multi-object tracking
WWW=		https://github.com/tryolabs/norfair

LICENSE=	BSD3CLAUSE
LICENSE_FILE=	${WRKSRC}/norfair-${PORTVERSION}.dist-info/LICENSE

# upstream pins numpy<2.0 but the code is numpy-2 compatible;
# matplotlib is not required at runtime
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}filterpy>=2.0:math/py-filterpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}numpy>=1.23:math/py-numpy@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}rich>=9.10:textproc/py-rich@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}scipy>=1.5.4:math/py-scipy@${PY_FLAVOR}

MASTER_SITES=	https://files.pythonhosted.org/packages/2c/00/4042d485641823d34bcefcc774d4874a4ff921fe7349b6f826d338d0bf5e/
DISTNAME=	norfair-${PORTVERSION}-py3-none-any
EXTRACT_SUFX=	.whl

USES=		python
NO_ARCH=	yes
WRKSRC=		${WRKDIR}

do-build:
	@${TRUE}

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKSRC} && ${COPYTREE_SHARE} "norfair norfair-${PORTVERSION}.dist-info" \
		${STAGEDIR}${PYTHON_SITELIBDIR}

.include <bsd.port.mk>