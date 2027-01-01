PORTNAME=	http-ece
PORTVERSION=	1.2.3
CATEGORIES=	security python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Encrypted Content-Encoding for HTTP in Python
WWW=		https://github.com/mjoshi-af/http-ece

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/LICENSE

MASTER_SITES=	PYPI
DISTNAME=	http_ece-${PORTVERSION}

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cryptography>=46.0.1:security/py-cryptography@${PY_FLAVOR}

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}setuptools>0:devel/py-setuptools@${PY_FLAVOR}

USES=	python
USE_PYTHON=	pep517 autoplist
NO_ARCH=	yes

.include <bsd.port.mk>