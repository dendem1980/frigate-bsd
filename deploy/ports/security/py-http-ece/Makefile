PORTNAME=	http-ece
PORTVERSION=	1.2.3
CATEGORIES=	security python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Encrypted Content-Encoding for HTTP in Python
WWW=		https://github.com/mjoshi-af/http-ece

LICENSE=	MPL20

MASTER_SITES=	PYPI
DISTNAME=	http_ece-${PORTVERSION}

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cryptography>=46.0.1:security/py-cryptography@${PY_FLAVOR}

USES=	python
USE_PYTHON=	distutils autoplist
NO_ARCH=	yes

.include <bsd.port.mk>