PORTNAME=	pywebpush
PORTVERSION=	2.5.0
CATEGORIES=	www python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Python library for sending Web Push notifications
WWW=		https://github.com/mariano54/pywebpush

LICENSE=	MPL20
LICENSE_FILE=	${WRKSRC}/LICENSE

MASTER_SITES=	PYPI

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}aiohttp>0:www/py-aiohttp@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}cryptography>=47:security/py-cryptography@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}http-ece>=1.1.0:security/py-http-ece@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}requests>0:www/py-requests@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}vapid>=1.7.0:security/py-vapid@${PY_FLAVOR}

BUILD_DEPENDS=	${PYTHON_PKGNAMEPREFIX}setuptools>0:devel/py-setuptools@${PY_FLAVOR}

USES=	python
USE_PYTHON=	pep517 autoplist
NO_ARCH=	yes

.include <bsd.port.mk>