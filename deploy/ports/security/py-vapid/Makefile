PORTNAME=	py-vapid
PORTVERSION=	1.9.6
CATEGORIES=	security python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	VAPID protocol implementation in Python
WWW=		https://github.com/vapiers/py_vapid

LICENSE=	MPL20
LICENSE_NAME=	Mozilla Public License 2.0
LICENSE_FILE=	${WRKSRC}/py_vapid-${PORTVERSION}.dist-info/licenses/LICENSE
LICENSE_PERMS=	dist-mirror dist-sell pkg-mirror pkg-sell auto-accept

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cryptography>=46:security/py-cryptography@${PY_FLAVOR}

# upstream ships a wheel only (no sdist on PyPI)
MASTER_SITES=	https://files.pythonhosted.org/packages/6b/46/8843d8e00eb4fcece8e12c109ecf5b17a3d4cc9355dab23c2585cb51ed3c/
DISTNAME=	py_vapid-${PORTVERSION}-py2.py3-none-any

USES=	python
NO_ARCH=	yes

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKSRC} && ${COPYTREE_SHARE} "py_vapid py_vapid-${PORTVERSION}.dist-info" \
		${STAGEDIR}${PYTHON_SITELIBDIR}

.include <bsd.port.mk>