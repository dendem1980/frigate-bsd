PORTNAME=	http-ece
PORTVERSION=	1.2.3
CATEGORIES=	security python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	dendem@gmail.com
COMMENT=	Encrypted Content-Encoding for HTTP in Python
WWW=		https://github.com/mjoshi-af/http-ece

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/http_ece-${PORTVERSION}.dist-info/licenses/LICENSE

RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}cryptography>=46.0.1:security/py-cryptography@${PY_FLAVOR}

# upstream sdist pins setuptools>=77.0.3 which the system python does not
# carry; install the upstream wheel instead
MASTER_SITES=	https://files.pythonhosted.org/packages/f8/49/799c9e3fc4d5fe3c4bd117127ae59573db97a09ad3dd77878cd581448e67/
DISTNAME=	http_ece-${PORTVERSION}-py2.py3-none-any
EXTRACT_SUFX=	.whl

USES=	python
NO_ARCH=	yes
WRKSRC=		${WRKDIR}

do-build:
	@${TRUE}

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${WRKSRC} && ${COPYTREE_SHARE} "http_ece http_ece-${PORTVERSION}.dist-info" \
		${STAGEDIR}${PYTHON_SITELIBDIR}

.include <bsd.port.mk>