PORTNAME=	onvif-zeep-async
DISTVERSION=	4.0.4
CATEGORIES=	net python
MASTER_SITES=	https://files.pythonhosted.org/packages/05/14/2faeef207f138c5e97c187bb275449a4695f576a6f65071f9fd1301c82a4/
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	onvif_zeep_async-${DISTVERSION}-py3-none-any
EXTRACT_SUFX=	.whl

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Zeep async bindings for ONVIF (Python)
WWW=		https://pypi.org/project/onvif-zeep-async/

LICENSE=	APACHE20

USES=		python
NO_BUILD=	yes
NO_ARCH=	yes
NO_WRKSUBDIR=	yes
EXTRACT_ONLY=

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	@(cd ${STAGEDIR}${PYTHON_SITELIBDIR} && ${PYTHON_CMD} -m zipfile -e ${DISTDIR}/${DISTFILES} .)

.include <bsd.port.mk>
