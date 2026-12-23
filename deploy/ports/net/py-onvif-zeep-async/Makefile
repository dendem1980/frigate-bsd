PORTNAME=	onvif-zeep-async
DISTVERSION=	4.0.4
CATEGORIES=	net python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Zeep async bindings for ONVIF (Python)
WWW=	https://pypi.org/project/onvif-zeep-async/

LICENSE=	Apache-2.0
LICENSE_FILE=	${WRKSRC}/LICENSE

MASTER_SITES=	https://files.pythonhosted.org/packages/05/14/2faeef207f138c5e97c187bb275449a4695f576a6f65071f9fd1301c82a4/:onvif
DISTFILES=	onvif_zeep_async-4.0.4-py3-none-any.whl

USES=	python

do-install:
	@${MKDIR} -p ${STAGEDIR}${PYTHON_SITELIBDIR}
	@cd ${STAGEDIR}${PYTHON_SITELIBDIR} && \
		${PYTHON_CMD} -m zipfile -e ${WRKSRC}/onvif_zeep_async-4.0.4-py3-none-any.whl .

.include <bsd.port.mk>
