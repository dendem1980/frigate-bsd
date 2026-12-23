PORTNAME=	transformers
DISTVERSION=	5.27.1
CATEGORIES=	python
MASTER_SITES=	https://files.pythonhosted.org/packages/07/b3/ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12/
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	${PORTNAME}-${DISTVERSION}-py3-none-any
EXTRACT_SUFX=	.whl

MAINTAINER=	ports@FreeBSD.org
COMMENT=	State-of-the-art Machine Learning for PyTorch, TensorFlow, and JAX
WWW=		https://github.com/huggingface/transformers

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
