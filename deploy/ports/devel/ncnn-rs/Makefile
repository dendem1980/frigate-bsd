PORTNAME=	ncnn-rs
DISTVERSION=	0.1.0
CATEGORIES=	devel python

MAINTAINER=	dendem1980@gmail.com
COMMENT=	Rust ncnn object detector backend for Frigate (Python bridge)
WWW=		https://github.com/dendem1980/ncnn-rs

LICENSE=	MIT

LIB_DEPENDS=	libncnn.so:misc/ncnn

# The bridge links the system interpreter (abi3-py312 -> libpython3.12.so);
# the shared ncnn carries its own Vulkan/GLSLang runtime dependencies.
RUN_DEPENDS=	${PYTHON_VERSION}:lang/python${PYTHON_VER:C/.//}

USES=		cargo python compiler:c++17-lang
USE_GITHUB=	yes
GH_ACCOUNT=	dendem1980
GH_PROJECT=	ncnn-rs
# Pinned to the system-ncnn branch: build.rs links against the shared
# system libncnn instead of a private static ncnn + glslang stack.
GH_TAGNAME=	9f0ca28f2cc358676acd1ff809073e4df6dec03d

# Build only the PyO3 bridge crate (release profile is added by cargo.mk).
CARGO_BUILD_ARGS+=	-p frigate-ncnn-py

# ncnn-sys build.rs reads NCNN_ROOT from the environment. The repo's
# .cargo/config.toml points NCNN_ROOT at a private static-build prefix
# with force = false, so the exported value below takes precedence.
# PYO3_PYTHON pins the interpreter the abi3-py312 bridge is built against.
CARGO_ENV+=	NCNN_ROOT=${LOCALBASE}
CARGO_ENV+=	PYO3_PYTHON=${PYTHON_CMD}

# cargo install has nothing to install: the deliverable is a cdylib,
# staged manually below.
CARGO_INSTALL=	no

PLIST_FILES=	${PYTHON_SITELIBDIR}/frigate_ncnn_py.abi3.so

do-install:
	@${MKDIR} ${STAGEDIR}${PYTHON_SITELIBDIR}
	${INSTALL_LIB} ${CARGO_TARGET_DIR}/release/libfrigate_ncnn_py.so \
		${STAGEDIR}${PYTHON_SITELIBDIR}/frigate_ncnn_py.abi3.so

.include <bsd.port.mk>