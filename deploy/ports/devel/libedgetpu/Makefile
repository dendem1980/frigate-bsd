PORTNAME=	libedgetpu
DISTVERSION=	2.16.1
CATEGORIES=	devel
MASTER_SITES=	https://github.com/google-coral/libedgetpu/archive/:le \
		https://github.com/dendem1980/libedgetpu-freebsd/releases/download/v${DISTVERSION}/:tf
DISTFILES=	e35aed18fea2e2d25d98352e5a5bd357c170bd4d.tar.gz:le \
		tensorflow-lite-${DISTVERSION}-src.tar.gz:tf
EXTRACT_ONLY=	e35aed18fea2e2d25d98352e5a5bd357c170bd4d.tar.gz

MAINTAINER=	ports@FreeBSD.org
COMMENT=	User-space driver library for Google Coral EdgeTPU devices
WWW=		https://coral.ai/docs/edgetpu/

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/LICENSE

# The second distfile is a subset of the OFFICIAL TensorFlow v2.16.1 source
# archive (only tensorflow/lite/**), re-packed as-is.  libedgetpu needs the
# TFLite C/C++ API headers plus three TF translation units (util.cc,
# array.cc, core/c/common.cc).  util.cc instantiates TfLiteArrayDeleter
# (defined in array.cc), so array.cc is compiled in as well: libedgetpu
# must be self-contained w.r.t. TFLite symbols, because Python's
# interpreter loads it via dlopen/RTLD_LOCAL and the TFLite runtime
# symbols are not visible in that scope.  Derivation and the SHA256 of the official archive are
# documented in the project README:
# https://github.com/dendem1980/libedgetpu-freebsd
#
# Upstream pins TF 2.16.1 ("Add support for TF 2.16.1", google-coral/libedgetpu
# commit e35aed18).  The vendored schema_generated.h in the TF tree was
# generated with flatbuffers 23.5.26; it is regenerated with the system flatc
# in post-extract so it matches the linked flatbuffers runtime.

LIB_DEPENDS=	libflatbuffers.so:devel/flatbuffers \
		libabsl_hash.so:devel/abseil

# libusb is provided by the FreeBSD base system (/usr/include/libusb.h,
# /usr/lib/libusb.so.3); no port dependency required.

BUILD_DEPENDS=	flatc:devel/flatbuffers \
		bash:shells/bash

USES=		compiler:c++17-lang gmake python:build

# The GitHub commit archive extracts to libedgetpu-<full-sha>/ (no modern
# tags upstream); the framework default (PORTNAME-DISTVERSION) does not
# match, so pin it explicitly.
WRKSRC=		${WRKDIR}/libedgetpu-e35aed18fea2e2d25d98352e5a5bd357c170bd4d

# Root of the extracted TensorFlow tree for the includes: the subset tarball
# has tensorflow/lite/** at its top level, so it is extracted into WRKDIR and
# TFROOT is WRKDIR itself (the upstream Makefile uses $(TFROOT) as the include
# root and references $(TFROOT)/tensorflow/lite/util.cc etc.).
TFROOT=		${WRKDIR}

post-extract:
	@cd ${WRKDIR} && ${TAR} -xf ${DISTDIR}/tensorflow-lite-${DISTVERSION}-src.tar.gz
	@cd ${WRKDIR}/tensorflow/lite/schema && \
		${LOCALBASE}/bin/flatc --cpp --gen-object-api -o . schema.fbs

post-patch:
	@${CP} ${FILESDIR}/firmware_gen.py ${WRKSRC}/makefile_build/firmware_gen.py

do-build:
	@cd ${WRKSRC}/makefile_build && ${SETENV} ${MAKE_ENV} \
		${GMAKE} -j${MAKE_JOBS_NUMBER} libedgetpu \
		CC=${CC} CXX=${CXX} \
		FLATC=${LOCALBASE}/bin/flatc \
		PYTHON=${PYTHON_CMD} \
		TFROOT=${TFROOT} \
		BUILDDIR=${WRKDIR}/out

do-install:
	${INSTALL_LIB} ${WRKDIR}/out/direct/k8/libedgetpu.so.1.0 \
		${STAGEDIR}${PREFIX}/lib
	@cd ${STAGEDIR}${PREFIX}/lib && \
		${LN} -sf libedgetpu.so.1.0 libedgetpu.so.1
	${MKDIR} ${STAGEDIR}${PREFIX}/include
	${INSTALL_DATA} ${WRKSRC}/tflite/public/edgetpu.h \
		${STAGEDIR}${PREFIX}/include
	${INSTALL_DATA} ${WRKSRC}/tflite/public/edgetpu_c.h \
		${STAGEDIR}${PREFIX}/include

do-test:
	@${FILE} ${WRKDIR}/out/direct/k8/libedgetpu.so.1.0 | \
		grep -Eq "shared (library|object)"
	@nm -D ${WRKDIR}/out/direct/k8/libedgetpu.so.1.0 | \
		grep -q "edgetpu"
	@nm -D -u ${WRKDIR}/out/direct/k8/libedgetpu.so.1.0 | \
		grep -q "_ZN6tflite" && \
		{ echo "ERROR: undefined TFLite symbols (libedgetpu must be self-contained)"; exit 1; } || \
		true

.include <bsd.port.mk>