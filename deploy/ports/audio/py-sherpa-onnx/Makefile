PORTNAME=	sherpa-onnx
DISTVERSION=	2.0.4
CATEGORIES=	audio python
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Offline speech recognition, TTS and keyword spotting toolkit (Python bindings)
WWW=		https://github.com/k2-fsa/sherpa-onnx

LICENSE=	APACHE20
LICENSE_FILE=	${WRKSRC}/LICENSE

BUILD_DEPENDS=	cmake:devel/cmake-core \
		${PYTHON_PKGNAMEPREFIX}onnxruntime>=1.32.0:misc/py-onnxruntime@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}setuptools>=63.1.0:devel/py-setuptools@${PY_FLAVOR} \
		${PYTHON_PKGNAMEPREFIX}wheel>=0:devel/py-wheel@${PY_FLAVOR}
RUN_DEPENDS=	${PYTHON_PKGNAMEPREFIX}numpy>=0:math/py-numpy@${PY_FLAVOR}

USES=		compiler:c++17-lang python

ORT_VERSION=	1.32.0

# Main source tarball plus ONNX Runtime headers. The ORT release tarball is
# used for its flat include/ layout ONLY (the Linux libonnxruntime.so inside
# it is ignored); linking is done against the FreeBSD libonnxruntime.so
# installed by misc/py-onnxruntime.
#
# The FetchContent dependencies below are pinned upstream in
# sherpa-onnx/cmake/*.cmake with SHA256 hashes; they are pre-fetched here as
# distfiles and wired in via FETCHCONTENT_SOURCE_DIR_* so the build needs no
# network access at configure time.
MASTER_SITES=	https://github.com/k2-fsa/sherpa-onnx/archive/refs/tags/:sherpa \
		https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/:ort \
		https://github.com/pybind/pybind11/archive/refs/tags/:pybind11 \
		https://gitlab.com/libeigen/eigen/-/archive/5.0.1/:eigen \
		https://github.com/chriskohlhoff/asio/archive/refs/tags/:asio \
		https://github.com/zaphoyd/websocketpp/archive/:websocketpp \
		https://github.com/nlohmann/json/archive/refs/tags/:json \
		https://github.com/k2-fsa/kaldifst/archive/refs/tags/:kaldifst \
		https://github.com/csukuangfj/openfst/archive/refs/tags/:openfst \
		https://github.com/csukuangfj/hclust-cpp/archive/refs/tags/:hclust \
		https://github.com/k2-fsa/kaldi-decoder/archive/refs/tags/:kaldidecoder \
		https://github.com/mborgerding/kissfft/archive/:kissfft \
		https://github.com/csukuangfj/kaldi_native_io/archive/refs/tags/:knativeio \
		https://github.com/csukuangfj/kaldi-hmm-gmm/archive/refs/tags/:khmmgmm \
		https://github.com/csukuangfj/kaldi-native-fbank/archive/refs/tags/:knativefbank \
		https://github.com/pkufool/simple-sentencepiece/archive/refs/tags/:simplesp \
		https://github.com/JuliaStrings/utf8proc/archive/refs/tags/:utf8proc

DISTFILES=	v${DISTVERSION}.tar.gz:sherpa \
		onnxruntime-linux-x64-${ORT_VERSION}.tgz:ort \
		v3.0.0.tar.gz:pybind11 \
		eigen-5.0.1.tar.gz:eigen \
		asio-1-24-0.tar.gz:asio \
		b9aeec6eaf3d5610503439b4fae3581d9aff08e8.zip:websocketpp \
		v3.12.0.tar.gz:json \
		v1.9.2.tar.gz:kaldifst \
		v1.8.5-2026-11-21.tar.gz:openfst \
		2026-02-25.tar.gz:hclust \
		v0.6.5.tar.gz:kaldidecoder \
		febd4caeed32e33ad8b2e0bb5ea77542c40f18ec.zip:kissfft \
		v1.23.2.tar.gz:knativeio \
		v1.4.0.tar.gz:khmmgmm \
		v1.24.0.tar.gz:knativefbank \
		v0.7.tar.gz:simplesp \
		v2.12.0.tar.gz:utf8proc

# Only the main tarball is auto-extracted into WRKSRC; the dependency
# tarballs are extracted manually in post-extract.
EXTRACT_ONLY=	v${DISTVERSION}.tar.gz

post-extract:
	@cd ${WRKDIR} && mkdir -p deps
	@for spec in \
		"pybind11:v3.0.0.tar.gz" \
		"eigen:eigen-5.0.1.tar.gz" \
		"asio:asio-1-24-0.tar.gz" \
		"websocketpp:b9aeec6eaf3d5610503439b4fae3581d9aff08e8.zip" \
		"json:v3.12.0.tar.gz" \
		"kaldifst:v1.9.2.tar.gz" \
		"openfst:v1.8.5-2026-11-21.tar.gz" \
		"hclust_cpp:2026-02-25.tar.gz" \
		"kaldi_decoder:v0.6.5.tar.gz" \
		"kissfft:febd4caeed32e33ad8b2e0bb5ea77542c40f18ec.zip" \
		"kaldi_native_io:v1.23.2.tar.gz" \
		"kaldi_hmm_gmm:v1.4.0.tar.gz" \
		"kaldi_native_fbank:v1.24.0.tar.gz" \
		"simple-sentencepiece:v0.7.tar.gz" \
		"utf8proc:v2.12.0.tar.gz" ; do \
		name=$${spec%%:*} ; file=$${spec#*:} ; \
		mkdir -p ${WRKDIR}/deps/$$name ; \
		${TAR} -xf ${DISTDIR}/$$file -C ${WRKDIR}/deps/$$name --strip-components=1 ; \
	done
	@cd ${WRKDIR} && ${TAR} -xf ${DISTDIR}/onnxruntime-linux-x64-${ORT_VERSION}.tgz
	@mv ${WRKDIR}/onnxruntime-linux-x64-${ORT_VERSION}/include ${WRKDIR}/ort-include
	@rm -rf ${WRKDIR}/onnxruntime-linux-x64-${ORT_VERSION}

pre-build:
	@mkdir -p ${WRKDIR}/ort-lib
	@ln -sf ${PYTHON_SITELIBDIR}/onnxruntime/capi/libonnxruntime.so.${ORT_VERSION} \
		${WRKDIR}/ort-lib/libonnxruntime.so.${ORT_VERSION}
	@ln -sf libonnxruntime.so.${ORT_VERSION} ${WRKDIR}/ort-lib/libonnxruntime.so.1
	@ln -sf libonnxruntime.so.1 ${WRKDIR}/ort-lib/libonnxruntime.so

FC_FLAGS=	-DFETCHCONTENT_SOURCE_DIR_PYBIND11=${WRKDIR}/deps/pybind11 \
		-DFETCHCONTENT_SOURCE_DIR_EIGEN=${WRKDIR}/deps/eigen \
		-DFETCHCONTENT_SOURCE_DIR_ASIO=${WRKDIR}/deps/asio \
		-DFETCHCONTENT_SOURCE_DIR_WEBSOCKETPP=${WRKDIR}/deps/websocketpp \
		-DFETCHCONTENT_SOURCE_DIR_JSON=${WRKDIR}/deps/json \
		-DFETCHCONTENT_SOURCE_DIR_KALDIFST=${WRKDIR}/deps/kaldifst \
		-DFETCHCONTENT_SOURCE_DIR_OPENFST=${WRKDIR}/deps/openfst \
		-DFETCHCONTENT_SOURCE_DIR_HCLUST_CPP=${WRKDIR}/deps/hclust_cpp \
		-DFETCHCONTENT_SOURCE_DIR_KALDI_DECODER=${WRKDIR}/deps/kaldi_decoder \
		-DFETCHCONTENT_SOURCE_DIR_KISSFFT=${WRKDIR}/deps/kissfft \
		-DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_IO=${WRKDIR}/deps/kaldi_native_io \
		-DFETCHCONTENT_SOURCE_DIR_KALDI_HMM_GMM=${WRKDIR}/deps/kaldi_hmm_gmm \
		-DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_FBANK=${WRKDIR}/deps/kaldi_native_fbank \
		-DFETCHCONTENT_SOURCE_DIR_SIMPLE-SENTENCEPIECE=${WRKDIR}/deps/simple-sentencepiece \
		-DFETCHCONTENT_SOURCE_DIR_UTF8PROC=${WRKDIR}/deps/utf8proc

do-build:
	@cd ${WRKSRC} && ${SETENV} ${MAKE_ENV} \
		SHERPA_ONNXRUNTIME_INCLUDE_DIR=${WRKDIR}/ort-include \
		SHERPA_ONNXRUNTIME_LIB_DIR=${WRKDIR}/ort-lib \
		SHERPA_ONNX_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DSHERPA_ONNX_ENABLE_BINARY=OFF -DSHERPA_ONNX_ENABLE_TESTS=OFF ${FC_FLAGS}" \
		SHERPA_ONNX_MAKE_ARGS="-j${MAKE_JOBS_NUMBER}" \
		CMAKE_BUILD_PARALLEL_LEVEL=${MAKE_JOBS_NUMBER} \
		${PYTHON_CMD} setup.py bdist_wheel

# Install the wheel contents wheel-style into site-packages (sherpa_onnx/lib
# bundles the native libs; RUNPATH $ORIGIN/sherpa_onnx/lib resolves them).
# The bundled copy of libonnxruntime is deduplicated to symlinks and stripped.
do-install:
	@${MKDIR} -p ${STAGEDIR}${PYTHONPREFIX_SITELIBDIR}
	@cd ${STAGEDIR}${PYTHONPREFIX_SITELIBDIR} && \
		${PYTHON_CMD} -m zipfile -e ${WRKSRC}/dist/sherpa_onnx-*.whl .
	@cd ${STAGEDIR}${PYTHONPREFIX_SITELIBDIR}/sherpa_onnx/lib && \
		rm -f libonnxruntime.so libonnxruntime.so.1 && \
		ln -s libonnxruntime.so.${ORT_VERSION} libonnxruntime.so.1 && \
		ln -s libonnxruntime.so.1 libonnxruntime.so
	@${STRIP_CMD} ${STAGEDIR}${PYTHONPREFIX_SITELIBDIR}/sherpa_onnx/lib/libonnxruntime.so.${ORT_VERSION}

do-test:
	cd ${WRKSRC} && ${PYTHON_CMD} -c "import sys; sys.path.insert(0, '${STAGEDIR}${PYTHONPREFIX_SITELIBDIR}'); import sherpa_onnx; print('sherpa_onnx', sherpa_onnx.__version__, 'OK')"

.include <bsd.port.mk>
