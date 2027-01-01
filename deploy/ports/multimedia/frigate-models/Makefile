PORTNAME=	frigate-models
DISTVERSION=	20270101
CATEGORIES=	multimedia
MASTER_SITES=	LOCAL/dendem1980

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Prebuilt ONNX/TFLite models for Frigate 0.18 (detector, face, LPR)
WWW=		https://github.com/dendem1980/frigate-bsd

LICENSE=	AGPLv3 APACHE20 MIT
LICENSE_COMB=	multi
# Provenance (see pkg-descr): yolo11n_q8.onnx is an Ultralytics YOLO11 export
# (AGPL-3.0); PaddleOCR ONNX models are Apache-2.0; the YuNet facedet ONNX and
# Frigate landmark model are MIT. The YOLOv9 plate model and facenet.tflite
# are redistribution-ready exports of permissively licensed weights.

NO_BUILD=	yes
NO_ARCH=	yes
NO_WRKSUBDIR=	yes

# With NO_WRKSUBDIR the framework force-extracts into ${WRKSRC}
# (= ${WRKDIR}/${PKGNAME}) even for a flat distfile.
MODELSDIR=	${WRKSRC}

do-install:
	@${MKDIR} ${STAGEDIR}${PREFIX}/share/frigate-models
	@cd ${MODELSDIR} && \
		${INSTALL_DATA} yolo11n_q8.onnx labelmap.txt MANIFEST.sha256 \
			cpu_audio_model.onnx \
			${STAGEDIR}${PREFIX}/share/frigate-models/
	@cd ${MODELSDIR}/facedet && \
		${MKDIR} ${STAGEDIR}${PREFIX}/share/frigate-models/facedet && \
		${INSTALL_DATA} facedet.onnx facenet.tflite landmarkdet.yaml \
			${STAGEDIR}${PREFIX}/share/frigate-models/facedet/
	@cd ${MODELSDIR}/yolov9_license_plate && \
		${MKDIR} ${STAGEDIR}${PREFIX}/share/frigate-models/yolov9_license_plate && \
		${INSTALL_DATA} yolov9-256-license-plates.onnx \
			${STAGEDIR}${PREFIX}/share/frigate-models/yolov9_license_plate/
	@cd ${MODELSDIR}/paddleocr-onnx && \
		${MKDIR} ${STAGEDIR}${PREFIX}/share/frigate-models/paddleocr-onnx && \
		${INSTALL_DATA} detection_v5-small.onnx recognition_v4.onnx \
			classification.onnx ppocr_keys_v1.txt \
			${STAGEDIR}${PREFIX}/share/frigate-models/paddleocr-onnx/

.include <bsd.port.mk>
