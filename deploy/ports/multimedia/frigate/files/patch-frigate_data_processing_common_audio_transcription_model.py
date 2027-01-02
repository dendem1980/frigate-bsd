--- frigate/data_processing/common/audio_transcription/model.py.orig
+++ frigate/data_processing/common/audio_transcription/model.py
@@ -3,8 +3,6 @@
 import logging
 import os
 
-import sherpa_onnx
-
 from frigate.comms.inter_process import InterProcessRequestor
 from frigate.const import MODEL_CACHE_DIR
 from frigate.data_processing.types import AudioTranscriptionModel
@@ -21,6 +19,9 @@
     ):
         self.model: AudioTranscriptionModel = None
         self.requestor = InterProcessRequestor()
+        # sherpa-onnx is optional: only the non-whisper model path uses it
+        if model_size != "large":
+            import sherpa_onnx
 
         if model_size == "large":
             # use the Whisper download function instead of our own
