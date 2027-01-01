--- frigate/data_processing/types.py.orig
+++ frigate/data_processing/types.py
@@ -6,7 +6,10 @@
 from multiprocessing.managers import DictProxy, SyncManager, ValueProxy
 from typing import Any
 
-import sherpa_onnx
+try:
+    import sherpa_onnx
+except ImportError:
+    sherpa_onnx = None
 
 from frigate.data_processing.real_time.whisper_online import FasterWhisperASR
 
@@ -66,4 +69,7 @@
     tracked_object = "tracked_object"
 
 
-AudioTranscriptionModel = FasterWhisperASR | sherpa_onnx.OnlineRecognizer | None
+if sherpa_onnx is not None:
+    AudioTranscriptionModel = FasterWhisperASR | sherpa_onnx.OnlineRecognizer | None
+else:
+    AudioTranscriptionModel = FasterWhisperASR | None
