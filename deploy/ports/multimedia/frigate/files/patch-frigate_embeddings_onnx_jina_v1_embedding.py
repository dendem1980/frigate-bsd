FreeBSD/kit patch: semantic search (jinav1) without transformers AutoFeatureExtractor.

transformers 5.x (the only version in FreeBSD pkg repos, 5.27.0) made
AutoFeatureExtractor audio-only and has no native jina_clip support, so
JinaV1VisionEmbedding cannot preprocess thumbnails anymore. Replace the
feature-extractor call with a manual CLIP-style numpy preprocessing that
matches preprocessor_config.json of jinaai/jina-clip-v1:
  resize shortest edge to 224 (bicubic) -> center crop 224x224 -> /255 ->
  normalize with CLIP mean/std -> CHW float32.

ONNX interface (verified): pixel_values (batch, 3, 224, 224) float32 ->
image_embeds (batch, 768).

--- a/frigate/embeddings/onnx/jina_v1_embedding.py
+++ b/frigate/embeddings/onnx/jina_v1_embedding.py
@@ -1,12 +1,14 @@
 """JinaV1 Embeddings."""
 
 import logging
 import os
 import threading
 import warnings
 
-from transformers import AutoFeatureExtractor, AutoTokenizer
+import numpy as np
+from PIL import Image
+from transformers import AutoTokenizer
 from transformers.utils.logging import disable_progress_bar
 
 from frigate.comms.inter_process import InterProcessRequestor
@@ -174,9 +176,6 @@
         if self.runner is None:
             if self.downloader:
                 self.downloader.wait_for_download()
 
-            self.feature_extractor = AutoFeatureExtractor.from_pretrained(
-                f"{MODEL_CACHE_DIR}/{self.model_name}",
-            )
-
             self.runner = get_optimized_runner(
                 os.path.join(self.download_path, self.model_file),
                 self.device,
@@ -184,11 +183,36 @@
             )
 
+    # CLIP mean/std from jinaai/jina-clip-v1 preprocessor_config.json
+    _CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
+    _CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
+
+    def _clip_preprocess(self, image: Image.Image) -> np.ndarray:
+        """resize shortest edge to 224 (bicubic), center crop, normalize."""
+        image = image.convert("RGB")
+        width, height = image.size
+        scale = 224 / min(width, height)
+        image = image.resize(
+            (round(width * scale), round(height * scale)), Image.Resampling.BICUBIC
+        )
+        left = (image.width - 224) // 2
+        top = (image.height - 224) // 2
+        image = image.crop((left, top, left + 224, top + 224))
+        arr = np.asarray(image, dtype=np.float32) / 255.0
+        arr = (arr - self._CLIP_MEAN) / self._CLIP_STD
+        return np.transpose(arr, (2, 0, 1)).astype(np.float32)
+
     def _preprocess_inputs(self, raw_inputs):
         with self._lock:
             processed_images = [self._process_image(img) for img in raw_inputs]
             return [
-                self.feature_extractor(images=image, return_tensors="np")
+                {"pixel_values": self._clip_preprocess(image)[np.newaxis, ...]}
                 for image in processed_images
             ]