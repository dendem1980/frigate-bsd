--- frigate/util/config.py.orig
+++ frigate/util/config.py
@@ -46,12 +46,16 @@
     if (
         path == "default"
         or not is_valid_ffmpeg_path(path)
         or (not path.startswith("/") and path not in INCLUDED_FFMPEG_VERSIONS)
     ):
         version = DEFAULT_FFMPEG_VERSION
     elif path in INCLUDED_FFMPEG_VERSIONS:
         version = path
     else:
         return f"{path}/bin/{binary}"
 
-    return f"/usr/lib/ffmpeg/{version}/bin/{binary}"
+    if not version:
+        # Native (non-docker) install: no bundled ffmpeg tree, fall back to
+        # the system binary on PATH (mirrors frigate/util/media.py).
+        return shutil.which(binary) or binary
+    return f"/usr/lib/ffmpeg/{version}/bin/{binary}"