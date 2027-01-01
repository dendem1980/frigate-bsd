--- frigate/record/cleanup.py.orig
+++ frigate/record/cleanup.py
@@ -9,7 +9,7 @@
 from pathlib import Path
 from typing import Any
 
-from playhouse.sqlite_ext import SqliteExtDatabase
+from peewee import SqliteDatabase as SqliteExtDatabase
 
 from frigate.config import CameraConfig, FrigateConfig, RetainModeEnum
 from frigate.const import CACHE_DIR, CLIPS_DIR, MAX_WAL_SIZE, RECORD_DIR