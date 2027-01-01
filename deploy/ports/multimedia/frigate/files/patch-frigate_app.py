--- frigate/app.py.orig
+++ frigate/app.py
@@ -13,7 +13,7 @@
 import psutil
 import uvicorn
 from peewee_migrate import Router
-from playhouse.sqlite_ext import SqliteExtDatabase
+from peewee import SqliteDatabase as SqliteExtDatabase
 
 from frigate.api.auth import hash_password
 from frigate.api.fastapi_app import create_fastapi_app