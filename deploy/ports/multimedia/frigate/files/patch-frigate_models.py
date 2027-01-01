--- frigate/models.py.orig
+++ frigate/models.py
@@ -10,7 +10,7 @@
     Model,
     TextField,
 )
-from playhouse.sqlite_ext import JSONField
+from peewee import JSONField
 
 
 class Event(Model):