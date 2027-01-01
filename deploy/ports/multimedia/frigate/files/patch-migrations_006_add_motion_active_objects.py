--- migrations/006_add_motion_active_objects.py.orig
+++ migrations/006_add_motion_active_objects.py
@@ -35,5 +35,5 @@
         motion=pw.IntegerField(null=True),
     )
     migrator.sql(
-        'CREATE INDEX "recordings_activity" ON "recordings" ("camera", "start_time" DESC, "regions")'
+        'CREATE INDEX "recordings_activity" ON "recordings" ("camera", "start_time" DESC)'
     )