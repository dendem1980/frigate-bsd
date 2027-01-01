--- frigate/data_processing/common/face/model.py.orig
+++ frigate/data_processing/common/face/model.py
@@ -398,7 +398,7 @@
                 score = confidence
                 label = name
 
-        return label, max(0, round(score - blur_reduction, 2))
+        return label, float(max(0, round(score - blur_reduction, 2)))
 
 
 class ArcFaceRecognizer(FaceRecognizer):
@@ -507,4 +507,4 @@
                 score = confidence
                 label = name
 
-        return label, max(0, round(score - blur_reduction, 2))
+        return label, float(max(0, round(score - blur_reduction, 2)))
