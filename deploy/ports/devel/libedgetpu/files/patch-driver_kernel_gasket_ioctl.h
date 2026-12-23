diff --git a/driver/kernel/gasket_ioctl.h b/driver/kernel/gasket_ioctl.h
index c9fe09a..16d8d19 100644
--- driver/kernel/gasket_ioctl.h
+++ driver/kernel/gasket_ioctl.h
@@ -21,6 +21,11 @@
 
 #ifdef _WIN32
 #include "driver/kernel/windows/windows_gasket_ioctl.inc"
+#elif defined(__FreeBSD__)
+/* FreeBSD: ioctl macros from base sys/ioctl.h, stdint for uintN_t */
+#include <sys/ioctl.h>
+#include <sys/types.h>
+#include <stdint.h>
 #else  // #ifdef _WIN32
 #include <linux/ioctl.h>
 #include <linux/types.h>
