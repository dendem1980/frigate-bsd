diff --git a/driver/usb/libusb_options.h b/driver/usb/libusb_options.h
index a1c70e9..bf482aa 100644
--- driver/usb/libusb_options.h
+++ driver/usb/libusb_options.h
@@ -19,7 +19,12 @@
 #if DARWINN_PORT_USE_EXTERNAL
 #include "libusb/libusb.h"
 #else  // !DARWINN_PORT_USE_EXTERNAL
+#ifdef __FreeBSD__
+/* FreeBSD base provides libusb 1.0 API directly (no -1.0 subdir) */
+#include <libusb.h>
+#else
 #include <libusb-1.0/libusb.h>
+#endif
 #endif  // DARWINN_PORT_USE_EXTERNAL
 
 namespace platforms {
