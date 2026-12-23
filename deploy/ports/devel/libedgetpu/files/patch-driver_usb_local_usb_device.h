diff --git a/driver/usb/local_usb_device.h b/driver/usb/local_usb_device.h
index 761ed02..8378d69 100644
--- driver/usb/local_usb_device.h
+++ driver/usb/local_usb_device.h
@@ -31,7 +31,12 @@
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
 
 // TODO: upgrade this to allow the latest version of libusb to be used.
