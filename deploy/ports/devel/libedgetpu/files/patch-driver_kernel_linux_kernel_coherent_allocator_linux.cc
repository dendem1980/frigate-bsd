diff --git a/driver/kernel/linux/kernel_coherent_allocator_linux.cc b/driver/kernel/linux/kernel_coherent_allocator_linux.cc
index 159c6f7..d08fe9a 100644
--- driver/kernel/linux/kernel_coherent_allocator_linux.cc
+++ driver/kernel/linux/kernel_coherent_allocator_linux.cc
@@ -36,9 +36,16 @@ StatusOr<char *> KernelCoherentAllocatorLinux::Map(FileDescriptor fd,
                                                    size_t size_bytes,
                                                    uint64 dma_address) {
   // Map the memory range so as it can be accessed by user.
+#ifdef MAP_LOCKED
+#define LE_MAP_EXTRA_FLAGS MAP_LOCKED
+#else
+/* FreeBSD: no MAP_LOCKED (Linux-only advisory residency lock). DMA coherent
+   buffers are device memory; locking is not required for correctness. */
+#define LE_MAP_EXTRA_FLAGS 0
+#endif
   char *mem_base =
       static_cast<char *>(mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE,
-                               MAP_SHARED | MAP_LOCKED, fd, dma_address));
+                               MAP_SHARED | LE_MAP_EXTRA_FLAGS, fd, dma_address));
   if (mem_base == MAP_FAILED) {
     return FailedPreconditionError(
         StringPrintf("CoherentAllocator Could not mmap size %zu.", size_bytes));
