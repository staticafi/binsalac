target datalayout = "e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

declare ptr @aligned_alloc(i64, i64)
declare ptr @malloc(i64)
declare i32 @posix_memalign(ptr, i64, i64)
declare void @free(ptr)
declare void @llvm.assume(i1)

define i32 @main() {
  %slot = alloca ptr
  %p = call ptr @aligned_alloc(i64 64, i64 128)
  call void @llvm.assume(i1 true) [ "align"(ptr %p, i64 64) ]
  %q = call ptr @malloc(i64 128)
  %result = call i32 @posix_memalign(ptr %slot, i64 64, i64 128)
  call void @free(ptr %p)
  call void @free(ptr %q)
  ret i32 %result
}
