; Never hide unsupported code when it is reachable through any kind of reference.
target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@callback_table = global ptr @assembly_target

declare void @register_callback(ptr)

define i32 @main() {
entry:
  %value = call i16 @assembly_target(i16 1)
  ret i32 0
}

define i32 @callback_entry() {
entry:
  call void @register_callback(ptr @assembly_target)
  ret i32 0
}

define i32 @indirect_entry() {
entry:
  %callee = load ptr, ptr @callback_table
  %value = call i16 %callee(i16 1)
  ret i32 0
}

define internal i16 @assembly_target(i16 %value) {
entry:
  %swapped = call i16 asm "rorw $$8, ${0:w}", "=r,0,~{dirflag},~{fpsr},~{flags}"(i16 %value)
  ret i16 %swapped
}
