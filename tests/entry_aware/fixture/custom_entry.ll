; --entry must control pruning as well as the final Sala entry index.
target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @main() {
entry:
  call void asm sideeffect "", ""()
  ret i32 0
}

; Even an otherwise unreferenced internal function can be selected as the root.
define internal i32 @start() {
entry:
  %value = call i32 @helper()
  ret i32 %value
}

define internal i32 @helper() {
entry:
  ret i32 17
}
