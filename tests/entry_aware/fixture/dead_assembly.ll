; Unused definitions from preprocessed headers must not block translation.
target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@dead_table = global ptr @unused_assembly
@unused_external_state = external global i32

declare void @unused_external()
declare i32 @external_entry()

define i32 @main() {
entry:
  %value = call i32 @live_function()
  ret i32 %value
}

define i32 @live_function() {
entry:
  ret i32 42
}

define i16 @unused_assembly(i16 %value) {
entry:
  %swapped = call i16 asm "rorw $$8, ${0:w}", "=r,0,~{dirflag},~{fpsr},~{flags}"(i16 %value)
  ret i16 %swapped
}

; A use-empty-only cleanup cannot remove this unreachable recursive component.
define void @dead_cycle_a() {
entry:
  call void @dead_cycle_b()
  ret void
}

define void @dead_cycle_b() {
entry:
  call void @dead_cycle_a()
  %ignored = call i16 @unused_assembly(i16 1)
  ret void
}
