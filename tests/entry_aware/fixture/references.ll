; Liveness follows all LLVM references, not just direct calls.
target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@initial_value = global i32 1234
@external_state = external global i32
@callback_state = global i32 0
@lifecycle_state = global i32 0
@lookup_table = constant { i32, [2 x ptr] } { i32 7, [2 x ptr] [ptr @indirect_target, ptr @initializer_only_target] }
@table_ptr = global ptr getelementptr ({ i32, [2 x ptr] }, ptr @lookup_table, i64 0, i32 1, i64 0)

; These are roots even though main does not reference them.
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @constructor_only, ptr null }]
@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @destructor_only, ptr null }]
@llvm.used = appending global [1 x ptr] [ptr @used_only], section "llvm.metadata"
@llvm.compiler.used = appending global [1 x ptr] [ptr @compiler_used_only], section "llvm.metadata"

; An address-taken function in a dead table is not an extra root.
@dead_table = global ptr @dead_table_target
@unused_external_state = external global i32

declare void @register_callback(ptr)
declare void @unused_external()

define i32 @main() {
entry:
  %table = load ptr, ptr @table_ptr
  %callee = load ptr, ptr %table
  %indirect = call i32 %callee()
  call void @register_callback(ptr @callback_target)
  %direct = call i32 @direct_target()
  %sum = add i32 %indirect, %direct
  ret i32 %sum
}

define internal i32 @direct_target() {
entry:
  %initial = load i32, ptr @initial_value
  %external = load i32, ptr @external_state
  %sum = add i32 %initial, %external
  ret i32 %sum
}

define internal i32 @indirect_target() {
entry:
  ret i32 1
}

define internal i32 @initializer_only_target() {
entry:
  ret i32 2
}

define internal void @callback_target() {
entry:
  store i32 3, ptr @callback_state
  ret void
}

define internal void @constructor_only() {
entry:
  store i32 4, ptr @lifecycle_state
  ret void
}

define internal void @destructor_only() {
entry:
  store i32 5, ptr @lifecycle_state
  ret void
}

define internal i32 @used_only() {
entry:
  ret i32 6
}

define internal i32 @compiler_used_only() {
entry:
  ret i32 7
}

define i16 @dead_table_target(i16 %value) {
entry:
  %swapped = call i16 asm "rorw $$8, ${0:w}", "=r,0,~{dirflag},~{fpsr},~{flags}"(i16 %value)
  ret i16 %swapped
}
