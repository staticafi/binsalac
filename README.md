# **salac**

**Salac** is a compiler from **LLVM** bitcode to **sala** program.

## **Entry-aware translation**

`llvm2sala --entry <name>` selects the program entry before Sala translation
(default: `main`). The entry must have a definition in the LLVM module; it may
have internal linkage.

The module is treated as a complete program, not a library with exported symbols.
LLVM internalization and global dead-code elimination remove functions and globals
that are not needed by the selected entry or LLVM's special roots. References
through function pointers, callback arguments, global initializers, constructor /
destructor tables, and `llvm.used` / `llvm.compiler.used` are preserved. Symbols
looked up only by name by external code are not additional roots.

Unsupported instructions in removed functions no longer block translation.
Unsupported instructions in retained functions still produce an error; this does
not add assembly support or change how initializers are executed.

## **Dependencies**

**libsala**
**libllvmutl**
**LLVM** framework

