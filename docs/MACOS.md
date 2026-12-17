# macOS arm64

`compileMachine(source, { target: "aarch64-macos", box: false })` prints an Apple arm64 Mach-O listing. The option string is `aarch64-macos`. There is no separate command-line flag.

This tree can assemble that listing and check the Mach-O file. It cannot run it. The commands under "On a Mac" are the ones that produce a program you can start.

## Emit the listing

From the repo root, on any machine with Node 22:

```
node --experimental-strip-types -e '
import { writeFileSync } from "node:fs";
import { compileMachine } from "./src/xae/hw/machine.ts";
const compiled = compileMachine("say 1 + 1\n", { box: false, target: "aarch64-macos" });
if (!compiled.ok) throw new Error(compiled.reason);
writeFileSync("prog.s", compiled.asm);
'
```

`say 1 + 1` is an integer program. It must not be linked with `src/xae/hw/heap.c`.

A program that uses text, a list, `null`, `vec`, `seal`, or `guard` does link that file. Emit it the same way, with your source in place of `say 1 + 1`, then use the heap link below.

Do not assemble `prog.s` with `aarch64-linux-gnu-gcc`. The listing is Mach-O: `__TEXT` sections, `@PAGE` / `@PAGEOFF` relocations, and an underscore on every global symbol.

## On a Mac

Integer program:

```
clang -arch arm64 -o prog prog.s
codesign -s - prog
./prog
```

`say 1 + 1` prints `2`.

Text, lists, `null`, vectors, records, or `guard`:

```
clang -arch arm64 -o prog prog.s src/xae/hw/heap.c
codesign -s - prog
./prog
```

`heap.c` is ordinary C. Apple clang compiles `xaert_say` to the symbol `_xaert_say`, which is the spelling the listing calls. `%ld` is a 64-bit `long` on Apple arm64. `printf`, `exit`, `malloc`, and `free` come from libSystem. Do not pass `-static`. macOS has no static libSystem. The heap ceiling is one quarter of `hw.memsize`. It is not a fixed buffer.

Host permits, including the value heap (`examples/hw/access.xae`):

```
node --experimental-strip-types -e '
import { readFileSync, writeFileSync } from "node:fs";
import { compileMachine } from "./src/xae/hw/machine.ts";
const source = readFileSync("examples/hw/access.xae", "utf8").split("\n").filter((line) => !line.startsWith("#")).join("\n");
const compiled = compileMachine(source, { box: false, target: "aarch64-macos" });
if (!compiled.ok) throw new Error(compiled.reason);
writeFileSync("prog.s", compiled.asm);
'
clang -arch arm64 -o prog prog.s src/xae/hw/heap.c
codesign -s - prog
./prog
```

The printout is `1`, `1`, `1`, `5`, `0`, `1`, `0`, `6`. This Linux tree can assemble the listing and run the same source on x86-64 and under QEMU. It cannot run `codesign` or start an Apple process.

Check the file you just linked:

```
otool -hv prog
otool -tv prog | head
codesign -dv --verbose=2 prog
```

`otool -hv` shows `MH_MAGIC_64`, `ARM64`, and `EXECUTE`. `otool -tv` shows `_main`. For an integer `say`, the disassembly contains `bl _printf` and, just above it, `str x0, [sp]`. A heap program also contains `bl _xaert_say`.

## Ad-hoc signature

Apple Silicon kills an unsigned executable before `main` (`SIGKILL`, status 137). `codesign -s - prog` writes an ad-hoc signature: the identity `-` means "no identity", a hash of this file, no Apple ID, and no notarization. That is enough for the Mac you just linked on to run the binary. It does not make Gatekeeper open a copy you downloaded.

Recent Xcode `clang` already ad-hoc signs an arm64 executable. `codesign -dv --verbose=2 prog` then prints `Signature=adhoc` and `flags=0x2(adhoc)`. If it says the code object is not signed, or `./prog` is killed, run `codesign -s - prog` and start it again. Sign again after every relink. The signature covers the bytes.

## What this Linux tree checks

`clang` 18 and `ld64.lld` from LLVM 18 can build a Mach-O here. They cannot execute it.

```
clang --target=arm64-apple-macosx14.0.0 -c prog.s -o prog.o
llvm-readobj --file-headers prog.o
llvm-objdump -d --macho prog.o
ld64.lld -arch arm64 -platform_version macos 14.0.0 14.0.0 -o prog prog.o -e _main -undefined dynamic_lookup
llvm-objdump --macho --private-headers prog
```

On Ubuntu those binaries are `llvm-readobj-18`, `llvm-objdump-18`, and `/usr/lib/llvm-18/bin/ld64.lld`.

`llvm-readobj --file-headers` on `prog.o` reports `Format: Mach-O arm64`, `Magic: Magic64`, `CpuType: Arm64`, and `FileType: Relocatable`. The linked file reports `FileType: Executable`. `--private-headers` contains `LC_MAIN` and `LC_CODE_SIGNATURE`. `ld64.lld` writes that signature for arm64 by default (`-adhoc_codesign`). It is a structure check, not a run.

`-undefined dynamic_lookup` is only for this Linux link. This machine has no libSystem, so `_printf` and `_exit` would otherwise be undefined. On a Mac, use the `clang -arch arm64` commands above and do not pass `-undefined dynamic_lookup`.

## ABI

The listing follows the Apple arm64 rules that differ from the Linux AArch64 listing.

- `x18` is reserved for the platform. The listing does not read or write it. Do not add it.
- The stack is 16-byte aligned at each call. The prologue is `stp x29, x30, [sp, #-16]!`. Every `sub sp, sp, #N` uses a multiple of 16.
- Variadic arguments go on the stack. The fixed arguments stay in registers. An integer `say` is `_printf` with the format in `x0` and the number stored by `str x0, [sp]` after `sub sp, sp, #16`. Linux AArch64 passes that number in `x1`. Do not copy that `mov x1, x0` into this listing.
- Global symbols have a leading underscore. `main` is `_main`. `exit` from libSystem is `_exit` (C `exit`, which flushes). The C function `_exit` would be `__exit`; the listing does not call that. `printf` is `_printf`, `malloc` is `_malloc`, `free` is `_free`. An Xae function `add` is `_xae_add`. A foreign C function `add1` is `_add1`.
