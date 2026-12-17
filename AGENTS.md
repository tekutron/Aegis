# Working on Xae

Xae (pronounced "zay") is the language. The source lives in `src/xae`. The display name used by the studio is `APP_NAME` in `src/routes/__root.tsx`, and the same word is `title` in `src/lib/og/site.json`.

## Build and test

Node 22 is the toolchain. Typecheck and the suite:

```
./node_modules/.bin/tsc --noEmit
npm test
```

`npm test` runs the script tests and `src/xae/*.test.ts`. That includes the hardware suite (x86-64 and AArch64 under QEMU) and `src/xae/examples.test.ts`, which runs every program in `examples/`. A documented example that no longer compiles or no longer prints its `.out` file fails here.

Native host tools used by those tests: `gcc`, `aarch64-linux-gnu-gcc`, `qemu-aarch64-static`. Benchmarks also want `rustc`, `go`, and `hyperfine`.

```
node --experimental-strip-types bench/compile.mjs
bash bench/run.sh
```

`bench/compile.mjs` writes assembly for `bench/*.xae` with the predictor on. `N` is read at runtime through `extern fn readn()`.

## Run a program

The full language, in process:

```
node --experimental-strip-types -e '
import { executeJs } from "./src/xae/jsrun.ts";
const r = executeJs("say 1 + 1\n", []);
console.log(r.ok, r.lines);
'
```

The native subset:

```
node --experimental-strip-types -e '
import { compileMachine, reference } from "./src/xae/hw/machine.ts";
const src = "say 1 + 1\n";
console.log(reference(src));
console.log(compileMachine(src, { box: false, target: "x64" }).ok);
'
```

`compileMachine` targets:

| `target` | What you get |
| --- | --- |
| omitted or `"x64"` | x86-64 System V assembly. `gcc` assembles it. |
| `"arm64"` | Linux AArch64 assembly. `aarch64-linux-gnu-gcc -static`, then `qemu-aarch64-static`. |
| `"aarch64-macos"` | Apple arm64 Mach-O assembly. That string is the `--target aarch64-macos` name. There is no separate command-line flag. Assemble, link, and ad-hoc sign it with the commands in `docs/MACOS.md`. |
| `"ptx"` | PTX text for sm_75. Nothing here loads it onto a GPU. `runKernel` runs the same instruction list on the CPU. |
| `"metal"` | Metal Shading Language for an integer function, plus the inference kernels in `src/xae/hw/infer.metal`. No Metal device is linked into Node, so `runKernel` runs the CPU kernels. The Mac build is in `docs/MACOS_GPU.md`. |

`box` defaults to on. `box: false` skips the predictor and emits the ordinary program. There is no command-line `--target` flag. Pass `target: "aarch64-macos"` to `compileMachine`.

Link a program that uses text, vectors, records, or `guard` with `src/xae/hw/heap.c`. An integer-only program must not refer to `xaert_` and links without that file.

## Repo map

| Path | Role |
| --- | --- |
| `src/xae/lexer.ts`, `parser.ts` | The language grammar |
| `src/xae/compile.ts`, `vm.ts`, `jsrun.ts` | The full-language compiler and interpreters |
| `src/xae/stdlib.ts` | Builtins such as `len`, `range`, math, tensors |
| `src/xae/hw/` | Native subset: instruction list, x86-64, Linux AArch64, macOS arm64 Mach-O, PTX, heap |
| `src/xae/hw/machine.ts` | `compileMachine`, `reference`, `runKernel`, `cHeader` |
| `docs/REFERENCE.md` | What a program may say |
| `docs/LAYER0.md`, `docs/LAYER1.md` | Save points for the native machine and the values on it |
| `docs/MACOS.md` | The Mac commands for the arm64 Mach-O listing |
| `docs/MACOS_GPU.md` | The Mac commands for the Metal kernels, and what this tree did not run |
| `examples/` | Programs the suite executes |
| `bench/` | The cross-language timings |

## Conventions

- New branches match `cursor/<name>-8c47`, lowercase.
- Update `docs/REFERENCE.md`, `docs/ERRORS.md`, and `examples/` in the same change as the feature. The suite runs the examples.
- The canonical source form omits `fn`, `let`, and a final `return`. `format(source)` prints it. `format(source, "human")` puts those words back. Both forms parse. `docs/SYNTAX.md` is the measurement.
- The predictor stays sealed. The artifact is `src/xae/hw/box.wasm`, 39144 bytes, sha256 `b3c8e1d7377a978f2d255006a2e6dfe0232ca8a5c3c4b0a3b00e1a2709b32943`. The loader checks that hash. `xae_v` is 1. A missing file or a wrong hash keeps the ordinary program, the same result as `box: false`. A proposal is kept only after the checker proves it, and a rejected proposal is rolled back. Docs do not describe how a proposal is chosen.
- Integer programs stay free of the heap runtime.
- The 53-bit shield is `±(2^53 − 1)`. Overflow and division by zero trap. Do not make integers wrap.

## What is not native yet

The hardware subset lowers UTF-8 text, lists written as `[1, 2]`, `null`, an Apple arm64 Mach-O listing (`target: "aarch64-macos"`), and Metal kernels (`target: "metal"`). The value heap grows with `mmap` up to one quarter of host RAM. `mem`, `syscall`, `libcall`, `simd`, `gpu`, `devmap`, and `layer` compile only after `permit memory`, `permit syscall`, `permit libsystem`, `permit simd`, `permit metal`, `permit device`, and `permit layer`. `chooseLoad` picks `f16`, `q8`, or `q4` and a map strategy. `is` still runs on the full-language interpreter. `docs/LAYER1.md` lists what the native values layer still owes. The Metal shaders were not compiled or run on a device here, and this machine cannot `codesign` or start a Mach-O. The Mac commands are in `docs/MACOS.md` and `docs/MACOS_GPU.md`. Zero is still false on the native machine. `null` is false too.
