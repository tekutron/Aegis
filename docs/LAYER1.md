# Layer 1 — the core language on the machine

Xae (pronounced "zay") is the everything language at lightspeed. Layer 0 is the integer machine. This layer is the values the rest of the language is written in: records, vectors, and text, on the same two CPUs. The language an AI should program is `docs/REFERENCE.md`. `examples/` is what the test suite runs.

## What landed

Round 1 put text, vectors, and records on x86-64 and AArch64.

Round 2 adds `guard` and a `range` step that is computed at run time.

- `guard cond` stops the program when `cond` is zero, the same test `if` and `while` use in this subset, and prints `guard failed`.
- `guard cond : message` prints that message instead. The message is any value this subset can show, and it is evaluated only when the guard fails.
- `for i in range(start, end, step)` takes a step that is not a constant. The step is read once. Zero traps with `range() step cannot be 0`. A positive step walks `i < end`; a negative step walks `i > end`. A constant step, including a constant zero, is still decided while compiling.

## What landed in round 1

The hardware subset now builds and uses three values, on x86-64 and on AArch64, with the same reference interpreter.

- **Text.** A literal lives in the read-only data of the binary, tagged, with no copy. `len`, indexing (including a negative index), and `+` are in. `say` prints the characters.
- **Vectors.** `vec [1, 2, 3]` holds safe integers. Index, update, `len`, and `+` `-` `*` `/` with another vector or a number. Lengths must match. A vector divided by zero traps.
- **Records.** `seal {a: 1, b: "z"}` is closed: a field can change, a new field cannot. Read and write use `.name`.

A reference is a pointer with bit 54 set. A safe integer never has that shape, so the integer shield and the integer call loops are unchanged. Values that are references skip that shield. `say` of a reference goes through one small routine; `say` of an integer still prints with `printf`. A program that stays on integers does not call that routine.

Both CPUs link the same bump heap. It is one buffer and a cursor. Collection is not in this round. `runKernel` runs the same operations on the checked instruction list, so a vector result can be checked without a GPU.

## Times

Before is `040a6e9` (the end of Layer 0). After is this round. Compile time is the median of five fresh processes, each timing the second compile of 2000 integer functions. The loop is the median of five runs of `say sum(2000000)` with the box off.

| | before | after |
| --- | --- | --- |
| compile 2000 functions | 27.2 ms, 6007 IR ops | 26.4 ms, 6007 IR ops |
| `say sum(2000000)` | 3.36 ms | 3.12 ms |

The integer path does not walk the new value code. The loop and the compile stayed fast, a little quicker in this pair of runs.

## Mission objectives

| Objective | What this round does |
| --- | --- |
| Lightspeed | Integer code keeps its shield and its leaf template. Text literals are not copied. The measured integer loop and compile stayed fast. |
| Built for AI | A vector of safe integers is the shape a later training kernel indexes. This round does not run training. |
| Secure by construction | Vector slots and vector arithmetic stay inside the 53-bit shield. A closed record rejects a new field. A bad index traps. |
| Self-auditing | The checker still has to accept a proposal. A heap call is a call, so dropping it is a different effect and is rolled back. |
| Talks to every language | The values are still `int64` words on the platform ABI. C can pass a reference it received from `xae_name`. |
| Hardware-native | x86-64 and AArch64 both run the new values. The PTX listing is still the same instruction list; this machine still has no device. |
| AI-to-AI protocol | Does not apply yet. Records are a place a later message can sit. |
| Self-evolving | The sealed predictor is unchanged. The checker still gates it. |
| Lightweight and Simple | One tag bit, one bump heap, three value kinds. Integer programs do not pay for them. |
| Predictive scope | On integer code the box behaves as it did in Layer 0. Aggregate calls are visible effects, so a proposal cannot delete one and still pass. |

## Save point

Done: text, `vec`, `seal`, `guard` with and without a message, and `for i in range` with a constant or a runtime step. x86-64 and AArch64 run them. The reference interpreter is the check. `runKernel` runs the same instruction list. Against `5ce05bc`, `say sum(2000000)` went from 3.36 ms to 3.08 ms. The 2000-function compile stayed on 6007 IR ops.

A value that dies is returned to a free list. The heap is a reserved region whose ceiling is one quarter of the host's RAM (`hw.memsize` on macOS, `sysinfo` on Linux). Pages are committed as values are allocated. A loop that builds a temporary `vec` and drops it each pass reuses those pages. Values that are still held must fit under that ceiling. Past it the runtime stops with `out of memory` and does not write past the reservation.

Done since the heap reclaim: UTF-8 text (`len` counts code points), the bracket list `[1, 2]` as its own value (`say` prints `[1, 2, 3]`, distinct from `vec`), and `null`. `null` is false in `if`, `while`, and `guard`. `null == null` is 1. `null == 0` is 0. Zero is still false here.

Left, in this order:

1. A real PTX device. `runKernel` is the execution this machine can check. Guard and a runtime step are in the instruction list; they are not launched on a GPU here.
2. Full-language truth for zero. This subset treats zero as false, matching its own `if` and `while`. The rest of Xae treats only `false` and `null` as false, so `guard 0` fails here and would pass there.

Known bugs:

- A function parameter is shielded as an integer unless the body indexes it, reads a field, or stores it in a list. `fn id(v) { return v }` still traps on a pointer.

The argument-register bug is fixed. A recursive call no longer reads its first argument from a caller-saved register after the call returns. `fib(10)` is 55 on x86-64 and on AArch64, and `fib(32)` is 2178309. The speed of that function, and of the integer sum, is recorded in `docs/LAYER0.md`.

`examples/hw/utf8.xae`, `examples/hw/list.xae`, and `examples/hw/null.xae` cover text, lists, and `null` on both Linux CPUs.

`compileMachine(source, { target: "aarch64-macos" })` prints the same program as an Apple arm64 Mach-O listing. This machine checks the object with `llvm-objdump` and `llvm-readobj` and links it with `ld64.lld`. It does not run it. The commands that do run it are in `docs/MACOS.md`.

`target: "metal"` prints MSL for an integer function. The inference kernels and the Mac build are in `docs/MACOS_GPU.md`. This machine ran those kernels on the CPU. It did not run a Metal device.
