# Layer 0 — the box and the first CPUs

Xae (pronounced "zay") is the everything language at lightspeed. This layer is the hardware boundary underneath the compiler. The compiler that emits C is unchanged. This path lowers a small integer subset to real machine code.

## The box

Abra sits between a fragment of a program and the bytes we keep. It is sealed. Its parameters are produced by a build-time search and shipped as `src/aegis/hw/abra.seal.json`. How it chooses a proposal is not part of this surface.

The boundary is one function, `seal`:

1. The predictor may write a proposal into a scratch slot. The proposal is one of three things: a replacement instruction sequence, a precomputed integer result, or which arm of a branch to keep.
2. A small checker accepts or rejects that scratch value. The checker does not read the predictor.
3. On accept, the proposal is copied out and becomes the code we emit.
4. On reject, or if the predictor says nothing, the scratch value is dropped and the ordinary deterministic lowering is what gets emitted.

There is no path from a rejected proposal to the output. A bad prediction cannot change what the program does. It can only cost a check, then the normal code runs.

## The checker

The checker is the auditable part. It is `verifyInsns` plus two comparisons in the backend.

- An instruction sequence is accepted when it denotes the same result as the reference sequence, and the same stores, calls, and prints. A call to a C function is not the same effect as a call to an Xae function. Sequences that contain jumps are accepted only when they are identical to the reference, because the checker does not prove across a jump.
- A precomputed result is accepted only when it equals the reference evaluator on that expression. A result the checker has already proved does not get a second 53-bit check in the generated code.
- A branch arm is accepted only when the condition is a constant and the checker's own evaluation of that constant selects the proposed arm.

Anything else is a rollback.

## The targets

All three printers consume the same checked instruction list.

- **x86-64** System V is the host target. Integer `+` `-` `*` `/` `%`, negation, functions of up to six arguments, calls, `if` / `else`, `while`, and `say` of an integer. `gcc` assembles it. The first four stored locals stay in callee-saved registers.
- **AArch64** is a second CPU that runs the same integer subset. The listing assembles with `aarch64-linux-gnu-gcc -static` and runs under QEMU: loops, division, and the 53-bit trap, not only `add`.
- **PTX** is the GPU listing (`sm_75`). This machine has no device and no `ptxas`, so the listing is not loaded onto a GPU. The same checked instruction list is what `runKernel` executes on the CPU, with the same overflow and divide-by-zero traps. That is the correctness check available here.

Every stored, returned, printed, or passed integer is checked against the language's 53-bit shield, `±(2^53 − 1)`, unless the checker has already proved that value sits inside it. On x86-64, each arithmetic instruction also traps on signed 64-bit wrap. On AArch64, add, subtract, and negate do too. Division or remainder by zero takes the same trap. The C backend still has its own copy of the shield; this target now enforces the same bound.

## Calling C, and being called from C

`extern fn` names a C function. It is allowed only after `permit foreign`, it takes at most six integer arguments, and the call uses the platform ABI (`System V` on x86-64, `AAPCS` on AArch64) with the C symbol, not the `xae_` prefix. `cHeader` prints the matching prototypes so a C file, or anything that can call C, can call `xae_name`. The values are signed integers inside the 53-bit shield. This is the language boundary at this layer, not a general foreign-function interface.

## What changed in round 2, and the times

Before is `c9f86f1f`. After is this round. Both columns were measured the same way on this machine. Call loops are 20 million calls from a C driver. Compile time is the median of eight fresh processes, each timing the second compile of 2000 functions. The `sum` times are medians of five runs of the binary.

| | before | after |
| --- | --- | --- |
| `return n + n + 1` | 25.0 ms, 10 machine ops, 6 IR ops | 26.0 ms, 10 machine ops, 6 IR ops |
| `return a + b` | 25.9 ms, 8 machine ops, 5 IR ops | 25.1 ms, 8 machine ops, 5 IR ops |
| `return n + 0`, deterministic | 25.4 ms, 8 machine ops, 5 IR ops | same 8 instructions |
| `return n + 0`, after the box | the shield stayed on the result | 26.3 ms, 6 machine ops, 4 IR ops |
| compile 2000 functions | 30.6 ms, 6007 IR ops | 27.9 ms, 6007 IR ops |
| `say sum(2000000)`, box off | 4.38 ms, 12 machine ops | 3.56 ms, 16 machine ops |
| `say sum(2000000)`, box on | the call ran the loop | 1.49 ms, same number as `say 1` |

The arithmetic call loops did not move. Their bodies were already small, and the 53-bit check on the way out still costs as much as the `addq $0` the box removes. The compiler is about 1.10× faster on the same 6007 IR ops. The lexer used to allocate its operator table on every character; that table is one constant now.

The loop is where the time moved. With the box off, `s` and `i` stay in registers and the 53-bit bounds are loaded once, so the binary goes from 4.38 ms to 3.56 ms even though the function is a few instructions longer. With the box on, the closed call `sum(2000000)` is a value the checker accepts, and the binary prints `1999999000000` in 1.49 ms, which matches `say 1`. The check of that one result happens at compile time.

## Mission objectives

| Objective | What Layer 0 does |
| --- | --- |
| Lightspeed | The 2000-function compile went from 30.6 ms to 27.9 ms. The `sum(2000000)` binary went from 4.38 ms to 3.56 ms, and to 1.49 ms when the box replaces the closed call. |
| Built for AI | The integer kernel is callable from C through `cHeader` and `xae_name`. A later training step can call that ABI. This layer still does not run training itself. |
| Secure by construction | The 53-bit shield and the divide-by-zero trap are in the generated code, on both CPUs and in `runKernel`. A rejected prediction never becomes that code. A proved constant does not carry a second shield. |
| Self-auditing | The checker re-derives every proposal. Stores, prints, and calls are part of that check, and a C call is a different effect from an Xae call. Jumps are accepted only when the sequence is unchanged. |
| Talks to every language | `extern fn` after `permit foreign` calls C. `cHeader` is the other direction: C, and anything that can call C, calls `xae_name`. Integers, six arguments, the platform ABI. |
| Hardware-native | x86-64 runs. AArch64 runs the integer subset under QEMU, including loops and the shield. PTX is emitted from the same list. `runKernel` executes that list on the CPU. |
| AI-to-AI protocol | Does not apply at this layer. |
| Self-evolving | The sealed parameters can be rebuilt. The checker still gates whatever they propose. How a proposal is chosen stays inside the box. |
| Lightweight and Simple | One instruction list, three printers, and a checker that fits in one file. The operator table in the lexer is no longer rebuilt per character. |
| Predictive scope | The box may skip a sequence, a result, or a dead arm. On `say sum(2000000)` the committed result is a wall-clock win: the binary matches a plain print, and the value matches the reference. |

## Next

- Run the PTX on a device. Until then the CPU execution of the same IR is the check.
- More of the ISA on both CPUs: the rest of the integer and boolean forms, then the tensor kernels.
- The 53-bit check on the way out of `return n + 0` still spends what the shorter body saves. The win that shows up in time is a closed result big enough that the call no longer dominates.
