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

- **x86-64** System V is the host target. Integer `+` `-` `*` `/` `%`, negation, `and` / `or` / `not`, `true` / `false`, comparisons, functions of up to six arguments, calls, `if` / `else`, `while`, `for i in range(...)` with a constant step, and `say` of an integer. `gcc` assembles it. The first four stored locals stay in callee-saved registers.
- **AArch64** runs that same subset. The listing assembles with `aarch64-linux-gnu-gcc -static` and runs under QEMU, including counted loops and the 53-bit trap.
- **PTX** is the GPU listing (`sm_75`). This machine has no device and no `ptxas`, so the listing is not loaded onto a GPU. `runKernel` executes the same checked list on the CPU, including divide-by-zero, which the listing also traps.

Every stored, returned, printed, or passed integer is checked against the language's 53-bit shield, `±(2^53 − 1)`, unless the checker has already proved that value sits inside it. On x86-64, each arithmetic instruction also traps on signed 64-bit wrap. On AArch64, add, subtract, and negate do too. Division or remainder by zero takes the same trap. The C backend still has its own copy of the shield; this target now enforces the same bound.

## Calling C, and being called from C

`extern fn` names a C function. It is allowed only after `permit foreign`, it takes at most six integer arguments, and the call uses the platform ABI (`System V` on x86-64, `AAPCS` on AArch64) with the C symbol, not the `xae_` prefix. `cHeader` prints the matching prototypes so a C file, or anything that can call C, can call `xae_name`. A program that is only functions does not emit `main`, so the C file owns the entry point. The values are signed integers inside the 53-bit shield. This is the language boundary at this layer, not a general foreign-function interface.

## From the first seal to now

`cf23e36` is the first sealed box, before round 1. `f916747` is the end of round 2. The last column is this round. Call loops are 20 million calls. Compile time is the median of fresh processes, each timing the second compile of 2000 functions. `sum` times are medians of five runs. The three commits were measured with the same harness on this machine.

| | cf23e36 | f916747 | now |
| --- | --- | --- | --- |
| `return n + n + 1` | 32.0 ms, 17 machine ops | 25.3 ms, 10 machine ops | 25.0 ms, 10 machine ops |
| `return a + b` | 28.1 ms, 13 machine ops | 24.7 ms, 8 machine ops | 25.2 ms, 8 machine ops |
| compile 2000 functions | 45.2 ms, 14003 IR ops | 31.4 ms, 6007 IR ops | 26.0 ms, 6007 IR ops |
| `say sum(2000000)`, the loop | outside the subset | 3.62 ms | 3.18 ms |
| `say sum(2000000)`, box on | outside the subset | 1.45 ms | 1.36 ms |

## What changed in round 3, and the times

The paired compile medians above are eight fresh processes, taken back to back: 31.4 ms down to 26.0 ms, the same 6007 IR ops, about 1.21×. The common leaf `return n + <constant>` now has a direct assembly template, so that compile does less work per function.

A bare `movq %rdi, %rax; ret` in the same 20-million-call loop measures about 26 ms, the same band as the shielded `return n + 0`. The C call is the floor. Removing the exit shield there does not move the clock. The clock moves inside a loop. `i` starts in range, `n` is checked once, and `i = i + 1` under `i < n` stays in range, so that store does not repeat the shield. The comparison branches directly. The `sum(2000000)` loop goes from 3.62 ms to 3.18 ms and still prints `1999999000000`. With the box on, the closed call remains a single print, about 1.4 ms.

`and` and `or` short-circuit and return the operand they select. `not`, `true`, and `false` are in the subset. `for i in range(...)` is a counted loop with a constant step, on both CPUs and in `runKernel`. A divide by zero in the PTX listing traps, the same as the CPU execution of that IR.

## Mission objectives

| Objective | What Layer 0 does |
| --- | --- |
| Lightspeed | Compile of 2000 functions went from 45.2 ms at the first seal to 26.0 ms. The `sum(2000000)` loop went from outside the subset to 3.18 ms, and to about 1.4 ms when the box commits the closed call. |
| Built for AI | The integer kernel is a C function, `xae_name`, with no `main` of its own when the program is only functions. A later training step can call that ABI. This layer does not run training. |
| Secure by construction | The 53-bit shield and the divide-by-zero trap are in the generated code, on both CPUs, in the PTX listing, and in `runKernel`. A rejected prediction never becomes that code. A value the checker has already proved in range does not carry a second shield. |
| Self-auditing | The checker re-derives every proposal. Stores, prints, and calls are part of that check, and a C call is a different effect from an Xae call. Jumps are accepted only when the sequence is unchanged. |
| Talks to every language | `extern fn` after `permit foreign` calls C. `cHeader` is the other direction. Integers, six arguments, the platform ABI, and the C file owns `main`. |
| Hardware-native | x86-64 and AArch64 run the integer and boolean subset, including `for i in range`. PTX is the same list, with the same divide-by-zero trap. `runKernel` executes that list on the CPU. |
| AI-to-AI protocol | Does not apply at this layer. |
| Self-evolving | The sealed parameters can be rebuilt. The checker still gates whatever they propose. How a proposal is chosen stays inside the box. |
| Lightweight and Simple | One instruction list, three printers, and a checker that fits in one file. The leaf `return n + <constant>` path is one template. |
| Predictive scope | The box may skip a sequence, a result, or a dead arm. On `say sum(2000000)` the committed result matches a plain print. The induction step's skipped shield is a separate, checked fact about a value that stays in range, and it shows up in the loop time. |

## Layer 0 status and what Layer 1 needs from it

Layer 0 is the integer and boolean machine, the C boundary, and the kernel IR. Both CPUs run it. The GPU path is that same IR: the PTX text carries the traps, and `runKernel` is the execution this machine can check. The box can replace a closed call with a value the checker recomputes, and a loop induction step does not repeat a shield the range already proved.

Layer 1 can take this as the bottom of the language. It needs three things from here, and they are in place: a stable calling convention (`xae_name`, six integer arguments, no private `main`), the counted loop `for i in range` that the tensor kernels are written in, and one instruction list that a CPU and a GPU listing both consume. Records, vectors, and strings are the first slice of Layer 1 (`docs/LAYER1.md`). Still above this boundary: `guard`, a non-constant `range` step, and a real device for the PTX.
