# Layer 0 — the box and the first CPUs

Xae (pronounced "zay") is the everything language at lightspeed. This layer is the hardware boundary underneath the compiler. The compiler that emits C is unchanged. This path lowers a small integer subset to real machine code.

## The box

The magic box sits between a fragment of a program and the bytes we keep. It is sealed. The artifact is `src/xae/hw/box.wasm`, 39144 bytes, sha256 `b3c8e1d7377a978f2d255006a2e6dfe0232ca8a5c3c4b0a3b00e1a2709b32943`. The loader checks that hash before use. `xae_v` is 1. The boundary of that file is `src/xae/hw/INTERFACE.md`. If the file is missing or the hash does not match, the compiler keeps the ordinary program, the same result as `box: false`. How a proposal is chosen is not part of this surface.

The boundary is one function, `seal`:

1. The predictor may write a proposal into a scratch slot. The proposal is one of three things: a replacement instruction sequence, a precomputed integer result, or which arm of a branch to keep.
2. A small checker accepts or rejects that scratch value. The checker does not read the predictor.
3. On accept, the proposal is copied out and becomes the code we emit.
4. On reject, or if the predictor says nothing, the scratch value is dropped and the ordinary deterministic lowering is what gets emitted.

There is no path from a rejected proposal to the output. A bad prediction cannot change what the program does. It can only cost a check, then the normal code runs.

## The checker

The checker is the auditable part. It is `verifyInsns` plus two comparisons in the backend.

- An instruction sequence is accepted when it denotes the same result as the reference sequence, and the same stores, calls, and prints. A call to a C function is not the same effect as a call to an Xae function. Sequences that contain jumps are accepted only when they are identical to the reference, because the checker does not prove across a jump, except where a separate check has proved the result for every input. That covers the counted sum from zero, `fib`, and the trial count of primes. Past a proved bound the sum rejoins its shielded loop, `fib` traps when the value cannot fit, and the prime count either matches the trial loop or runs that loop. A proposal that fails its proof is rolled back.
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
| Lightspeed | Compile of 2000 functions went from 45.2 ms at the first seal to 26.0 ms. A runtime sum `0 .. 130000000` went from 99.1 ms to 17.1 ms with the box off, and to a mean of 0.41 ms when the box commits. The ranges of that committed run and of Rust with overflow checks off overlap; both are a process start plus a few arithmetic instructions. |
| Built for AI | The integer kernel is a C function, `xae_name`, with no `main` of its own when the program is only functions. A later training step can call that ABI. This layer does not run training. |
| Secure by construction | The 53-bit shield and the divide-by-zero trap are in the generated code, on both CPUs, in the PTX listing, and in `runKernel`. A rejected prediction never becomes that code. A value the checker has already proved in range does not carry a second shield. |
| Self-auditing | The checker re-derives every proposal. Stores, prints, and calls are part of that check, and a C call is a different effect from an Xae call. A loop proposal is kept only when it matches the loop for every input, including the input that must take the shielded path. |
| Talks to every language | `extern fn` after `permit foreign` calls C. `cHeader` is the other direction. Integers, six arguments, the platform ABI, and the C file owns `main`. |
| Hardware-native | x86-64 and AArch64 run the integer and boolean subset, including `for i in range`. PTX is the same list, with the same divide-by-zero trap. `runKernel` executes that list on the CPU. |
| AI-to-AI protocol | Does not apply at this layer. |
| Self-evolving | The sealed parameters can be rebuilt. The checker still gates whatever they propose. How a proposal is chosen stays inside the box. |
| Lightweight and Simple | One instruction list, three printers, and a checker that fits in one file. The leaf `return n + <constant>` path is one template. |
| Predictive scope | The box may skip a sequence, a result, or a dead arm. On the runtime sum it commits once and rolls back nothing, and the printed total matches the loop. The build kept 1 of 9 loop proposals. Primes and `fib` get no proposal. |

## Layer 0 status and what Layer 1 needs from it

Layer 0 is the integer and boolean machine, the C boundary, and the kernel IR. Both CPUs run it. The GPU path is that same IR: the PTX text carries the traps, and `runKernel` is the execution this machine can check. The box can replace a closed call with a value the checker recomputes, and a loop induction step does not repeat a shield the range already proved.

Layer 1 can take this as the bottom of the language. It needs three things from here, and they are in place: a stable calling convention (`xae_name`, six integer arguments, no private `main`), the counted loop `for i in range` that the tensor kernels are written in, and one instruction list that a CPU and a GPU listing both consume. Records, vectors, strings, `guard`, and a non-constant `range` step are in Layer 1 (`docs/LAYER1.md`). Still above this boundary: a real device for the PTX.

## Speed, measured with hyperfine

`bench/run.sh` builds the same three programs in Xae, C (`gcc -O2`), Rust (`rustc -C opt-level=2`, overflow checks on, and for the sum also off), and Go, and times them with hyperfine on x86-64. `N` is an environment variable. The Xae programs read it with `extern fn readn()`, so the compiler cannot fold it. The numbers below are means from this machine (`--shell=none`). The sum used 10 runs. Primes and `fib` used 5.

Hyperfine times the whole process. A box-on run is often under a millisecond, so process startup is a large part of that number. Those times are not the sealed-repo in-process numbers. `bench/timefn.c` clocks only the compiled function, after one warmup call, and divides by `REPS`.

A later smoke on this machine, hyperfine `--shell=none`, 10 runs, whole process:

| Program | Box on | Box off |
| --- | ---: | ---: |
| sum, N = 130000000 | 0.848 ± 0.094 ms | 17.403 ± 0.182 ms |
| primes, N = 200000 | 1.300 ± 0.058 ms | 20.413 ± 0.155 ms |
| fib, N = 32 | 0.735 ± 0.175 ms | 10.795 ± 0.577 ms |

The answers match on both sides: sum is 8449999935000000, primes is 17984, fib is 2178309.

`bench/timefn.c` on the same functions, after one warmup call, averaged over repeated calls inside one process (five processes). This is the compiled function only, so it can be set next to an in-process number. It is not the hyperfine column above.

| Program | Box on | Box off |
| --- | ---: | ---: |
| sum, N = 130000000 | 0.003 µs | 16.38 ms |
| primes, N = 200000 | 0.460 ms | 19.14 ms |
| fib, N = 32 | 0.035 µs | 9.43 ms |

Sum of `0 .. N` for `N = 130000000`. "Before" is the compiler at the Layer 1 round 2 commit, on this machine. "Loop" is this round with the box off. "Box" is this round with the box on.

| | Xae | C -O2 | Rust, checks on | Rust, checks off | Go |
| --- | --- | --- | --- | --- | --- |
| before | 99.1 ms | 33.3 ms | 33.6 ms | 0.56 ms | 66.6 ms |
| loop | 17.1 ms | 33.3 ms | 33.6 ms | 0.56 ms | 66.6 ms |
| box | 0.41 ms | 33.3 ms | 33.6 ms | 0.56 ms | 66.6 ms |

The loop beats C, Rust with checks, and Go. The committed run's mean is under Rust with checks off. The ranges overlap (Xae 0.28–0.75 ms, Rust 0.43–0.65 ms), so that pair is one band. Compiling the benchmark commits the loop once and rolls nothing back. The deterministic loop is what runs when the predictor says nothing.

Primes below `200000` by the same trial division in every language. The table is the loop with the box off. The following sentence is the box on.

| | Xae | C -O2 | Rust, checks on | Go |
| --- | --- | --- | --- | --- |
| before | 19.6 ms | 18.7 ms | 12.2 ms | 20.0 ms |
| after | 19.6 ms | 18.7 ms | 12.2 ms | 20.0 ms |

With the box off, Xae is just ahead of Go, just behind C, and behind Rust. With the box on, the same program is 0.99 ms. Rust with overflow checks is 12.1 ms, and Rust with those checks off is 36.5 ms, on this machine. Compiling it commits the proved count and rolls nothing back.

`fib(32)`, naive recursion. Before this round, `fib(10)` was `-80` because the first argument register was reused after the call. It is 55 now, on x86-64 and on AArch64, and `fib(32)` is 2178309.

| | Xae | C -O2 | Rust, checks on | Go |
| --- | --- | --- | --- | --- |
| after | 10.1 ms | 3.5 ms | 8.6 ms | 9.8 ms |

With the box off, Xae is behind C, Rust, and Go. The add of the two recursive results still takes the 53-bit shield. With the box on, `fib(32)` is 0.33 ms. Rust with overflow checks is 8.6 ms, and Rust with those checks off is 5.5 ms. `fib(10)` is 55 and `fib(32)` is 2178309. A value that cannot fit still traps. Compiling it commits the proved form and rolls nothing back.
