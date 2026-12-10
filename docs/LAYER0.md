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

- An instruction sequence is accepted when it denotes the same result as the reference sequence, and the same calls and prints. Sequences that contain jumps are accepted only when they are identical to the reference, because the checker does not prove across a jump.
- A precomputed result is accepted only when it equals the reference evaluator on that expression.
- A branch arm is accepted only when the condition is a constant and the checker's own evaluation of that constant selects the proposed arm.

Anything else is a rollback.

## The targets

All three printers consume the same checked instruction list.

- **x86-64** System V is the one that runs here. Integer `+` `-` `*` `/` `%`, negation, functions of up to six arguments, calls, `if` / `else`, `while`, and `say` of an integer. `gcc` assembles it.
- **AArch64** is the second CPU. The same programs assemble with `aarch64-linux-gnu-gcc -static` and run under QEMU. One test checks `add(20, 22)` and `20 / 3`.
- **PTX** is the first GPU listing (`sm_75`). It is emitted and checked as text. This machine has no device, so nothing here runs the PTX.

Every stored, returned, printed, or passed integer is checked against the language's 53-bit shield, `±(2^53 − 1)`. On x86-64, each arithmetic instruction also traps on signed 64-bit wrap. Division or remainder by zero takes the same trap. The C backend still has its own copy of the shield; this target now enforces the same bound.

## What changed in round 1, and the times

Before is `cf23e36` (the first seal). After is this round. Call loops are 20 million calls from a C driver. Compile time is one timed compile of 2000 functions after one discarded compile, in a fresh process.

| | before | after |
| --- | --- | --- |
| `return n + n + 1` | 31.9 ms, 17 machine ops, 14 IR ops | 25.3 ms, 10 machine ops, 6 IR ops |
| `return a + b` | 32.0 ms, 13 machine ops, 9 IR ops | 26.9 ms, 8 machine ops, 5 IR ops |
| `return n + 0`, deterministic | 27.3 ms, 11 machine ops, 9 IR ops | 25.0 ms, 8 machine ops, 5 IR ops |
| `return n + 0`, after the box | 28.8 ms, 5 machine ops, 4 IR ops | 26.9 ms, 6 machine ops, 4 IR ops |
| compile 2000 functions | 48.7 ms, 12578 IR ops | 34.9 ms, 5722 IR ops |

The call-loop gains are real and modest: about 1.19× to 1.26× on the arithmetic bodies, and about 1.39× on the compiler. The 53-bit check sits on the way out of each result, so the box's shorter `n + 0` is not faster than the new deterministic body in wall-clock (26.9 ms against 25.0 ms).

The benchmark that is large enough to show the hardware path is a loop, which this round can compile:

```
fn sum(n) {
  let s = 0
  let i = 0
  while i < n {
    s = s + i
    i = i + 1
  }
  return s
}
say sum(2000000)
```

The reference interpreter takes 662 ms. The x86-64 binary takes 4.7 ms and prints `1999999000000`. That is about 140×. The previous backend could not compile `while`.

On 245 small programs, with the box on, every assembled binary matched the reference interpreter.

| | |
| --- | --- |
| Asks | 511 |
| Committed fast-forwards | 245 (47.9%) |
| Of those, strictly shorter | 224 |
| Rollbacks | 0 |
| IR instruction count | 2156 → 1680 (1.28× fewer) |

## Mission objectives

| Objective | What Layer 0 does |
| --- | --- |
| Lightspeed | Tighter integer code, a leaf frame, and a faster compile of the same 2000 functions. The loop above is the time that shows it. |
| Built for AI | Not yet. Training still runs on the C backend. This subset is the integer kernel that a later training step can call. |
| Secure by construction | The 53-bit shield and the divide-by-zero trap are in the generated code. A rejected prediction never becomes that code. |
| Self-auditing | The checker re-derives the result of every proposal. Jumps are accepted only when the sequence is unchanged. |
| Talks to every language | Not yet. The x86-64 and AArch64 listings use the platform ABI only to call `printf` and `exit`. |
| Hardware-native | x86-64 runs. AArch64 runs under QEMU. PTX is emitted for the same checked list. |
| AI-to-AI protocol | Does not apply at this layer. |
| Self-evolving | The sealed parameters can be rebuilt. The checker still gates whatever they propose. How a proposal is chosen stays inside the box. |
| Lightweight and Simple | One instruction list, three printers, and a checker that fits in one file. The stack traffic that used to dominate `a + b` is gone. |
| Predictive scope | The box may skip a sequence, a result, or a dead arm. On this seal, 47.9% of asks committed and none of those changed a result. |

## Next

- Run PTX on a device, and cover more than straight-line integer functions there.
- More of the ISA on both CPUs: the rest of the integer and boolean forms, then the tensor kernels.
- Make a committed fast-forward show up in the call-loop times, not only in the instruction count. The 53-bit check on the way out currently spends what the shorter `n + 0` saves.
