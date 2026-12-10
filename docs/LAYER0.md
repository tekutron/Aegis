# Layer 0 — the box and a first CPU

Xae (pronounced "zay") is the everything language at lightspeed. This layer is the hardware boundary underneath the compiler. The compiler that emits C is unchanged. This path is a separate backend for a small integer subset.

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

## This CPU

The target is x86-64 System V. The subset is integer arithmetic (`+`, `-`, `*`, negation), functions of up to six arguments, calls, `if` / `else`, and `say` of an integer. `gcc` assembles the listing and links `printf` and `exit`.

Signed `int64` overflow takes a trap (`jo` to `exit`) instead of wrapping. That is not yet the language's 53-bit integer shield. The C backend still owns that rule.

## What the current seal did

Measured on 245 small programs (constant arithmetic, `n + 0` / `n * 1` / `n - 0`, and constant branches), every assembled program matched the reference interpreter. None of the proposals were rolled back.

| | |
| --- | --- |
| Asks | 511 |
| Committed fast-forwards | 245 (47.9%) |
| Of those, strictly shorter | 224 |
| Abstentions | 266 |
| Rollbacks | 0 |
| Instruction count | 3528 → 1960 (1.80× fewer) |

Wall-clock is not that ratio. On 40 million calls, `return n + 0` was about 1.01× to 1.07× against the unshortened function, and `return 2 + 3` was slightly slower in three runs (0.90× to 0.96×). The call frame dominates these bodies. The skip is real in the instruction stream. It is not yet a stable time win.

## Next

- More of the ISA: division, remainder, local control beyond `if`, and the 53-bit overflow shield.
- A second CPU target.
- A GPU target, still behind the same seal.
- Larger functions, where a committed fast-forward can show up in time and not only in instruction count.
