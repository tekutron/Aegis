# Layer 1 — the core language on the machine

Xae (pronounced "zay") is the everything language at lightspeed. Layer 0 is the integer machine. This layer is the values the rest of the language is written in: records, vectors, and text, on the same two CPUs.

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

## What Layer 1 still needs

- `guard`, including the message form.
- A `range` step that is not a constant.
- A real device for the PTX. `runKernel` remains the check this machine can do.
- Reclaiming the bump heap, and text beyond a single byte.
- The bracket list form. `vec` is the packed integer vector; `[1, 2]` is still outside this subset.
