# Interface

Little-endian WebAssembly. `xae_v` returns the version. This version is 1.

Pointers are indexes into the exported `memory`. A pointer from `xae_alloc` or `xae_ask` is invalid after the next `xae_alloc` or `xae_ask`.

## Exports

| Export | Signature | Result |
| --- | --- | --- |
| `memory` | memory | Linear memory |
| `xae_v` | `() -> i32` | Version |
| `xae_caps` | `() -> i32` | Pointer to the capability table |
| `xae_alloc` | `(i32 n) -> i32` | Pointer to `n` writable bytes, or 0 |
| `xae_ask` | `(i32 kind, i32 ptr, i32 len) -> i32` | 0, or a pointer to a proposal |
| `xae_note` | `(i32 slot, i32 ok, i32 cost) -> ()` | Optional host report |
| `xae_last` | `() -> i32` | Slot id of the last proposal, or 0 |

`xae_note` with `ok == 0` disables that slot id for the rest of this instance. Other values leave the slot enabled. The host may skip `xae_note`.

## Capability table

```
u32 version
u32 count
u32 slot_id[count]
```

`version` is the same number as `xae_v`. `count` and the ids can grow. The host ignores ids it does not know. `xae_ask` stays the same when ids are added.

## Kinds

| Kind | Input |
| --- | --- |
| 1 | Instruction list |
| 2 | Expression |
| 3 | Expression |
| 4 | Instruction list |

Map the compiler asks as follows:

| Compiler ask | Kind |
| --- | --- |
| `expr` instruction list | 1 |
| `expr` instruction list whose key begins with `q:` | 4, without the `q:` prefix |
| `result` expression | 2 |
| `arm` expression | 3 |

A zero return from `xae_ask` means there is no proposal. The host keeps the deterministic program. A non-zero return is a proposal for the host checker already used for that ask. The host rolls the proposal back when that checker rejects it.

## Proposal

At the pointer from `xae_ask`:

```
u32 nbytes
nbytes of payload
```

Payload:

```
u8 tag
u32 slot
body
```

| Tag | Body | Host value |
| --- | --- | --- |
| 1 | Instruction list | `{ tag: "insns", insns }` |
| 2 | i64 | `{ tag: "result", value }` |
| 3 | u8 `0` or `1` | `{ tag: "arm", take }` |

`slot` is the capability-table id that produced the payload. The host value does not include it. `xae_last` returns the same id after a successful ask.

## Instruction list

```
u32 count
repeated count times: u8 opcode, payload
```

| Opcode | Name | Payload |
| --- | --- | --- |
| 1 | `imm` | i64 `value` |
| 2 | `load` | u8 `slot` |
| 3 | `store` | u8 `slot`, u8 flags |
| 4 | `add` | u8 `slot`, u8 flags |
| 5 | `sub` | u8 `slot` |
| 6 | `mul` | u8 `slot` |
| 7 | `addi` | i64 `value`, u8 flags |
| 8 | `subi` | i64 `value` |
| 9 | `muli` | i64 `value` |
| 10 | `divi` | i64 `value` |
| 11 | `remi` | i64 `value` |
| 12 | `div` | u8 `slot` |
| 13 | `rem` | u8 `slot` |
| 14 | `neg` | none |
| 15 | `argslot` | u8 `i`, u8 `slot`, u8 flags |
| 16 | `cmp` | u8 cc, u8 `slot` |
| 17 | `cmpi` | u8 cc, i64 `value` |
| 18 | `arg` | u8 `i`, u8 flags |
| 19 | `call` | u8 length, name bytes, u8 `n`, u8 flags |
| 20 | `say` | u8 flags |
| 21 | `ret` | u8 flags |
| 22 | `lit` | u16 `id` |
| 23 | `sym` | u16 `id` |
| 24 | `shield` | none |
| 25 | `label` | u8 length, name bytes |
| 26 | `jmp` | u8 length, name bytes |
| 27 | `jz` | u8 length, name bytes |
| 28 | `jf` | u8 cc, u8 `slot`, u8 length, name bytes |
| 29 | `jfi` | u8 cc, i64 `value`, u8 length, name bytes |
| 30 | `inrange` | u8 `slot` |
| 31 | `trap` | none |
| 32 | `stepsum` | u8 `acc`, u8 `ind`, u8 `bound`, u8 length, head bytes |
| 33 | `pcount` | u8 `slot`, u8 length, slow bytes |

Names are raw bytes, not terminated. i64 and u16 and u32 are little-endian. i64 is two's complement.

Compare codes:

| Code | Name |
| --- | --- |
| 0 | `lt` |
| 1 | `le` |
| 2 | `gt` |
| 3 | `ge` |
| 4 | `eq` |
| 5 | `ne` |

Flag bits, set only when the field is true:

| Bit | Field |
| --- | --- |
| 1 | `proven` |
| 2 | `ref` |
| 4 | `dyn` |
| 8 | `bare` |
| 16 | `raw` |
| 32 | `foreign` |
| 64 | `direct` |

Object fields, when present, are emitted in this order:

- `store`, `say`, `ret`: `proven`, `ref`, `dyn`
- `add`: `bare`
- `addi`: `bare`
- `arg`, `argslot`: `raw`
- `call`: `foreign`, `direct`

`stepsum` fields are `op`, `acc`, `ind`, `bound`, `head`. `pcount` fields are `op`, `slot`, `slow`.

## Expression

```
u8 tag
payload
```

| Tag | Form | Payload |
| --- | --- | --- |
| 0 | number | i64 |
| 1 | name | u8 length, bytes |
| 2 | neg | expression |
| 3 | not | expression |
| 4 | and | expression, expression |
| 5 | or | expression, expression |
| 6 | bin | u8 operator, expression, expression |
| 7 | call | u8 length, name bytes, u8 argc, argc expressions |

Binary operators:

| Code | Operator |
| --- | --- |
| 0 | `+` |
| 1 | `-` |
| 2 | `*` |
| 3 | `/` |
| 4 | `%` |
| 5 | `<` |
| 6 | `<=` |
| 7 | `>` |
| 8 | `>=` |
| 9 | `==` |
| 10 | `!=` |

## Host

This file is the ask format. It does not grant memory, syscalls, libSystem, SIMD, Metal, or mapped devices. Those are permits in the language, listed in `docs/REFERENCE.md`. `chooseLoad` picks `f16`, `q8`, or `q4` and `full`, `partial`, or `stream` from the host RAM and the parameter count. A caller may override that pick. The Mac commands that compile, link, sign, and run are in `docs/MACOS.md` and `docs/MACOS_GPU.md`.
