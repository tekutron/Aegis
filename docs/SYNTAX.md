# Syntax for an AI reader

The canonical source form drops three words the compiler can infer: `fn`, `let`, and a final `return`. Braces, `if`, `while`, `for`, `guard`, and `say` stay. They keep the grammar unambiguous. `fn`, `let`, and `return` are still accepted, so an older program runs unchanged.

`format(source)` prints the canonical form. `format(source, "human")` puts the three words back.

A function written without `fn` returns its last expression. A function written with `fn` still needs `return`; that is the old rule, and it is why existing programs do not change meaning. `name = expr` introduces `name` when that name is new in the block. A later `name = expr` assigns.

## Token counts

Counted with tiktoken `o200k_base` and `cl100k_base` over every file in `examples/`. On this text the two tokenizers returned the same counts. Human is `format(source, "human")`. Compact is the canonical form. Numeric replaces the keywords in the human form with the opcodes `fn=10`, `let=11`, `return=12`, `while=13`, `say=14`, `if=15`, `else=16`, `guard=17`, `for=18`, `in=19`, and the same idea for `permit`, `extern`, `vec`, `seal`, `and`, `or`, `not`, `true`, `false`, and `null`.

| Program | Human | Compact | Numeric |
| --- | ---: | ---: | ---: |
| errors/divzero.xae | 7 | 7 | 7 |
| errors/guard.xae | 26 | 24 | 28 |
| hw/extern.xae | 27 | 25 | 29 |
| hw/fib.xae | 49 | 47 | 52 |
| hw/guard.xae | 26 | 24 | 28 |
| hw/hello.xae | 4 | 4 | 4 |
| hw/list.xae | 70 | 67 | 71 |
| hw/null.xae | 59 | 57 | 75 |
| hw/range.xae | 90 | 84 | 98 |
| hw/sum.xae | 57 | 53 | 61 |
| hw/temps.xae | 60 | 55 | 66 |
| hw/utf8.xae | 35 | 35 | 35 |
| hw/values.xae | 88 | 86 | 90 |
| lang/list.xae | 35 | 34 | 35 |
| lang/text.xae | 24 | 24 | 24 |
| lang/truth.xae | 39 | 37 | 50 |
| **Total** | **696** | **663** | **753** |

Compact is 33 tokens under human, **−4.7%**. Numeric is 57 tokens over human, **+8.2%**. Short English words are already one token. Replacing `while` with `13` does not save a token, and `null` becomes `29`, which is two tokens in these encodings. The compact form wins because it deletes words, not because it renames them.

## Parse and compile time

Mean of 200 runs, parsing or compiling all 16 example files in one pass, on this machine, `box: false` for compile. The numeric form has no parser.

| Form | Parse | Compile |
| --- | ---: | ---: |
| Human | 0.178 ms | 1.193 ms |
| Compact | 0.088 ms | 0.613 ms |
| Numeric | — | — |

Compact is about half the time of the human form on this set. `scripts/syntax-bench.mjs` repeats the timing. The token table above was counted from the same human and compact strings.

## Error rate

No separate model was asked to rewrite the cookbook in each form, so there is no measured error rate. The compact form keeps the braces and the words that mark control flow. A missing final `return` is the value of the last expression only when `fn` was omitted, which is the case the formatter writes. That removes one reason an otherwise finished function returns nothing. It is not a substitute for a measured failure count.

## Interchange bytes

`encodeAir` / `decodeAir` in `src/xae/air.ts` write a parsed program as bytes. The first four bytes are `XAIR`. The next two are version `1` as a little-endian unsigned 16-bit integer. A different magic or version is rejected. The test suite round-trips every shape used by `examples/hw/sum.xae` and checks that a bad magic throws.

## Permits

Host calls stay closed until a top-level permit. The canonical spelling is the same as any other program:

```
permit memory
say mem(16) > 0
```

`mem` needs `permit memory`. `syscall` needs `permit syscall`. `libcall` needs `permit libsystem`. `simd` needs `permit simd`. `gpu` needs `permit metal`. `devmap` needs `permit device`. `layer` needs `permit layer`. Missing one is a compile error. `examples/hw/access.xae` opens all of them. `layerInfo` in `src/xae/layers.ts` lists layers 0 through 6. `chooseLoad({ ramBytes, params, metal })` picks how a model is stored. Pass `dtype` or `strategy` to override that pick.
