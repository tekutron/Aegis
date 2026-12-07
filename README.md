# Aegis Programming

Aegis is a programming language that compiles to a sealed core. A `guard` is a shield. If the core can prove it, the check is erased and costs nothing. If the core can prove it is false, the program is refused before it runs. If neither can be proved, the shield stays and stops the program on that line.

Effects stay shut. `clock` and `roll` do nothing until a `permit` opens them. Integers trap on overflow instead of wrapping. A `seal` cannot grow new fields.

The studio lexes, compiles, and runs Aegis in the browser. Nothing is sent to a server.

Licensed under the [MIT License](LICENSE).

## A program

```aegis
fn transfer(balance, amount) {
  guard balance is number
  guard amount is number
  guard amount > 0 : "amount must be positive"
  guard amount <= balance : "shield holds"
  guard balance is number
  return balance - amount
}

let vault = seal { owner: "ada", balance: 80 }
say transfer(vault.balance, 25)
```

The second `guard balance is number` is erased. `balance` was already proved to be a number, and nothing in the function assigns it.

A `for` over `range` compiles to a JavaScript loop, which the machine can optimize. The listing in the studio is still the sealed core: proved shields are erased there, and an impossible shield is refused before the run.

## Vectors

Vectors are packed numbers. They are the working type for a small model and for a layout.

```aegis
let x = vec [1, 0, 1]
let w = vec [1, -2, 1]
say relu(dot(w, x))

let start = vec [0, 0]
let end = vec [12, 8]
say lerp(start, end, 0.5)
```

`+`, `-`, and `*` on two vectors of the same length run element by element. A number on either side broadcasts. `vec / number` scales. `dot`, `norm`, `dist`, `matmul`, `softmax`, `rmsnorm`, `gelu`, `argmax`, and `attention` are native loops over that packing. `lerp`, `clamp`, and `remap` cover the design cases. `matmul` takes two matrices, each a list of row vectors. `attention` takes query, key, and value matrices the same way.

A vector literal compiles to one template and is copied when it runs, so a later write cannot corrupt the template. `v[i] = n` updates that copy in place.

`say` writes a line. `let` introduces a name. `fn` defines a function. `#` starts a comment.

## A model, later

A transformer step is `attention`, then `rmsnorm`, then a `gelu` layer, then `matmul`. Those kernels exist. A tokenizer, a training loop, a weight file, and a GPU do not. The studio example named Model is one attention step on two tokens, which is the shape, not a language model.

The same loops are in [src/aegis/port/numeric.c](src/aegis/port/numeric.c). That file is the portable core: compile it with any C compiler, and a GPU port starts there instead of in the JavaScript host. In this engine, `dot` and `matmul` run on a WebAssembly port of those loops when the machine has one, and on the same JavaScript loops when it does not. `silu` is the activation beside `gelu`. Scalar programs also lower to C through the port emitter (`emitC`), so a `for` over `range` can be built as a native binary. The rest of a program still runs as JavaScript, because that is the machine the studio has. When a counted loop cannot overflow a safe integer, the compiler emits a raw add and the check stays on the path that can.

```aegis
let text = "to be or not to be"
let vocab = trainVocab(text, 8)
let ids = encode(vocab, text)
let model = initModel(vocab, 8)
say step(model, ids)
```

`trainVocab` learns byte-pair merges. `encode` and `decode` use that vocab. `initModel` builds a weight profile, and `step` runs one next-token pass and updates the weights in place. That is a training loop for a tiny model, not a trained language model.

The host is the program you write. It keeps the shields, the permits, and the control flow. Number work goes through one door, [src/aegis/core.ts](src/aegis/core.ts). A loop that reads vector lanes compiles to raw arithmetic in that same host, so a dot written in Aegis does not call out. WebAssembly is used only when one call for the whole array is faster than that loop: `dot` from length 64, `matmul` from 128 multiplies. Smaller work stays in Aegis, which is the case where a foreign call would be slower. The GPU is not on that door. A synchronous program cannot wait for it, so the studio only probes a 2×2 product.

## Values

| Kind | Written as | Ask with |
| --- | --- | --- |
| number | `10`, `3.5` | `n is number` |
| text | `"Aegis"` | `s is text` |
| bool | `true`, `false` | `b is bool` |
| list | `[1, 2, 3]` | `xs is list` |
| seal | `seal { name: "ada" }` | `row is seal` |
| vector | `vec [1, 2, 3]` | `w is vec` |
| function | `fn(n) { return n }` | `f is fn` |
| null | `null` | `x is null` |

Only `false` and `null` are falsy. `0` and `""` still pass an `if` or a `guard`.

`+` adds numbers. If either side is text, it joins them. Integer `+`, `-`, and `*` trap with `integer overflow` instead of wrapping past the safe integer range. `and` / `or` short-circuit and return the deciding value.

## Shields

`guard` is allowed only inside a function.

```aegis
fn fib(n) {
  guard n is number : "fib needs a number"
  guard n >= 0 : "fib needs n >= 0"
  if n < 2 { return n }
  return fib(n - 1) + fib(n - 2)
}
```

The text after `:` is the breach message. Without it, a failed guard says `guard failed`. A shield the core can prove is omitted from the bytecode. A shield the core can disprove is a compile error: `shield is impossible`.

## Seals

```aegis
let vault = seal { owner: "ada", balance: 80 }
say vault.owner
vault.balance = 55
```

Field names are fixed at the seal. `vault.note = "x"` is refused. Fields are read and written with `.name`, not an index.

## Permits

```aegis
permit clock
permit entropy

say clock()
say roll(6)
```

`permit` is only allowed at the top level, not inside a function or a block. `clock()` without `permit clock` stops with `clock() is sealed`. `hash(text)` is pure and needs no permit. `say` is the program's output port, not an effect you permit.

## Flow

```aegis
if n % 15 == 0 {
  say "FizzBuzz"
} else if n % 3 == 0 {
  say "Fizz"
} else {
  say n
}

while n < 3 {
  n = n + 1
}

for item in range(1, 4) {
  say item
}
```

`range(end)`, `range(start, end)`, and `range(start, end, step)` follow the half-open interval used by most languages: `range(1, 4)` is `1, 2, 3`. A `for` over a direct `range(...)` call does not build the list.

## Builtins

`len` `str` `num` `type` `range` `abs` `floor` `min` `max` `sum` `push` `pop` `slice` `reverse` `join` `split` `upper` `lower` `contains` `hash` `dot` `norm` `dist` `lerp` `clamp` `remap` `relu` `softmax` `matmul`

`clock` and `roll` need a permit. `push` and `pop` change the list you pass in. `reverse` and `slice` return a new list.

## Layout

The language lives in `src/aegis`:

- `lexer.ts` tokens
- `parser.ts` grammar
- `compile.ts` bytecode, shield proofs, and the register folds
- `vm.ts` stack core
- `kernel.ts` vector kernels for models and layout
- `stdlib.ts` builtins
- `examples.ts` programs shipped in the studio

A run stops itself if it prints too much, recurses too deep, or takes too many cycles.
