# Aegis Programming

The language is Xae (pronounced "zay"). `llms.txt` points at the reference, the cookbook, and the error list.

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

`+`, `-`, and `*` on two vectors of the same length run element by element. A number on either side broadcasts. `vec / number` scales. `dot`, `norm`, `dist`, `matmul`, `softmax`, `rmsnorm`, `gelu`, `argmax`, and `attention` run on a packed numeric port (WebAssembly when the machine has it, the same loops in JavaScript when it does not). `lerp`, `clamp`, and `remap` cover the design cases. `matmul` takes two matrices, each a list of row vectors, or two rank-2 tensors. `attention` takes query, key, and value the same way.

A tensor is one contiguous buffer, rank 1 to 4:

```aegis
let w = tensor([2, 2], [1, 2, 3, 4], "f32")
say matmul(w, w)
```

`f64` and `f32` are compute dtypes. `f16` and `bf16` are storage: they round on the way in and promote on the way out. `shape`, `dtype`, `rank`, `at`, and `put` read that buffer. `t[i]` on a rank-1 tensor is a number. On a higher rank it is the next slice, still the same buffer.

A vector literal compiles to one template and is copied when it runs, so a later write cannot corrupt the template. `v[i] = n` updates that copy in place.

`say` writes a line. `let` introduces a name. `fn` defines a function. `#` starts a comment.

## A model, later

A transformer step is `attention`, then `rmsnorm`, then a `gelu` layer, then `matmul`. Those kernels exist, and so do a byte-pair tokenizer, one training step, a weight file, and an async GPU matmul. The studio example named Model is one attention step on two tokens, which is the shape, not a language model. `initModel` and `step` are a tiny next-token loop, not a trained transformer.

The loops live in [src/aegis/port/numeric.c](src/aegis/port/numeric.c). That file is the portable core: `gcc -O2` builds the native port, and the same source is compiled to WebAssembly for the studio. Dot, matmul, rmsnorm, silu, gelu, softmax, attention, and the training step run there when the module loads, and on the JavaScript loops when it does not. Weights allocated for a profile sit in the wasm arena, so a step does not copy them. Scalar programs also lower to C through `emitC`. The rest of a program still runs as JavaScript, because that is the machine the studio has. When a counted loop cannot overflow a safe integer, the compiler emits a raw add and the check stays on the path that can.

`saveModel` and `loadModel` write a little-endian checkpoint (`AGCK`). `saveTensor` and `loadTensor` write a packed bundle (`AGWT`). Both need `permit files`, and the host must grant a directory. The program cannot leave that directory.

Large f32 matmuls have an async batch entry, `gpuGemmBatch` / `coreGemmF32`. It uses WebGPU when a probe has succeeded and the product is large enough, and the same f32 loops otherwise. A synchronous Aegis program does not wait on the GPU. `foreign("dot", ...)` and the other names in that table are the only foreign calls, and they need `permit foreign`. The table is fixed. It does not load a library.

```aegis
let text = "to be or not to be"
let vocab = trainVocab(text, 8)
let ids = encode(vocab, text)
let model = initModel(vocab, 8)
say step(model, ids)
```

`trainVocab` learns byte-pair merges. `encode` and `decode` use that vocab. `initModel` builds a weight profile, and `step` runs one next-token pass and updates the weights in place. That is a training loop for a tiny model, not a trained language model.

The host is the program you write. It keeps the shields, the permits, and the control flow. On Node, a program the native backend can lower is compiled to C and executed directly: loops over buffers become C loops, a proved guard is one check in front of the loop, and the step, output, depth, and range caps live in that runtime. That C compiler is written in Aegis (`src/aegis/selfhost.aegis`). The TypeScript emitter builds it once; the resulting binary compiles later programs, including itself, and its C matches the bootstrap byte for byte. TypeScript remains the bootstrap seed, the bytecode listing in the studio, and the JavaScript engine the browser uses, because the browser has no C compiler. Closures and seals stay on that JavaScript engine. A reverse-mode tape in Aegis differentiates the transformer ops, and a stacked model trains through it. The GPU stays an async door for large f32 products. A synchronous training step does not wait on it.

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

`permit files` and `permit foreign` open those two effects and nothing else. A cap permit raises one limit and cannot pass the ceiling: `permit steps N`, `permit output N`, `permit depth N`, `permit range N`, `permit dim N`, `permit merges N`. The defaults stay in force until a permit raises them. There is no permit that turns a limit off.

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

`len` `str` `num` `type` `range` `abs` `floor` `min` `max` `sum` `push` `pop` `slice` `reverse` `join` `split` `upper` `lower` `contains` `hash` `dot` `norm` `dist` `lerp` `clamp` `remap` `relu` `softmax` `matmul` `tensor` `zeros` `shape` `dtype` `rank` `at` `put`

`clock` and `roll` need a permit. `readFile`, `writeFile`, `saveModel`, `loadModel`, `saveTensor`, and `loadTensor` need `permit files` and a host directory. `foreign` needs `permit foreign`. `push` and `pop` change the list you pass in. `reverse` and `slice` return a new list.

## Layout

The language lives in `src/aegis`:

- `lexer.ts` tokens
- `parser.ts` grammar
- `compile.ts` bytecode, shield proofs, and the register folds
- `vm.ts` stack core
- `kernel.ts` vector and tensor kernels
- `port/numeric.c` packed numeric core, native and wasm
- `machine.ts` wasm arena and the JavaScript fallback
- `gpu.ts` async f32 matmul, WebGPU or CPU
- `stdlib.ts` builtins
- `examples.ts` programs shipped in the studio

A run stops itself if it prints too much, recurses too deep, or takes too many cycles.
