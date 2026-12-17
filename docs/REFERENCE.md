# Xae language reference

Xae is pronounced "zay". This file is the language an AI should program against. Two runners accept that language today.

- The full language runs through `executeJs` (and the studio). `is` works here.
- The native subset runs through `compileMachine` to x86-64, Linux AArch64, or macOS arm64 Mach-O. It is integers, booleans, UTF-8 text, `[1, 2]` lists, `null`, `vec`, `seal`, `guard`, `range`, and `extern fn`. Anything else is a compile error. See the section "Native subset". The Mac commands are in `docs/MACOS.md`.

Examples under `examples/` are executed by the test suite. The expected lines are the matching `.out` file.

## Grammar

A program is a sequence of statements. A newline separates statements. `;` is also a separator. `#` or `//` starts a comment that runs to the end of the line. Spaces and blank lines do not matter. `{ ... }` groups statements and may span lines.

```
program    = { statement } ;
statement  = [ "let" ] name "=" expr
           | [ "fn" ] name "(" [ name { "," name } ] ")" block
           | "extern" "fn" name "(" [ name { "," name } ] ")"
           | "permit" name [ number ]
           | "if" expr block [ "else" ( statement | block ) ]
           | "while" expr block
           | "for" name "in" expr block
           | "return" expr
           | "guard" expr [ ":" expr ]
           | "say" expr
           | block
           | expr [ "=" expr ] ;
block      = "{" { statement } "}" ;
expr       = or ;
or         = and { "or" and } ;
and        = not { "and" not } ;
not        = { "not" } cmp ;
cmp        = add [ ( "==" | "!=" | "<" | "<=" | ">" | ">=" | "is" type ) add ] ;
add        = mul { ( "+" | "-" ) mul } ;
mul        = unary { ( "*" | "/" | "%" ) unary } ;
unary      = ( "-" unary ) | postfix ;
postfix    = primary { "(" [ expr { "," expr } ] ")" | "[" expr "]" | "." name } ;
primary    = number | string | "true" | "false" | "null"
           | name | "(" expr ")"
           | "[" [ expr { "," expr } ] "]"
           | "vec" "[" [ expr { "," expr } ] "]"
           | "seal" "{" [ name ":" expr { "," name ":" expr } ] "}"
           | "fn" "(" [ name { "," name } ] ")" block ;
```

`and` and `or` stop at the first decisive operand and return that operand, not only `true` or `false`. A comparison does not chain: `1 < 2 < 3` is `(1 < 2) < 3`, one comparison whose right side is an addition, not three numbers compared together.

Names are letters, digits, and `_`, and do not start with a digit. Strings use double quotes. Escapes are `\n`, `\t`, `\\`, and `\"`.

## Keywords

`let`, `fn`, `if`, `else`, `while`, `for`, `in`, `return`, `guard`, `say`, `permit`, `seal`, `vec`, `true`, `false`, `null`, `and`, `or`, `not`, `is`.

`extern` is not a keyword. It is the identifier `extern` only in the form `extern fn`.

## Numbers and the shield

A numeric literal is a safe integer: at most `2^53 − 1` in magnitude, which is `9007199254740991`. A larger literal is rejected.

On the native machine every stored, returned, printed, or passed integer is checked against that same bound unless the checker has already proved it sits inside. Signed 64-bit wrap also traps. Division or remainder by zero traps. The program exits with status 1 and prints nothing for that trap.

```
say 20 / 3
say 20 % 3
say (0 - 7) / 2
```

Expected output:

```
6
6
-3
```

`say 1 / 0` compiles on the native machine and traps when it runs. See `examples/errors/divzero.xae`.

In the full language, numbers are JavaScript numbers. Overflow becomes non-finite rather than a native trap. Prefer the native subset when the shield matters.

## Booleans and truth

`true` and `false` are booleans. Comparisons return a boolean in the full language and `0` or `1` on the native machine.

Truth is not the same in the two runners.

- Full language: only `false` and `null` are false. `0` is true. `guard 0` passes.
- Native subset: `0` and `null` are false, the same test `if`, `while`, and `guard` use. `guard 0` fails. `examples/hw/null.xae` prints `null`, `1`, `0`, `1`, `5`, `null`, and `0`.

`examples/lang/truth.xae` prints:

```
true
5
true
```

`not false` is `true`. `true and 5` returns `5` because `and` returns the operand it keeps. `null == null` is `true`.

## Text

A string is text. `+` concatenates. `len` is the length. A negative index counts from the end. `s[i]` is the character at that index.

On the native machine text is UTF-8. `len` counts Unicode code points, and `s[i]` is one code point, including a negative index from the end. `examples/hw/utf8.xae` prints `café`, `4`, `é`, `你`, `1`, and `a你`. ASCII matches `examples/hw/values.xae`.

In the full language, `len` is the JavaScript string length (UTF-16 code units). `examples/lang/text.xae` prints:

```
café
4
1
ab
```

`你` is one code unit there. The native machine agrees on these examples because each character is one code point.

## Lists

`[1, 2, 3]` is a list. It runs in the full language and on the native machine. `vec` stays the packed vector of numbers. A list may hold numbers, text, and other values. `==` compares items. `examples/hw/list.xae` is the native run of the same program.

`examples/lang/list.xae` prints:

```
[1, 2, 3]
3
1
[9, 2, 3]
```

`len` is the number of items. `xs[i]` reads. `xs[i] = n` updates. A negative index counts from the end.

## Vectors

`vec [1, 2, 3]` is a packed vector of numbers. This is the native list of numbers. Index, update, `len`, and `+` `-` `*` with another vector or a number are in. Lengths must match. `vec / vec` is an error (`divide a vector by a number`). A vector divided by zero traps. `==` compares elements.

From `examples/hw/values.xae`:

```
say v[1]     # 2
v[0] = 9
say v        # vec [9, 2, 3]
say v + 1    # vec [10, 3, 4]
```

The native vector holds safe integers, not floating-point values. A reference stored into a slot is rejected (`vector slots hold numbers` or `vec expects numbers`).

A vector or record that is no longer held is reused. `examples/hw/temps.xae` builds one `vec` per pass and prints `2` for `go(3)`. The values that are still held must fit in the heap ceiling, one quarter of host RAM. Past that the runtime stops with `out of memory`.

## Records

`seal {a: 1, b: "z"}` is a closed record. Fields are read and written with `.name`. A missing field is `no field 'name' on this seal`. Assigning a new name is `can't add 'name' — the seal is closed`. `.` on a non-seal is `'.' expects a seal`.

```
let s = seal {a: 1, b: "z"}
say s.b
s.a = 5
say s.a
```

Expected output:

```
z
5
```

Field order is the order written in the seal.

## Guard

`guard` is only legal inside a function. `guard cond` stops the program when the condition is false for that runner. The default message is `guard failed`. `guard cond : message` evaluates `message` only on failure and shows it.

Native, from `examples/hw/guard.xae`:

```
fn need(n) {
  guard n > 0 : "need n"
  return n
}
say need(4)
```

Output is `4`. `say need(0)` exits 1 and the error text contains `need n` (`examples/errors/guard.xae`).

## Ranges and loops

`while cond { ... }` repeats while the condition is true for that runner.

`for i in range(...)` walks integers.

- `range(n)` is `0, 1, ..., n - 1`.
- `range(start, end)` uses step `1` and stops before `end`.
- `range(start, end, step)` reads `step` once. A positive step walks while `i < end`. A negative step walks while `i > end`. Step `0` is an error.

`examples/hw/range.xae` prints `45` and `20` (`0+2+4+6+8`).

On the native machine a constant step is folded while compiling. A constant step of `0` is `range() step cannot be 0` at compile time. A computed step of `0` traps at run time with the same message.

The full language also limits how many steps a `range` may take. The default cap is 100000. Raise it with `permit range <n>` up to 10000000.

## Functions

The canonical form, which is what `examples/` and `format(source)` use:

```
sum(n) {
  s = 0
  i = 0
  while i < n {
    s = s + i
    i = i + 1
  }
  s
}
say sum(10)
```

Output is `45` (`examples/hw/sum.xae`). A function written without `fn` returns its last expression. `return` still leaves early, and an empty `return` is outside the native subset.

The older spelling is still a program:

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
```

With the `fn` keyword, a trailing expression is not a return. `return` carries the value, as before. `format(source, "human")` prints this spelling. `docs/SYNTAX.md` is the token count that chose the shorter form.

A function may call itself. `examples/hw/fib.xae` prints `0`, `1`, and `55` for `fib(0)`, `fib(1)`, and `fib(10)`.

Names are local to the block that binds them. `name = expr` introduces `name` when it is new and assigns it when it is already bound. `let` still does the introduction. `extern fn` keeps both words.

## extern fn and permit foreign

Effects and caps stay shut until a top-level `permit` opens them.

Effect permits: `clock`, `entropy`, `files`, `foreign`.

Cap permits, each followed by a positive integer: `steps`, `output`, `depth`, `range`, `dim`, `merges`. A cap cannot exceed its ceiling (`permit steps cannot exceed 100000000`, and the same shape for the others).

`permit` inside a function or a block is `'permit' is only allowed at the top level`.

Native calls to C:

```
permit foreign
extern fn add1(n)
```

`extern fn` is legal only after `permit foreign`. It takes at most six integer arguments. The generated call uses the platform ABI and the C symbol `add1`, not `xae_add1`. `cHeader` prints `int64_t` prototypes so C can call `xae_name`. A program that is only functions emits no `main`.

`examples/hw/extern.xae` declares `add1` and then calls the Xae function `go`, so the file runs without a separate C file. Output is `42`. To call C, `say add1(41)` and link a definition `int64_t add1(int64_t n)`.

`permit foreign` without the permit, then `extern fn`, is `extern needs permit foreign`.

## Host access

These calls compile only after the matching top-level permit. Without it the message is `name needs permit name`.

| Call | Permit | What you get |
| --- | --- | --- |
| `mem(n)` | `memory` | A raw pointer to `n` zeroed bytes in the heap. |
| `syscall(0)` | `syscall` | The process id, through the Linux syscall path. |
| `libcall(0)` | `libsystem` | The process id. On macOS this is libSystem. |
| `simd(a, b)` | `simd` | `a + b` with NEON on arm64 and SSE2 on x86-64. |
| `gpu(0)` | `metal` | `0` when this process has no Metal device. |
| `devmap(0)` | `device` | `1` after an anonymous page is mapped and released. |
| `layer(n)` | `layer` | `n` for layers 0 through 6, otherwise `-1`. |

`examples/hw/access.xae` prints `1`, `1`, `1`, `5`, `0`, `1`, `0`, and `6`. From TypeScript, `layerInfo(n)` in `src/xae/layers.ts` is the same list, and `chooseLoad` in `src/xae/hw/load.ts` picks `f16`, `q8`, or `q4` plus `full`, `partial`, or `stream`. Pass `dtype` or `strategy` to override. A choice that does not fit returns `{ ok: false, reason }`.

## Kernels

`runKernel(source, name, args)` executes one function from the native instruction list on the CPU. It uses the same overflow and divide-by-zero rules as the assembly. It does not launch a GPU.

```
runKernel("fn first() {\n  let v = vec [4, 5]\n  return v[0]\n}\n", "first", [])
```

returns `{ value: 4n }`.

`compileMachine(source, { target: "ptx" })` prints PTX for the same list. This tree has no device and does not load that text.

`compileMachine(source, { target: "aarch64-macos", box: false })` prints an Apple arm64 Mach-O listing. The option string is `aarch64-macos`. `docs/MACOS.md` is the assemble, link, and ad-hoc sign sequence.

`compileMachine(source, { target: "metal", box: false })` prints Metal Shading Language. `docs/MACOS_GPU.md` is the Mac build. On this machine the same kernels run on the CPU.

The full language also has `tensor`, `matmul`, `softmax`, and the other names in `src/xae/stdlib.ts`. Those run in the interpreter and the numeric port. They are not the native subset.

## The predictor

The native compiler asks a sealed predictor for a replacement of some instruction sequences. It is on by default (`compileMachine(source)`). Turn it off with `compileMachine(source, { box: false })`.

A proposal is emitted only after a small checker proves it has the same result for every input the program can see. Stores, calls, and prints are part of that proof. If the proof fails, the proposal is rolled back and the ordinary program runs. The program's result does not change. How the predictor chooses a proposal is not part of this language.

## Native subset, in one list

In: integers inside the shield, `true` / `false` as `1` / `0`, `and` / `or` / `not`, UTF-8 text, `[1, 2]` lists, `null`, `vec`, `seal`, `len`, index and update, `guard`, `if` / `while` / `for` / `range`, functions, `say`, `extern fn` after `permit foreign`, and `mem`, `syscall`, `libcall`, `simd`, `gpu`, `devmap`, `layer` after their permits.

Out: `is`, anonymous functions, and anything the message names `outside the x86-64 subset`.
