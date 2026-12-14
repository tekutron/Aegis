# Xae cookbook

Short programs for the jobs that come up first. Each one matches a file under `examples/` unless the section says it is full-language only. Run the native ones with `compileMachine`. Run the full-language ones with `executeJs`.

## Count and sum

`examples/hw/sum.xae` sums `0 .. n-1`. `say sum(10)` prints `45`. `say sum(0)` prints `0`.

`examples/hw/range.xae` is the same walk with `for`:

```
fn total(n) {
  let t = 0
  for i in range(n) {
    t = t + i
  }
  return t
}
```

`range(0, n, 2)` keeps the even indexes. Step `2` over `0 .. 10` sums to `20`.

## A guard in front of the work

`examples/hw/guard.xae`:

```
fn need(n) {
  guard n > 0 : "need n"
  return n
}
```

`say need(4)` prints `4`. `need(0)` stops. On the native machine the process status is 1 and the message is `need n`.

## Text

Native UTF-8 (`examples/hw/utf8.xae` and `examples/hw/values.xae`):

```
say "a" + "b"
say len("hi")
say "ab"[-1]
```

prints `ab`, `2`, `b`.

The same characters in the full language (`examples/lang/text.xae`):

```
say "café"
say len("café")
say len("你")
```

prints `café`, `4`, `1`.

## A temporary vector in a loop

`examples/hw/temps.xae` keeps only the latest vector. Each pass drops the previous one, so the loop is not limited to how many vectors fit in 1 MiB at once. `say go(3)` prints `2`.

## A vector and a record

```
let v = vec [1, 2, 3]
v[0] = 9
say v + 1

let s = seal {a: 1, b: "z"}
s.a = 5
say s.a
```

`v + 1` is `vec [10, 3, 4]`. `s.a` is `5`. Adding a field that was not in the seal stops with `can't add 'name' — the seal is closed`.

## A list

`examples/hw/list.xae` is `[1, 2, 3]` on the native machine. `say` prints `[1, 2, 3]`, then `3`, `1`, and `[9, 2, 3]` after the update. `vec` is still the packed vector. `examples/hw/null.xae` prints `null`. `null` is false in `if`, `while`, and `guard`. `0` is still false on this machine.

## Calling C

Declare the C function after the permit, then call it. The symbol is the name you wrote, with at most six integer arguments.

```
permit foreign
extern fn add1(n)
say add1(41)
```

Link the assembly with a C file:

```
#include <stdint.h>
int64_t add1(int64_t n) { return n + 1; }
```

The other direction is `cHeader(source)`, which prints `int64_t xae_name(...)` prototypes. A file that contains only functions does not emit `main`, so the C file owns the entry point.

`examples/hw/extern.xae` checks that the declaration compiles, and calls a Xae function so the example runs with no extra C. Output is `42`.

## A kernel on the CPU

`runKernel` takes the source of a function, the function name, and the arguments.

```
fn first() {
  let v = vec [4, 5]
  return v[0]
}
```

`runKernel(source, "first", [])` is `{ value: 4n }`. The same source with `target: "ptx"` is a PTX listing. It is not launched on a device in this tree. `target: "metal"` is Metal Shading Language for the function, and `runKernel` still returns the CPU result. `docs/MACOS_GPU.md` builds the Metal tool. The CPU execution is the one the tests check.

## Recursion

`examples/hw/fib.xae` is the direct recursive definition. `fib(10)` is `55`. The native machine keeps the argument live across the call. A result that does not fit in the 53-bit shield traps.
