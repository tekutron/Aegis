# Aegis Programming

Aegis is a small programming language with shields built in. A `guard` runs before a function body can continue. If it fails, the program stops on that line.

The studio in this project lexes, parses, and runs Aegis in the browser. Nothing is sent to a server.

Licensed under the [MIT License](LICENSE).

## A program

```aegis
fn withdraw(balance, amount) {
  guard balance is number
  guard amount is number
  guard amount > 0 : "amount must be positive"
  guard amount <= balance : "shield holds — not enough funds"
  return balance - amount
}

say withdraw(80, 25)
```

`say` writes a line. `let` introduces a name. `fn` defines a function. `#` starts a comment.

## Values

| Kind | Written as | Ask with |
| --- | --- | --- |
| number | `10`, `3.5` | `n is number` |
| text | `"Aegis"` | `s is text` |
| bool | `true`, `false` | `b is bool` |
| list | `[1, 2, 3]` | `xs is list` |
| function | `fn(n) { return n }` | `f is fn` |
| null | `null` | `x is null` |

Only `false` and `null` are falsy. `0` and `""` still pass an `if` or a `guard`.

`+` adds numbers. If either side is text, it joins them. `and` / `or` short-circuit and return the deciding value.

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

The text after `:` is the breach message. Without it, a failed guard says `guard failed`.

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

`range(end)`, `range(start, end)`, and `range(start, end, step)` follow the half-open interval used by most languages: `range(1, 4)` is `1, 2, 3`.

## Builtins

`len` `str` `num` `type` `range` `abs` `floor` `min` `max` `sum` `push` `pop` `slice` `reverse` `join` `split` `upper` `lower` `contains`

`push` and `pop` change the list you pass in. `reverse` and `slice` return a new list.

## Layout

The language lives in `src/aegis`:

- `lexer.ts` tokens
- `parser.ts` grammar
- `interpret.ts` tree-walk evaluator
- `stdlib.ts` builtins
- `examples.ts` programs shipped in the studio

A run stops itself if it prints too much, recurses too deep, or takes too many steps.
