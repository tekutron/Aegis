# Xae errors

The message text is what the compiler or the runtime raises. The native column is `compileMachine` / the native heap. The language column is the parser and `executeJs`. When a message exists only on one runner, the other column says so.

## Parse

| Message | Cause | Fix |
| --- | --- | --- |
| `unterminated string` | A `"` was not closed before the end of the line. | Close the quote, or use `\n` instead of a raw newline. |
| `unknown escape '\X'` | The only escapes are `\n`, `\t`, `\\`, and `\"`. | Remove the escape or use one of those four. |
| `unexpected character '…'` | The character is not part of the grammar. | Delete it or put it inside a string. |
| `'else' without a matching 'if'` | `else` does not follow an `if`. | Attach it to the `if`, or delete it. |
| `can't assign to that` | The left side of `=` is not a name, an index, or a field. | Assign to `name`, `a[i]`, or `a.field`. |
| `expected an expression` | A statement or a list ended where a value was required. | Write the missing value. |
| `expected a new line after the statement` | Two statements sit on one line with no newline or `;`. | Break the line or insert `;`. |
| `'return' is only allowed inside a function` | Same shape for `guard`. | Move it inside `fn`. |
| `'permit' is only allowed at the top level` | `permit` is inside a function or a block. | Move it above the first function. |
| `unknown permit 'name' — clock, entropy, files, foreign, memory, syscall, libsystem, simd, metal, device, layer, or a cap (steps, output, depth, range, dim, merges)` | The name is not an effect or a cap. | Use one of the names in the message. |
| `permit NAME expects a positive integer` | A cap permit is missing a positive integer. | Write `permit steps 1000000`. |
| `permit NAME cannot exceed N` | The cap is above the ceiling. | Use a smaller number. Ceilings: steps 100000000, output 100000, depth 2000, range 10000000, dim 4096, merges 16384. |
| `permit 'name' is already open` | The same permit appears twice. | Keep one. |
| `duplicate parameter 'name'` | The same parameter is listed twice. | Rename one. |
| `duplicate field 'name'` | A seal literal repeats a field. | Keep one definition. |
| `unknown type 'name'` | `is` was given a type that does not exist. | Use `number`, `text`, `bool`, `list`, `fn`, `null`, `seal`, `vec`, `tensor`, `vocab`, or `profile`. |
| `expected a type name` | `is` has no type after it. | Write `is number` or another type. |
| `expected ']'` / `expected ')'` / `expected '}'` / `expected ':'` | The closer or the colon is missing. | Add the token the message names. |

## Full language, while running

| Message | Cause | Fix |
| --- | --- | --- |
| `'name' is not defined` | The name was never bound. | Introduce it with `let`, or call a real builtin. |
| `'name' is not defined — use let` | An assignment reached a name that is not in scope. A source line `name = expr` binds a new name, so this is not that line. | Bind it in the block that uses it. |
| `can't reassign builtin 'name'` | Assignment to `len` or another builtin. | Use a different name. |
| `'name' is already declared in this scope` | A second `let` or `fn` uses the same name. | Rename one, or assign instead of `let`. |
| `NAME() expects N argument(s), got M` | Wrong arity. | Pass the number of arguments the message says. |
| `can only call functions` | The callee is not a function. | Call a `fn` or a builtin. |
| `len() expects text, a list, a vector, or a tensor` | `len` saw a number, a boolean, a seal, or null. | Pass text, a list, a `vec`, or a tensor. |
| `num() expects text or a number` | `num` saw some other value. | Pass text or a number. |
| `num() could not read a number` | The text is empty or not numeric. | Pass digits. |
| `for expects a list, text, vector, or rank-1 tensor` | `for` walked something else. | Use `range`, a list, text, a vec, or a rank-1 tensor. |
| `NAME() is sealed — add 'permit EFFECT'` | `clock`, `roll`, or another sealed builtin. | Add the permit at the top of the file. |
| `division by zero` | `/` or `%` by zero in the interpreter. | Guard the divisor, or handle the zero case. |
| `shield stopped the program — too much output` | More lines than the output cap. | Print less, or `permit output N`. |
| `shield stopped the program — call stack too deep` | Recursion or calls exceeded the depth cap. | Shrink the recursion, or `permit depth N`. |
| `guard failed` | `guard` with no message, and the condition was false. | Fix the condition or add `: "message"`. |

`guard` with a message shows that message. In the full language `0` does not fail a guard. `false` and `null` do.

## Native compiler

These are `compileMachine` failures. The program does not assemble.

| Message | Cause | Fix |
| --- | --- | --- |
| `only safe integer literals are in this subset` | A literal is outside `±(2^53 − 1)`. | Compute it, or stay inside the shield. |
| `operator OP is outside this hardware subset` | The operator is not `+ - * / %` or a comparison. | Rewrite it with those operators. |
| `expression is outside the x86-64 subset` | `is`, an anonymous function, or another form the native subset does not lower. | Run `executeJs`, or stay inside the native list in `docs/REFERENCE.md`. |
| `empty return is outside the x86-64 subset` | `return` with no value. | `return 0` or the value you mean. |
| `STMT is outside the x86-64 subset` | A statement the native subset does not lower. | Stay inside the list in `docs/REFERENCE.md`. |
| `for expects range()` | `for` is not walking a `range` call. | Write `for i in range(...)`. |
| `range() takes 1, 2, or 3 integers` | The wrong number of arguments. | Use one of those forms. |
| `range() step cannot be 0` | The step is the constant `0`. | Use a non-zero step. A computed zero traps at run time with the same text. |
| `extern needs permit foreign` | `extern fn` appears before `permit foreign`. | Put `permit foreign` at the top. |
| `this target passes at most 6 arguments` | A function or an extern has a seventh parameter. | Split the call. |
| `name NAME is reserved` | The function is named `main`, `printf`, or `exit`. | Rename it. Those are the runtime's. |
| `unbound name` | A name is used and never bound in the native program. | Add `let` or a parameter. |
| `duplicate name` | The same name is bound twice in one block. | Rename one. |
| `bad call name` | The callee is missing or the arity does not match. | Define it with the same number of parameters. |
| `expression is too wide for this frame` | One expression needs more than 24 scratch slots. | Split the expression. |
| `too many locals` | Locals plus scratch exceed 48. | Split the function. |
| `parse failed` | The parser threw and the native compiler wrapped it. | Fix the syntax. The wrapped text is the parser message. |

## Native runtime

The process exits with status 1. Integer traps print nothing. `guard` and heap errors print the message on stderr.

| Message | Cause | Fix |
| --- | --- | --- |
| `integer overflow` | A result left `±(2^53 − 1)`, or a signed 64-bit operation wrapped. | Shrink the value. The trap is the shield working. |
| `division by zero` | `/` or `%` by zero. `examples/errors/divzero.xae` compiles and traps. | Test the divisor first. |
| `range() step cannot be 0` | A computed range step was zero. | Pass a non-zero step. |
| `out of memory` | The values still held do not fit under the heap ceiling (one quarter of host RAM), a page could not be committed, or a printed value did not fit the show buffer. A temporary that dies at the end of a loop is reused. | Keep fewer values live at once, or print a shorter value. |
| `could not read host memory` | The runtime could not read `hw.memsize` or `sysinfo`. | Run on a host that reports its RAM. |
| `mem needs permit memory` | `mem` was called with no `permit memory`. The same shape is `syscall` / `permit syscall`, `libcall` / `permit libsystem`, `simd` / `permit simd`, `gpu` / `permit metal`, `devmap` / `permit device`, and `layer` / `permit layer`. | Open the permit at the top of the file. See `examples/hw/access.xae` and `examples/errors/permit.xae`. |
| `guard failed` | `guard` with no message saw a zero condition. | Change the condition or add a message. |
| `need n` and any other guard message | The message expression on a failing guard. | Same as `guard failed`, with your text. |
| `len() expects text, a list, a vector, or a tensor` | `len` of a number. | Pass text or a `vec`. |
| `only text and lists can be indexed` | Index of a number or other non-indexable value. | Index text or a `vec`. |
| `text index out of range` | The index is outside the string, or the value was not text when text was required. | Use an index from `-len` to `len - 1`. |
| `vector index out of range` | The index is outside the vector. | Same bound as text. |
| `vector slots hold numbers` | An update tried to store a reference in a `vec`. | Store an integer. |
| `vec expects numbers` | A `vec` literal or fill saw a reference. | Pass integers. |
| `vector is too large` | Length above 100000 or negative. | Shrink it. |
| `vector lengths differ` | `+`, `-`, or `*` of vectors with different lengths. | Use vectors of the same length. |
| `divide a vector by a number` | `vec / vec`. | Divide by a number. |
| `seal is too large` | More than 256 fields, or a negative count. | Shrink the seal. |
| `'.' expects a seal` | `.name` on a non-seal. | Use a `seal`. |
| `no field 'name' on this seal` | The field was never defined. | Add it to the seal literal. |
| `can't add 'name' — the seal is closed` | Assignment of a new field. | Update an existing field only. |
| `sealed records use .field, not an index` | `seal[i]`. | Write `seal.field`. |
| `expected a reference` | A runtime operation needed a pointer and got an integer. | Pass the `vec`, text, or seal. |
| `can't add those values` | `+` of two values the vector helper does not add. | Add numbers, or a vector and a number, or two vectors. |
| `expects numbers` | The same helper saw a mix it does not support. | Stay on numbers and vectors. |
| `fuel` | The reference interpreter or `runKernel` ran past its step budget. | Shrink the input, or run the assembled binary. |
