export interface Example {
  id: string;
  title: string;
  blurb: string;
  source: string;
}

export const examples: Example[] = [
  {
    id: "core",
    title: "Core",
    blurb: "Proved shields cost nothing",
    source: `# Proved shields are erased. The second balance check never runs.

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

fn sumTo(n) {
  guard n is number
  guard n >= 0 : "n must be >= 0"
  let total = 0
  for i in range(0, n) {
    total = total + i
  }
  return total
}

say sumTo(1000)
say hash("aegis")
`,
  },
  {
    id: "layer",
    title: "Layer",
    blurb: "A tiny network on packed vectors",
    source: `# Weights stay packed. dot and matmul are the tight loops.

let x = vec [1, 0, 1]
let w0 = vec [1, -2, 1]
let w1 = vec [-1, 4, 1]
say relu(dot(w0, x))
say relu(dot(w1, x))

let left = [vec [1, 2], vec [3, 4]]
let right = [vec [5, 6], vec [7, 8]]
say matmul(left, right)
`,
  },
  {
    id: "tensor",
    title: "Tensor",
    blurb: "One buffer, more than one axis",
    source: `# A tensor is packed. f32 is a compute dtype. f16 is storage.

let w = tensor([2, 2], [1, 2, 3, 4], "f32")
let x = tensor([2, 2], [5, 6, 7, 8], "f32")
say matmul(w, x)
say dtype(w)
say rank(w)
`,
  },
  {
    id: "layout",
    title: "Layout",
    blurb: "Place a point between two corners",
    source: `# Design math: interpolate, measure, remap a range.

let start = vec [0, 0]
let end = vec [12, 8]
say lerp(start, end, 0.5)
say dist(vec [0, 0], vec [3, 4])
say remap(5, 0, 10, 0, 100)
`,
  },
  {
    id: "permit",
    title: "Permits",
    blurb: "Effects stay shut until opened",
    source: `# clock and roll are sealed. A permit opens one effect.

permit clock
permit entropy

say clock() is number
say roll(1)
`,
  },
  {
    id: "greet",
    title: "First shield",
    blurb: "A function that refuses a bad name",
    source: `# A guard runs before the body can.

fn greet(name) {
  guard name is text : "name must be text"
  guard len(name) > 0 : "name cannot be empty"
  say "Shield up, " + name + "."
}

greet("Aegis")
`,
  },
  {
    id: "fib",
    title: "Fibonacci",
    blurb: "Recursion with a numeric shield",
    source: `fn fib(n) {
  guard n is number : "fib needs a number"
  guard n >= 0 : "fib needs n >= 0"
  if n < 2 {
    return n
  }
  return fib(n - 1) + fib(n - 2)
}

say fib(10)
`,
  },
  {
    id: "fizz",
    title: "Fizz buzz",
    blurb: "else if, modulo, and range",
    source: `for n in range(1, 16) {
  if n % 15 == 0 {
    say "FizzBuzz"
  } else if n % 3 == 0 {
    say "Fizz"
  } else if n % 5 == 0 {
    say "Buzz"
  } else {
    say n
  }
}
`,
  },
  {
    id: "vault",
    title: "Vault breach",
    blurb: "A guard that holds the line",
    source: `fn withdraw(balance, amount) {
  guard balance is number
  guard amount is number
  guard amount > 0 : "amount must be positive"
  guard amount <= balance : "shield holds — not enough funds"
  return balance - amount
}

let left = withdraw(80, 25)
say "remaining " + str(left)

# The next call is refused. Delete it to see a clean withdrawal.
say withdraw(40, 100)
`,
  },
  {
    id: "scores",
    title: "Score list",
    blurb: "Lists, loops, and a mean",
    source: `let scores = [18, 22, 15, 30, 27]
let total = 0
for s in scores {
  total = total + s
}

say "count " + str(len(scores))
say "sum " + str(total)
say "mean " + str(total / len(scores))
say "top " + str(max(scores))
`,
  },
  {
    id: "counter",
    title: "Closure",
    blurb: "A function that keeps its own count",
    source: `fn makeCounter(start) {
  guard start is number
  let n = start
  return fn() {
    n = n + 1
    return n
  }
}

let next = makeCounter(0)
say next()
say next()
say next()
`,
  },
  {
    id: "model",
    title: "Model",
    blurb: "One attention step, the shape of a model",
    source: `# A language model is this block, repeated.
# q, k, v are packed rows. attention, rmsnorm, and gelu are the core.

let q = [vec [1, 0], vec [0, 1]]
let k = [vec [1, 0], vec [0, 1]]
let v = [vec [2, 0], vec [0, 3]]
let y = attention(q, k, v)
say y[0]
say argmax(y[0])
say rmsnorm(vec [3, 4])
say gelu(vec [-1, 0, 2])
`,
  },
  {
    id: "train",
    title: "Train",
    blurb: "A vocab, a weight profile, one loop",
    source: `# Train a tiny next-token model on one line.
# The vocab is byte-pair. The profile holds the weights. step updates them.

let text = "to be or not to be"
let vocab = trainVocab(text, 8)
let ids = encode(vocab, text)
say decode(vocab, ids)
let model = initModel(vocab, 8)
let first = step(model, ids)
let loss = first
for i in range(0, 20) {
  loss = step(model, ids)
}
say first
say loss
say model
`,
  },
];

export const blankProgram = `# New program

say "The shield is listening."
`;
