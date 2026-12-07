// Reverse-mode tape written in Aegis. The native runtime only owns a pool of
// value/grad buffers; every op, the vector-Jacobian product, and the trainer
// are Aegis. Opcodes: 1 gemm, 2 add, 3 mul, 4 gelu, 5 silu, 6 rms, 7 softmax,
// 8 causal attention, 9 embedding, 10 cross-entropy, 11 transpose.

export const OPS = `
let OP_GEMM = 1
let OP_ADD = 2
let OP_MUL = 3
let OP_GELU = 4
let OP_SILU = 5
let OP_RMS = 6
let OP_SOFT = 7
let OP_ATTN = 8
let OP_EMBED = 9
let OP_CE = 10
let OP_TRANS = 11

let tapeN = 0
let top = ints(2048)
let ta = ints(2048)
let tb = ints(2048)
let tc = ints(2048)
let td = ints(2048)
let tn0 = ints(2048)
let tn1 = ints(2048)
let tn2 = ints(2048)
let tn3 = ints(2048)
let dip = zeros([256], "f32")
let scratch = zeros([256], "f32")
let spr = zeros([256], "f32")
let seed = zeros([64], "f32")

fn rec(code, ia, ib, ic, id, n0, n1, n2, n3) {
  guard tapeN < 2040
  top[tapeN] = code
  ta[tapeN] = ia
  tb[tapeN] = ib
  tc[tapeN] = ic
  td[tapeN] = id
  tn0[tapeN] = n0
  tn1[tapeN] = n1
  tn2[tapeN] = n2
  tn3[tapeN] = n3
  tapeN = tapeN + 1
}

fn gemm(a, b, c, rows, inner, cols) {
  guard len(a) >= rows * inner
  guard len(b) >= inner * cols
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[i * inner + k] * b[k * cols + j]
      }
      c[i * cols + j] = s
    }
  }
}

fn gemm_at_add(a, b, c, rows, inner, cols) {
  guard len(a) >= inner * rows
  guard len(b) >= inner * cols
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[k * rows + i] * b[k * cols + j]
      }
      c[i * cols + j] = c[i * cols + j] + s
    }
  }
}

fn gemm_ta_add(a, b, c, rows, inner, cols) {
  guard len(a) >= rows * inner
  guard len(b) >= cols * inner
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[i * inner + k] * b[j * inner + k]
      }
      c[i * cols + j] = c[i * cols + j] + s
    }
  }
}

fn add_raw(a, b, c, n) {
  for i in range(0, n) {
    c[i] = a[i] + b[i]
  }
}

fn mul_raw(a, b, c, n) {
  for i in range(0, n) {
    c[i] = a[i] * b[i]
  }
}

fn gelu(x) {
  let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
  return 0.5 * x * (1 + tanh(inner))
}

fn dgelu(x) {
  let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
  let t = tanh(inner)
  let dinner = 0.7978845608028654 * (1 + 3 * 0.044715 * x * x)
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * dinner
}

fn silu(x) {
  let s = 1 / (1 + exp(0 - x))
  return x * s
}

fn dsilu(x) {
  let s = 1 / (1 + exp(0 - x))
  return s * (1 + x * (1 - s))
}

fn rms(x, w, y, rows, dim) {
  for r in range(0, rows) {
    let ss = 0
    for d in range(0, dim) {
      let v = x[r * dim + d]
      ss = ss + v * v
    }
    let inv = 1 / sqrt(ss / dim + 0.000001)
    for d in range(0, dim) {
      y[r * dim + d] = x[r * dim + d] * inv * w[d]
    }
  }
}

fn soft_fwd(x, y, rows, dim) {
  for r in range(0, rows) {
    let peak = x[r * dim]
    for d in range(1, dim) {
      if x[r * dim + d] > peak { peak = x[r * dim + d] }
    }
    let acc = 0
    for d in range(0, dim) {
      let e = exp(x[r * dim + d] - peak)
      y[r * dim + d] = e
      acc = acc + e
    }
    for d in range(0, dim) {
      y[r * dim + d] = y[r * dim + d] / acc
    }
  }
}

fn attn_fwd(q, k, v, o, pr, TT, DD, HH) {
  let DH = DD / HH
  let scale = 1 / sqrt(DH)
  for h in range(0, HH) {
    for t in range(0, TT) {
      let peak = -1000000
      for s in range(0, t + 1) {
        let dot = 0
        for d in range(0, DH) {
          dot = dot + q[t * DD + h * DH + d] * k[s * DD + h * DH + d]
        }
        let sc = dot * scale
        if sc > peak { peak = sc }
        pr[h * TT * TT + t * TT + s] = sc
      }
      let acc = 0
      for s in range(0, t + 1) {
        let e = exp(pr[h * TT * TT + t * TT + s] - peak)
        pr[h * TT * TT + t * TT + s] = e
        acc = acc + e
      }
      for s in range(0, t + 1) {
        pr[h * TT * TT + t * TT + s] = pr[h * TT * TT + t * TT + s] / acc
      }
      for s in range(t + 1, TT) {
        pr[h * TT * TT + t * TT + s] = 0
      }
      for d in range(0, DH) {
        let acc2 = 0
        for s in range(0, t + 1) {
          acc2 = acc2 + pr[h * TT * TT + t * TT + s] * v[s * DD + h * DH + d]
        }
        o[t * DD + h * DH + d] = acc2
      }
    }
  }
}

fn embed_fwd(table, y, p, TT, DD) {
  for t in range(0, TT) {
    let id = seq[p + t]
    for d in range(0, DD) {
      y[t * DD + d] = table[id * DD + d]
    }
  }
}

fn ce_fwd(logits, probs, p, TT, VV) {
  let total = 0
  for t in range(0, TT) {
    let target = seq[p + t + 1]
    let peak = logits[t * VV]
    for v in range(1, VV) {
      if logits[t * VV + v] > peak { peak = logits[t * VV + v] }
    }
    let acc = 0
    for v in range(0, VV) {
      let e = exp(logits[t * VV + v] - peak)
      probs[t * VV + v] = e
      acc = acc + e
    }
    for v in range(0, VV) {
      probs[t * VV + v] = probs[t * VV + v] / acc
    }
    let prob = probs[t * VV + target]
    if prob < 0.000000000001 { prob = 0.000000000001 }
    total = total + (0 - log(prob))
  }
  loss = total / TT
}

fn trans_fwd(x, y, rows, cols) {
  for i in range(0, rows) {
    for j in range(0, cols) {
      y[j * rows + i] = x[i * cols + j]
    }
  }
}

fn vjp_gemm(ia, ib, ic, rows, inner, cols) {
  let ga = grad(ia)
  let gb = grad(ib)
  let gc = grad(ic)
  let ba = buf(ia)
  let bb = buf(ib)
  gemm_ta_add(gc, bb, ga, rows, cols, inner)
  gemm_at_add(ba, gc, gb, inner, rows, cols)
}

fn vjp_add(ia, ib, ic, n) {
  let ga = grad(ia)
  let gb = grad(ib)
  let gc = grad(ic)
  for i in range(0, n) {
    ga[i] = ga[i] + gc[i]
    gb[i] = gb[i] + gc[i]
  }
}

fn vjp_mul(ia, ib, ic, n) {
  let ga = grad(ia)
  let gb = grad(ib)
  let gc = grad(ic)
  let ba = buf(ia)
  let bb = buf(ib)
  for i in range(0, n) {
    ga[i] = ga[i] + gc[i] * bb[i]
    gb[i] = gb[i] + gc[i] * ba[i]
  }
}

fn vjp_gelu(ia, ib, n) {
  let gx = grad(ia)
  let gy = grad(ib)
  let bx = buf(ia)
  for i in range(0, n) {
    gx[i] = gx[i] + gy[i] * dgelu(bx[i])
  }
}

fn vjp_silu(ia, ib, n) {
  let gx = grad(ia)
  let gy = grad(ib)
  let bx = buf(ia)
  for i in range(0, n) {
    gx[i] = gx[i] + gy[i] * dsilu(bx[i])
  }
}

fn vjp_rms(ia, ib, ic, rows, dim) {
  let bx = buf(ia)
  let bw = buf(ib)
  let gx = grad(ia)
  let gw = grad(ib)
  let gy = grad(ic)
  for r in range(0, rows) {
    let ss = 0
    for d in range(0, dim) {
      let v = bx[r * dim + d]
      ss = ss + v * v
    }
    let inv = 1 / sqrt(ss / dim + 0.000001)
    let dot = 0
    for d in range(0, dim) {
      let xhat = bx[r * dim + d] * inv
      let dxhat = gy[r * dim + d] * bw[d]
      gw[d] = gw[d] + gy[r * dim + d] * xhat
      dot = dot + dxhat * xhat
    }
    for d in range(0, dim) {
      let xhat = bx[r * dim + d] * inv
      let dxhat = gy[r * dim + d] * bw[d]
      gx[r * dim + d] = gx[r * dim + d] + inv * (dxhat - xhat * dot / dim)
    }
  }
}

fn vjp_soft(ia, ib, rows, dim) {
  let y = buf(ib)
  let gx = grad(ia)
  let gy = grad(ib)
  for r in range(0, rows) {
    let dot = 0
    for d in range(0, dim) {
      dot = dot + y[r * dim + d] * gy[r * dim + d]
    }
    for d in range(0, dim) {
      gx[r * dim + d] = gx[r * dim + d] + y[r * dim + d] * (gy[r * dim + d] - dot)
    }
  }
}

fn vjp_attn(q, k, v, o, TT, DD, HH, pr) {
  let bq = buf(q)
  let bk = buf(k)
  let bv = buf(v)
  let bp = buf(pr)
  let gq = grad(q)
  let gk = grad(k)
  let gv = grad(v)
  let go = grad(o)
  let DH = DD / HH
  let scale = 1 / sqrt(DH)
  for h in range(0, HH) {
    for t in range(0, TT) {
      let dotp = 0
      for s in range(0, t + 1) {
        let dp = 0
        for d in range(0, DH) {
          dp = dp + go[t * DD + h * DH + d] * bv[s * DD + h * DH + d]
        }
        dip[s] = dp
        dotp = dotp + bp[h * TT * TT + t * TT + s] * dp
      }
      for s in range(0, t + 1) {
        let prob = bp[h * TT * TT + t * TT + s]
        let ds = prob * (dip[s] - dotp) * scale
        for d in range(0, DH) {
          gq[t * DD + h * DH + d] = gq[t * DD + h * DH + d] + ds * bk[s * DD + h * DH + d]
          gk[s * DD + h * DH + d] = gk[s * DD + h * DH + d] + ds * bq[t * DD + h * DH + d]
          gv[s * DD + h * DH + d] = gv[s * DD + h * DH + d] + prob * go[t * DD + h * DH + d]
        }
      }
    }
  }
}

fn vjp_embed(table, y, p, TT, DD) {
  let gt = grad(table)
  let gy = grad(y)
  for t in range(0, TT) {
    let id = seq[p + t]
    for d in range(0, DD) {
      gt[id * DD + d] = gt[id * DD + d] + gy[t * DD + d]
    }
  }
}

fn vjp_ce(logits, probs, p, TT, VV) {
  let g = grad(logits)
  let bp = buf(probs)
  for t in range(0, TT) {
    let target = seq[p + t + 1]
    for v in range(0, VV) {
      let val = bp[t * VV + v]
      if v == target { val = val - 1 }
      g[t * VV + v] = g[t * VV + v] + val / TT
    }
  }
}

fn vjp_trans(x, y, rows, cols) {
  let gx = grad(x)
  let gy = grad(y)
  for i in range(0, rows) {
    for j in range(0, cols) {
      gx[i * cols + j] = gx[i * cols + j] + gy[j * rows + i]
    }
  }
}

fn backward() {
  let i = tapeN
  while i > 0 {
    i = i - 1
    let code = top[i]
    if code == OP_GEMM { vjp_gemm(ta[i], tb[i], tc[i], tn0[i], tn1[i], tn2[i]) }
    if code == OP_ADD { vjp_add(ta[i], tb[i], tc[i], tn0[i]) }
    if code == OP_MUL { vjp_mul(ta[i], tb[i], tc[i], tn0[i]) }
    if code == OP_GELU { vjp_gelu(ta[i], tb[i], tn0[i]) }
    if code == OP_SILU { vjp_silu(ta[i], tb[i], tn0[i]) }
    if code == OP_RMS { vjp_rms(ta[i], tb[i], tc[i], tn0[i], tn1[i]) }
    if code == OP_SOFT { vjp_soft(ta[i], tb[i], tn0[i], tn1[i]) }
    if code == OP_ATTN { vjp_attn(ta[i], tb[i], tc[i], td[i], tn0[i], tn1[i], tn2[i], tn3[i]) }
    if code == OP_EMBED { vjp_embed(ta[i], tb[i], tn0[i], tn1[i], tn2[i]) }
    if code == OP_CE { vjp_ce(ta[i], tb[i], tn0[i], tn1[i], tn2[i]) }
    if code == OP_TRANS { vjp_trans(ta[i], tb[i], tn0[i], tn1[i]) }
  }
}

fn mm(a, b, rows, inner, cols) {
  let c = alloc(rows * cols)
  gemm(buf(a), buf(b), buf(c), rows, inner, cols)
  rec(OP_GEMM, a, b, c, 0, rows, inner, cols, 0)
  return c
}

fn add_op(a, b, n) {
  let c = alloc(n)
  add_raw(buf(a), buf(b), buf(c), n)
  rec(OP_ADD, a, b, c, 0, n, 0, 0, 0)
  return c
}

fn mul_op(a, b, n) {
  let c = alloc(n)
  mul_raw(buf(a), buf(b), buf(c), n)
  rec(OP_MUL, a, b, c, 0, n, 0, 0, 0)
  return c
}

fn gelu_op(x, n) {
  let y = alloc(n)
  let bx = buf(x)
  let by = buf(y)
  for i in range(0, n) { by[i] = gelu(bx[i]) }
  rec(OP_GELU, x, y, 0, 0, n, 0, 0, 0)
  return y
}

fn silu_op(x, n) {
  let y = alloc(n)
  let bx = buf(x)
  let by = buf(y)
  for i in range(0, n) { by[i] = silu(bx[i]) }
  rec(OP_SILU, x, y, 0, 0, n, 0, 0, 0)
  return y
}

fn rms_op(x, w, rows, dim) {
  let y = alloc(rows * dim)
  rms(buf(x), buf(w), buf(y), rows, dim)
  rec(OP_RMS, x, w, y, 0, rows, dim, 0, 0)
  return y
}

fn soft_op(x, rows, dim) {
  let y = alloc(rows * dim)
  soft_fwd(buf(x), buf(y), rows, dim)
  rec(OP_SOFT, x, y, 0, 0, rows, dim, 0, 0)
  return y
}

fn attn_op(q, k, v, TT, DD, HH) {
  let o = alloc(TT * DD)
  let pr = alloc(HH * TT * TT)
  attn_fwd(buf(q), buf(k), buf(v), buf(o), buf(pr), TT, DD, HH)
  rec(OP_ATTN, q, k, v, o, TT, DD, HH, pr)
  return o
}

fn embed_op(table, p, TT, DD) {
  let y = alloc(TT * DD)
  embed_fwd(buf(table), buf(y), p, TT, DD)
  rec(OP_EMBED, table, y, 0, 0, p, TT, DD, 0)
  return y
}

fn ce_op(logits, p, TT, VV) {
  let pr = alloc(TT * VV)
  ce_fwd(buf(logits), buf(pr), p, TT, VV)
  rec(OP_CE, logits, pr, 0, 0, p, TT, VV, 0)
  return pr
}

fn trans_op(x, rows, cols) {
  let y = alloc(rows * cols)
  trans_fwd(buf(x), buf(y), rows, cols)
  rec(OP_TRANS, x, y, 0, 0, rows, cols, 0, 0)
  return y
}

fn fill_id(id, n, seedv) {
  let p = buf(id)
  for i in range(0, n) {
    p[i] = ((i * seedv) % 100 - 50) / 200
  }
}

fn fill_const(id, n, value) {
  let p = buf(id)
  for i in range(0, n) { p[i] = value }
}

fn zero_buf(id, n) {
  fill_const(id, n, 0)
}

fn zero_grad(id, n) {
  let g = grad(id)
  for i in range(0, n) { g[i] = 0 }
}

fn shift_id(id, n, delta) {
  let p = buf(id)
  for i in range(0, n) { p[i] = p[i] + delta }
}
`;

const GRAD_HEAD = `
permit steps 100000000
permit range 10000000
let seq = ints(32)
let loss = 0
`;

const CHECK = `
let mode = 0
let side = 0
let hold = 0
let holdB = 0
let holdC = 0
let holdY = 0
let holdN = 0
let holdAt = 0
let gradSum = 0

fn loss_of(y, n) {
  let s = 0
  for i in range(0, n) { s = s + y[i] * seed[i] }
  return s
}

fn adiff(a, b) {
  let d = a - b
  if d < 0 { d = 0 - d }
  return d
}

fn init_seed() {
  for i in range(0, 64) { seed[i] = ((i * 3) % 7 - 3) / 4 }
}

fn seed_grad(id, n) {
  let g = grad(id)
  for i in range(0, n) { g[i] = seed[i] }
}

fn analytic() {
  let g = grad(hold)
  if side == 1 { g = grad(holdB) }
  return g[holdAt]
}

fn rerun(eps) {
  let bufp = buf(hold)
  if side == 1 { bufp = buf(holdB) }
  let old = bufp[holdAt]
  bufp[holdAt] = old + eps
  if mode == 1 { gemm(buf(hold), buf(holdB), scratch, 2, 3, 2) }
  if mode == 2 { add_raw(buf(hold), buf(holdB), scratch, 4) }
  if mode == 3 { mul_raw(buf(hold), buf(holdB), scratch, 4) }
  if mode == 4 {
    let bx = buf(hold)
    for i in range(0, 4) { scratch[i] = gelu(bx[i]) }
  }
  if mode == 5 {
    let bx = buf(hold)
    for i in range(0, 4) { scratch[i] = silu(bx[i]) }
  }
  if mode == 6 { rms(buf(hold), buf(holdB), scratch, 2, 4) }
  if mode == 7 { soft_fwd(buf(hold), scratch, 2, 4) }
  if mode == 8 { attn_fwd(buf(hold), buf(holdB), buf(holdC), scratch, spr, 3, 4, 1) }
  if mode == 9 { embed_fwd(buf(hold), scratch, 0, 2, 3) }
  if mode == 10 { ce_fwd(buf(hold), scratch, 0, 2, 4) }
  if mode == 11 { trans_fwd(buf(hold), scratch, 2, 3) }
  bufp[holdAt] = old
  if mode == 10 { return loss }
  return loss_of(scratch, holdN)
}

fn check_one(m) {
  mode = m
  seed_grad(holdY, holdN)
  backward()
}

fn report(sd, at) {
  side = sd
  holdAt = at
  let a = analytic()
  let n = (rerun(0.01) - rerun(0 - 0.01)) / 0.02
  gradSum = gradSum + adiff(a, 0)
  say adiff(a, n)
}

fn check() {
  init_seed()
  say "grad"
  tapeN = 0
  hold = alloc(6)
  holdB = alloc(6)
  fill_id(hold, 6, 3)
  fill_id(holdB, 6, 5)
  holdY = mm(hold, holdB, 2, 3, 2)
  holdN = 4
  check_one(1)
  report(0, 0)
  report(1, 0)

  tapeN = 0
  hold = alloc(4)
  holdB = alloc(4)
  fill_id(hold, 4, 3)
  fill_id(holdB, 4, 9)
  holdY = add_op(hold, holdB, 4)
  holdN = 4
  check_one(2)
  report(0, 0)

  tapeN = 0
  hold = alloc(4)
  holdB = alloc(4)
  fill_id(hold, 4, 4)
  fill_id(holdB, 4, 6)
  holdY = mul_op(hold, holdB, 4)
  holdN = 4
  check_one(3)
  report(0, 1)

  tapeN = 0
  hold = alloc(4)
  fill_id(hold, 4, 3)
  holdY = gelu_op(hold, 4)
  holdN = 4
  check_one(4)
  report(0, 1)

  tapeN = 0
  hold = alloc(4)
  fill_id(hold, 4, 5)
  holdY = silu_op(hold, 4)
  holdN = 4
  check_one(5)
  report(0, 2)

  tapeN = 0
  hold = alloc(8)
  holdB = alloc(4)
  fill_id(hold, 8, 4)
  fill_id(holdB, 4, 6)
  shift_id(holdB, 4, 1)
  holdY = rms_op(hold, holdB, 2, 4)
  holdN = 8
  check_one(6)
  report(0, 0)
  report(1, 0)

  tapeN = 0
  hold = alloc(8)
  fill_id(hold, 8, 5)
  holdY = soft_op(hold, 2, 4)
  holdN = 8
  check_one(7)
  report(0, 1)

  tapeN = 0
  hold = alloc(12)
  holdB = alloc(12)
  holdC = alloc(12)
  fill_id(hold, 12, 3)
  fill_id(holdB, 12, 5)
  fill_id(holdC, 12, 7)
  holdY = attn_op(hold, holdB, holdC, 3, 4, 1)
  holdN = 12
  check_one(8)
  report(0, 0)

  tapeN = 0
  seq[0] = 1
  seq[1] = 4
  hold = alloc(15)
  fill_id(hold, 15, 8)
  holdY = embed_op(hold, 0, 2, 3)
  holdN = 6
  check_one(9)
  report(0, 3)

  tapeN = 0
  seq[1] = 2
  seq[2] = 0
  hold = alloc(8)
  fill_id(hold, 8, 4)
  holdY = ce_op(hold, 0, 2, 4)
  holdN = 8
  check_one(10)
  report(0, 0)

  tapeN = 0
  hold = alloc(6)
  fill_id(hold, 6, 5)
  holdY = trans_op(hold, 2, 3)
  holdN = 6
  check_one(11)
  report(0, 0)

  say gradSum
}

check()
`;

export const GRAD_SOURCE = GRAD_HEAD + OPS + CHECK;

function modelHeader(merges: number, pair: number, vocab: number, cap: number): string {
  return `
permit files
permit clock
permit steps 100000000
permit range 10000000
permit dim 256

let D = 16
let H = 2
let FF = 32
let T = 8
let BASE = 256
let MERGES = ${merges}
let V = ${vocab}
let PAIR = ${pair}
let text = ""
let raw = ints(${cap})
let rawN = 0
let seq = ints(${cap})
let seqN = 0
let mergesL = ints(64)
let mergesR = ints(64)
let mergeN = 0
let tokOff = ints(400)
let tokLen = ints(400)
let tokBytes = ints(65536)
let tokFill = 0
let loss = 0
let bc1 = 1
let bc2 = 1
let lastLog = 0
let E = 0
let HE = 0
let mE = 0
let vE = 0
let mH = 0
let vH = 0
let Wq = ints(4)
let Wk = ints(4)
let Wv = ints(4)
let Wo = ints(4)
let W1 = ints(4)
let W2 = ints(4)
let N1 = ints(4)
let N2 = ints(4)
let Mq = ints(4)
let Mk = ints(4)
let Mv = ints(4)
let Mo = ints(4)
let M1 = ints(4)
let M2 = ints(4)
let Mn1 = ints(4)
let Mn2 = ints(4)
let Vq = ints(4)
let Vk = ints(4)
let Vv = ints(4)
let Vo = ints(4)
let V1 = ints(4)
let V2 = ints(4)
let Vn1 = ints(4)
let Vn2 = ints(4)
`;
}

const MODEL = `
fn load_text() {
  text = readFile("corpus.txt")
  let data = bytes(text)
  rawN = len(data)
  guard rawN > T + 2
  guard rawN <= len(raw)
  for i in range(0, rawN) {
    raw[i] = data[i]
    seq[i] = data[i]
  }
  seqN = rawN
  for b in range(0, BASE) {
    tokOff[b] = tokFill
    tokLen[b] = 1
    tokBytes[tokFill] = b
    tokFill = tokFill + 1
  }
}

fn best_pair(left, right) {
  let counts = ints(PAIR * PAIR)
  let best = 1
  let bl = 0
  let br = 0
  for i in range(0, seqN - 1) {
    let a = seq[i]
    let b = seq[i + 1]
    let slot = a * PAIR + b
    counts[slot] = counts[slot] + 1
    let n = counts[slot]
    if n > best {
      best = n
      bl = a
      br = b
    }
  }
  left[0] = bl
  right[0] = br
  return best
}

fn apply_merge(left, right, id) {
  let m = 0
  let i = 0
  while i < seqN {
    if i < seqN - 1 {
      if seq[i] == left {
        if seq[i + 1] == right {
          seq[m] = id
          m = m + 1
          i = i + 2
        } else {
          seq[m] = seq[i]
          m = m + 1
          i = i + 1
        }
      } else {
        seq[m] = seq[i]
        m = m + 1
        i = i + 1
      }
    } else {
      seq[m] = seq[i]
      m = m + 1
      i = i + 1
    }
  }
  seqN = m
}

fn train_bpe() {
  mergeN = 0
  for m in range(0, MERGES) {
    let boxL = ints(1)
    let boxR = ints(1)
    let n = best_pair(boxL, boxR)
    if n < 2 {
      m = MERGES
    } else {
      let id = BASE + mergeN
      let L = boxL[0]
      let R = boxR[0]
      mergesL[mergeN] = L
      mergesR[mergeN] = R
      let start = tokFill
      for k in range(0, tokLen[L]) {
        tokBytes[tokFill] = tokBytes[tokOff[L] + k]
        tokFill = tokFill + 1
      }
      for k in range(0, tokLen[R]) {
        tokBytes[tokFill] = tokBytes[tokOff[R] + k]
        tokFill = tokFill + 1
      }
      tokOff[id] = start
      tokLen[id] = tokLen[L] + tokLen[R]
      apply_merge(L, R, id)
      mergeN = mergeN + 1
    }
  }
  V = BASE + mergeN
}

fn bind_all() {
  bind(E, "E")
  bind(HE, "H")
  bind(Wq[0], "q0")
  bind(Wq[1], "q1")
  bind(Wq[2], "q2")
  bind(Wq[3], "q3")
  bind(Wk[0], "k0")
  bind(Wk[1], "k1")
  bind(Wk[2], "k2")
  bind(Wk[3], "k3")
  bind(Wv[0], "v0")
  bind(Wv[1], "v1")
  bind(Wv[2], "v2")
  bind(Wv[3], "v3")
  bind(Wo[0], "o0")
  bind(Wo[1], "o1")
  bind(Wo[2], "o2")
  bind(Wo[3], "o3")
  bind(W1[0], "a0")
  bind(W1[1], "a1")
  bind(W1[2], "a2")
  bind(W1[3], "a3")
  bind(W2[0], "b0")
  bind(W2[1], "b1")
  bind(W2[2], "b2")
  bind(W2[3], "b3")
  bind(N1[0], "n0")
  bind(N1[1], "n1")
  bind(N1[2], "n2")
  bind(N1[3], "n3")
  bind(N2[0], "m0")
  bind(N2[1], "m1")
  bind(N2[2], "m2")
  bind(N2[3], "m3")
}

fn setup() {
  E = alloc(V * D)
  HE = alloc(D * V)
  mE = alloc(V * D)
  vE = alloc(V * D)
  mH = alloc(D * V)
  vH = alloc(D * V)
  for layer in range(0, 4) {
    Wq[layer] = alloc(D * D)
    Wk[layer] = alloc(D * D)
    Wv[layer] = alloc(D * D)
    Wo[layer] = alloc(D * D)
    W1[layer] = alloc(D * FF)
    W2[layer] = alloc(FF * D)
    N1[layer] = alloc(D)
    N2[layer] = alloc(D)
    Mq[layer] = alloc(D * D)
    Mk[layer] = alloc(D * D)
    Mv[layer] = alloc(D * D)
    Mo[layer] = alloc(D * D)
    M1[layer] = alloc(D * FF)
    M2[layer] = alloc(FF * D)
    Mn1[layer] = alloc(D)
    Mn2[layer] = alloc(D)
    Vq[layer] = alloc(D * D)
    Vk[layer] = alloc(D * D)
    Vv[layer] = alloc(D * D)
    Vo[layer] = alloc(D * D)
    V1[layer] = alloc(D * FF)
    V2[layer] = alloc(FF * D)
    Vn1[layer] = alloc(D)
    Vn2[layer] = alloc(D)
  }
  bind_all()
  mark()
}

fn refill() {
  fill_id(E, V * D, 17)
  fill_id(HE, D * V, 23)
  zero_buf(mE, V * D)
  zero_buf(vE, V * D)
  zero_buf(mH, D * V)
  zero_buf(vH, D * V)
  for layer in range(0, 4) {
    fill_id(Wq[layer], D * D, 3 + layer)
    fill_id(Wk[layer], D * D, 5 + layer)
    fill_id(Wv[layer], D * D, 7 + layer)
    fill_id(Wo[layer], D * D, 11 + layer)
    fill_id(W1[layer], D * FF, 13 + layer)
    fill_id(W2[layer], FF * D, 19 + layer)
    fill_const(N1[layer], D, 1)
    fill_const(N2[layer], D, 1)
    zero_buf(Mq[layer], D * D)
    zero_buf(Mk[layer], D * D)
    zero_buf(Mv[layer], D * D)
    zero_buf(Mo[layer], D * D)
    zero_buf(M1[layer], D * FF)
    zero_buf(M2[layer], FF * D)
    zero_buf(Mn1[layer], D)
    zero_buf(Mn2[layer], D)
    zero_buf(Vq[layer], D * D)
    zero_buf(Vk[layer], D * D)
    zero_buf(Vv[layer], D * D)
    zero_buf(Vo[layer], D * D)
    zero_buf(V1[layer], D * FF)
    zero_buf(V2[layer], FF * D)
    zero_buf(Vn1[layer], D)
    zero_buf(Vn2[layer], D)
  }
  bc1 = 1
  bc2 = 1
}

fn block(x, layer) {
  let xn = rms_op(x, N1[layer], T, D)
  let q = mm(xn, Wq[layer], T, D, D)
  let k = mm(xn, Wk[layer], T, D, D)
  let vv = mm(xn, Wv[layer], T, D, D)
  let ao = attn_op(q, k, vv, T, D, H)
  let xr = mm(ao, Wo[layer], T, D, D)
  let y = add_op(xr, x, T * D)
  let xn2 = rms_op(y, N2[layer], T, D)
  let h = mm(xn2, W1[layer], T, D, FF)
  let g = gelu_op(h, T * FF)
  let f = mm(g, W2[layer], T, FF, D)
  return add_op(f, y, T * D)
}

fn forward(p, layers) {
  rewind()
  tapeN = 0
  let x = embed_op(E, p, T, D)
  for layer in range(0, layers) {
    x = block(x, layer)
  }
  let logits = mm(x, HE, T, D, V)
  lastLog = logits
  ce_op(logits, p, T, V)
}

fn zero_params(layers) {
  zero_grad(E, V * D)
  zero_grad(HE, D * V)
  for layer in range(0, layers) {
    zero_grad(Wq[layer], D * D)
    zero_grad(Wk[layer], D * D)
    zero_grad(Wv[layer], D * D)
    zero_grad(Wo[layer], D * D)
    zero_grad(W1[layer], D * FF)
    zero_grad(W2[layer], FF * D)
    zero_grad(N1[layer], D)
    zero_grad(N2[layer], D)
  }
}

fn adam_id(pid, mid, vid, n, lr) {
  let p = buf(pid)
  let g = grad(pid)
  let m = buf(mid)
  let vv = buf(vid)
  for i in range(0, n) {
    m[i] = 0.9 * m[i] + 0.1 * g[i]
    vv[i] = 0.95 * vv[i] + 0.05 * g[i] * g[i]
    let mh = m[i] / (1 - bc1)
    let vh = vv[i] / (1 - bc2)
    p[i] = p[i] - lr * mh / (sqrt(vh) + 0.00000001) - lr * 0.001 * p[i]
  }
}

fn adam_all(layers, lr) {
  adam_id(E, mE, vE, V * D, lr)
  adam_id(HE, mH, vH, D * V, lr)
  for layer in range(0, layers) {
    adam_id(Wq[layer], Mq[layer], Vq[layer], D * D, lr)
    adam_id(Wk[layer], Mk[layer], Vk[layer], D * D, lr)
    adam_id(Wv[layer], Mv[layer], Vv[layer], D * D, lr)
    adam_id(Wo[layer], Mo[layer], Vo[layer], D * D, lr)
    adam_id(W1[layer], M1[layer], V1[layer], D * FF, lr)
    adam_id(W2[layer], M2[layer], V2[layer], FF * D, lr)
    adam_id(N1[layer], Mn1[layer], Vn1[layer], D, lr)
    adam_id(N2[layer], Mn2[layer], Vn2[layer], D, lr)
  }
}

fn step_batch(p0, p1, layers, lr) {
  zero_params(layers)
  forward(p0, layers)
  backward()
  forward(p1, layers)
  backward()
  bc1 = bc1 * 0.9
  bc2 = bc2 * 0.95
  adam_all(layers, lr)
}

fn run_report(layers, steps, lr) {
  refill()
  let windows = seqN - T - 1
  guard windows > 1
  forward(0, layers)
  say loss
  let t0 = clock()
  let cursor = 0
  for step in range(0, steps) {
    let p0 = cursor
    let p1 = cursor + 1
    if p1 >= windows { p1 = 0 }
    step_batch(p0, p1, layers, lr)
    cursor = cursor + 2
    if cursor >= windows { cursor = 0 }
    if step == 9 {
      forward(0, layers)
      say loss
    }
  }
  say clock() - t0
  forward(0, layers)
  say loss
}

fn argmax_row(t) {
  let logits = buf(lastLog)
  let best = 0
  let peak = logits[t * V]
  for v in range(1, V) {
    if logits[t * V + v] > peak {
      peak = logits[t * V + v]
      best = v
    }
  }
  return best
}

fn say_sample(layers) {
  forward(0, layers)
  let shown = ""
  for t in range(0, T) {
    let id = argmax_row(t)
    let n = tokLen[id]
    for k in range(0, n) {
      let ch = tokBytes[tokOff[id] + k]
      if ch < 32 { ch = 32 }
      shown = shown + chr(ch)
    }
  }
  say shown
}

fn resume_demo(layers) {
  forward(0, layers)
  say loss
  let eb = buf(E)
  say eb[0]
  saveBundle("model.agwt")
  shift_id(E, V * D, 1)
  shift_id(Wq[0], D * D, 1)
  forward(0, layers)
  say loss
  loadBundle("model.agwt")
  forward(0, layers)
  say loss
  let windows = seqN - T - 1
  let cursor = 0
  for step in range(0, 8) {
    let p0 = cursor
    let p1 = cursor + 1
    if p1 >= windows { p1 = 0 }
    step_batch(p0, p1, layers, 0.0015)
    cursor = cursor + 2
    if cursor >= windows { cursor = 0 }
  }
  forward(0, layers)
  say loss
}

fn fresh_resume() {
  load_text()
  train_bpe()
  setup()
  loadBundle("model.agwt")
  forward(0, 4)
  say loss
  let eb = buf(E)
  say eb[0]
  let windows = seqN - T - 1
  let cursor = 0
  for step in range(0, 8) {
    let p0 = cursor
    let p1 = cursor + 1
    if p1 >= windows { p1 = 0 }
    step_batch(p0, p1, 4, 0.0015)
    cursor = cursor + 2
    if cursor >= windows { cursor = 0 }
  }
  forward(0, 4)
  say loss
  say V
}
`;

const STACK_MAIN = `
fn train_stack() {
  load_text()
  train_bpe()
  setup()
  say "L1"
  run_report(1, 30, 0.004)
  say "L2"
  run_report(2, 30, 0.003)
  say "L4"
  run_report(4, 30, 0.0015)
  say_sample(4)
  say "resume"
  resume_demo(4)
  say V
}
train_stack()
`;

const LOAD_MAIN = `
fresh_resume()
`;

const BENCH_MAIN = `
fn train_bench() {
  load_text()
  train_bpe()
  setup()
  say "bench"
  run_report(1, 40, 0.004)
  say V
  say mergeN
}
train_bench()
`;

export const STACK_SOURCE = modelHeader(16, 320, 272, 16384) + OPS + MODEL + STACK_MAIN;
export const LOAD_SOURCE = modelHeader(16, 320, 272, 16384) + OPS + MODEL + LOAD_MAIN;
export const BENCH_SOURCE = modelHeader(12, 280, 268, 4096) + OPS + MODEL + BENCH_MAIN;
