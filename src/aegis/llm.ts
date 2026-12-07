// A one-block causal transformer with a hand-written backward, kept as the
// speed baseline. The general tape and the stacked trainer live in autograd.ts.

export const TRAIN_SOURCE = `
permit files
permit steps 100000000
permit range 10000000
permit dim 256

let D = 16
let H = 2
let DH = 8
let FF = 32
let T = 8
let BASE = 256
let MERGES = 12
let V = 268
let PAIR = 280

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

fn gemm_at(a, b, c, rows, inner, cols) {
  guard len(a) >= inner * rows
  guard len(b) >= inner * cols
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[k * rows + i] * b[k * cols + j]
      }
      c[i * cols + j] = s
    }
  }
}

fn gemm_ta(a, b, c, rows, inner, cols) {
  guard len(a) >= rows * inner
  guard len(b) >= cols * inner
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[i * inner + k] * b[j * inner + k]
      }
      c[i * cols + j] = s
    }
  }
}

fn add_into(dst, src, n) {
  guard len(dst) >= n
  guard len(src) >= n
  for i in range(0, n) {
    dst[i] = dst[i] + src[i]
  }
}

fn zero(buf, n) {
  guard len(buf) >= n
  for i in range(0, n) {
    buf[i] = 0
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

fn rms(x, w, y, rows, dim) {
  guard len(x) >= rows * dim
  guard len(y) >= rows * dim
  guard len(w) >= dim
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

fn fill(buf, n, seed) {
  guard len(buf) >= n
  for i in range(0, n) {
    buf[i] = ((i * seed) % 100 - 50) / 200
  }
}

let text = ""
let raw = ints(4096)
let rawN = 0
let seq = ints(4096)
let seqN = 0
let mergesL = ints(64)
let mergesR = ints(64)
let mergeN = 0
let tokOff = ints(300)
let tokLen = ints(300)
let tokBytes = ints(8000)
let tokFill = 0

fn load_text() {
  text = readFile("corpus.txt")
  let data = bytes(text)
  rawN = len(data)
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

let E = zeros([268 * 16], "f32")
let Wq = zeros([16 * 16], "f32")
let Wk = zeros([16 * 16], "f32")
let Wv = zeros([16 * 16], "f32")
let Wo = zeros([16 * 16], "f32")
let W1 = zeros([16 * 32], "f32")
let W2 = zeros([32 * 16], "f32")
let N1 = zeros([16], "f32")
let N2 = zeros([16], "f32")
let HE = zeros([16 * 268], "f32")
let gE = zeros([268 * 16], "f32")
let gQ = zeros([16 * 16], "f32")
let gK = zeros([16 * 16], "f32")
let gV = zeros([16 * 16], "f32")
let gO = zeros([16 * 16], "f32")
let g1 = zeros([16 * 32], "f32")
let g2 = zeros([32 * 16], "f32")
let gn1 = zeros([16], "f32")
let gn2 = zeros([16], "f32")
let gH = zeros([16 * 268], "f32")
let mE = zeros([268 * 16], "f32")
let mQ = zeros([16 * 16], "f32")
let mK = zeros([16 * 16], "f32")
let mV = zeros([16 * 16], "f32")
let mO = zeros([16 * 16], "f32")
let m1 = zeros([16 * 32], "f32")
let m2 = zeros([32 * 16], "f32")
let mn1 = zeros([16], "f32")
let mn2 = zeros([16], "f32")
let mH = zeros([16 * 268], "f32")
let vE = zeros([268 * 16], "f32")
let vQ = zeros([16 * 16], "f32")
let vK = zeros([16 * 16], "f32")
let vV = zeros([16 * 16], "f32")
let vO = zeros([16 * 16], "f32")
let v1 = zeros([16 * 32], "f32")
let v2 = zeros([32 * 16], "f32")
let vn1 = zeros([16], "f32")
let vn2 = zeros([16], "f32")
let vH = zeros([16 * 268], "f32")

let X = zeros([8 * 16], "f32")
let XN = zeros([8 * 16], "f32")
let Q = zeros([8 * 16], "f32")
let K = zeros([8 * 16], "f32")
let VV = zeros([8 * 16], "f32")
let SC = zeros([2 * 8 * 8], "f32")
let PR = zeros([2 * 8 * 8], "f32")
let AO = zeros([8 * 16], "f32")
let XR = zeros([8 * 16], "f32")
let XN2 = zeros([8 * 16], "f32")
let H1 = zeros([8 * 32], "f32")
let HG = zeros([8 * 32], "f32")
let YF = zeros([8 * 16], "f32")
let LOG = zeros([8 * 268], "f32")
let PB = zeros([8 * 268], "f32")
let loss = 0

fn init_model() {
  fill(E, V * D, 17)
  fill(Wq, D * D, 3)
  fill(Wk, D * D, 5)
  fill(Wv, D * D, 7)
  fill(Wo, D * D, 11)
  fill(W1, D * FF, 13)
  fill(W2, FF * D, 19)
  fill(HE, D * V, 23)
  for i in range(0, D) {
    N1[i] = 1
    N2[i] = 1
  }
}

fn embed_ids(p) {
  for t in range(0, T) {
    let id = seq[p + t]
    for d in range(0, D) {
      X[t * D + d] = E[id * D + d]
    }
  }
}

fn attend() {
  let scale = 1 / sqrt(DH)
  for h in range(0, H) {
    for t in range(0, T) {
      let peak = -1000000
      for s in range(0, t + 1) {
        let dot = 0
        for d in range(0, DH) {
          dot = dot + Q[t * D + h * DH + d] * K[s * D + h * DH + d]
        }
        let sc = dot * scale
        SC[h * T * T + t * T + s] = sc
        if sc > peak { peak = sc }
      }
      let acc = 0
      for s in range(0, t + 1) {
        let e = exp(SC[h * T * T + t * T + s] - peak)
        PR[h * T * T + t * T + s] = e
        acc = acc + e
      }
      for s in range(0, t + 1) {
        PR[h * T * T + t * T + s] = PR[h * T * T + t * T + s] / acc
      }
      for s in range(t + 1, T) {
        PR[h * T * T + t * T + s] = 0
        SC[h * T * T + t * T + s] = 0
      }
      for d in range(0, DH) {
        let acc2 = 0
        for s in range(0, t + 1) {
          acc2 = acc2 + PR[h * T * T + t * T + s] * VV[s * D + h * DH + d]
        }
        AO[t * D + h * DH + d] = acc2
      }
    }
  }
}

fn forward(p) {
  embed_ids(p)
  rms(X, N1, XN, T, D)
  gemm(XN, Wq, Q, T, D, D)
  gemm(XN, Wk, K, T, D, D)
  gemm(XN, Wv, VV, T, D, D)
  attend()
  gemm(AO, Wo, XR, T, D, D)
  add_into(XR, X, T * D)
  rms(XR, N2, XN2, T, D)
  gemm(XN2, W1, H1, T, D, FF)
  for i in range(0, T * FF) {
    HG[i] = gelu(H1[i])
  }
  gemm(HG, W2, YF, T, FF, D)
  add_into(YF, XR, T * D)
  gemm(YF, HE, LOG, T, D, V)
  let total = 0
  for t in range(0, T) {
    let target = seq[p + t + 1]
    let peak = LOG[t * V]
    for v in range(1, V) {
      if LOG[t * V + v] > peak { peak = LOG[t * V + v] }
    }
    let acc = 0
    for v in range(0, V) {
      let e = exp(LOG[t * V + v] - peak)
      PB[t * V + v] = e
      acc = acc + e
    }
    for v in range(0, V) {
      PB[t * V + v] = PB[t * V + v] / acc
    }
    let prob = PB[t * V + target]
    if prob < 0.000000000001 { prob = 0.000000000001 }
    total = total + (0 - log(prob))
  }
  loss = total / T
}

fn backward(p) {
  zero(gE, V * D)
  zero(gQ, D * D)
  zero(gK, D * D)
  zero(gV, D * D)
  zero(gO, D * D)
  zero(g1, D * FF)
  zero(g2, FF * D)
  zero(gn1, D)
  zero(gn2, D)
  zero(gH, D * V)
  let dLog = zeros([T * V], "f32")
  for t in range(0, T) {
    let target = seq[p + t + 1]
    for v in range(0, V) {
      let g = PB[t * V + v]
      if v == target { g = g - 1 }
      dLog[t * V + v] = g / T
    }
  }
  let dFF = zeros([T * D], "f32")
  gemm_at(YF, dLog, gH, D, T, V)
  gemm_ta(dLog, HE, dFF, T, V, D)
  let dXR = zeros([T * D], "f32")
  for i in range(0, T * D) { dXR[i] = dFF[i] }
  let dHG = zeros([T * FF], "f32")
  gemm_at(HG, dFF, g2, FF, T, D)
  gemm_ta(dFF, W2, dHG, T, D, FF)
  let dH1 = zeros([T * FF], "f32")
  for i in range(0, T * FF) { dH1[i] = dHG[i] * dgelu(H1[i]) }
  let dXN2 = zeros([T * D], "f32")
  gemm_at(XN2, dH1, g1, D, T, FF)
  gemm_ta(dH1, W1, dXN2, T, FF, D)
  let dXR2 = zeros([T * D], "f32")
  rms_back(XR, N2, XN2, dXN2, dXR2, gn2, T, D)
  add_into(dXR, dXR2, T * D)
  let dAO = zeros([T * D], "f32")
  gemm_at(AO, dXR, gO, D, T, D)
  gemm_ta(dXR, Wo, dAO, T, D, D)
  let dQ = zeros([T * D], "f32")
  let dK = zeros([T * D], "f32")
  let dVV = zeros([T * D], "f32")
  attend_back(dAO, dQ, dK, dVV)
  let dXN = zeros([T * D], "f32")
  gemm_at(XN, dQ, gQ, D, T, D)
  gemm_ta(dQ, Wq, dXN, T, D, D)
  let tmp = zeros([T * D], "f32")
  gemm_at(XN, dK, gK, D, T, D)
  gemm_ta(dK, Wk, tmp, T, D, D)
  add_into(dXN, tmp, T * D)
  zero(tmp, T * D)
  gemm_at(XN, dVV, gV, D, T, D)
  gemm_ta(dVV, Wv, tmp, T, D, D)
  add_into(dXN, tmp, T * D)
  let dX = zeros([T * D], "f32")
  rms_back(X, N1, XN, dXN, dX, gn1, T, D)
  for t in range(0, T) {
    let id = seq[p + t]
    for d in range(0, D) {
      gE[id * D + d] = gE[id * D + d] + dX[t * D + d]
    }
  }
}

fn rms_back(x, w, y, dy, dx, dw, rows, dim) {
  for r in range(0, rows) {
    let ss = 0
    for d in range(0, dim) {
      let v = x[r * dim + d]
      ss = ss + v * v
    }
    let inv = 1 / sqrt(ss / dim + 0.000001)
    let dot = 0
    for d in range(0, dim) {
      let xhat = x[r * dim + d] * inv
      let dxhat = dy[r * dim + d] * w[d]
      dw[d] = dw[d] + dy[r * dim + d] * xhat
      dot = dot + dxhat * xhat
    }
    for d in range(0, dim) {
      let xhat = x[r * dim + d] * inv
      let dxhat = dy[r * dim + d] * w[d]
      dx[r * dim + d] = inv * (dxhat - xhat * dot / dim)
    }
  }
}

fn attend_back(dAO, dQ, dK, dV) {
  let scale = 1 / sqrt(DH)
  for h in range(0, H) {
    for t in range(0, T) {
      let dotp = 0
      for s in range(0, t + 1) {
        let dp = 0
        for d in range(0, DH) {
          dp = dp + dAO[t * D + h * DH + d] * VV[s * D + h * DH + d]
        }
        SC[h * T * T + t * T + s] = dp
        dotp = dotp + PR[h * T * T + t * T + s] * dp
      }
      for s in range(0, t + 1) {
        let ds = PR[h * T * T + t * T + s] * (SC[h * T * T + t * T + s] - dotp) * scale
        for d in range(0, DH) {
          dQ[t * D + h * DH + d] = dQ[t * D + h * DH + d] + ds * K[s * D + h * DH + d]
          dK[s * D + h * DH + d] = dK[s * D + h * DH + d] + ds * Q[t * D + h * DH + d]
          dV[s * D + h * DH + d] = dV[s * D + h * DH + d] + PR[h * T * T + t * T + s] * dAO[t * D + h * DH + d]
        }
      }
    }
  }
}

fn adam(p, g, m, v, n, bc1, bc2, lr) {
  for i in range(0, n) {
    m[i] = 0.9 * m[i] + 0.1 * g[i]
    v[i] = 0.95 * v[i] + 0.05 * g[i] * g[i]
    let mh = m[i] / (1 - bc1)
    let vh = v[i] / (1 - bc2)
    p[i] = p[i] - lr * mh / (sqrt(vh) + 0.00000001) - lr * 0.001 * p[i]
  }
}

let bc1 = 1
let bc2 = 1

fn step_batch(p0, p1, lr) {
  zero(gE, V * D)
  backward(p0)
  let sE = zeros([V * D], "f32")
  let sQ = zeros([D * D], "f32")
  let sK = zeros([D * D], "f32")
  let sV = zeros([D * D], "f32")
  let sO = zeros([D * D], "f32")
  let s1 = zeros([D * FF], "f32")
  let s2 = zeros([FF * D], "f32")
  let sn1 = zeros([D], "f32")
  let sn2 = zeros([D], "f32")
  let sH = zeros([D * V], "f32")
  add_into(sE, gE, V * D)
  add_into(sQ, gQ, D * D)
  add_into(sK, gK, D * D)
  add_into(sV, gV, D * D)
  add_into(sO, gO, D * D)
  add_into(s1, g1, D * FF)
  add_into(s2, g2, FF * D)
  add_into(sn1, gn1, D)
  add_into(sn2, gn2, D)
  add_into(sH, gH, D * V)
  backward(p1)
  add_into(gE, sE, V * D)
  add_into(gQ, sQ, D * D)
  add_into(gK, sK, D * D)
  add_into(gV, sV, D * D)
  add_into(gO, sO, D * D)
  add_into(g1, s1, D * FF)
  add_into(g2, s2, FF * D)
  add_into(gn1, sn1, D)
  add_into(gn2, sn2, D)
  add_into(gH, sH, D * V)
  bc1 = bc1 * 0.9
  bc2 = bc2 * 0.95
  adam(E, gE, mE, vE, V * D, bc1, bc2, lr)
  adam(Wq, gQ, mQ, vQ, D * D, bc1, bc2, lr)
  adam(Wk, gK, mK, vK, D * D, bc1, bc2, lr)
  adam(Wv, gV, mV, vV, D * D, bc1, bc2, lr)
  adam(Wo, gO, mO, vO, D * D, bc1, bc2, lr)
  adam(W1, g1, m1, v1, D * FF, bc1, bc2, lr)
  adam(W2, g2, m2, v2, FF * D, bc1, bc2, lr)
  adam(N1, gn1, mn1, vn1, D, bc1, bc2, lr)
  adam(N2, gn2, mn2, vn2, D, bc1, bc2, lr)
  adam(HE, gH, mH, vH, D * V, bc1, bc2, lr)
}

fn argmax_row(t) {
  let best = 0
  let peak = LOG[t * V]
  for v in range(1, V) {
    if LOG[t * V + v] > peak {
      peak = LOG[t * V + v]
      best = v
    }
  }
  return best
}

fn sample_top(t, temp, k) {
  let scores = zeros([V], "f32")
  let order = ints(V)
  let peak = -1000000
  for v in range(0, V) {
    let z = LOG[t * V + v] / temp
    scores[v] = z
    if z > peak { peak = z }
    order[v] = v
  }
  for a in range(0, k) {
    let best = a
    for b in range(a + 1, V) {
      if scores[order[b]] > scores[order[best]] { best = b }
    }
    let tmp = order[a]
    order[a] = order[best]
    order[best] = tmp
  }
  let acc = 0
  for i in range(0, k) {
    let e = exp(scores[order[i]] - peak)
    scores[order[i]] = e
    acc = acc + e
  }
  let draw = (rng % 10000) / 10000
  rng = (rng * 13 + 7) % 100000
  let pick = order[0]
  let run = 0
  for i in range(0, k) {
    run = run + scores[order[i]] / acc
    if draw <= run {
      if pick == order[0] { pick = order[i] }
    }
  }
  return pick
}

let rng = 7

fn train() {
  load_text()
  train_bpe()
  init_model()
  let windows = seqN - T - 1
  forward(0)
  let first = loss
  say first
  let cursor = 0
  for step in range(0, 40) {
    let p0 = cursor
    let p1 = cursor + 1
    if p1 >= windows { p1 = 0 }
    step_batch(p0, p1, 0.004)
    cursor = cursor + 2
    if cursor >= windows { cursor = 0 }
  }
  forward(0)
  say loss
  say first
  let greedy = argmax_row(0)
  say greedy
  forward(0)
  let tok = sample_top(T - 1, 0.8, 4)
  say tok
  let shown = ""
  for k in range(0, tokLen[tok]) {
    shown = shown + chr(tokBytes[tokOff[tok] + k])
  }
  say shown
  say V
  say mergeN
  say seqN
}

train()
`;
