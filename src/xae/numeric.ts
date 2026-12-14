/** Reference kernels. The C and wasm ports use the same loop order. */

const GELU_K = 0.7978845608028654;

export function jsDot(left: ArrayLike<number>, right: ArrayLike<number>): number {
  let sum = 0;
  const n = left.length;
  for (let i = 0; i < n; i++) sum += left[i] * right[i];
  return sum;
}

export function jsGemmPacked(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  rows: number,
  inner: number,
  cols: number,
  out: Float64Array = new Float64Array(rows * cols),
): Float64Array {
  for (let i = 0; i < rows; i++) {
    const ai = i * inner;
    const oi = i * cols;
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let k = 0; k < inner; k++) sum += a[ai + k] * b[k * cols + j];
      out[oi + j] = sum;
    }
  }
  return out;
}

export function jsGemmF32(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  rows: number,
  inner: number,
  cols: number,
  out: Float32Array = new Float32Array(rows * cols),
): Float32Array {
  for (let i = 0; i < rows; i++) {
    const ai = i * inner;
    const oi = i * cols;
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let k = 0; k < inner; k++) sum += a[ai + k] * b[k * cols + j];
      out[oi + j] = sum;
    }
  }
  return out;
}

export function jsRmsnorm(data: ArrayLike<number>, weight: ArrayLike<number>, eps: number): Float64Array {
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const scale = 1 / Math.sqrt(sum / data.length + eps);
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] * scale * weight[i];
  return out;
}

export function jsSilu(data: ArrayLike<number>): Float64Array {
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const x = data[i];
    out[i] = x / (1 + Math.exp(-x));
  }
  return out;
}

export function jsGelu(data: ArrayLike<number>): Float64Array {
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = gelu1(data[i]);
  return out;
}

export function gelu1(x: number): number {
  const inner = GELU_K * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(inner));
}

export function jsSoftmax(data: ArrayLike<number>): Float64Array {
  let max = data[0];
  for (let i = 1; i < data.length; i++) if (data[i] > max) max = data[i];
  const out = new Float64Array(data.length);
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    out[i] = Math.exp(data[i] - max);
    sum += out[i];
  }
  if (!(sum > 0)) throw new Error("softmax() could not normalize");
  for (let i = 0; i < data.length; i++) out[i] /= sum;
  return out;
}

export function jsAttention(
  q: ArrayLike<number>,
  k: ArrayLike<number>,
  v: ArrayLike<number>,
  rows: number,
  keys: number,
  d: number,
): Float64Array {
  const out = new Float64Array(rows * d);
  const scores = new Float64Array(keys);
  const scale = 1 / Math.sqrt(d);
  for (let i = 0; i < rows; i++) {
    let max = -Infinity;
    const qi = i * d;
    for (let j = 0; j < keys; j++) {
      const kj = j * d;
      let score = 0;
      for (let t = 0; t < d; t++) score += q[qi + t] * k[kj + t];
      scores[j] = score * scale;
      if (scores[j] > max) max = scores[j];
    }
    let sum = 0;
    for (let j = 0; j < keys; j++) {
      scores[j] = Math.exp(scores[j] - max);
      sum += scores[j];
    }
    if (!(sum > 0)) throw new Error("attention() could not normalize");
    const oi = i * d;
    for (let t = 0; t < d; t++) out[oi + t] = 0;
    for (let j = 0; j < keys; j++) {
      const p = scores[j] / sum;
      const vj = j * d;
      for (let t = 0; t < d; t++) out[oi + t] += p * v[vj + t];
    }
  }
  return out;
}

/** One next-token step. Updates embed and wout in place. Layout matches numeric.c. */
export function jsStep(
  embed: Float64Array,
  wout: Float64Array,
  ids: ArrayLike<number>,
  V: number,
  D: number,
  lr: number,
): number {
  const gEmbed = new Float64Array(V * D);
  const gOut = new Float64Array(D * V);
  const logits = new Float64Array(V);
  const prob = new Float64Array(V);
  const dh = new Float64Array(D);
  let total = 0;
  const pairs = ids.length - 1;
  for (let t = 0; t < pairs; t++) {
    const id = ids[t];
    const target = ids[t + 1];
    const h = id * D;
    let max = -Infinity;
    for (let v = 0; v < V; v++) {
      let s = 0;
      for (let d = 0; d < D; d++) s += embed[h + d] * wout[d * V + v];
      logits[v] = s;
      if (s > max) max = s;
    }
    let sum = 0;
    for (let v = 0; v < V; v++) {
      const e = Math.exp(logits[v] - max);
      prob[v] = e;
      sum += e;
    }
    if (!(sum > 0)) throw new Error("step() could not normalize");
    for (let v = 0; v < V; v++) prob[v] /= sum;
    const p = prob[target] > 1e-12 ? prob[target] : 1e-12;
    total += -Math.log(p);
    dh.fill(0);
    for (let v = 0; v < V; v++) {
      const grad = prob[v] - (v === target ? 1 : 0);
      for (let d = 0; d < D; d++) {
        gOut[d * V + v] += embed[h + d] * grad;
        dh[d] += wout[d * V + v] * grad;
      }
    }
    for (let d = 0; d < D; d++) gEmbed[h + d] += dh[d];
  }
  const scale = lr / pairs;
  for (let i = 0; i < embed.length; i++) {
    embed[i] -= scale * gEmbed[i];
    wout[i] -= scale * gOut[i];
  }
  return total / pairs;
}
