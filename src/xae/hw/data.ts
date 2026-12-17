/** Reference heap for records, vectors, and strings. Bit 62 marks a pointer.
 *  Safe integers never set that bit, so the integer path stays untouched. */

export const TAG = 1n << 54n;

export type Obj =
  | { k: "str"; s: string }
  | { k: "vec"; data: bigint[] }
  | { k: "list"; data: bigint[] }
  | { k: "seal"; fields: { name: string; v: bigint }[] };

export const NULL_REF = TAG;

export function isNull(v: bigint): boolean {
  return v === NULL_REF;
}

export type Heap = { n: bigint; objs: Map<bigint, Obj>; names: string[] };

export function makeHeap(names: string[] = []): Heap {
  return { n: 1n, objs: new Map(), names };
}

export function isRef(v: bigint): boolean {
  return (v >> 54n) === 1n;
}

function put(heap: Heap, obj: Obj): bigint {
  const id = heap.n++;
  heap.objs.set(id, obj);
  return (id << 3n) | TAG;
}

function obj(heap: Heap, v: bigint): Obj {
  const id = (v & ~TAG) >> 3n;
  const found = heap.objs.get(id);
  if (!found) throw new Error("expected a reference");
  return found;
}

export function makeStr(heap: Heap, s: string): bigint {
  return put(heap, { k: "str", s });
}

export function nameAddr(id: number): bigint {
  return (1n << 41n) + BigInt(id);
}

export function nameOf(heap: Heap, addr: bigint): string {
  const id = Number(addr - (1n << 41n));
  const name = heap.names[id];
  if (name === undefined) throw new Error("expected a reference");
  return name;
}

function at(i: bigint, n: number, msg: string): number {
  const idx = i < 0n ? Number(i) + n : Number(i);
  if (idx < 0 || idx >= n) throw new Error(msg);
  return idx;
}

const SAFE = 9007199254740991n;

function fit(v: bigint): bigint {
  if (v > SAFE || v < -SAFE) throw new Error("integer overflow");
  return v;
}

export function show(heap: Heap, v: bigint, nested: boolean): string {
  if (isNull(v)) return "null";
  if (!isRef(v)) return v.toString();
  const item = obj(heap, v);
  if (item.k === "str") return nested ? JSON.stringify(item.s) : item.s;
  if (item.k === "vec") return `vec [${item.data.map((n) => n.toString()).join(", ")}]`;
  if (item.k === "list") return `[${item.data.map((n) => show(heap, n, true)).join(", ")}]`;
  const parts = item.fields.map((field) => `${field.name}: ${show(heap, field.v, true)}`);
  return `seal {${parts.join(", ")}}`;
}

export function hwLen(heap: Heap, v: bigint): bigint {
  if (!isRef(v)) throw new Error("len() expects text, a list, a vector, or a tensor");
  const item = obj(heap, v);
  if (item.k === "seal") throw new Error("len() expects text, a list, a vector, or a tensor");
  return BigInt(item.k === "str" ? Array.from(item.s).length : item.data.length);
}

export function hwIndex(heap: Heap, target: bigint, index: bigint): bigint {
  if (!isRef(target)) throw new Error("only text and lists can be indexed");
  const item = obj(heap, target);
  if (item.k === "vec") return item.data[at(index, item.data.length, "vector index out of range")];
  if (item.k === "list") return item.data[at(index, item.data.length, "list index out of range")];
  if (item.k === "str") {
    const chars = Array.from(item.s);
    const ch = chars[at(index, chars.length, "text index out of range")] ?? "";
    return makeStr(heap, ch);
  }
  throw new Error("sealed records use .field, not an index");
}

export function hwSetIndex(heap: Heap, target: bigint, index: bigint, value: bigint): void {
  if (!isRef(target)) throw new Error("only lists can be updated by index");
  const item = obj(heap, target);
  if (item.k === "list") {
    const slot = at(index, item.data.length, "list index out of range");
    item.data[slot] = isRef(value) ? value : fit(value);
    return;
  }
  if (item.k !== "vec") throw new Error("only lists can be updated by index");
  if (isRef(value)) throw new Error("vector slots hold numbers");
  item.data[at(index, item.data.length, "vector index out of range")] = fit(value);
}

export function hwListNew(heap: Heap, n: bigint): bigint {
  if (n < 0n || n > 100000n) throw new Error("list is too large");
  return put(heap, { k: "list", data: Array.from({ length: Number(n) }, () => 0n) });
}

export function hwListSet(heap: Heap, target: bigint, index: bigint, value: bigint): bigint {
  const item = obj(heap, target);
  if (item.k !== "list") throw new Error("only lists can be updated by index");
  if (index < 0n || index >= BigInt(item.data.length)) throw new Error("list index out of range");
  item.data[Number(index)] = isRef(value) ? value : fit(value);
  return target;
}

export function hwListNewFilled(heap: Heap, data: bigint[]): bigint {
  const list = hwListNew(heap, BigInt(data.length));
  data.forEach((n, i) => hwListSet(heap, list, BigInt(i), n));
  return list;
}

export function hwVecNew(heap: Heap, n: bigint): bigint {
  if (n < 0n || n > 100000n) throw new Error("vector is too large");
  return put(heap, { k: "vec", data: Array.from({ length: Number(n) }, () => 0n) });
}

export function hwVecSet(heap: Heap, target: bigint, index: bigint, value: bigint): bigint {
  if (!isRef(target) || obj(heap, target).k !== "vec") throw new Error("vector index out of range");
  if (isRef(value)) throw new Error("vec expects numbers");
  const item = obj(heap, target);
  if (item.k !== "vec") throw new Error("vector index out of range");
  if (index < 0n || index >= BigInt(item.data.length)) throw new Error("vector index out of range");
  item.data[Number(index)] = fit(value);
  return target;
}

export function hwSealNew(heap: Heap, n: bigint): bigint {
  if (n < 0n || n > 256n) throw new Error("seal is too large");
  return put(heap, { k: "seal", fields: Array.from({ length: Number(n) }, () => ({ name: "", v: 0n })) });
}

export function hwSealPut(heap: Heap, target: bigint, index: bigint, name: string, value: bigint): bigint {
  const item = obj(heap, target);
  if (item.k !== "seal") throw new Error("'.' expects a seal");
  item.fields[Number(index)] = { name, v: value };
  return target;
}

export function hwField(heap: Heap, target: bigint, name: string): bigint {
  if (!isRef(target) || obj(heap, target).k !== "seal") throw new Error("'.' expects a seal");
  const item = obj(heap, target);
  if (item.k !== "seal") throw new Error("'.' expects a seal");
  const field = item.fields.find((entry) => entry.name === name);
  if (!field) throw new Error(`no field '${name}' on this seal`);
  return field.v;
}

export function hwSetField(heap: Heap, target: bigint, name: string, value: bigint): void {
  if (!isRef(target) || obj(heap, target).k !== "seal") throw new Error("'.' expects a seal");
  const item = obj(heap, target);
  if (item.k !== "seal") throw new Error("'.' expects a seal");
  const field = item.fields.find((entry) => entry.name === name);
  if (!field) throw new Error(`can't add '${name}' — the seal is closed`);
  field.v = value;
}

export function hwConcat(heap: Heap, left: bigint, right: bigint): bigint {
  return makeStr(heap, show(heap, left, false) + show(heap, right, false));
}

function vop(heap: Heap, left: bigint, right: bigint, op: "+" | "-" | "*" | "/"): bigint {
  const leftVec = isRef(left) && obj(heap, left).k === "vec";
  const rightVec = isRef(right) && obj(heap, right).k === "vec";
  const apply = (a: bigint, b: bigint) => {
    if (op === "/" && b === 0n) throw new Error("division by zero");
    const z = op === "+" ? a + b : op === "-" ? a - b : op === "*" ? a * b : a / b;
    return fit(z);
  };
  if (leftVec && rightVec) {
    if (op === "/") throw new Error("divide a vector by a number");
    const a = obj(heap, left);
    const b = obj(heap, right);
    if (a.k !== "vec" || b.k !== "vec") throw new Error("vector lengths differ");
    if (a.data.length !== b.data.length) throw new Error("vector lengths differ");
    return put(heap, { k: "vec", data: a.data.map((n, i) => apply(n, b.data[i])) });
  }
  if (leftVec && !isRef(right)) {
    const a = obj(heap, left);
    if (a.k !== "vec") throw new Error("can't add those values");
    return put(heap, { k: "vec", data: a.data.map((n) => apply(n, right)) });
  }
  if (!isRef(left) && rightVec && op !== "/") {
    const b = obj(heap, right);
    if (b.k !== "vec") throw new Error("can't add those values");
    return put(heap, { k: "vec", data: b.data.map((n) => apply(left, n)) });
  }
  throw new Error(op === "+" ? "can't add those values" : "expects numbers");
}

export function hwVadd(heap: Heap, a: bigint, b: bigint): bigint {
  return vop(heap, a, b, "+");
}
export function hwVsub(heap: Heap, a: bigint, b: bigint): bigint {
  return vop(heap, a, b, "-");
}
export function hwVmul(heap: Heap, a: bigint, b: bigint): bigint {
  return vop(heap, a, b, "*");
}
export function hwVdiv(heap: Heap, a: bigint, b: bigint): bigint {
  return vop(heap, a, b, "/");
}

export function hwEq(heap: Heap, a: bigint, b: bigint): bigint {
  if (isNull(a) || isNull(b)) return a === b ? 1n : 0n;
  if (!isRef(a) && !isRef(b)) return a === b ? 1n : 0n;
  if (!isRef(a) || !isRef(b)) return 0n;
  const left = obj(heap, a);
  const right = obj(heap, b);
  if (left.k !== right.k) return 0n;
  if (left.k === "str" && right.k === "str") return left.s === right.s ? 1n : 0n;
  if (left.k === "list" && right.k === "list") {
    if (left.data.length !== right.data.length) return 0n;
    for (let i = 0; i < left.data.length; i++) if (hwEq(heap, left.data[i], right.data[i]) === 0n) return 0n;
    return 1n;
  }
  if (left.k === "vec" && right.k === "vec") {
    if (left.data.length !== right.data.length) return 0n;
    for (let i = 0; i < left.data.length; i++) if (left.data[i] !== right.data[i]) return 0n;
    return 1n;
  }
  if (left.k === "seal" && right.k === "seal") {
    if (left.fields.length !== right.fields.length) return 0n;
    for (let i = 0; i < left.fields.length; i++) {
      if (left.fields[i].name !== right.fields[i].name || hwEq(heap, left.fields[i].v, right.fields[i].v) === 0n) return 0n;
    }
    return 1n;
  }
  return 0n;
}

export function hwVecNewFilled(heap: Heap, data: bigint[]): bigint {
  const vec = hwVecNew(heap, BigInt(data.length));
  data.forEach((n, i) => hwVecSet(heap, vec, BigInt(i), n));
  return vec;
}

export function hwSealFilled(heap: Heap, fields: { name: string; v: bigint }[]): bigint {
  const seal = hwSealNew(heap, BigInt(fields.length));
  fields.forEach((field, i) => hwSealPut(heap, seal, BigInt(i), field.name, field.v));
  return seal;
}

export function objKind(heap: Heap, v: bigint): "str" | "vec" | "list" | "seal" {
  return obj(heap, v).k;
}

export function hwCall(heap: Heap, name: string, args: bigint[]): bigint {
  if (name === "xaert_fail") throw new Error(show(heap, args[0], false));
  if (name === "xaert_retain") return args[0] ?? 0n;
  if (name === "xaert_drop") return 0n;
  if (name === "xaert_say") return 0n;
  if (name === "xaert_len") return hwLen(heap, args[0]);
  if (name === "xaert_index") return hwIndex(heap, args[0], args[1]);
  if (name === "xaert_set_index") {
    hwSetIndex(heap, args[0], args[1], args[2]);
    return 0n;
  }
  if (name === "xaert_list_new") return hwListNew(heap, args[0]);
  if (name === "xaert_list_set") return hwListSet(heap, args[0], args[1], args[2]);
  if (name === "xaert_vec_new") return hwVecNew(heap, args[0]);
  if (name === "xaert_vec_set") return hwVecSet(heap, args[0], args[1], args[2]);
  if (name === "xaert_seal_new") return hwSealNew(heap, args[0]);
  if (name === "xaert_seal_put") return hwSealPut(heap, args[0], args[1], nameOf(heap, args[2]), args[3]);
  if (name === "xaert_field") return hwField(heap, args[0], nameOf(heap, args[1]));
  if (name === "xaert_set_field") {
    hwSetField(heap, args[0], nameOf(heap, args[1]), args[2]);
    return 0n;
  }
  if (name === "xaert_concat") return hwConcat(heap, args[0], args[1]);
  if (name === "xaert_vadd") return hwVadd(heap, args[0], args[1]);
  if (name === "xaert_vsub") return hwVsub(heap, args[0], args[1]);
  if (name === "xaert_vmul") return hwVmul(heap, args[0], args[1]);
  if (name === "xaert_vdiv") return hwVdiv(heap, args[0], args[1]);
  if (name === "xaert_eq") return hwEq(heap, args[0], args[1]);
  if (name === "xaert_mem") return args[0] > 0n ? 1n : 0n;
  if (name === "xaert_touch") return args[0] > 0n ? 1n : 0n;
  if (name === "xaert_syscall" || name === "xaert_libcall") return args[0] === 0n ? 1n : 0n;
  if (name === "xaert_simd") return args[0] + args[1];
  if (name === "xaert_gpu") return 0n;
  if (name === "xaert_devmap") return args[0] === 0n ? 1n : 0n;
  if (name === "xaert_layer") return args[0] >= 0n && args[0] <= 6n ? args[0] : -1n;
  throw new Error(`extern ${name}`);
}
