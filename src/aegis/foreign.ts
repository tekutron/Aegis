import { coreAttentionPacked, coreDot, coreGemmPacked, coreGelu, coreRmsnorm, coreSilu, coreSoftmax } from "./core.ts";
import { isTensor, makeTensor, tensorToF64, type DType } from "./tensor.ts";
import { isProfile, step } from "./train.ts";
import { isVec, type Value } from "./value.ts";

// The foreign table is closed. A name that is not listed here cannot be called,
// and nothing in the table loads a library or builds a call from a string.

const EXPORTS = ["dot", "gemm", "rmsnorm", "silu", "gelu", "softmax", "attention", "step"] as const;

export function foreignExports(): readonly string[] {
  return EXPORTS;
}

function asRank1(value: Value, name: string): Float64Array {
  if (isVec(value)) return value.data;
  if (isTensor(value)) {
    if (value.shape.length !== 1) throw new Error(`${name} expects a rank-1 tensor`);
    return tensorToF64(value);
  }
  throw new Error(`${name} expects a vector`);
}

function asMatrix(value: Value, name: string): { data: Float64Array; rows: number; cols: number; dtype: DType } {
  if (!isTensor(value) || value.shape.length !== 2) throw new Error(`${name} expects a rank-2 tensor`);
  return { data: tensorToF64(value), rows: value.shape[0], cols: value.shape[1], dtype: value.dtype };
}

function resultDtype(left: DType, right: DType): DType {
  if (left === "f64" && right === "f64") return "f64";
  return "f32";
}

export function callForeign(name: string, args: Value[]): Value {
  switch (name) {
    case "dot": {
      if (args.length !== 2) throw new Error("foreign dot expects 2 argument(s)");
      return coreDot(asRank1(args[0], "foreign dot"), asRank1(args[1], "foreign dot"));
    }
    case "gemm": {
      if (args.length !== 2) throw new Error("foreign gemm expects 2 argument(s)");
      const a = asMatrix(args[0], "foreign gemm");
      const b = asMatrix(args[1], "foreign gemm");
      if (a.cols !== b.rows) throw new Error("foreign gemm inner dimensions differ");
      const fixed = coreGemmPacked(a.data, b.data, a.rows, a.cols, b.cols);
      return makeTensor(resultDtype(a.dtype, b.dtype), [a.rows, b.cols], fixed);
    }
    case "rmsnorm": {
      if (args.length < 1 || args.length > 2) throw new Error("foreign rmsnorm expects 1 to 2 argument(s)");
      const data = asRank1(args[0], "foreign rmsnorm");
      const weight = args.length === 2 ? asRank1(args[1], "foreign rmsnorm") : new Float64Array(data.length).fill(1);
      return makeTensor("f64", [data.length], coreRmsnorm(data, weight, 1e-6));
    }
    case "silu": {
      if (args.length !== 1) throw new Error("foreign silu expects 1 argument(s)");
      const data = asRank1(args[0], "foreign silu");
      return makeTensor("f64", [data.length], coreSilu(data));
    }
    case "gelu": {
      if (args.length !== 1) throw new Error("foreign gelu expects 1 argument(s)");
      const data = asRank1(args[0], "foreign gelu");
      return makeTensor("f64", [data.length], coreGelu(data));
    }
    case "softmax": {
      if (args.length !== 1) throw new Error("foreign softmax expects 1 argument(s)");
      const data = asRank1(args[0], "foreign softmax");
      return makeTensor("f64", [data.length], coreSoftmax(data));
    }
    case "attention": {
      if (args.length !== 3) throw new Error("foreign attention expects 3 argument(s)");
      const q = asMatrix(args[0], "foreign attention");
      const k = asMatrix(args[1], "foreign attention");
      const v = asMatrix(args[2], "foreign attention");
      if (q.cols !== k.cols || q.cols !== v.cols || k.rows !== v.rows) {
        throw new Error("foreign attention shapes differ");
      }
      const out = coreAttentionPacked(q.data, k.data, v.data, q.rows, k.rows, q.cols);
      return makeTensor("f64", [q.rows, q.cols], out);
    }
    case "step": {
      if (args.length < 2 || args.length > 3) throw new Error("foreign step expects 2 to 3 argument(s)");
      if (!isProfile(args[0])) throw new Error("foreign step expects a profile");
      if (!Array.isArray(args[1])) throw new Error("foreign step expects a list of token ids");
      const ids: number[] = [];
      for (const item of args[1]) {
        if (typeof item !== "number" || !Number.isInteger(item)) throw new Error("foreign step expects integer token ids");
        ids.push(item);
      }
      const lr = args.length === 3 ? args[2] : 0.2;
      if (typeof lr !== "number") throw new Error("foreign step expects a learning rate");
      return step(args[0], ids, lr);
    }
    default:
      throw new Error(`foreign() has no export '${name}'`);
  }
}
