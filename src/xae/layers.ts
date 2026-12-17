/** Documented entries for layers 0 through 6. Import this module to reach them. */

export type LayerInfo = { layer: number; name: string; entry: string };

const LAYERS: LayerInfo[] = [
  { layer: 0, name: "machine", entry: "compileMachine, runKernel, reference" },
  { layer: 1, name: "values", entry: "text, list, vec, seal, heap" },
  { layer: 2, name: "numeric", entry: "gemm, rmsnorm, softmax, rope, silu, gelu, attention" },
  { layer: 3, name: "loader", entry: "chooseLoad" },
  { layer: 4, name: "permits", entry: "memory, syscall, libsystem, simd, metal, device, layer" },
  { layer: 5, name: "gpu", entry: "infer.metal and metal_cpu.c" },
  { layer: 6, name: "devices", entry: "mmap weights, devmap" },
];

export function layerInfo(n: number): LayerInfo | null {
  return LAYERS[n] ?? null;
}

export function layerCount(): number {
  return LAYERS.length;
}
