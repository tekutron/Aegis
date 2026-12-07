// WebGPU port of the same product the wasm core computes.
// A synchronous program cannot wait on a GPU readback, so matmul and step
// stay on the wasm core. The studio probes the device and keeps it only
// when a 2×2 product matches.

const SHADER = `
struct Dims { rows: u32, inner: u32, cols: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= dims.cols || id.y >= dims.rows) { return; }
  var sum = 0.0;
  for (var k = 0u; k < dims.inner; k = k + 1u) {
    sum = sum + a[id.y * dims.inner + k] * b[k * dims.cols + id.x];
  }
  c[id.y * dims.cols + id.x] = sum;
}
`;

export type GpuState = "probing" | "off" | "live";

let state: GpuState = "off";

type Gpu = {
  requestAdapter: () => Promise<GPUAdapter | null>;
};

type GPUAdapter = {
  requestDevice: () => Promise<GPUDevice>;
};

type GPUDevice = {
  createShaderModule: (desc: { code: string }) => GPUShader;
  createBuffer: (desc: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }) => GPUBuffer;
  createBindGroupLayout: (desc: { entries: unknown[] }) => unknown;
  createBindGroup: (desc: { layout: unknown; entries: unknown[] }) => unknown;
  createPipelineLayout: (desc: { bindGroupLayouts: unknown[] }) => unknown;
  createComputePipeline: (desc: { layout: unknown; compute: { module: GPUShader; entryPoint: string } }) => GPUPipeline;
  createCommandEncoder: () => GPUEncoder;
  queue: { submit: (cmds: GPUCommand[]) => void };
};

type GPUShader = unknown;
type GPUPipeline = unknown;
type GPUCommand = unknown;
type GPUEncoder = {
  beginComputePass: () => {
    setPipeline: (p: GPUPipeline) => void;
    setBindGroup: (i: number, g: unknown) => void;
    dispatchWorkgroups: (x: number, y: number) => void;
    end: () => void;
  };
  copyBufferToBuffer: (src: GPUBuffer, s: number, dst: GPUBuffer, d: number, n: number) => void;
  finish: () => GPUCommand;
};
type GPUBuffer = {
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
  mapAsync: (mode: number) => Promise<void>;
  destroy: () => void;
};

const usage = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
  UNIFORM: 0x0040,
};

export function gpuState(): GpuState {
  return state;
}

export function deviceLine(): string {
  const numeric = "wasm";
  if (state === "live") return `numeric ${numeric} · gpu live`;
  if (state === "probing") return `numeric ${numeric} · gpu probing`;
  return `numeric ${numeric} · gpu off`;
}

export async function probeGpu(): Promise<GpuState> {
  const gpu = (globalThis as { navigator?: { gpu?: Gpu } }).navigator?.gpu;
  if (!gpu) {
    state = "off";
    return state;
  }
  state = "probing";
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      state = "off";
      return state;
    }
    const device = await adapter.requestDevice();
    const left = new Float32Array([1, 2, 3, 4]);
    const right = new Float32Array([5, 6, 7, 8]);
    const got = await multiply(device, left, right, 2, 2, 2);
    const ok = got.length === 4 && got[0] === 19 && got[1] === 22 && got[2] === 43 && got[3] === 50;
    state = ok ? "live" : "off";
  } catch {
    state = "off";
  }
  return state;
}

async function multiply(
  device: GPUDevice,
  a: Float32Array,
  b: Float32Array,
  rows: number,
  inner: number,
  cols: number,
): Promise<Float32Array> {
  const module = device.createShaderModule({ code: SHADER });
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: 4, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: 4, buffer: { type: "storage" } },
      { binding: 3, visibility: 4, buffer: { type: "uniform" } },
    ],
  });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint: "main" },
  });
  const aBuf = storage(device, a);
  const bBuf = storage(device, b);
  const cBuf = device.createBuffer({ size: rows * cols * 4, usage: usage.STORAGE | usage.COPY_SRC });
  const dims = device.createBuffer({
    size: 16,
    usage: usage.UNIFORM | usage.COPY_DST,
    mappedAtCreation: true,
  });
  new Uint32Array(dims.getMappedRange()).set([rows, inner, cols, 0]);
  dims.unmap();
  const read = device.createBuffer({ size: rows * cols * 4, usage: usage.COPY_DST | usage.MAP_READ });
  const group = device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: aBuf } },
      { binding: 1, resource: { buffer: bBuf } },
      { binding: 2, resource: { buffer: cBuf } },
      { binding: 3, resource: { buffer: dims } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(cols / 8), Math.ceil(rows / 8));
  pass.end();
  encoder.copyBufferToBuffer(cBuf, 0, read, 0, rows * cols * 4);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(usage.MAP_READ);
  const out = new Float32Array(read.getMappedRange().slice(0));
  read.unmap();
  aBuf.destroy();
  bBuf.destroy();
  cBuf.destroy();
  dims.destroy();
  read.destroy();
  return out;
}

function storage(device: GPUDevice, data: Float32Array): GPUBuffer {
  const buffer = device.createBuffer({
    size: data.byteLength,
    usage: usage.STORAGE | usage.COPY_DST,
    mappedAtCreation: true,
  });
  new Float32Array(buffer.getMappedRange()).set(data);
  buffer.unmap();
  return buffer;
}

export { SHADER };
