import { cpuGemmF32, coreName } from "./machine.ts";

// WebGPU port of the same product the core computes.
// A synchronous program cannot wait on a GPU readback, so the core does not
// call it. The studio probes the device and keeps it only when a 2×2 product matches.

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

export const GPU_MIN_FLOPS = 32 * 32 * 32;

let state: GpuState = "off";
let liveDevice: GPUDevice | null = null;

type Gpu = {
  requestAdapter: () => Promise<GPUAdapter | null>;
};

type GPUAdapter = {
  requestDevice: () => Promise<GPUDevice>;
};

type GPUDevice = {
  createShaderModule: (desc: { code: string }) => GPUShader;
  createBuffer: (desc: { size: number; usage: number; mappedAtCreation?: boolean }) => GPUBuffer;
  createBindGroupLayout: (desc: { entries: unknown[] }) => unknown;
  createBindGroup: (desc: { layout: unknown; entries: unknown[] }) => unknown;
  createPipelineLayout: (desc: { bindGroupLayouts: unknown[] }) => unknown;
  createComputePipeline: (desc: {
    layout: unknown;
    compute: { module: GPUShader; entryPoint: string };
  }) => GPUPipeline;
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

/** Pure policy: large products use WebGPU only after a live probe. */
export function gemmPortFor(flops: number, live: GpuState = state): "webgpu" | "cpu" {
  if (live !== "live") return "cpu";
  if (!(flops >= GPU_MIN_FLOPS)) return "cpu";
  return "webgpu";
}

export function deviceLine(): string {
  const numeric = coreName();
  if (state === "live") return `core ${numeric} · gpu live`;
  if (state === "probing") return `core ${numeric} · gpu probing`;
  return `core ${numeric} · gpu off`;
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
    const got = await multiply(device, new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8]), 2, 2, 2);
    const ok = got.length === 4 && got[0] === 19 && got[1] === 22 && got[2] === 43 && got[3] === 50;
    state = ok ? "live" : "off";
    liveDevice = ok ? device : null;
  } catch {
    state = "off";
    liveDevice = null;
  }
  return state;
}

export type GpuGemmJob = {
  a: Float32Array;
  b: Float32Array;
  rows: number;
  inner: number;
  cols: number;
};

export async function gpuGemmBatch(
  jobs: GpuGemmJob[],
  opts: { prefer?: "webgpu" | "cpu" } = {},
): Promise<{ port: "webgpu" | "cpu"; results: Float32Array[] }> {
  for (const job of jobs) checkJob(job);
  const flops = jobs.reduce((sum, job) => sum + job.rows * job.inner * job.cols, 0);
  const wantGpu = opts.prefer !== "cpu" && gemmPortFor(flops) === "webgpu" && liveDevice !== null;
  if (wantGpu && liveDevice) {
    try {
      const results = await multiplyBatch(liveDevice, jobs);
      return { port: "webgpu", results };
    } catch {
      state = "off";
      liveDevice = null;
    }
  }
  return { port: "cpu", results: jobs.map((job) => cpuGemmF32(job.a, job.b, job.rows, job.inner, job.cols)) };
}

function checkJob(job: GpuGemmJob) {
  const { rows, inner, cols, a, b } = job;
  if (!Number.isInteger(rows) || !Number.isInteger(inner) || !Number.isInteger(cols)) {
    throw new Error("gemm dimensions must be integers");
  }
  if (rows < 1 || inner < 1 || cols < 1 || rows > 4096 || inner > 4096 || cols > 4096) {
    throw new Error("gemm dimensions are out of range");
  }
  if (a.length !== rows * inner || b.length !== inner * cols) throw new Error("gemm buffers do not match the shape");
}

async function multiplyBatch(device: GPUDevice, jobs: GpuGemmJob[]): Promise<Float32Array[]> {
  const module = device.createShaderModule({ code: SHADER });
  const layoutFixed = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: 4, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: 4, buffer: { type: "storage" } },
      { binding: 3, visibility: 4, buffer: { type: "uniform" } },
    ],
  });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layoutFixed] }),
    compute: { module, entryPoint: "main" },
  });
  const encoder = device.createCommandEncoder();
  const reads: GPUBuffer[] = [];
  const trash: GPUBuffer[] = [];
  for (const job of jobs) {
    const aBuf = storage(device, job.a);
    const bBuf = storage(device, job.b);
    const cBuf = device.createBuffer({ size: job.rows * job.cols * 4, usage: usage.STORAGE | usage.COPY_SRC });
    const dims = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST, mappedAtCreation: true });
    new Uint32Array(dims.getMappedRange()).set([job.rows, job.inner, job.cols, 0]);
    dims.unmap();
    const read = device.createBuffer({ size: job.rows * job.cols * 4, usage: usage.COPY_DST | usage.MAP_READ });
    const group = device.createBindGroup({
      layout: layoutFixed,
      entries: [
        { binding: 0, resource: { buffer: aBuf } },
        { binding: 1, resource: { buffer: bBuf } },
        { binding: 2, resource: { buffer: cBuf } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(job.cols / 8), Math.ceil(job.rows / 8));
    pass.end();
    encoder.copyBufferToBuffer(cBuf, 0, read, 0, job.rows * job.cols * 4);
    reads.push(read);
    trash.push(aBuf, bBuf, cBuf, dims);
  }
  device.queue.submit([encoder.finish()]);
  const results: Float32Array[] = [];
  for (let i = 0; i < reads.length; i++) {
    await reads[i].mapAsync(usage.MAP_READ);
    results.push(new Float32Array(reads[i].getMappedRange().slice(0)));
    reads[i].unmap();
  }
  for (const buf of trash) buf.destroy();
  for (const buf of reads) buf.destroy();
  return results;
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
  const dims = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST, mappedAtCreation: true });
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
