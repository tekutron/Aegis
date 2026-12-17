# Metal on Apple Silicon

`compileMachine(source, { target: "metal", box: false })` prints Metal Shading Language for an integer Xae function. The inference kernels (matmul, matvec, RMSNorm, softmax, RoPE, SiLU, GELU, quantized matvec, attention with a KV cache) live in `src/xae/hw/infer.metal`. A process with no Metal device runs the same math on the CPU through `src/xae/hw/metal_cpu.c`. `runKernel(source, name, args, { target: "metal" })` is that CPU path inside Node.

This Linux tree compiled and ran the CPU kernels. It did not compile `metal.m`, it did not run a Metal device, and it did not load a 24 GB model. The commands under "On a Mac" are the ones that do.

`chooseLoad({ ramBytes, params, metal: true })` picks `f16`, `q8`, or `q4` and `full`, `partial`, or `stream` so the weights fit in half of RAM for a full map, in RAM for a partial map, and otherwise streams Q4. On a Mac pass `metal: true`. Elsewhere the backend is `cpu` and the math is `metal_cpu.c`. Pass `dtype` or `strategy` to override. A pick that does not fit is `{ ok: false, reason }`. The simulated sizes 8, 16, 24, 32, 64, and 128 GB are in `src/xae/load.test.ts`.

## What the CPU check measured

`gcc` builds `xae-infer` from `metal_bench.c`, `metal_cpu.c`, and `metal_fallback.c`. `xae-infer check` compares a 2×2 matmul, f16 matmul, Q8 and Q4 matvec, RMSNorm, softmax, RoPE, SiLU, GELU, attention, and a KV-cache step with the formulas in `src/xae/numeric.ts`. It also maps a file, pads it to a page, and checks that the pointer is page-aligned and the original bytes are unchanged.

`xae-infer bench` on this machine ran 20 matvecs of a 256×256 f32 matrix on the CPU. One run printed `device cpu` and about 28000 steps per second. That number is one small CPU matvec, not tokens per second of a 24 GB model on a GPU.

The MSL in `infer.metal` was checked for balanced brackets and for the kernel names. No Metal compiler is installed here, so the shader was not compiled.

## Weight file

A mapped file is the pointer the kernel reads. There is no second copy.

```
uint32 rows
uint32 cols
float32 data[rows * cols]
```

The file must be a multiple of the page size before Metal will take it with `newBufferWithBytesNoCopy`. Page size on Apple Silicon is 16384.

```
xae-infer pad model.bin
```

opens the file read-write and extends it with zeros to the next page. The original bytes stay at the start. Do that once. `xae-infer bench model.bin` then maps it and multiplies a 256×256 matrix stored after the 8-byte header. The pointer printed by the tool is the mmap address. On a Mac, `metal.m` registers that address as a shared Metal buffer with no copy. A pointer that was not mapped this way stays on the CPU, so a large model is not copied by accident.

Q8 and Q4 blocks are 32 values. Q8 is an fp16 scale and 32 int8 values. Q4 is an fp16 scale and 16 bytes of nibbles. The low nibble of byte `i` is element `i`, the high nibble is element `i + 16`, and the stored nibble is the signed value plus 8. The same layout is what `gemv_q8` and `gemv_q4` in `infer.metal` read.

KV cache layout is `[seq, heads, dim]`. `kv_attend` writes K and V at `pos` and attends over positions `0..pos`.

## On a Mac

From the repo root:

```
clang -arch arm64 -fobjc-arc -framework Metal -framework Foundation -O2 -o xae-infer \
  src/xae/hw/metal_bench.c src/xae/hw/metal_cpu.c src/xae/hw/metal.m
codesign -s - xae-infer
./xae-infer check
./xae-infer bench
```

`codesign -s -` is an ad-hoc signature. An unsigned arm64 binary is killed before `main`. Sign again after every relink. See `docs/MACOS.md` for the same rule on the Mach-O listing.

`xae-infer check` prints `device metal` when `MTLCreateSystemDefaultDevice` returns a device, and `device cpu` when it does not. The numeric lines must match the Linux check. That is the first real-hardware confirmation.

A small benchmark, still not a 24 GB model:

```
./xae-infer bench
```

prints `device metal` or `device cpu`, then `steps_per_s`. On Metal this is 20 launches of a 256×256 matvec. Use it to see that the device path runs. It is not the tokens/sec of a large model.

A page-aligned weight file:

```
python3 - << 'PY'
import struct, pathlib
rows, cols = 256, 256
data = struct.pack("<II", rows, cols) + struct.pack("<" + "f" * (rows * cols), *([0.001] * (rows * cols)))
page = 16384
if len(data) % page:
    data += bytes(page - (len(data) % page))
pathlib.Path("weights.bin").write_bytes(data)
PY
./xae-infer bench weights.bin
```

`aligned 1` means the map starts on a page. `metal.m` then builds the weight buffer with `newBufferWithBytesNoCopy` and `MTLResourceStorageModeShared`. Activations are small shared buffers. The weight bytes are not copied.

Set `XAE_METAL_LIB` if `infer.metal` is not at `src/xae/hw/infer.metal`:

```
XAE_METAL_LIB=src/xae/hw/infer.metal ./xae-infer bench weights.bin
```

For a ~24 GB model, pad the file to a page, map it with the same call, and dispatch `gemv_f16`, `gemv_q8`, or `gemv_q4` over the mapped pointer. Tokens per second is the reciprocal of one full decode step (the matvecs, norms, RoPE, attention, and the KV update for every layer). Measure that on the Mac after the weights are in this layout. This tree does not contain those weights and did not time them.

## Integer kernels

```
node --experimental-strip-types -e '
import { compileMachine, runKernel } from "./src/xae/hw/machine.ts";
const source = "fn add(a, b) {\n  return a + b\n}\n";
const compiled = compileMachine(source, { target: "metal", box: false });
console.log(compiled.ok && compiled.asm);
console.log(runKernel(source, "add", [2n, 3n], { target: "metal" }));
'
```

The listing is MSL. A function that calls another function, or that builds text or a list, is marked for the CPU interpreter. `runKernel` returns `{ value: 5n }` here because no Metal device is linked into Node.
