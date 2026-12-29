# The driver export tables ("dark API")

NVIDIA's CUDA runtime comes in two forms. The **shared** runtime
(`nvcc -cudart shared`) resolves `libcudart.so` at load time, so VirtualGPU's
own `libcudart` answers and everything works — this is the supported path, and
everything else in this project is built on it. The **static** runtime, which is
nvcc's default, puts NVIDIA's runtime *inside the binary*; it then reaches the
driver not through the documented driver API but through `cuGetExportTable`, a
set of undocumented vtables looked up by UUID.

This page records what a static runtime actually asks for, because that question
comes up every time someone tries to run a default-built binary, a profiler that
bundles its own CUPTI, or CuPy.

Everything here was obtained by **observing what the runtime asks us** — the
UUIDs it requests, the arguments it passes to slots we serve it, the order it
does things in. Nothing was obtained by disassembling NVIDIA's runtime, and no
NVIDIA code appears in this project.

## What happens today

A static-cudart binary gets as far as failing cleanly:

```
$ vgpu run --gpu nvidia/a10 ./prog_built_with_default_nvcc
cudaGetDeviceCount(&n)  -> 103 cudaErrorSoftwareValidityNotEstablished
```

Error 103 is documented in `driver_types.h` as:

> By default, the CUDA runtime may perform a minimal set of self-tests, as well
> as CUDA driver tests, to establish the validity of both. [...] this error
> return indicates that at least one of these tests has failed and the validity
> of either the runtime or the driver could not be established.

Every subsequent CUDA call returns 103 as well: the runtime latches the failure
during its own initialization and never reaches a device.

## The bootstrap, in order

With `VGPU_TRACE=2` (every driver call) and `VGPU_TRACE=1` (table lookups and
slot calls with arguments), the whole sequence is visible. For CUDA 13.0:

| # | UUID | Name | Required? |
| --- | --- | --- | --- |
| 1 | `f8cff951-2146-8b4e-b9e2-fb469e7c0dd9` | unknown; fetched before `cuInit` | no — refusing it changes nothing |
| 2 | `6bd5fb6c-5bf4-e74a-8987-d93912fd9df9` | cudart interface | yes — refusing gives a clean `cudaErrorNotSupported` |
| 3 | `a094798c-2e74-2e74-93f2-0800200c0a66` | tools runtime hooks | yes — same |
| 4 | `42d85a81-23f6-cb47-8298-f6e78a3aecdc` | unknown | **mandatory** — the process aborts before `main` without it |
| 5 | `c693336e-1121-df11-a8c3-68f355d89593` | context-local storage | **mandatory** — same |
| 6 | `263e8860-7cd2-6143-92f6-bbd5006dfa7e` | unknown | **mandatory** — same |
| 7 | `d4082055-bde6-704b-8d34-ba123c66e1f2` | integrity check (slot 1) | yes — refusing gives `cudaErrorNotSupported` |

Interleaved with those, through the ordinary documented driver API:
`cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`,
`cuDeviceTotalMem`, `cuDeviceGetUuid`, and ~73 `cuDeviceGetAttribute` queries.

Then the runtime gives up. It never creates a context, never allocates, never
launches anything.

### Where it stops: table 7, slot 1

The first API call that needs a context (`cudaMalloc` in a hello-kernel) calls
slot 1 of table `d4082055` three times and then returns 103:

```
slot 1(13000, unix_time, out,      0,    0x0a, 0)
slot 1(13001, unix_time, out + 16, 0x54, 0x65, 0)
slot 1(13002, unix_time, out + 32, 0x54, 0x69, 0)
```

The first argument starts at the runtime's version (13.0), the second is the
current time, and the third is a fresh 16-byte output buffer each call: a
challenge the driver must answer. An unwritten or zeroed buffer gives 103;
refusing the table gives 801. VirtualGPU prints the table and slot and leaves
the buffer unwritten. The expected answer is compared inside NVIDIA's
runtime, so observing calls cannot reveal it.

## What the failure is not

- **Not a missing table.** All seven are served. Withholding them one at a time
  (`VGPU_DARK_DENY=<uuid prefix>`) only ever makes things worse.
- **Not the device model.** The ~73 attribute queries are all answered from
  documented per-compute-capability values.

The runtime never allocates, launches or compares a result before it gives up,
so being functionally correct does not get past it.

## Why this is where it stops

The check exists to tell NVIDIA's driver from anything else. Answering it means
reverse engineering NVIDIA's runtime or driver, and this project does neither:
it is clean-room from public documentation and observation. **Build against the
shared runtime.**

```bash
nvcc -cudart shared my_app.cu -o my_app     # or build inside `vgpu shell`
```

`vgpu run` detects the static case up front — a `.nv_fatbin` section with no
CUDA library in `DT_NEEDED` — and says so before the program starts.

A program that links the shared runtime can end up here too: it asks for
`libcudart.so.N` by name, and VirtualGPU's has the major version of the toolkit it was
built with. If the two differ, the loader finds NVIDIA's library, where there is one, and
that fails with the same error 103. The driver names the file it found
(`test_driver_export_table`); the cure is a VirtualGPU built with the program's CUDA major version.

A slot with no implementation prints its table UUID and slot number once and
returns `CUDA_ERROR_NOT_SUPPORTED` (`test_driver_export_table`). Two start-up
slots are answered with success and nothing else, because the runtime needs no
more from them to reach the check: cudart interface slot 2, and slot 3 of
`263e8860`.

## Consequences elsewhere

- **CuPy** (as shipped in its wheels) links the runtime statically and dies
  here, at `cudaGetDeviceCount`, before it compiles a kernel. See
  [jit.md](jit.md#cupy), which also shows how a source build avoids this. Numba and Triton are unaffected, because neither loads a
  CUDA runtime at all.
- **Nsight Systems** loads its own CUPTI by absolute path and does call
  `cuGetExportTable` itself (seven tables, served from the stubs above), but
  with the shim's own libcupti put in that path (a private mount), the first
  thing that stops it is an undocumented CUPTI function, and after it the host
  side does not recognize the GPU; its GPU-information helper links the static
  runtime. See
  [cupti.md](cupti.md). `nvprof` works, because its path goes through the
  public CUPTI that VirtualGPU does implement.

## The knobs used here

Both are diagnostics for this question, not features:

| Variable | Effect |
| --- | --- |
| `VGPU_TRACE=1` | Table lookups, and every unimplemented-slot call with its six arguments |
| `VGPU_TRACE=2` | Also every driver call and its result |
| `VGPU_DARK_DENY=<hex prefix>,...` or `all` | Refuse the named tables |
| `VGPU_DARK_FILL=1` | Zero the memory at pointer-shaped stub arguments |
