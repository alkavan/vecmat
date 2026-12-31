# Fast path

Dispatch, ISA notes, backends, and exports. The README keeps the selection
order and the ISA matrix.

## `_ptr` kernels

The real work lives in `_ptr` functions (pointers in, pointers out).
The dispatched set is `VECMAT_DISPATCH_LIST` in `vecmat/backend.h`.
Scalar queries (`length`, `dot`, `distance`, `angle`, determinants, equality)
keep the by-value function as the body. Their `_ptr` names are header adapters:
same result, inputs passed by pointer, not exported kernels.

`vm_backend_register()` installs a complete `_ptr` table (`vm_backend_ops`).
Call it before the first `vm_cpu_init()`. A later register rebinds the
table. The same pointer is idempotent; a table with a missing slot is
rejected. Public code does not `dlopen`.

```c
vm_cpu_init();
printf("compiled=%s runtime=%s selected=%s\n",
       vm_cpu_name(vm_cpu_compiled_features()),
       vm_cpu_name(vm_cpu_runtime_features()),
       vm_cpu_name(vm_cpu_selected_features()));
```

`vm_cpu_init()` is thread-safe (C11 atomics, double-checked locking) and
idempotent. Concurrent first-use of dispatched kernels is safe. Kernels
call it themselves. Call it first if you read `vm_cpu_selected_features()`
before any dispatched kernel.

## GEMM tiles

The GEMM ukernel slot in `VECMAT_DISPATCH_LIST` stays 8×8. With no registered
backend, the packer uses 12×8 on AVX2 and 16×14 on AVX-512 when that kernel was
compiled. The f64 16×14 kernel keeps all 28 accumulators live so each
packed B value is read once. When `N` spans more than one NC panel and one KC
slice of packed A fits in 4 MiB, that slice is packed once and reused across
those panels. A larger slice reuses each MC slab across the NC panels. See
[Numerics extras](numerics.md).

## AVX2 and FMA

AVX2 kernels are built with `-mfma`, so the tier is picked only when
`vm_cpu_runtime_features()` also has `VM_CPU_FMA` (CPUID.1:ECX bit 12 plus
the OS YMM state AVX needs). A CPU or VM that hides FMA falls to the next
tier: AVX for the dispatched set, scalar for the direct-call kernels
(array, batch3, eos, sph). AVX-512F kernels are also built with `-mfma`,
but every AVX-512F CPU has FMA3, so that tier checks only `VM_CPU_AVX512F`;
a hypervisor that masks FMA while exposing AVX-512F is unsupported. The
`vm_soa3_*` AVX2 kernels emit no FMA and need only AVX2. `VM_CPU_FMA` is a
feature bit, not a tier: `vm_cpu_selected_features()` never returns it and
`VECMAT_FORCE_ISA` has no `fma` value. A forced `avx2` or `avx512f` binds
that tier without checking FMA, just as it does not check the ISA itself.

## CI coverage

A native run counts. A qemu run counts only when the label says qemu.
SVE and SVE2 are supported AArch64 backends. Runtime detection uses Linux
`AT_HWCAP` / `AT_HWCAP2`; off Linux those bits stay clear. CI compile-tests
those kernels because the current ARM runners do not execute SVE; forcing
`sve` or `sve2` there would SIGILL. Force-ISA jobs run `scalar` on
every platform, `avx` and `avx2` on x86-64, and `neon` on AArch64.
`avx512f` runs only when the host advertises it; otherwise that job is
compile-tested. `VECMAT_FORCE_ISA` does not make an uncompiled ISA selectable.

MSVC ARM64 jobs compile and run tests. `VECMAT_FORCE_ISA`
(`scalar`, `avx`, `avx2`, `avx512f`, `neon`, `sve`, `sve2`) overrides the
compiled/runtime pick when that ISA is compiled in. A registered backend
still wins.

## SVE and SVE2 kernels

SVE and SVE2 f64 `vec4` / `mat4` kernels cover four doubles in `svcntd()`
chunks, so a 128-bit core takes two passes and a 256-bit core takes one.
f64 `quat_mul` uses the scalar formula: `svtbl` needs all four lanes in one
register. MSVC has no SVE intrinsics, so those kernels are off on MSVC for
both widths.

## Modules and devices

Optional CPU backends are not in the default library. They register through
`vm_backend_register()` and can be left out of a build. See
[Modules](modules.md).

GPUs, NPUs, and accelerators use the device API. Device 0 is the CPU.
A device module registers with `vm_device_register`. It is not a CPU feature
bit and it does not fill `vm_backend_ops`. See [Devices](device.md).

Public modules live in `vecmat-vendors`. The recommended layout is a
`vendors/` checkout under this tree (optional submodule). Then
`-DVECMAT_MODULES=arm/fp16` is enough. If the repository is checked out beside
the tree instead, pass `-DVECMAT_MODULES_PATH=../vecmat-vendors`. That
relative path is resolved from this Vecmat source tree. Each entry
is a `backend`, a `width`, a `feature`, or a `device`. Private modules are
loaded the same way from their own tree. The NEON row in the README ISA
matrix is the in-tree Armv8-A schedule. Tests and benchmarks call
`vm_backend_modules_register()` and do not include a backend header. A
backend may append `VECMAT_MODULE_TEST_SOURCES` and
`VECMAT_MODULE_BENCH_SOURCES`; those files live in the vendor tree. A device
module builds its own library. The example is `nvidia/ga10x` in
[Modules](modules.md).

## Windows exports

Windows shared builds export with `VEC_API`. Float exports are `name32` /
`name64`. Integer names and `vm_cpu_*` stay unsuffixed.
