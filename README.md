# Vecmat
A simple math and linear algebra library in C for 2D/3D graphics,
machine learning, physics, and science.

* Runtime SIMD dispatch
* Modular backends, widths, features, and devices
* Device API (CPU, GPU, NPU, accelerator)
* Unified precision (fp64/fp32)
* Clip-space (OpenGL, Vulkan, D3D)
* Dense algebra and GEMM
* Softmax, SiLU, and RMSNorm
* Sparse and dense solvers, including GMRES, AMG, CSC, and banded solves
* Lanczos, spectral spacing, uniform and normal draws, GOE/GUE, FFT, lattice hash, and simplex maps
* Integrators

### Advanced Physics Features

- **Continuum strain measures** — Right Cauchy-Green, Green-Lagrange, Almansi,
  and logarithmic strain from the stretch or the deformation gradient.
  Isotropic Hooke stress from Voigt-6 strain. J2 radial return of that
  trial stress onto the von Mises surface.
- **Local equations of state** — ideal gas, stiffened gas, Mie-Grüneisen on a linear
  Hugoniot, and Jones-Wilkins-Lee, with sound speed from the same derivative.
- **One-cell hydro primitives** — Newtonian viscous stress, von Neumann-Richtmyer
  artificial viscosity, Rusanov face flux, and a CFL time-step limit.
- **Incompressible projection** — MAC divergence residual and a variable-density
  Laplacian for `vm_cg`. Constant density 1 matches the assembled grid Laplacian.
- **MAC momentum** — cell-centered curl, bilinear and trilinear sample,
  viscous Laplacian, and first-order upwind of `(u·∇)u`, in 2-D and 3-D.
- **Bernoulli and continuity** — steady inviscid constant-density relations
  along a streamline: continuity, dynamic pressure, Pitot speed, Torricelli
  efflux, fountain height, and Bernoulli pressure.
- **SPH** — cubic and Wendland kernels, linked-cell neighbors, artificial
  viscosity, and a fused pressure-plus-viscosity force.
- **Radiation** — Planck spectrum, angular quadrature, ray transport,
  Rosseland diffusion, and a discrete-ordinates sweep.
- **Geometry and tensors** — closest point on a triangle, barycentric
  coordinates, edge and segment gaps, ray hits, triangle AABB, OBB SAT overlap,
  and Voigt-6 symmetric-tensor algebra.
- **Batched 3×3** — strided multiply, inverse, polar decomposition, and the
  Voigt double contraction.
- **Structural scale** — lumped nodal acceleration and Rayleigh damping.
- **Array and SoA helpers** — element-wise divide and rsqrt, reductions,
  orthorhombic periodics, and structure-of-arrays geometry.

## Philosophy

**Vecmat is a heartfelt ❤ love letter to the C programming language**
— showcasing that readability and ease-of-use shouldn't be second to performance or functionality.

### Priorities
1. Elegance, simplicity, and readability matter more than squeezing every cycle.
2. Performance lives under the same names; it does not own the API.

### Goals
- One **common, easy-to-read API**.
- **Usability first**, then performance. Default functions take and return
  values by copy, so call sites stay simple.
- Keep the **public API stable**. Speedups live behind the same names.
- Stay **portable C11**, easy to pull in with CMake (`FetchContent` or `find_package`).
- **Runtime SIMD dispatch** so apps do not pass ISA flags.

### What this library is not
- At the current state — not a complete replacement for GLM+OpenBLAS+PETSc stack.
- Not a graphics engine, not a physics engine, or an ocean / SPH / constraint product —
  **but is built to support such products**.
- No SSE on purpose. Pre-AVX x86 runs the scalar kernels.

## Product contract

| Layer               | What it is                                                                                                                                |
|---------------------|-------------------------------------------------------------------------------------------------------------------------------------------|
| **Core**            | Vectors, matrices, quaternion, dual quaternions, clip-space, transforms, easing. Called every frame. Dual float ABI.                      |
| **Fast path**       | `_ptr` kernels, `vm_cpu_*`, runtime dispatch, backend registration.                                                                       |
| **Device offload**  | Buffers, one in-order queue, ops table (`vm_device_ops`). CPU as device 0. A GPU, NPU, or accelerator is added with `vm_device_register`. |
| **Numerics extras**  | Dense algebra, solvers, and scientific helpers beyond Core. SIMD coverage is limited.                                                     |

### Experimental gate

A name that is not ready for one of those four layers uses a `vm_x_*` prefix.
Those names may change.

`-DVECMAT_EXPERIMENTAL=ON` is off by default. The option builds
`VECMAT_EXPERIMENTAL_SOURCES` and defines `VECMAT_EXPERIMENTAL` on the library.
Install leaves `x_*` headers out unless the option is on. The source list on
this branch is empty, so no `vm_x_*` API ships yet.

Include one header:

```c
#include <vecmat.h>
```

Individual headers work on their own. See [Basic usage](doc/basic-usage.md#minimal-includes)
for the minimum include of each layer. `types.h` includes `config.h`. Math
module headers include `types.h` and `abi.h`. `cpu.h` and `device.h` include
`config.h`. `backend.h` includes `types.h`, `abi.h`, and `cpu.h`. `fp16.h`
and `bf16.h` are optional headers included on their own. Version macros stay
in `vecmat.h`.

```c
#include <vecmat/vec.h>
#include <vecmat/mat.h>
#include <vecmat/quat.h>
```

## Core

- Default interfaces use **value types** and obvious names (`vector3`,
  `matrix4`, `quaternion`).
- Angles are **radians** on unsuffixed APIs. Write `VM_DEG(90)` or call
  the `_deg` suffix at the human/config edge; `VM_RAD(M_PI_2)` documents an
  already-radian literal.
- Layout is **column-major**. Matrix products are `AB` so `(AB)v == A(Bv)`
  (column vector on the right). Every `mat*_mul` brief states that.
- Components are **`.x/.y/.z`**, **`m11`, `m21`, …**, or a flat **`.v[]`**.
- BSD 3-Clause License.
- Tests use [`unitest.h`](test/unitest.h) and [`except.h`](test/except.h).

### Precision
- One library exports both float widths. Float symbols are `name32` and `name64`
  (`vec4_add32`, `vec4_add64`).
- `-DVECMAT_FLOAT_ABI=32` or `64` omits the other set. Integer names and
  `vm_cpu_*` have no width suffix.
- A vendor float entry point uses `VECMAT_SYMBOL`. It pastes `32` or `64`
  with the same rule as `include/vecmat/abi.h`. When both widths are built,
  the f64 objects define `VECMAT_ABI_REPLICA` and skip integer bodies, so
  those unsuffixed symbols are emitted once. See
  [Modules](doc/modules.md#floats-interfaces-and-abi).
- Call sites keep `vec4_add` and `vector4`. Those names are the 32-bit symbols
  unless `VECMAT_USE_F64` is defined before the `#include`. `vector4` is that
  translation unit's width.
- Integer width is configure-time (`vm_int_t`). It is separate from the float width.
- `vm_compiled_float_bits()` reports which float widths are in the linked
  library. `vm_abi_mismatch()` is non-zero when this translation unit's width is
  not one of them.
- 0.4.5 renumbers the `VM_CPU_*` feature bits into per-family ranges (see
  [Dispatch model](doc/modules.md#dispatch-model)). Rebuild modules and any
  code that stored a mask as a number.

### Math types

Everyday calls take and return these value types. Float types use the
translation unit's width. Integer types use the library's integer width.
See [Precision](#precision). Components are named fields or a flat `.v[]`.
Matrices are column-major; `m11` is column 0, row 0.

#### Vectors

| Type | Kind | Size | Fields |
|------|------|------|--------|
| `vector2` | float | 2-D | `.x`, `.y` |
| `vector3` | float | 3-D | `.x`, `.y`, `.z` |
| `vector4` | float | 4-D | `.x`, `.y`, `.z`, `.w` |
| `vector2i` | integer | 2-D | `.x`, `.y` |
| `vector3i` | integer | 3-D | `.x`, `.y`, `.z` |
| `vector4i` | integer | 4-D | `.x`, `.y`, `.z`, `.w` |

See [Vector usage](doc/vector-usage.md).

#### Matrices

| Type | Kind | Size |
|------|------|------|
| `matrix2` | float | 2×2 |
| `matrix3` | float | 3×3 |
| `matrix4` | float | 4×4 |
| `matrix2i` | integer | 2×2 |
| `matrix3i` | integer | 3×3 |
| `matrix4i` | integer | 4×4 |

Named elements are `m11`, `m21`, etc. See [Matrix usage](doc/matrix-usage.md).

#### Rotations and rigid transforms

| Type | What it stores |
|------|----------------|
| `quaternion` | Rotation. Vector part `.x` / `.y` / `.z`, scalar `.w`. |
| `dual_quaternion` | Rigid transform. `.real` is the rotation, `.dual` is the dual part. |
| `dquat_screw` | Screw of that transform: `.axis`, `.angle`, `.pitch`, `.point`. `.ok` is false when the real part is zero. |

### Two ways to call everything
- By-value helpers for everyday code.
- `_ptr` kernels for hot paths and SIMD. Those are what backends implement.

## Fast path

The **real work** lives in `_ptr` functions (pointers in, pointers out).
Dispatched kernels call `vm_cpu_init()` on first use.

![Vecmat CPU dispatch graph](doc/dispatch-graph.svg)

If the graph does not render: a registered backend (highest priority) binds
the whole `_ptr` table and wins over `VECMAT_FORCE_ISA`. Otherwise the first
compiled-and-present tier on this machine is AArch64 SVE2, then SVE, then
NEON, then scalar; x86-64 AVX-512F, then AVX2 with FMA, then AVX, then
scalar; other machines scalar. SVE runtime detection is Linux-only. Probed
side features (FMA, F16C, AVX-512BW, AVX-512VL, AVX-512 BF16, ARM FP16,
ARM BF16, I8MM) are not dispatch tiers. AVX2 without FMA falls to AVX.
`VECMAT_FORCE_ISA` overrides the graph when that ISA is compiled; a
registered backend still wins.

### ISA matrix

| Backend      | CMake flag              | Default       | Dispatched ops                                      | CI label                                                                      |
|--------------|-------------------------|---------------|-----------------------------------------------------|-------------------------------------------------------------------------------|
| Scalar       | (always)                | ON            | dispatched `_ptr` table                             | run on every job (fallback)                                                   |
| AVX          | `VECMAT_ENABLE_AVX`     | ON on x86-64  | same set                                            | compiled + run on Linux / Windows x86-64 jobs                                 |
| AVX2 (FMA)   | `VECMAT_ENABLE_AVX2`    | ON on x86-64  | same set; lerp / mat4 / quat use FMA                | compiled + typically selected on GitHub x86-64 runners                        |
| AVX-512F     | `VECMAT_ENABLE_AVX512F` | ON on x86-64  | same set                                            | compiled on x86-64 jobs; **runtime only if the host has AVX-512F**            |
| NEON / ASIMD | `VECMAT_ENABLE_NEON`    | ON on AArch64 | same set (in-tree Armv8-A ASIMD schedule)           | compiled + run on Linux aarch64 and Windows ARM64 jobs                        |
| SVE          | `VECMAT_ENABLE_SVE`     | ON on AArch64 | same set; f64 walks `svcntd()` chunks               | **compile-tested only** (permanent; no native or qemu run job)                |
| SVE2         | `VECMAT_ENABLE_SVE2`    | ON on AArch64 | same set; f64 walks `svcntd()` chunks               | **compile-tested only** (permanent; no native or qemu run job)                |

The dispatched set is `VECMAT_DISPATCH_LIST` in `vecmat/backend.h`.

**x86 floor is AVX.** Pre-AVX x86 runs scalar kernels. There is no SSE
backend, and none will be added for completeness.

**AVX2 also needs FMA.** Without FMA the dispatched set falls to AVX.

**Strict math.** By default AVX2 / AVX-512 / NEON / SVE / SVE2 kernels use FMA;
scalar does not. Last bits may differ. Set `-DVECMAT_STRICT_MATH=ON` for
bit-identical results across all backends on the fixed-size kernels. See
[Numerics extras](doc/numerics.md).

**SVE and SVE2** are supported on AArch64. Runtime detection uses Linux
`AT_HWCAP` / `AT_HWCAP2`; off Linux the SVE bits stay clear and the picker
falls to NEON unless `VECMAT_FORCE_ISA` forces a compiled SVE kernel. CI
compile-tests those kernels; the current ARM runners do not execute them.

**Optional CPU backends** register through `vm_backend_register()`. See
[Modules](doc/modules.md).

**GPUs, NPUs, and accelerators use the device API.** Device 0 is the CPU.
See [Devices](doc/device.md).

Dispatch, ISA notes, `VECMAT_FORCE_ISA`, backends, and exports are in
[Fast path](doc/fast-path.md).

## Numerics extras

Heap matrices, GEMM, softmax, SiLU, RMSNorm, Lanczos, spectral spacing,
uniform and normal draws, GOE and GUE, FFT, sparse solvers, integrators,
curves, and the clip-space helpers are in [Numerics extras](doc/numerics.md). That
page is the contract for GEMM tiles and packed-A reuse.

## Documentation

Guides, also built as pages on the docs site:

* [Online Documentation](https://docs.tekfed.org/vecmat/latest/)

API pages use the [m.css Doxygen theme](https://mcss.mosra.cz/documentation/doxygen/)
with a custom **Dark Fire** palette (`doc/m-theme-dark-fire.css`).
`doc/conf.py` and `doc/Doxyfile-mcss` drive that pipeline. The published
HTML is built from the **public headers** (`include/vecmat.h` and
`include/vecmat/*.h`). Briefs and `@param` / `@return` live on the
declarations. Implementation comments are only for static functions and
other special cases.

### Generate local docs with m.css
```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install jinja2 Pygments
git clone --depth 1 https://github.com/mosra/m.css /tmp/m.css
python3 /tmp/m.css/documentation/doxygen.py doc/conf.py
```
HTML lands in `doc/html/`. Doxygen writes XML to `doc/xml/` first; both
directories are git-ignored.

### Stock Doxygen HTML
```bash
cd doc && doxygen Doxyfile
```

### Relevant resources
* [Convenient CPU feature detection and dispatch](https://blog.magnum.graphics/backstage/cpu-feature-detection-dispatch/) by [Vladimír Vondruš](https://github.com/mosra)
* [Eigen 5.0.1 Documentation](https://libeigen.gitlab.io/eigen/docs-5.0.1/)
* [LAPACK: Linear Algebra PACKage](https://www.netlib.org/lapack/explore-html/d3/dcc/md__r_e_a_d_m_e.html)
* [BiCGSTAB](https://www.ctcms.nist.gov/~langer/oof2man/RegisteredClass-StabilizedBiConjugateGradient.html)

## CMake Integration

### Source using `FetchContent`

Set module options before Vecmat is configured. A from-source consumer
sets `VECMAT_MODULES_PATH` and an explicit `VECMAT_MODULES` list, then
links `vecmat::vecmat`. That target already publishes each loaded
module's headers and device library. Do not add those include dirs or
device libraries by hand. Naming a width module whose last path
component is `fp16` or `bf16` enables that core width.

```cmake
set(VECMAT_MODULES_PATH "${CMAKE_CURRENT_SOURCE_DIR}/vendors" CACHE STRING
    "Root searched for Vecmat modules")
set(VECMAT_MODULES "arm/fp16" CACHE STRING
    "Vecmat modules to load")

if(NOT TARGET vecmat::vecmat)
    include(FetchContent)
    FetchContent_Declare(vecmat
        GIT_REPOSITORY https://github.com/alkavan/vecmat.git
        GIT_TAG v0.6.0
    )
    FetchContent_MakeAvailable(vecmat)
endif()

target_link_libraries(my_app PRIVATE vecmat::vecmat)
```

`find_package` of an installed Vecmat uses the library that was already
built. Module selection applies when Vecmat is configured from source.

### Installed Package
```cmake
find_package(vecmat 0.6 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vecmat::vecmat)
```

## System integration / Out-of-source build and installation
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
  -DVECMAT_BUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
cmake --install build
```

**Note:** Use `-DVECMAT_INSTALL=ON` only when install rules were turned off or `vecmat`
isn't top-level — and you still want `cmake --install` to install it.

### Scalar precision flags

Integer width is selected when configuring the library and published on
`vecmat::vecmat`. Float width is per translation unit: a `BOTH` library
holds both symbol sets, and a TU picks the 64-bit aliases with
`VECMAT_USE_F64`. `-DVECMAT_USE_F64=ON` applies that to this build's tests
and benchmarks. It does not omit `name32`; pass `-DVECMAT_FLOAT_ABI=64` for that.

**Defaults** (no flags): unsuffixed float names are the 32-bit symbols,
`vm_int_t` is `int32_t`.

| CMake flag                          | Header macro               | Effect                                                           |
|-------------------------------------|----------------------------|------------------------------------------------------------------|
| `-DVECMAT_FLOAT_ABI=BOTH`/`32`/`64` | `VECMAT_HAVE_ABI_32`/`_64` | Which float symbol sets are in the `.a` / `.so` (default `BOTH`) |
| `-DVECMAT_USE_F64=ON`               | `VECMAT_USE_F64`           | This TU's unsuffixed float names alias `name64`                  |
| `-DVECMAT_USE_INT8=ON`              | `VECMAT_USE_INT8`          | `vm_int_t` is `int8_t`                                           |
| `-DVECMAT_USE_INT16=ON`             | `VECMAT_USE_INT16`         | `vm_int_t` is `int16_t`                                          |
| `-DVECMAT_USE_INT32=ON`             | `VECMAT_USE_INT32`         | `vm_int_t` is `int32_t`                                          |

The integer flags are mutually exclusive. CMake will error if more than one is `ON`.
Integer width must match the library. Float width does not: a `BOTH` lib accepts both.

Configure from the command line:

```bash
cmake -S . -B build \
  -DVECMAT_USE_F64=ON \
  -DVECMAT_USE_INT16=ON \
  -DVECMAT_BUILD_TESTS=ON
```

With FetchContent, set the cache variables **before** `FetchContent_MakeAvailable`:

```cmake
set(VECMAT_USE_F64 ON CACHE BOOL "" FORCE)
set(VECMAT_USE_INT16 ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(vecmat)
```

Without CMake, define the same macros yourself (compiler flag or before the library include):

```bash
cc -DVECMAT_USE_F64 -DVECMAT_USE_INT16 ...
```

```c
#define VECMAT_USE_F64
#define VECMAT_USE_INT16
#include <vecmat.h>
```

Integer macros must match the linked library. `VECMAT_USE_F64` is per TU.

### Other CMake options

| CMake flag                               | Default                                 | Effect                                                                            |
|------------------------------------------|-----------------------------------------|-----------------------------------------------------------------------------------|
| `VECMAT_RUNTIME_DISPATCH`                | ON, except MSVC                         | Build the ISA probes and the dispatched kernels. OFF leaves scalar bodies only.   |
| `VECMAT_ENABLE_AVX` / `AVX2` / `AVX512F` | ON on x86-64                            | Compile that kernel set. Ignored off x86-64. See the [ISA matrix](#isa-matrix).   |
| `VECMAT_ENABLE_NEON` / `SVE` / `SVE2`    | ON on AArch64                           | Compile that kernel set. SVE/SVE2 are ignored on MSVC. See the [ISA matrix](#isa-matrix). |
| `VECMAT_STRICT_MATH`                     | OFF                                     | Dispatched mat4 / quat / lerp use mul+add so every backend matches scalar bits.   |
| `VECMAT_MODULES`                         | empty                                   | Module paths such as `arm/fp16`, relative to `vendors/` or `VECMAT_MODULES_PATH`. A from-source consumer names the list, then links `vecmat::vecmat`. |
| `VECMAT_MODULES_PATH`                    | empty                                   | Extra roots when modules are not under `vendors/`. A relative root is resolved from this Vecmat source tree. |
| `VECMAT_ENABLE_FP16`                     | OFF                                     | IEEE binary16 and `vm_gemm_fp16f32`. See `doc/fp16.md`. Not a `vm_float_t` width. A named `.../fp16` module turns this on. |
| `VECMAT_ENABLE_BF16`                     | OFF                                     | bfloat16 and `vm_gemm_bf16f32`. See `doc/bf16.md`. Not a `vm_float_t` width. A named `.../bf16` module turns this on.      |
| `VECMAT_EXPERIMENTAL`                    | OFF                                     | Build `vm_x_*` sources and define `VECMAT_EXPERIMENTAL`.                          |
| `VECMAT_BUILD_TESTS`                     | ON when Vecmat is the top-level project | Build `vecmat_tests`, `vecmat_benchmarks`, and `vecmat_minimal_includes`.         |
| `VECMAT_INSTALL`                         | ON when Vecmat is the top-level project | Generate the install rules.                                                       |

`VECMAT_BUILD_ABI_32` and `VECMAT_BUILD_ABI_64` are derived from `VECMAT_FLOAT_ABI`. Do not set them. `VECMAT_FORCE_ISA`
and `VECMAT_GEMM_THREADS` are environment variables, not CMake options.

## Usage and Examples

* [Basic usage](doc/basic-usage.md) — include, values, and an affine model matrix.
* [Vector usage](doc/vector-usage.md) — constructors, slide / reflect, a particle step.
* [Matrix usage](doc/matrix-usage.md) — column-major layout, `mat4_trs`, a camera.
* [Easing](doc/easing.md) — remaps of normalized time, and smoothstep.
* [Explicit mechanics](doc/explicit.md) — strain, Hooke, J2, geometry, and batch 3×3.
* [Hydrodynamics](doc/hydro.md) — EOS, one-cell hydro, projection, and MAC.
* [Bernoulli](doc/bernoulli.md) — continuity and streamline pressure.
* [Radiation](doc/radiation.md) — Planck, quadrature, transport, diffusion, and a discrete-ordinates sweep.
* [Comments](doc/comments.md) — public comment order.
