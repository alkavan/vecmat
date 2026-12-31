// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_H
#define VECMAT_H

/**
 * @file vecmat.h
 * @brief An umbrella header.
 *
 * Layered modules under `vecmat/` may also be included directly!
 */

/**
 * @defgroup vecmat_core Core
 * @brief Value types and helpers: vec/mat/quat, clip-space, easing.
 */

/**
 * @defgroup vecmat_fastpath Fast path
 * @brief `_ptr` kernels, `vm_cpu_*`, runtime dispatch, backends.
 */

/**
 * @defgroup vecmat_device Device path
 * @brief Device discovery, buffers, in-order queues, and queued ops.
 *
 * Device API for running vecmat work on CPU, GPU, NPU, or other accelerators:
 * register devices, allocate or wrap buffers, submit ops on a queue, and
 * finish. Includes the backend `vm_device_ops` table for vendor modules.
 */

/**
 * @defgroup vecmat_extras Numerics extras
 * @brief GEMM, heap `vm_mat`, factorizations, CSR/CSC/KSP, integrators.
 */

/**
 * @defgroup vecmat_experimental Experimental
 * @brief Opt-in `vm_x_*` names. Not core, the fast path, or numerics extras.
 *
 * The umbrella header includes these declarations only when
 * `VECMAT_EXPERIMENTAL` is defined. CMake `-DVECMAT_EXPERIMENTAL=ON` builds
 * the sources and defines that macro. A header may also be included on its
 * own. The names may change.
 */

// Version
#define VECMAT_VERSION_MAJOR 0
#define VECMAT_VERSION_MINOR 6
#define VECMAT_VERSION_PATCH 0

// Version macros
#define VECMAT_STR_HELPER(x) #x
#define VECMAT_STR(x) VECMAT_STR_HELPER(x)
#define VECMAT_VERSION VECMAT_STR(VECMAT_VERSION_MAJOR) "." \
    VECMAT_STR(VECMAT_VERSION_MINOR) "." VECMAT_STR(VECMAT_VERSION_PATCH)

#include "vecmat/config.h"
#include "vecmat/abi.h"
#include "vecmat/types.h"
#include "vecmat/cpu.h"
#include "vecmat/backend.h"
#include "vecmat/device.h"
#include "vecmat/vec.h"
#include "vecmat/mat.h"
#include "vecmat/quat.h"
#include "vecmat/easing.h"
#include "vecmat/curve.h"
#include "vecmat/clip.h"
#include "vecmat/gemm.h"
#include "vecmat/dense.h"
#include "vecmat/spectral.h"
#include "vecmat/random.h"
#include "vecmat/hash.h"
#include "vecmat/lattice.h"
#include "vecmat/simplex.h"
#include "vecmat/fft.h"
#include "vecmat/lanczos.h"
#include "vecmat/sym3.h"
#include "vecmat/strain.h"
#include "vecmat/geom3.h"
#include "vecmat/eos.h"
#include "vecmat/hydro.h"
#include "vecmat/bernoulli.h"
#include "vecmat/project.h"
#include "vecmat/mac.h"
#include "vecmat/planck.h"
#include "vecmat/angular.h"
#include "vecmat/ray.h"
#include "vecmat/raddiff.h"
#include "vecmat/ordinates.h"
#include "vecmat/sph.h"
#include "vecmat/batch3.h"
#include "vecmat/array.h"
#include "vecmat/reduce.h"
#include "vecmat/softmax.h"
#include "vecmat/rmsnorm.h"
#include "vecmat/periodic.h"
#include "vecmat/soa3.h"
#include "vecmat/sparse.h"
#include "vecmat/ode.h"

#endif /* VECMAT_H */
