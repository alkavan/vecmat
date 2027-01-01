// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURES_GEMM_KERNEL_H
#define VECMAT_FEATURES_GEMM_KERNEL_H

/**
 * @file
 * @brief Pack and block sizes shared by the GEMM driver and ISA micro-kernels.
 *
 * `MR` / `NR` are the default 8×8 tile. A selected tile may be larger, up
 * to the max.
 */
enum {
    VM_GEMM_MC = 128,
    VM_GEMM_NC = 128,
    VM_GEMM_KC = 128,
    VM_GEMM_MR = 8,
    VM_GEMM_NR = 8,
    VM_GEMM_MR_MAX = 16,
    VM_GEMM_NR_MAX = 16,
    /* Default ceiling for one KC slice of packed A reused across NC panels.
     * A vendor backend may raise or lower the runtime value. Core does not
     * probe the CPU cache. */
    VM_GEMM_PACK_CACHE = 4 * 1024 * 1024,
    VM_GEMM_BLOCK_MAX = 2048,
    VM_GEMM_PACK_CACHE_MAX = 64 * 1024 * 1024
};

#endif /* VECMAT_FEATURES_GEMM_KERNEL_H */
