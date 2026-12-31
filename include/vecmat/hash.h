// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_HASH_H
#define VECMAT_HASH_H

/**
 * @file
 * @brief Stateless splitmix64 lattice hash.
 * @ingroup vecmat_extras
 *
 * A hash is a pure function of `(seed, cell)`. Fold coordinates in axis
 * order. Each fold is one splitmix64 step of
 * `state + (uint32_t)coord + 0x9E3779B97F4A7C15`. Negative cells use the
 * `int` two's-complement bits. The same inputs produce the same bits on
 * every IEEE-754 platform. This is not a replacement for `vm_rng`.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Hash a 1-D lattice cell.
 *
 * @param seed Any seed, including 0.
 * @param i Cell coordinate.
 * @return Mixed 64-bit hash.
 */
VEC_API uint64_t vm_hash1(uint64_t seed, int i);

/**
 * @brief Hash a 2-D lattice cell.
 *
 * @param seed Any seed, including 0.
 * @param i Cell x.
 * @param j Cell y.
 * @return Mixed 64-bit hash.
 */
VEC_API uint64_t vm_hash2(uint64_t seed, int i, int j);

/**
 * @brief Hash a 3-D lattice cell.
 *
 * @param seed Any seed, including 0.
 * @param i Cell x.
 * @param j Cell y.
 * @param k Cell z.
 * @return Mixed 64-bit hash.
 */
VEC_API uint64_t vm_hash3(uint64_t seed, int i, int j, int k);

/**
 * @brief Hash a 4-D lattice cell.
 *
 * @param seed Any seed, including 0.
 * @param i Cell x.
 * @param j Cell y.
 * @param k Cell z.
 * @param w Cell w.
 * @return Mixed 64-bit hash.
 */
VEC_API uint64_t vm_hash4(uint64_t seed, int i, int j, int k, int w);

/**
 * @brief Advance a hash by one splitmix64 step.
 * @param h Current hash.
 * @return Next hash.
 */
VEC_API uint64_t vm_hash_next(uint64_t h);

/**
 * @brief Map a hash to `[0, 1)`.
 *
 * The top 53 bits times `2^-53`, rounded to `vm_float_t`. Unlike
 * `vm_uniform`, the low bit is not forced, so 0 is possible.
 *
 * @param h Hash.
 * @return Unit value in `[0, 1)`.
 */
VEC_API vm_float_t vm_hash_unit(uint64_t h);

/**
 * @brief Map a hash to an index in `0 .. n-1`.
 *
 * `n > 0` returns `(int)(h % (uint64_t)n)`. That remainder is slightly
 * biased when `n` does not divide `2^64`. `n <= 0` returns 0.
 *
 * @param h Hash.
 * @param n Bucket count.
 * @return Index, or 0 when `n <= 0`.
 */
VEC_API int vm_hash_index(uint64_t h, int n);

/**
 * @brief Continuous unit 2-D gradient from a hash.
 *
 * Angle `2π * vm_hash_unit(h)`. Not a discrete Perlin table entry.
 *
 * @see vm_hash_grad2_ptr
 *
 * @param h Hash.
 * @return Unit vector.
 */
VEC_API vector2 vm_hash_grad2(uint64_t h);

/**
 * @brief Continuous unit 3-D gradient from a hash.
 *
 * `z = 2u - 1`, azimuth `2π v`, with `u = vm_hash_unit(h)` and
 * `v = vm_hash_unit(vm_hash_next(h))`.
 *
 * @see vm_hash_grad3_ptr
 *
 * @param h Hash.
 * @return Unit vector.
 */
VEC_API vector3 vm_hash_grad3(uint64_t h);

/**
 * @brief Continuous unit 4-D gradient from a hash.
 *
 * Normalize four values `2 * unit - 1` from `h` and three `vm_hash_next`
 * steps. A zero length returns `(1, 0, 0, 0)`.
 *
 * @see vm_hash_grad4_ptr
 *
 * @param h Hash.
 * @return Unit vector.
 */
VEC_API vector4 vm_hash_grad4(uint64_t h);

/**
 * @brief Point in `[0, 1)^2` from a hash.
 *
 * @see vm_hash_point2_ptr
 *
 * @param h Hash.
 * @return Two unit components.
 */
VEC_API vector2 vm_hash_point2(uint64_t h);

/**
 * @brief Point in `[0, 1)^3` from a hash.
 *
 * @see vm_hash_point3_ptr
 *
 * @param h Hash.
 * @return Three unit components.
 */
VEC_API vector3 vm_hash_point3(uint64_t h);

/**
 * @brief Point in `[0, 1)^4` from a hash.
 *
 * @see vm_hash_point4_ptr
 *
 * @param h Hash.
 * @return Four unit components.
 */
VEC_API vector4 vm_hash_point4(uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_grad2`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_grad2_ptr(vector2 *res, uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_grad3`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_grad3_ptr(vector3 *res, uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_grad4`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_grad4_ptr(vector4 *res, uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_point2`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_point2_ptr(vector2 *res, uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_point3`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_point3_ptr(vector3 *res, uint64_t h);

/**
 * @brief Pointer kernel for `vm_hash_point4`.
 *
 * @param res Output. Must not be NULL.
 * @param h Hash.
 */
VEC_API void vm_hash_point4_ptr(vector4 *res, uint64_t h);

#endif /* VECMAT_HASH_H */
