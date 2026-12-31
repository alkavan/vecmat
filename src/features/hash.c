// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static const uint64_t hash_increment = 0x9E3779B97F4A7C15ULL;

/*
 * Same Stafford Mix13 body as `src/features/random.c`. The increment is
 * applied by the caller so a fold can add the cell bits first.
 */
static uint64_t splitmix64_mix(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t hash_fold(uint64_t state, const int coord)
{
    state += (uint64_t)(uint32_t)coord + hash_increment;
    return splitmix64_mix(state);
}

static uint64_t hash_advance(uint64_t h)
{
    h += hash_increment;
    return splitmix64_mix(h);
}

#ifndef VECMAT_ABI_REPLICA

uint64_t vm_hash1(const uint64_t seed, const int i)
{
    return hash_fold(seed, i);
}

uint64_t vm_hash2(const uint64_t seed, const int i, const int j)
{
    return hash_fold(hash_fold(seed, i), j);
}

uint64_t vm_hash3(const uint64_t seed, const int i, const int j, const int k)
{
    return hash_fold(hash_fold(hash_fold(seed, i), j), k);
}

uint64_t vm_hash4(const uint64_t seed, const int i, const int j, const int k, const int w)
{
    return hash_fold(hash_fold(hash_fold(hash_fold(seed, i), j), k), w);
}

uint64_t vm_hash_next(const uint64_t h)
{
    return hash_advance(h);
}

int vm_hash_index(const uint64_t h, const int n)
{
    if (n <= 0) {
        return 0;
    }
    return (int)(h % (uint64_t)n);
}

#endif /* VECMAT_ABI_REPLICA */

vm_float_t vm_hash_unit(const uint64_t h)
{
    return (vm_float_t)ldexp((double)(h >> 11), -53);
}

void vm_hash_grad2_ptr(vector2 *res, const uint64_t h)
{
    const vm_float_t angle = (vm_float_t)(2.0 * M_PI) * vm_hash_unit(h);
    res->x = VECMAT_COS(angle);
    res->y = VECMAT_SIN(angle);
}

vector2 vm_hash_grad2(const uint64_t h)
{
    vector2 res;
    vm_hash_grad2_ptr(&res, h);
    return res;
}

void vm_hash_grad3_ptr(vector3 *res, const uint64_t h)
{
    const vm_float_t u = vm_hash_unit(h);
    const vm_float_t v = vm_hash_unit(vm_hash_next(h));
    const vm_float_t z = VM_F(2.0) * u - VM_F(1.0);
    const vm_float_t r = VECMAT_SQRT(VECMAT_FMAX(VM_F(0.0), VM_F(1.0) - z * z));
    const vm_float_t angle = (vm_float_t)(2.0 * M_PI) * v;
    res->x = r * VECMAT_COS(angle);
    res->y = r * VECMAT_SIN(angle);
    res->z = z;
}

vector3 vm_hash_grad3(const uint64_t h)
{
    vector3 res;
    vm_hash_grad3_ptr(&res, h);
    return res;
}

void vm_hash_grad4_ptr(vector4 *res, const uint64_t h)
{
    uint64_t cur = h;
    res->x = VM_F(2.0) * vm_hash_unit(cur) - VM_F(1.0);
    cur = vm_hash_next(cur);
    res->y = VM_F(2.0) * vm_hash_unit(cur) - VM_F(1.0);
    cur = vm_hash_next(cur);
    res->z = VM_F(2.0) * vm_hash_unit(cur) - VM_F(1.0);
    cur = vm_hash_next(cur);
    res->w = VM_F(2.0) * vm_hash_unit(cur) - VM_F(1.0);
    const vm_float_t len = vec4_length(*res);
    if (len == VM_F(0.0)) {
        res->x = VM_F(1.0);
        res->y = VM_F(0.0);
        res->z = VM_F(0.0);
        res->w = VM_F(0.0);
        return;
    }
    res->x /= len;
    res->y /= len;
    res->z /= len;
    res->w /= len;
}

vector4 vm_hash_grad4(const uint64_t h)
{
    vector4 res;
    vm_hash_grad4_ptr(&res, h);
    return res;
}

void vm_hash_point2_ptr(vector2 *res, const uint64_t h)
{
    res->x = vm_hash_unit(h);
    res->y = vm_hash_unit(vm_hash_next(h));
}

vector2 vm_hash_point2(const uint64_t h)
{
    vector2 res;
    vm_hash_point2_ptr(&res, h);
    return res;
}

void vm_hash_point3_ptr(vector3 *res, const uint64_t h)
{
    uint64_t cur = h;
    res->x = vm_hash_unit(cur);
    cur = vm_hash_next(cur);
    res->y = vm_hash_unit(cur);
    cur = vm_hash_next(cur);
    res->z = vm_hash_unit(cur);
}

vector3 vm_hash_point3(const uint64_t h)
{
    vector3 res;
    vm_hash_point3_ptr(&res, h);
    return res;
}

void vm_hash_point4_ptr(vector4 *res, const uint64_t h)
{
    uint64_t cur = h;
    res->x = vm_hash_unit(cur);
    cur = vm_hash_next(cur);
    res->y = vm_hash_unit(cur);
    cur = vm_hash_next(cur);
    res->z = vm_hash_unit(cur);
    cur = vm_hash_next(cur);
    res->w = vm_hash_unit(cur);
}

vector4 vm_hash_point4(const uint64_t h)
{
    vector4 res;
    vm_hash_point4_ptr(&res, h);
    return res;
}
