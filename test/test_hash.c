// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

TEST_CASE(hash_is_deterministic, "[hash]") {
    REQUIRE(vm_hash1(1, 2) == vm_hash1(1, 2));
    REQUIRE(vm_hash2(1, 2, 3) == vm_hash2(1, 2, 3));
    REQUIRE(vm_hash3(1, 2, 3, 4) == vm_hash3(1, 2, 3, 4));
    REQUIRE(vm_hash4(1, 2, 3, 4, 5) == vm_hash4(1, 2, 3, 4, 5));
    REQUIRE(vm_hash3(1, 2, 3, 4) != vm_hash3(1, 2, 3, 5));
}

TEST_CASE(hash_negative_cells, "[hash]") {
    const uint64_t a = vm_hash2(7, -1, -2);
    const uint64_t b = vm_hash2(7, -1, -2);
    REQUIRE(a == b);
    REQUIRE(a != vm_hash2(7, 1, 2));
    REQUIRE(vm_hash3(0, -3, 0, 4) == vm_hash3(0, -3, 0, 4));
}

TEST_CASE(hash_unit_and_index, "[hash]") {
    const uint64_t h = vm_hash1(42, 9);
    const vm_float_t u = vm_hash_unit(h);
    REQUIRE(u >= VM_F(0.0));
    REQUIRE(u < VM_F(1.0));
    REQUIRE(vm_hash_index(h, 16) >= 0);
    REQUIRE(vm_hash_index(h, 16) < 16);
    REQUIRE(vm_hash_index(h, 0) == 0);
    REQUIRE(vm_hash_next(h) == vm_hash_next(h));
}

TEST_CASE(hash_grad_and_point, "[hash]") {
    const uint64_t h = vm_hash3(3, -1, 2, -3);
    const vector2 g2 = vm_hash_grad2(h);
    const vector3 g3 = vm_hash_grad3(h);
    const vector4 g4 = vm_hash_grad4(h);
    REQUIRE(VECMAT_EQ(vec2_length(g2), VM_F(1.0), VM_F(1.0e-5)));
    REQUIRE(VECMAT_EQ(vec3_length(g3), VM_F(1.0), VM_F(1.0e-5)));
    REQUIRE(VECMAT_EQ(vec4_length(g4), VM_F(1.0), VM_F(1.0e-5)));

    const vector3 p = vm_hash_point3(h);
    REQUIRE(p.x >= VM_F(0.0) && p.x < VM_F(1.0));
    REQUIRE(p.y >= VM_F(0.0) && p.y < VM_F(1.0));
    REQUIRE(p.z >= VM_F(0.0) && p.z < VM_F(1.0));

    vector3 p_ptr;
    vm_hash_point3_ptr(&p_ptr, h);
    REQUIRE(p_ptr.x == p.x && p_ptr.y == p.y && p_ptr.z == p.z);
}
