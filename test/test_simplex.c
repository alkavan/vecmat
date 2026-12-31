// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

#include "unitest.h"

TEST_CASE(simplex_skew_unskew_roundtrip, "[simplex]") {
    const vector2 p2 = {.x = VM_F(0.3), .y = VM_F(-1.2)};
    const vector3 p3 = {.x = VM_F(0.3), .y = VM_F(-1.2), .z = VM_F(2.5)};
    const vector4 p4 = {.x = VM_F(0.3), .y = VM_F(-1.2), .z = VM_F(2.5), .w = VM_F(0.7)};
    const vector2 r2 = vm_simplex_unskew2(vm_simplex_skew2(p2));
    const vector3 r3 = vm_simplex_unskew3(vm_simplex_skew3(p3));
    const vector4 r4 = vm_simplex_unskew4(vm_simplex_skew4(p4));
    REQUIRE(VECMAT_EQ(r2.x, p2.x, EPSILON));
    REQUIRE(VECMAT_EQ(r2.y, p2.y, EPSILON));
    REQUIRE(VECMAT_EQ(r3.x, p3.x, EPSILON));
    REQUIRE(VECMAT_EQ(r3.y, p3.y, EPSILON));
    REQUIRE(VECMAT_EQ(r3.z, p3.z, EPSILON));
    REQUIRE(VECMAT_EQ(r4.w, p4.w, EPSILON));
    REQUIRE(vm_simplex_skew_factor(1) == VM_F(0.0));
    REQUIRE(vm_simplex_unskew_factor(5) == VM_F(0.0));
}

TEST_CASE(simplex_vertices_count, "[simplex]") {
    vector2i v2[3];
    vector3i v3[4];
    vector4i v4[5];
    REQUIRE(vm_simplex_vertices2((vector2){.x = VM_F(0.4), .y = VM_F(0.5)}, v2) == 3);
    REQUIRE(vm_simplex_vertices3((vector3){.x = VM_F(0.4), .y = VM_F(0.5), .z = VM_F(0.3)}, v3) == 4);
    REQUIRE(vm_simplex_vertices4((vector4){.x = VM_F(0.1), .y = VM_F(0.2), .z = VM_F(0.3), .w = VM_F(0.4)}, v4) == 5);
    REQUIRE(vm_simplex_vertices3((vector3){.x = VM_F(0.4), .y = VM_F(0.5), .z = VM_F(0.3)}, 0) == 0);
    REQUIRE(vec3i_eq(v3[0], (vector3i){.x = 0, .y = 0, .z = 0}));
    REQUIRE(vec3i_eq(v3[3], (vector3i){.x = 1, .y = 1, .z = 1}));
}

TEST_CASE(simplex_rank_ties, "[simplex]") {
    int order[2];
    vm_simplex_rank2((vector2){.x = VM_F(0.5), .y = VM_F(0.5)}, order);
    REQUIRE(order[0] == 0);
    REQUIRE(order[1] == 1);
}
