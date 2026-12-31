// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

#include "unitest.h"

TEST_CASE(lattice_neighbor_count, "[lattice]") {
    REQUIRE(vm_lattice_neighbor_count(1) == 3);
    REQUIRE(vm_lattice_neighbor_count(2) == 9);
    REQUIRE(vm_lattice_neighbor_count(3) == 27);
    REQUIRE(vm_lattice_neighbor_count(4) == 81);
    REQUIRE(vm_lattice_neighbor_count(0) == 0);
    REQUIRE(vm_lattice_neighbor_count(5) == 0);
}

TEST_CASE(lattice_neighbor_index0, "[lattice]") {
    vector2i o2;
    vector3i o3;
    vector4i o4;
    REQUIRE(vm_lattice_neighbor2(0, &o2));
    REQUIRE(vm_lattice_neighbor3(0, &o3));
    REQUIRE(vm_lattice_neighbor4(0, &o4));
    REQUIRE(vec2i_eq(o2, (vector2i){.x = -1, .y = -1}));
    REQUIRE(vec3i_eq(o3, (vector3i){.x = -1, .y = -1, .z = -1}));
    REQUIRE(vec4i_eq(o4, (vector4i){.x = -1, .y = -1, .z = -1, .w = -1}));
}

TEST_CASE(lattice_neighbor_rejects, "[lattice]") {
    vector3i o = {.x = 9, .y = 9, .z = 9};
    REQUIRE(!vm_lattice_neighbor3(-1, &o));
    REQUIRE(!vm_lattice_neighbor3(27, &o));
    REQUIRE(!vm_lattice_neighbor3(0, 0));
    REQUIRE(o.x == 9);
}
