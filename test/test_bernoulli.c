// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vecmat.h>

#include "unitest.h"

static int quiet_nan(vm_float_t x)
{
    if (!isnan(x)) {
        return 0;
    }
#ifdef VECMAT_USE_F64
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x0008000000000000ull) != 0;
#else
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x00400000u) != 0;
#endif
}

TEST_CASE(bernoulli_continuity_area_ratio, "[bernoulli]") {
    /* A1 = 2, v1 = 1, A2 = 1 => v2 = 2. */
    REQUIRE(VECMAT_EQ(vm_continuity_velocity(VM_F(2.0), VM_F(1.0), VM_F(1.0)),
                      VM_F(2.0), EPSILON));
    /* Diffuser: larger area, lower speed. */
    REQUIRE(VECMAT_EQ(vm_continuity_velocity(VM_F(1.0), VM_F(4.0), VM_F(4.0)),
                      VM_F(1.0), EPSILON));
    /* Sign of the upstream velocity is preserved. */
    REQUIRE(VECMAT_EQ(vm_continuity_velocity(VM_F(2.0), VM_F(-3.0), VM_F(1.0)),
                      VM_F(-6.0), EPSILON));
}

TEST_CASE(bernoulli_flow_speed_and_area, "[bernoulli]") {
    REQUIRE(VECMAT_EQ(vm_flow_speed(VM_F(6.0), VM_F(3.0)), VM_F(2.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_flow_speed(VM_F(-6.0), VM_F(3.0)), VM_F(-2.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_flow_area(VM_F(6.0), VM_F(3.0)), VM_F(2.0), EPSILON));
    /* Nozzle: the same flow through a smaller area is faster. */
    REQUIRE(VECMAT_EQ(vm_flow_speed(VM_F(8.0), VM_F(2.0)), VM_F(4.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_flow_area(VM_F(8.0), VM_F(4.0)), VM_F(2.0), EPSILON));
}

TEST_CASE(bernoulli_dynamic_pressure, "[bernoulli]") {
    REQUIRE(VECMAT_EQ(vm_dynamic_pressure(VM_F(2.0), VM_F(3.0)), VM_F(9.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_dynamic_pressure(VM_F(2.0), VM_F(-3.0)), VM_F(9.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_dynamic_pressure(VM_F(2.0), VM_F(0.0)), VM_F(0.0), EPSILON));
    /* 0.5 * 8 * 1024^2 = 4194304, exact in both widths. */
    REQUIRE(VECMAT_EQ(vm_dynamic_pressure(VM_F(8.0), VM_F(1024.0)),
                      VM_F(4194304.0), EPSILON));
}

TEST_CASE(bernoulli_pitot_speed, "[bernoulli]") {
    /* rho = 2, p0 - p = 9 => v = sqrt(9) = 3. */
    REQUIRE(VECMAT_EQ(vm_pitot_speed(VM_F(14.0), VM_F(5.0), VM_F(2.0)),
                      VM_F(3.0), EPSILON));
    const vm_float_t rho = VM_F(1.2);
    const vm_float_t speed = VM_F(10.0);
    const vm_float_t q = vm_dynamic_pressure(rho, speed);
    REQUIRE(VECMAT_EQ(vm_pitot_speed(VM_F(100.0) + q, VM_F(100.0), rho),
                      speed, EPSILON * speed));
}

TEST_CASE(bernoulli_torricelli, "[bernoulli]") {
    /* h = 2, g = 4 => sqrt(16) = 4. */
    REQUIRE(VECMAT_EQ(vm_torricelli(VM_F(2.0), VM_F(4.0)), VM_F(4.0), EPSILON));

    /* h = 5, g = 9.81 => v ≈ 9.90. A siphon uses this call with the drop. */
    const vm_float_t g = VM_F(9.81);
    const vm_float_t h = VM_F(5.0);
    const vm_float_t v = vm_torricelli(h, g);
    REQUIRE(VECMAT_EQ(v, VECMAT_SQRT(VM_F(2.0) * g * h), EPSILON * v));
    REQUIRE(VECMAT_EQ(v, VM_F(9.904544412477414), VM_F(1e-4) * v));
    REQUIRE(VECMAT_EQ(vm_fountain_height(v, g), h, EPSILON * h * VM_F(16.0)));
}

TEST_CASE(bernoulli_fountain_height, "[bernoulli]") {
    REQUIRE(VECMAT_EQ(vm_fountain_height(VM_F(10.0), VM_F(10.0)), VM_F(5.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_fountain_height(VM_F(0.0), VM_F(9.81)), VM_F(0.0), EPSILON));

    /* v0 = 10, g = 9.81 => h ≈ 5.1. */
    const vm_float_t g = VM_F(9.81);
    const vm_float_t h = vm_fountain_height(VM_F(10.0), g);
    REQUIRE(VECMAT_EQ(h, VM_F(100.0) / (VM_F(2.0) * g), EPSILON * h));
    REQUIRE(VECMAT_EQ(h, VM_F(5.09683995922528), VM_F(1e-4) * h));
    REQUIRE(VECMAT_EQ(vm_fountain_height(VM_F(-10.0), g), h, EPSILON * h));
}

TEST_CASE(bernoulli_pressure_round_trip, "[bernoulli]") {
    const vm_float_t p1 = VM_F(101325.0);
    const vm_float_t rho = VM_F(1000.0);
    const vm_float_t v1 = VM_F(2.0);
    const vm_float_t v2 = VM_F(4.0);
    const vm_float_t z1 = VM_F(3.0);
    const vm_float_t z2 = VM_F(1.0);
    const vm_float_t g = VM_F(9.81);
    const vm_float_t p2 = vm_bernoulli_pressure(p1, rho, v1, v2, z1, z2, g);
    const vm_float_t expect = p1
        + VM_F(0.5) * rho * (v1 * v1 - v2 * v2)
        + rho * g * (z1 - z2);
    REQUIRE(VECMAT_EQ(p2, expect, EPSILON * VECMAT_FABS(expect)));
    /* 101325 - 6000 + 1000 * 9.81 * 2 = 114945. */
    REQUIRE(VECMAT_EQ(p2, VM_F(114945.0), VM_F(1e-2)));

    const vm_float_t back = vm_bernoulli_pressure(p2, rho, v2, v1, z2, z1, g);
    REQUIRE(VECMAT_EQ(back, p1, EPSILON * p1 * VM_F(64.0)));

    const vm_float_t flat = vm_bernoulli_pressure(p1, rho, v1, v1, z1, z1, g);
    REQUIRE(VECMAT_EQ(flat, p1, EPSILON * p1));

    const vm_float_t horizontal = vm_bernoulli_pressure(p1, rho, v1, v2, z1, z1, VM_F(0.0));
    REQUIRE(VECMAT_EQ(horizontal, p1 + VM_F(0.5) * rho * (v1 * v1 - v2 * v2),
                      EPSILON * p1));
}

TEST_CASE(bernoulli_venturi, "[bernoulli]") {
    /* A1 = 4, v1 = 1, A2 = 1 => v2 = 4. rho = 2, same elevation. */
    const vm_float_t v2 = vm_continuity_velocity(VM_F(4.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(VECMAT_EQ(v2, VM_F(4.0), EPSILON));

    const vm_float_t p1 = VM_F(100.0);
    const vm_float_t rho = VM_F(2.0);
    const vm_float_t p2 = vm_bernoulli_pressure(p1, rho, VM_F(1.0), v2,
                                                VM_F(0.0), VM_F(0.0), VM_F(9.81));
    /* Drop equals the rise in dynamic pressure: 16 - 1 = 15, so p2 = 85. */
    REQUIRE(VECMAT_EQ(p2, VM_F(85.0), EPSILON * p2));
    const vm_float_t drop = vm_dynamic_pressure(rho, v2) - vm_dynamic_pressure(rho, VM_F(1.0));
    REQUIRE(VECMAT_EQ(p1 - p2, drop, EPSILON * drop));
}

TEST_CASE(bernoulli_domain_errors, "[bernoulli]") {
    REQUIRE(quiet_nan(vm_continuity_velocity(VM_F(0.0), VM_F(1.0), VM_F(1.0))));
    REQUIRE(quiet_nan(vm_continuity_velocity(VM_F(-1.0), VM_F(1.0), VM_F(1.0))));
    REQUIRE(quiet_nan(vm_continuity_velocity(VM_F(1.0), VM_F(1.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_continuity_velocity(VM_F(1.0), VM_F(1.0), VM_F(-0.5))));

    REQUIRE(quiet_nan(vm_flow_speed(VM_F(1.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_flow_speed(VM_F(1.0), VM_F(-2.0))));
    REQUIRE(quiet_nan(vm_flow_area(VM_F(1.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_flow_area(VM_F(1.0), VM_F(-2.0))));

    REQUIRE(quiet_nan(vm_dynamic_pressure(VM_F(0.0), VM_F(3.0))));
    REQUIRE(quiet_nan(vm_dynamic_pressure(VM_F(-1.0), VM_F(3.0))));

    REQUIRE(quiet_nan(vm_pitot_speed(VM_F(10.0), VM_F(10.0), VM_F(1.2))));
    REQUIRE(quiet_nan(vm_pitot_speed(VM_F(4.0), VM_F(9.0), VM_F(1.2))));
    REQUIRE(quiet_nan(vm_pitot_speed(VM_F(9.0), VM_F(4.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_pitot_speed(VM_F(9.0), VM_F(4.0), VM_F(-1.0))));

    REQUIRE(quiet_nan(vm_torricelli(VM_F(0.0), VM_F(9.81))));
    REQUIRE(quiet_nan(vm_torricelli(VM_F(-5.0), VM_F(9.81))));
    REQUIRE(quiet_nan(vm_torricelli(VM_F(5.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_torricelli(VM_F(5.0), VM_F(-9.81))));

    REQUIRE(quiet_nan(vm_fountain_height(VM_F(10.0), VM_F(0.0))));
    REQUIRE(quiet_nan(vm_fountain_height(VM_F(10.0), VM_F(-9.81))));

    REQUIRE(quiet_nan(vm_bernoulli_pressure(VM_F(1.0), VM_F(0.0),
                                            VM_F(1.0), VM_F(1.0),
                                            VM_F(0.0), VM_F(0.0), VM_F(9.81))));
    REQUIRE(quiet_nan(vm_bernoulli_pressure(VM_F(1.0), VM_F(-1.0),
                                            VM_F(2.0), VM_F(1.0),
                                            VM_F(1.0), VM_F(0.0), VM_F(9.81))));
}
