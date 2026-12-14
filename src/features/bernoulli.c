// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "vecmat/bernoulli.h"

static vm_float_t bernoulli_nan(void)
{
#ifdef VECMAT_USE_F64
    return nan("");
#else
    return nanf("");
#endif
}

vm_float_t vm_continuity_velocity(const vm_float_t A1, const vm_float_t v1, const vm_float_t A2)
{
    if (A1 <= VM_F(0.0) || A2 <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return A1 * v1 / A2;
}

vm_float_t vm_flow_speed(const vm_float_t Q, const vm_float_t A)
{
    if (A <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return Q / A;
}

vm_float_t vm_flow_area(const vm_float_t Q, const vm_float_t v)
{
    if (v <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return Q / v;
}

vm_float_t vm_dynamic_pressure(const vm_float_t rho, const vm_float_t v)
{
    if (rho <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return VM_F(0.5) * rho * v * v;
}

vm_float_t vm_pitot_speed(const vm_float_t p0, const vm_float_t p, const vm_float_t rho)
{
    const vm_float_t delta = p0 - p;
    if (rho <= VM_F(0.0) || delta <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return VECMAT_SQRT(VM_F(2.0) * delta / rho);
}

vm_float_t vm_torricelli(const vm_float_t h, const vm_float_t g)
{
    if (h <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    const vm_float_t rad = VM_F(2.0) * g * h;
    if (rad <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return VECMAT_SQRT(rad);
}

vm_float_t vm_fountain_height(const vm_float_t v0, const vm_float_t g)
{
    if (g <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    return v0 * v0 / (VM_F(2.0) * g);
}

vm_float_t vm_bernoulli_pressure(const vm_float_t p1, const vm_float_t rho,
                                 const vm_float_t v1, const vm_float_t v2,
                                 const vm_float_t z1, const vm_float_t z2,
                                 const vm_float_t g)
{
    if (rho <= VM_F(0.0)) {
        return bernoulli_nan();
    }

    const vm_float_t kinetic = VM_F(0.5) * rho * (v1 * v1 - v2 * v2);
    const vm_float_t potential = rho * g * (z1 - z2);

    return p1 + kinetic + potential;
}
