// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

#include "unitest.h"

static matrix3 diag3(const vm_float_t a, const vm_float_t b, const vm_float_t c)
{
    matrix3 m;
    for (int i = 0; i < 9; ++i) {
        m.v[i] = VM_F(0.0);
    }
    m.m11 = a;
    m.m22 = b;
    m.m33 = c;
    return m;
}

static int near_mat(const matrix3 *a, const matrix3 *b, const vm_float_t tol)
{
    for (int i = 0; i < 9; ++i) {
        if (!VECMAT_EQ(a->v[i], b->v[i], tol)) {
            return 0;
        }
    }
    return 1;
}

TEST_CASE(strain_log_of_isotropic_stretch, "[strain]") {
    /* U = λ I → ln(U) = ln(λ) I */
    const vm_float_t lambda = VM_F(2.0);
    const matrix3 U = diag3(lambda, lambda, lambda);
    matrix3 logU;
    REQUIRE(vm_strain_logarithmic(&logU, &U));
    const vm_float_t ln_l = VECMAT_LOG(lambda);
    const matrix3 expect = diag3(ln_l, ln_l, ln_l);
    REQUIRE(near_mat(&logU, &expect, EPSILON * VM_F(16.0)));
}

TEST_CASE(strain_green_lagrange_pure_rotation, "[strain]") {
    /* Pure rotation → E = 0 */
    const matrix3 R = mat3_rotation_z(VM_F(0.7));
    const matrix3 E = vm_strain_green_lagrange(&R);
    const matrix3 zero = diag3(VM_F(0.0), VM_F(0.0), VM_F(0.0));
    REQUIRE(near_mat(&E, &zero, EPSILON * VM_F(16.0)));
}

TEST_CASE(strain_cauchy_green_pure_rotation, "[strain]") {
    const matrix3 R = mat3_rotation_x(VM_F(0.4));
    const matrix3 C = vm_strain_cauchy_green(&R);
    const matrix3 I = mat3_identity();
    REQUIRE(near_mat(&C, &I, EPSILON * VM_F(16.0)));
}

TEST_CASE(strain_green_lagrange_uniaxial, "[strain]") {
    /* F = diag(2, 1, 1) → C = diag(4, 1, 1) → E = diag(1.5, 0, 0) */
    const matrix3 F = diag3(VM_F(2.0), VM_F(1.0), VM_F(1.0));
    const matrix3 E = vm_strain_green_lagrange(&F);
    const matrix3 expect = diag3(VM_F(1.5), VM_F(0.0), VM_F(0.0));
    REQUIRE(near_mat(&E, &expect, EPSILON * VM_F(8.0)));
}

TEST_CASE(strain_almansi_uniaxial, "[strain]") {
    /* F = diag(2, 1, 1) → b = diag(4, 1, 1) → b^{-1} = diag(0.25, 1, 1)
       e = 1/2 (I - b^{-1}) = diag(0.375, 0, 0) */
    const matrix3 F = diag3(VM_F(2.0), VM_F(1.0), VM_F(1.0));
    matrix3 e;
    REQUIRE(vm_strain_almansi(&e, &F));
    const matrix3 expect = diag3(VM_F(0.375), VM_F(0.0), VM_F(0.0));
    REQUIRE(near_mat(&e, &expect, EPSILON * VM_F(8.0)));
}

TEST_CASE(strain_log_from_grad_matches_polar, "[strain]") {
    const matrix3 F = diag3(VM_F(1.5), VM_F(0.8), VM_F(1.2));
    matrix3 log_e;
    REQUIRE(vm_strain_logarithmic_from_grad(&log_e, &F));
    const matrix3 expect = diag3(VECMAT_LOG(VM_F(1.5)),
                                 VECMAT_LOG(VM_F(0.8)),
                                 VECMAT_LOG(VM_F(1.2)));
    REQUIRE(near_mat(&log_e, &expect, EPSILON * VM_F(32.0)));
}

TEST_CASE(strain_log_rejects_nonpositive, "[strain]") {
    const matrix3 U = diag3(VM_F(1.0), VM_F(0.0), VM_F(1.0));
    matrix3 log_e;
    REQUIRE(!vm_strain_logarithmic(&log_e, &U));
}

TEST_CASE(strain_rotation_to_quat_proper, "[strain]") {
    const matrix3 R = mat3_rotation_y(VM_F(0.5));
    quaternion q;
    REQUIRE(vm_strain_rotation_to_quat(&q, &R));
    const quaternion expect = quat_from_mat3(R);
    REQUIRE(VECMAT_EQ(q.w, expect.w, EPSILON));
    REQUIRE(VECMAT_EQ(q.x, expect.x, EPSILON));
    REQUIRE(VECMAT_EQ(q.y, expect.y, EPSILON));
    REQUIRE(VECMAT_EQ(q.z, expect.z, EPSILON));
}

TEST_CASE(strain_rotation_to_quat_rejects_improper, "[strain]") {
    /* Reflection: diag(1, 1, -1) */
    const matrix3 R = diag3(VM_F(1.0), VM_F(1.0), VM_F(-1.0));
    quaternion q;
    REQUIRE(!vm_strain_rotation_to_quat(&q, &R));
}

static vm_sym3 voigt_zero(void)
{
    vm_sym3 s;
    for (int i = 0; i < 6; ++i) {
        s.c[i] = VM_F(0.0);
    }
    return s;
}

TEST_CASE(hooke_isotropic_zero_strain, "[strain]") {
    const vm_sym3 eps = voigt_zero();
    const vm_sym3 s = vm_hooke_isotropic(&eps, VM_F(3.0), VM_F(2.0));
    REQUIRE(VECMAT_EQ(s.xx, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.yy, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.zz, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.xy, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.yz, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.zx, VM_F(0.0), EPSILON));
}

TEST_CASE(hooke_isotropic_uniaxial_strain, "[strain]") {
    /* ε = diag(e, 0, 0): σ_xx = (λ + 2μ) e, σ_yy = σ_zz = λ e. */
    vm_sym3 eps = voigt_zero();
    const vm_float_t e = VM_F(0.01);
    eps.xx = e;
    const vm_float_t lambda = VM_F(3.0);
    const vm_float_t mu = VM_F(2.0);
    const vm_sym3 s = vm_hooke_isotropic(&eps, lambda, mu);
    REQUIRE(VECMAT_EQ(s.xx, (lambda + VM_F(2.0) * mu) * e, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(s.yy, lambda * e, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(s.zz, lambda * e, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(s.xy, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.yz, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.zx, VM_F(0.0), EPSILON));
}

TEST_CASE(hooke_isotropic_tensor_shear, "[strain]") {
    /* Tensor shear ε_xy = g gives σ_xy = 2 μ g. */
    vm_sym3 eps = voigt_zero();
    const vm_float_t g = VM_F(0.02);
    eps.xy = g;
    const vm_float_t mu = VM_F(2.5);
    const vm_sym3 s = vm_hooke_isotropic(&eps, VM_F(1.0), mu);
    REQUIRE(VECMAT_EQ(s.xy, VM_F(2.0) * mu * g, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(s.xx, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.yy, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.zz, VM_F(0.0), EPSILON));
}

TEST_CASE(hooke_isotropic_null_is_zero, "[strain]") {
    const vm_sym3 s = vm_hooke_isotropic(NULL, VM_F(3.0), VM_F(2.0));
    REQUIRE(VECMAT_EQ(s.xx, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.xy, VM_F(0.0), EPSILON));
}

TEST_CASE(hooke_isotropic_from_green_lagrange, "[strain]") {
    /* Small uniaxial stretch. Pack Green–Lagrange into Voigt, then Hooke. */
    const matrix3 F = diag3(VM_F(1.01), VM_F(1.0), VM_F(1.0));
    const matrix3 E = vm_strain_green_lagrange(&F);
    const vm_sym3 eps = vm_sym3_from_mat3(&E);
    const vm_float_t lambda = VM_F(4.0);
    const vm_float_t mu = VM_F(1.5);
    const vm_sym3 s = vm_hooke_isotropic(&eps, lambda, mu);
    const vm_float_t tr = eps.xx + eps.yy + eps.zz;
    REQUIRE(VECMAT_EQ(s.xx, lambda * tr + VM_F(2.0) * mu * eps.xx, EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(s.yy, lambda * tr + VM_F(2.0) * mu * eps.yy, EPSILON * VM_F(16.0)));
}

static int near_sym(const vm_sym3 *a, const vm_sym3 *b, const vm_float_t tol)
{
    for (int i = 0; i < 6; ++i) {
        if (!VECMAT_EQ(a->c[i], b->c[i], tol)) {
            return 0;
        }
    }
    return 1;
}

static vm_float_t von_mises(const vm_sym3 *s)
{
    vm_float_t J2 = VM_F(0.0);
    vm_sym3_invariants(s, NULL, &J2, NULL);
    return VECMAT_SQRT(VM_F(3.0) * J2);
}

TEST_CASE(j2_return_elastic_matches_hooke, "[strain]") {
    vm_sym3 eps = voigt_zero();
    eps.xx = VM_F(0.001);
    const vm_float_t lambda = VM_F(3.0);
    const vm_float_t mu = VM_F(2.0);
    const vm_float_t yield = VM_F(10.0);
    const vm_sym3 trial = vm_hooke_isotropic(&eps, lambda, mu);
    REQUIRE(von_mises(&trial) < yield);
    const vm_sym3 s = vm_j2_return(&eps, lambda, mu, yield);
    REQUIRE(near_sym(&s, &trial, EPSILON * VM_F(16.0)));
}

TEST_CASE(j2_return_uniaxial_plastic, "[strain]") {
    /* Large uniaxial strain. After return, q equals the yield stress
       and the hydrostatic part of the trial stress is kept. */
    vm_sym3 eps = voigt_zero();
    eps.xx = VM_F(0.05);
    const vm_float_t lambda = VM_F(3.0);
    const vm_float_t mu = VM_F(2.0);
    const vm_float_t yield = VM_F(0.05);
    const vm_sym3 trial = vm_hooke_isotropic(&eps, lambda, mu);
    REQUIRE(von_mises(&trial) > yield);
    const vm_sym3 s = vm_j2_return(&eps, lambda, mu, yield);
    REQUIRE(VECMAT_EQ(von_mises(&s), yield, EPSILON * VM_F(32.0)));
    REQUIRE(VECMAT_EQ(vm_sym3_hydrostatic(&s), vm_sym3_hydrostatic(&trial),
                      EPSILON * VM_F(32.0)));
}

TEST_CASE(j2_return_pure_shear, "[strain]") {
    /* Tensor shear: trial σ_xy = 2 μ g, q = √3 |σ_xy|. After return
       |σ_xy| = yield / √3. */
    vm_sym3 eps = voigt_zero();
    const vm_float_t g = VM_F(0.04);
    eps.xy = g;
    const vm_float_t mu = VM_F(2.5);
    const vm_float_t yield = VM_F(0.1);
    const vm_sym3 trial = vm_hooke_isotropic(&eps, VM_F(1.0), mu);
    REQUIRE(von_mises(&trial) > yield);
    const vm_sym3 s = vm_j2_return(&eps, VM_F(1.0), mu, yield);
    const vm_float_t tau = yield / VECMAT_SQRT(VM_F(3.0));
    REQUIRE(VECMAT_EQ(s.xy, tau, EPSILON * VM_F(32.0)));
    REQUIRE(VECMAT_EQ(s.xx, VM_F(0.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(s.yy, VM_F(0.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(s.zz, VM_F(0.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(von_mises(&s), yield, EPSILON * VM_F(32.0)));
}

TEST_CASE(j2_return_hydrostatic_stays_elastic, "[strain]") {
    /* Hydrostatic strain has q = 0, so the return is Hooke. */
    vm_sym3 eps = voigt_zero();
    eps.xx = eps.yy = eps.zz = VM_F(0.02);
    const vm_float_t lambda = VM_F(4.0);
    const vm_float_t mu = VM_F(1.5);
    const vm_sym3 trial = vm_hooke_isotropic(&eps, lambda, mu);
    REQUIRE(VECMAT_EQ(von_mises(&trial), VM_F(0.0), EPSILON * VM_F(16.0)));
    const vm_sym3 s = vm_j2_return(&eps, lambda, mu, VM_F(0.01));
    REQUIRE(near_sym(&s, &trial, EPSILON * VM_F(16.0)));
}

TEST_CASE(j2_return_from_green_lagrange, "[strain]") {
    const matrix3 F = diag3(VM_F(1.08), VM_F(1.0), VM_F(1.0));
    const matrix3 E = vm_strain_green_lagrange(&F);
    const vm_sym3 eps = vm_sym3_from_mat3(&E);
    const vm_float_t lambda = VM_F(4.0);
    const vm_float_t mu = VM_F(1.5);
    const vm_float_t yield = VM_F(0.05);
    const vm_sym3 trial = vm_hooke_isotropic(&eps, lambda, mu);
    REQUIRE(von_mises(&trial) > yield);
    const vm_sym3 s = vm_j2_return(&eps, lambda, mu, yield);
    REQUIRE(VECMAT_EQ(von_mises(&s), yield, EPSILON * VM_F(64.0)));
    REQUIRE(VECMAT_EQ(vm_sym3_hydrostatic(&s), vm_sym3_hydrostatic(&trial),
                      EPSILON * VM_F(32.0)));
}

TEST_CASE(j2_return_null_is_zero, "[strain]") {
    const vm_sym3 s = vm_j2_return(NULL, VM_F(3.0), VM_F(2.0), VM_F(1.0));
    REQUIRE(VECMAT_EQ(s.xx, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(s.xy, VM_F(0.0), EPSILON));
}

TEST_CASE(j2_return_rejects_nonpositive_mu_or_yield, "[strain]") {
    vm_sym3 eps = voigt_zero();
    eps.xx = VM_F(0.01);
    const vm_sym3 bad_mu = vm_j2_return(&eps, VM_F(3.0), VM_F(0.0), VM_F(1.0));
    const vm_sym3 bad_yield = vm_j2_return(&eps, VM_F(3.0), VM_F(2.0), VM_F(-1.0));
    REQUIRE(VECMAT_EQ(bad_mu.xx, VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(bad_yield.xx, VM_F(0.0), EPSILON));
}
