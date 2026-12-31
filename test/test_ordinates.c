// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdlib.h>
#include <vecmat.h>

#include "unitest.h"

TEST_CASE(ordinates_phi_isotropic_is_4pi_I, "[ordinates]") {
    const int count = vm_angular_count(4);
    vm_float_t *mu = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *eta = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *xi = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *I = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    REQUIRE(mu && eta && xi && w && I);
    REQUIRE(vm_angular_sn(4, mu, eta, xi, w) == count);
    for (int i = 0; i < count; ++i) {
        I[i] = VM_F(2.0);
    }
    vm_float_t wsum = VM_F(0.0);
    for (int i = 0; i < count; ++i) {
        wsum += w[i];
    }
    const vm_float_t phi = vm_ordinates_phi(w, I, count);
    REQUIRE(VECMAT_EQ(phi, VM_F(2.0) * wsum, VM_F(1e-5)));
    free(mu);
    free(eta);
    free(xi);
    free(w);
    free(I);
}

TEST_CASE(ordinates_current_isotropic_vanishes, "[ordinates]") {
    const int count = vm_angular_count(2);
    vm_float_t *mu = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *eta = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *xi = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    vm_float_t *I = (vm_float_t *)malloc((size_t)count * sizeof(vm_float_t));
    REQUIRE(mu && eta && xi && w && I);
    REQUIRE(vm_angular_sn(2, mu, eta, xi, w) == count);
    for (int i = 0; i < count; ++i) {
        I[i] = VM_F(1.5);
    }
    vm_float_t Jx = VM_F(1.0);
    vm_float_t Jy = VM_F(1.0);
    vm_float_t Jz = VM_F(1.0);
    REQUIRE(vm_ordinates_current(&Jx, &Jy, &Jz, mu, eta, xi, w, I, count));
    REQUIRE(VECMAT_EQ(Jx, VM_F(0.0), VM_F(1e-5)));
    REQUIRE(VECMAT_EQ(Jy, VM_F(0.0), VM_F(1e-5)));
    REQUIRE(VECMAT_EQ(Jz, VM_F(0.0), VM_F(1e-5)));
    free(mu);
    free(eta);
    free(xi);
    free(w);
    free(I);
}

TEST_CASE(ordinates_diamond_matches_balance, "[ordinates]") {
    const vm_float_t I_in = VM_F(1.0);
    const vm_float_t Q = VM_F(0.4);
    const vm_float_t sigma = VM_F(1.2);
    const vm_float_t mu = VM_F(0.5);
    const vm_float_t dx = VM_F(0.25);
    vm_float_t avg = VM_F(0.0);
    const vm_float_t I_out = vm_ordinates_diamond(I_in, Q, sigma, mu, dx, &avg);
    const vm_float_t a = VECMAT_FABS(mu) / dx;
    const vm_float_t expect_avg = (VM_F(2.0) * a * I_in + Q) / (VM_F(2.0) * a + sigma);
    REQUIRE(VECMAT_EQ(avg, expect_avg, EPSILON));
    REQUIRE(VECMAT_EQ(I_out, VM_F(2.0) * avg - I_in, EPSILON));
    REQUIRE(vm_ordinates_diamond(I_in, Q, sigma, VM_F(0.0), dx, NULL) == VM_F(0.0));
}

TEST_CASE(ordinates_step_matches_ray, "[ordinates]") {
    const vm_float_t I_in = VM_F(0.8);
    const vm_float_t Q = VM_F(0.3);
    const vm_float_t sigma = VM_F(2.0);
    const vm_float_t mu = VM_F(-0.6);
    const vm_float_t dx = VM_F(0.5);
    vm_float_t avg = VM_F(0.0);
    const vm_float_t I_out = vm_ordinates_step(I_in, Q, sigma, mu, dx, &avg);
    const vm_float_t s = dx / VECMAT_FABS(mu);
    const vm_float_t tau = vm_ray_tau(sigma, s);
    const vm_float_t S = Q / sigma;
    const vm_float_t expect = I_in * vm_ray_transmit(tau) + vm_ray_emit(tau, S);
    REQUIRE(VECMAT_EQ(I_out, expect, EPSILON));
    REQUIRE(avg > VM_F(0.0));
}

TEST_CASE(ordinates_sweep_slab_vacuum_decay, "[ordinates]") {
    const int ncells = 4;
    const int nord = vm_angular_count(2);
    vm_float_t *mu = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *eta = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *xi = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *I = (vm_float_t *)malloc((size_t)ncells * (size_t)nord * sizeof(vm_float_t));
    vm_float_t *Q = (vm_float_t *)malloc((size_t)ncells * (size_t)nord * sizeof(vm_float_t));
    vm_float_t *I_left = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t sigma[4] = { VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    REQUIRE(mu && eta && xi && w && I && Q && I_left);
    REQUIRE(vm_angular_sn(2, mu, eta, xi, w) == nord);
    for (int i = 0; i < ncells * nord; ++i) {
        Q[i] = VM_F(0.0);
        I[i] = VM_F(-1.0);
    }
    for (int m = 0; m < nord; ++m) {
        I_left[m] = (mu[m] > VM_F(0.0)) ? VM_F(1.0) : VM_F(0.0);
    }
    REQUIRE(vm_ordinates_sweep_slab(I, Q, sigma, mu, ncells, nord, VM_F(0.5), I_left, NULL));

    int pos = -1;
    for (int m = 0; m < nord; ++m) {
        if (mu[m] > VM_F(0.0)) {
            pos = m;
            break;
        }
    }
    REQUIRE(pos >= 0);
    vm_float_t incoming = VM_F(1.0);
    for (int c = 0; c < ncells; ++c) {
        vm_float_t avg = VM_F(0.0);
        incoming = vm_ordinates_diamond(incoming, VM_F(0.0), sigma[c], mu[pos], VM_F(0.5), &avg);
        REQUIRE(VECMAT_EQ(I[c * nord + pos], avg, EPSILON));
    }
    REQUIRE(I[0 * nord + pos] > I[(ncells - 1) * nord + pos]);
    free(mu);
    free(eta);
    free(xi);
    free(w);
    free(I);
    free(Q);
    free(I_left);
}

TEST_CASE(ordinates_sweep_thick_source_limit, "[ordinates]") {
    const vm_grid3 g = vm_grid3_make(1, 1, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    const int nord = vm_angular_count(2);
    const int nwork = vm_ordinates_sweep_work(g);
    REQUIRE(nwork > 0);
    vm_float_t *mu = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *eta = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *xi = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *I = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *Q = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *work = (vm_float_t *)malloc((size_t)nwork * sizeof(vm_float_t));
    REQUIRE(mu && eta && xi && w && I && Q && work);
    REQUIRE(vm_angular_sn(2, mu, eta, xi, w) == nord);
    const vm_float_t sigma = VM_F(1.0e6);
    const vm_float_t src = VM_F(3.0e6);
    for (int m = 0; m < nord; ++m) {
        Q[m] = src;
        I[m] = VM_F(0.0);
    }
    REQUIRE(vm_ordinates_sweep(I, Q, &sigma, mu, eta, xi, nord, g,
                        NULL, NULL, NULL, NULL, NULL, NULL, work, nwork));
    for (int m = 0; m < nord; ++m) {
        REQUIRE(VECMAT_EQ(I[m], src / sigma, VM_F(1e-3)));
    }
    REQUIRE(!vm_ordinates_sweep(I, Q, &sigma, mu, eta, xi, nord, g,
                         NULL, NULL, NULL, NULL, NULL, NULL, work, nwork - 1));
    free(mu);
    free(eta);
    free(xi);
    free(w);
    free(I);
    free(Q);
    free(work);
}

TEST_CASE(ordinates_sweep_3d_uses_angular_nodes, "[ordinates]") {
    const vm_grid3 g = vm_grid3_make(3, 2, 2, VM_F(0.4), VM_F(0.5), VM_F(0.6));
    const int ncells = vm_grid_ncells(g);
    const int nord = vm_angular_count(4);
    const int nwork = vm_ordinates_sweep_work(g);
    vm_float_t *mu = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *eta = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *xi = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)nord * sizeof(vm_float_t));
    vm_float_t *I = (vm_float_t *)malloc((size_t)ncells * (size_t)nord * sizeof(vm_float_t));
    vm_float_t *Q = (vm_float_t *)malloc((size_t)ncells * (size_t)nord * sizeof(vm_float_t));
    vm_float_t *sigma = (vm_float_t *)malloc((size_t)ncells * sizeof(vm_float_t));
    vm_float_t *work = (vm_float_t *)malloc((size_t)nwork * sizeof(vm_float_t));
    vm_float_t *bc = (vm_float_t *)malloc((size_t)g.ny * (size_t)g.nz * (size_t)nord * sizeof(vm_float_t));
    REQUIRE(mu && eta && xi && w && I && Q && sigma && work && bc);
    REQUIRE(vm_angular_sn(4, mu, eta, xi, w) == nord);
    for (int c = 0; c < ncells; ++c) {
        sigma[c] = VM_F(0.7);
        for (int m = 0; m < nord; ++m) {
            Q[c * nord + m] = VM_F(0.0);
            I[c * nord + m] = VM_F(-1.0);
        }
    }
    for (int f = 0; f < g.ny * g.nz; ++f) {
        for (int m = 0; m < nord; ++m) {
            bc[f * nord + m] = (mu[m] > VM_F(0.0)) ? VM_F(1.0) : VM_F(0.0);
        }
    }
    REQUIRE(vm_ordinates_sweep(I, Q, sigma, mu, eta, xi, nord, g,
                        bc, NULL, NULL, NULL, NULL, NULL, work, nwork));

    int pos = -1;
    for (int m = 0; m < nord; ++m) {
        if (mu[m] > VM_F(0.0) && eta[m] > VM_F(0.0) && xi[m] > VM_F(0.0)) {
            pos = m;
            break;
        }
    }
    REQUIRE(pos >= 0);
    const int first = vm_grid_cell(g, 0, 0, 0);
    const int last = vm_grid_cell(g, g.nx - 1, g.ny - 1, g.nz - 1);
    REQUIRE(I[first * nord + pos] > VM_F(0.0));
    REQUIRE(I[first * nord + pos] > I[last * nord + pos]);

    vm_float_t phi0 = VM_F(0.0);
    vm_float_t phiL = VM_F(0.0);
    vm_float_t *I0 = I + first * nord;
    vm_float_t *IL = I + last * nord;
    phi0 = vm_ordinates_phi(w, I0, nord);
    phiL = vm_ordinates_phi(w, IL, nord);
    REQUIRE(phi0 > phiL);
    free(mu);
    free(eta);
    free(xi);
    free(w);
    free(I);
    free(Q);
    free(sigma);
    free(work);
    free(bc);
}

TEST_CASE(ordinates_invalid_inputs, "[ordinates]") {
    REQUIRE(vm_ordinates_phi(NULL, NULL, 4) == VM_F(0.0));
    REQUIRE(!vm_ordinates_current(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0));
    REQUIRE(!vm_ordinates_sweep_slab(NULL, NULL, NULL, NULL, 2, 8, VM_F(1.0), NULL, NULL));
    REQUIRE(vm_ordinates_sweep_work(vm_grid3_make(0, 2, 2, VM_F(1.0), VM_F(1.0), VM_F(1.0))) == 0);
}

TEST_CASE(ordinates_sweep_work_rejects_overflow, "[ordinates]") {
    const vm_grid3 issue = vm_grid3_make(5, 1000000001, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_ordinates_sweep_work(issue) == 0);

    const vm_grid3 wrap = vm_grid3_make(2, 2, 268435456, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_grid_ncells(wrap) == 1073741824);
    REQUIRE(vm_ordinates_sweep_work(wrap) == 0);

    vm_float_t dummy = VM_F(0.0);
    REQUIRE(!vm_ordinates_sweep(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 1, issue,
                                NULL, NULL, NULL, NULL, NULL, NULL, &dummy, 0));
    REQUIRE(!vm_ordinates_sweep(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, 1, wrap,
                                NULL, NULL, NULL, NULL, NULL, NULL, &dummy, 0));
}
