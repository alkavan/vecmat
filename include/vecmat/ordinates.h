// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_ORDINATES_H
#define VECMAT_ORDINATES_H

/**
 * @file
 * @brief Discrete-ordinates moments and diamond-difference sweep.
 * @ingroup vecmat_extras
 *
 * Uses caller-owned \f$S_N\f$ nodes from `vm_angular_sn`. One sweep
 * updates cell-centered angular intensity for a given source. Source
 * iteration, time dependence, and scattering assembly stay with the
 * caller. Planck emission, ray march, and Rosseland diffusion stay in
 * their own headers.
 *
 * Cell-major layout is `I[cell * nord + m]`. A NULL boundary face is
 * vacuum (incoming intensity 0). Diamond difference can produce a
 * negative intensity; the sweep does not clamp.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"
#include "vecmat/ode.h"

/**
 * @brief Scalar flux \f$\phi = \sum_m w_m I_m\f$.
 *
 * @param w Ordinate weights; length `n`.
 * @param I Intensity at each ordinate; length `n`.
 * @param n Number of ordinates.
 *
 * @return Scalar flux, or 0 on invalid input.
 */
VEC_API vm_float_t vm_ordinates_phi(const vm_float_t *w, const vm_float_t *I, int n);

/**
 * @brief First angular moment \f$J = \sum_m w_m \Omega_m I_m\f$.
 *
 * @param Jx Output current in x.
 * @param Jy Output current in y.
 * @param Jz Output current in z.
 * @param mu Ordinate cosines in x; length `n`.
 * @param eta Ordinate cosines in y; length `n`.
 * @param xi Ordinate cosines in z; length `n`.
 * @param w Ordinate weights; length `n`.
 * @param I Intensity at each ordinate; length `n`.
 * @param n Number of ordinates.
 *
 * @return false if a pointer is NULL or `n <= 0`.
 */
VEC_API bool vm_ordinates_current(vm_float_t *Jx, vm_float_t *Jy, vm_float_t *Jz,
                           const vm_float_t *mu, const vm_float_t *eta,
                           const vm_float_t *xi, const vm_float_t *w,
                           const vm_float_t *I, int n);

/**
 * @brief One-cell diamond-difference update on a 1-D slab.
 *
 * \f$a = |\mu|/\Delta x\f$,
 * \f$I = (2 a I_{\mathrm{in}} + Q)/(2 a + \sigma)\f$,
 * \f$I_{\mathrm{out}} = 2 I - I_{\mathrm{in}}\f$.
 *
 * @param I_in Incoming intensity.
 * @param Q Cell source.
 * @param sigma Total opacity. Must be non-negative.
 * @param mu Direction cosine. Must be nonzero.
 * @param dx Cell width. Must be positive.
 * @param I_avg Optional cell-average intensity; can be NULL.
 *
 * @return Outgoing intensity, or 0 on invalid input.
 */
VEC_API vm_float_t vm_ordinates_diamond(vm_float_t I_in, vm_float_t Q, vm_float_t sigma,
                                 vm_float_t mu, vm_float_t dx, vm_float_t *I_avg);

/**
 * @brief One-cell step-characteristic update on a 1-D slab.
 *
 * Path length \f$s = \Delta x / |\mu|\f$. Uses `vm_ray_transmit` and
 * `vm_ray_emit`. When `sigma <= 0` the intensity grows by `Q s`.
 *
 * @param I_in Incoming intensity.
 * @param Q Cell source.
 * @param sigma Total opacity. Must be non-negative.
 * @param mu Direction cosine. Must be nonzero.
 * @param dx Cell width. Must be positive.
 * @param I_avg Optional cell-average intensity; can be NULL.
 *
 * @return Outgoing intensity, or 0 on invalid input.
 */
VEC_API vm_float_t vm_ordinates_step(vm_float_t I_in, vm_float_t Q, vm_float_t sigma,
                              vm_float_t mu, vm_float_t dx, vm_float_t *I_avg);

/**
 * @brief Diamond-difference sweep of a 1-D slab for every ordinate.
 *
 * Infinite in y and z: only `mu` streams. `I` and `Q` are cell-major,
 * length `ncells * nord`. `sigma` has length `ncells`. `I_left[m]` is
 * incident for `mu[m] > 0`; `I_right[m]` is incident for `mu[m] < 0`.
 * A NULL boundary array is vacuum.
 *
 * @param I Cell-centered intensity (out); length `ncells * nord`.
 * @param Q Cell source; length `ncells * nord`.
 * @param sigma Opacity; length `ncells`.
 * @param mu Ordinate cosines in x; length `nord`.
 * @param ncells Number of cells.
 * @param nord Number of ordinates.
 * @param dx Cell width.
 * @param I_left Incident intensity at x = 0; length `nord`, or NULL.
 * @param I_right Incident intensity at x = L; length `nord`, or NULL.
 *
 * @return false if a pointer is NULL, a size is non-positive, `dx` is
 *         non-positive, a cosine is 0, or an opacity is negative.
 */
VEC_API bool vm_ordinates_sweep_slab(vm_float_t *I, const vm_float_t *Q,
                              const vm_float_t *sigma, const vm_float_t *mu,
                              int ncells, int nord, vm_float_t dx,
                              const vm_float_t *I_left,
                              const vm_float_t *I_right);

/**
 * @brief Workspace length for one Cartesian sweep.
 * @param g Grid dimensions.
 * @return Face-buffer length, or 0 if the grid is invalid or the face count
 *         does not fit in `int`.
 */
VEC_API int vm_ordinates_sweep_work(vm_grid3 g);

/**
 * @brief Diamond-difference sweep on a Cartesian grid for every ordinate.
 *
 * `nz <= 1` is 2-D and drops the z faces. `I` and `Q` are cell-major,
 * length `vm_grid_ncells(g) * nord`. `sigma` has length
 * `vm_grid_ncells(g)`. Face arrays are `(face cells) * nord`, or NULL
 * for vacuum. `work` has length at least `vm_ordinates_sweep_work(g)`.
 *
 * @param I Cell-centered intensity (out).
 * @param Q Cell source.
 * @param sigma Opacity.
 * @param mu Ordinate cosines in x; length `nord`.
 * @param eta Ordinate cosines in y; length `nord`.
 * @param xi Ordinate cosines in z; length `nord`.
 * @param nord Number of ordinates.
 * @param g Grid dimensions and spacing.
 * @param bc_x0 Incident intensity on the x = 0 face, or NULL.
 * @param bc_x1 Incident intensity on the x = Lx face, or NULL.
 * @param bc_y0 Incident intensity on the y = 0 face, or NULL.
 * @param bc_y1 Incident intensity on the y = Ly face, or NULL.
 * @param bc_z0 Incident intensity on the z = 0 face, or NULL.
 * @param bc_z1 Incident intensity on the z = Lz face, or NULL.
 * @param work Caller-owned face workspace.
 * @param nwork Length of `work`.
 *
 * @return false on invalid input or a short workspace.
 */
VEC_API bool vm_ordinates_sweep(vm_float_t *I, const vm_float_t *Q,
                         const vm_float_t *sigma,
                         const vm_float_t *mu, const vm_float_t *eta,
                         const vm_float_t *xi, int nord, vm_grid3 g,
                         const vm_float_t *bc_x0, const vm_float_t *bc_x1,
                         const vm_float_t *bc_y0, const vm_float_t *bc_y1,
                         const vm_float_t *bc_z0, const vm_float_t *bc_z1,
                         vm_float_t *work, int nwork);

#endif /* VECMAT_ORDINATES_H */
