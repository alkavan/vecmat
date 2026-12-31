// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_SPH_H
#define VECMAT_SPH_H

/**
 * @file
 * @brief SPH kernels and per-particle discretizations.
 * @ingroup vecmat_extras
 *
 * Cubic spline and Wendland C2, both supported on \f$r < 2h\f$ and normalized
 * so the integral is 1. Neighbor lists are arrays of indices. A uniform
 * linked-cell bin and a CSR neighbor build sit next to the kernels; the
 * caller owns every buffer.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Kernel selector.
 */
typedef enum {
    VM_SPH_CUBIC = 0,     /**< Cubic spline. */
    VM_SPH_WENDLAND = 1   /**< Wendland C2. */
} vm_sph_kernel_t;

/**
 * @brief Kernel value \f$W(r, h)\f$.
 *
 * @param r Separation.
 * @param h Smoothing length.
 * @param dim Dimension, 1, 2, or 3.
 * @param kernel `VM_SPH_CUBIC` or `VM_SPH_WENDLAND`.
 *
 * @return Kernel value. Zero outside the support or on invalid input.
 */
VEC_API vm_float_t vm_sph_w(vm_float_t r, vm_float_t h, int dim, int kernel);

/**
 * @brief Radial derivative \f$dW/dr\f$.
 *
 * @param r Separation.
 * @param h Smoothing length.
 * @param dim Dimension, 1, 2, or 3.
 * @param kernel `VM_SPH_CUBIC` or `VM_SPH_WENDLAND`.
 *
 * @return Radial derivative. Zero at \f$r = 0\f$.
 */
VEC_API vm_float_t vm_sph_dw(vm_float_t r, vm_float_t h, int dim, int kernel);

/**
 * @brief Density sum \f$\rho_i = m_i W(0, h) + \sum_j m_j W_{ij}\f$.
 *
 * An empty neighbor list returns the self term only. `z` can be NULL in 1-D
 * and 2-D.
 *
 * @param x Particle x coordinates; length at least the indices used.
 * @param y Particle y coordinates.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param m Particle masses.
 * @param i Index of the particle being summed.
 * @param neighbors Neighbor indices; length `nn`.
 * @param nn Number of neighbors.
 * @param h Smoothing length.
 * @param dim Dimension, 1, 2, or 3.
 * @param kernel Kernel selector.
 *
 * @return Density. Zero on invalid input.
 */
VEC_API vm_float_t vm_sph_density(const vm_float_t *x, const vm_float_t *y,
                                  const vm_float_t *z, const vm_float_t *m,
                                  int i, const int *neighbors, int nn,
                                  vm_float_t h, int dim, int kernel);

/**
 * @brief Symmetric pressure gradient.
 *
 * \f$\sum_j m_j (p_i/\rho_i^2 + p_j/\rho_j^2) \nabla W_{ij}\f$.
 *
 * @param gx Output x component.
 * @param gy Output y component.
 * @param gz Output z component; can be NULL below 3-D.
 * @param x Particle x coordinates.
 * @param y Particle y coordinates.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param m Particle masses.
 * @param rho Particle densities.
 * @param p Particle pressures.
 * @param i Index of the particle.
 * @param neighbors Neighbor indices; length `nn`.
 * @param nn Number of neighbors.
 * @param h Smoothing length.
 * @param dim Dimension, 1, 2, or 3.
 * @param kernel Kernel selector.
 *
 * @return false if a required pointer is NULL or a density is non-positive.
 */
VEC_API bool vm_sph_pressure_grad(vm_float_t *gx, vm_float_t *gy, vm_float_t *gz,
                                  const vm_float_t *x, const vm_float_t *y,
                                  const vm_float_t *z, const vm_float_t *m,
                                  const vm_float_t *rho, const vm_float_t *p,
                                  int i, const int *neighbors, int nn,
                                  vm_float_t h, int dim, int kernel);

/**
 * @brief Continuity rate \f$d\rho_i/dt = \sum_j m_j (v_i - v_j)\cdot\nabla W_{ij}\f$.
 *
 * No self term. An empty neighbor list returns 0. This is the rate; the
 * caller integrates it.
 *
 * @return The rate. Zero on invalid input.
 */
VEC_API vm_float_t vm_sph_continuity(const vm_float_t *x, const vm_float_t *y,
                                     const vm_float_t *z,
                                     const vm_float_t *vx, const vm_float_t *vy,
                                     const vm_float_t *vz, const vm_float_t *m,
                                     int i, const int *neighbors, int nn,
                                     vm_float_t h, int dim, int kernel);

/**
 * @brief Laminar viscosity acceleration (Morris form).
 *
 * \f$a_i = \sum_j m_j \frac{\mu_i+\mu_j}{\rho_i\rho_j}
 *        \frac{(v_i-v_j)\cdot r_{ij}}{r_{ij}^2+(\eta h)^2}\nabla_i W_{ij}\f$.
 * Add the result to \f$dv/dt\f$. `eta` is the dimensionless floor; 0 is allowed.
 *
 * @return false if a required pointer is NULL, `h` is non-positive, or a
 * density is non-positive.
 */
VEC_API bool vm_sph_viscosity(vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                              const vm_float_t *x, const vm_float_t *y,
                              const vm_float_t *z,
                              const vm_float_t *vx, const vm_float_t *vy,
                              const vm_float_t *vz,
                              const vm_float_t *m, const vm_float_t *rho,
                              const vm_float_t *mu,
                              int i, const int *neighbors, int nn,
                              vm_float_t h, vm_float_t eta, int dim, int kernel);

/**
 * @brief Monaghan pair artificial viscosity \f$\Pi_{ij}\f$.
 *
 * \f$\mu_{ij} = h(v\cdot r)/(r^2+(\eta h)^2)\f$.
 * \f$\Pi = (-\alpha \bar c\,\mu + \beta\mu^2)/\bar\rho\f$ when
 * \f$v\cdot r < 0\f$, else 0. \f$\bar c\f$ and \f$\bar\rho\f$ are arithmetic
 * means. This is the pair term; `vm_hydro_q` is the grid form.
 *
 * @param r Separation, non-negative.
 * @param v_dot_r \f$(v_i-v_j)\cdot(x_i-x_j)\f$.
 * @param rho_i Density of particle `i`.
 * @param rho_j Density of particle `j`.
 * @param c_i Sound speed of particle `i`.
 * @param c_j Sound speed of particle `j`.
 * @param h Smoothing length.
 * @param alpha Linear viscosity coefficient.
 * @param beta Quadratic viscosity coefficient.
 * @param eta Dimensionless floor on the separation; 0 is allowed.
 *
 * @return The pair term. Zero in expansion or on invalid input.
 */
VEC_API vm_float_t vm_sph_pi(vm_float_t r, vm_float_t v_dot_r,
                             vm_float_t rho_i, vm_float_t rho_j,
                             vm_float_t c_i, vm_float_t c_j,
                             vm_float_t h, vm_float_t alpha, vm_float_t beta,
                             vm_float_t eta);

/**
 * @brief Artificial-viscosity acceleration \f$a_i = -\sum_j m_j\Pi_{ij}\nabla_i W_{ij}\f$.
 *
 * Add the result to \f$dv/dt\f$. Uses `vm_sph_pi`.
 *
 * @return false on invalid input or a non-positive density.
 */
VEC_API bool vm_sph_artvisc(vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                            const vm_float_t *x, const vm_float_t *y,
                            const vm_float_t *z,
                            const vm_float_t *vx, const vm_float_t *vy,
                            const vm_float_t *vz,
                            const vm_float_t *m, const vm_float_t *rho,
                            const vm_float_t *c,
                            int i, const int *neighbors, int nn,
                            vm_float_t h, vm_float_t alpha, vm_float_t beta,
                            vm_float_t eta, int dim, int kernel);

/**
 * @brief Pressure gradient and artificial viscosity in one neighbor walk.
 *
 * Writes the same two results as `vm_sph_pressure_grad` and `vm_sph_artvisc`.
 * The caller still combines them (`a = -g + a_art + ...`).
 *
 * @return false on invalid input or a non-positive density.
 */
VEC_API bool vm_sph_forces(vm_float_t *gx, vm_float_t *gy, vm_float_t *gz,
                           vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                           const vm_float_t *x, const vm_float_t *y,
                           const vm_float_t *z,
                           const vm_float_t *vx, const vm_float_t *vy,
                           const vm_float_t *vz,
                           const vm_float_t *m, const vm_float_t *rho,
                           const vm_float_t *p, const vm_float_t *c,
                           int i, const int *neighbors, int nn,
                           vm_float_t h, vm_float_t alpha, vm_float_t beta,
                           vm_float_t eta, int dim, int kernel);

/**
 * @brief XSPH velocity correction \f$\delta v_i = \varepsilon\sum_j (m_j/\rho_j)(v_j-v_i)W_{ij}\f$.
 *
 * Add the result to the velocity. `epsilon` is the filter strength.
 *
 * @return false on invalid input or a non-positive neighbor density.
 */
VEC_API bool vm_sph_xsph(vm_float_t *dvx, vm_float_t *dvy, vm_float_t *dvz,
                         const vm_float_t *x, const vm_float_t *y,
                         const vm_float_t *z,
                         const vm_float_t *vx, const vm_float_t *vy,
                         const vm_float_t *vz,
                         const vm_float_t *m, const vm_float_t *rho,
                         int i, const int *neighbors, int nn,
                         vm_float_t h, vm_float_t epsilon, int dim, int kernel);

/**
 * @brief Tensile-instability correction (Monaghan).
 *
 * \f$f_{ij} = W(r_{ij})/W(\Delta)\f$, \f$R = \varepsilon|p|/\rho^2\f$ when
 * \f$p < 0\f$, else 0. Returns
 * \f$a_i = -\sum_j m_j(R_i+R_j) f_{ij}^{n}\nabla_i W_{ij}\f$.
 * Add the result to \f$dv/dt\f$. `delta` is the reference spacing; `nexp` is
 * the exponent (4 is the usual choice).
 *
 * @return false on invalid input, a non-positive density, or `W(delta) == 0`.
 */
VEC_API bool vm_sph_tensile(vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                            const vm_float_t *x, const vm_float_t *y,
                            const vm_float_t *z,
                            const vm_float_t *m, const vm_float_t *rho,
                            const vm_float_t *p,
                            int i, const int *neighbors, int nn,
                            vm_float_t h, vm_float_t delta, vm_float_t epsilon,
                            int nexp, int dim, int kernel);

/**
 * @brief Repulsive acceleration from a plane.
 *
 * `n` is a unit normal pointing into the fluid. `gap = (p - q) \cdot n`.
 * For `0 < gap < cutoff`,
 * \f$a = s\big((c/g)^4 - (c/g)^2\big) n\f$; otherwise 0. One particle, one
 * plane; the caller loops.
 *
 * @return false if an output pointer is NULL or `cutoff` is non-positive.
 */
VEC_API bool vm_sph_wall(vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                         vm_float_t px, vm_float_t py, vm_float_t pz,
                         vm_float_t qx, vm_float_t qy, vm_float_t qz,
                         vm_float_t nx, vm_float_t ny, vm_float_t nz,
                         vm_float_t cutoff, vm_float_t strength);

/**
 * @brief Repulsive acceleration from boundary particles.
 *
 * For each boundary index with \f$r < r_0\f$,
 * \f$a \mathrel{+}= m_j s\big((r_0/r)^4-(r_0/r)^2\big) r_{ij}/r^2\f$.
 * Add the result to \f$dv/dt\f$.
 *
 * @param ax Output x acceleration.
 * @param ay Output y acceleration.
 * @param az Output z acceleration; can be NULL below 3-D.
 * @param x Particle x coordinates.
 * @param y Particle y coordinates, or NULL below 2-D.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param m Particle masses.
 * @param i Index of the particle.
 * @param boundary Boundary-particle indices; length `nb`.
 * @param nb Number of boundary indices.
 * @param r0 Cutoff radius. Must be positive.
 * @param strength Repulsion scale.
 * @param dim Dimension, 1, 2, or 3.
 *
 * @return false on invalid input.
 */
VEC_API bool vm_sph_boundary(vm_float_t *ax, vm_float_t *ay, vm_float_t *az,
                             const vm_float_t *x, const vm_float_t *y,
                             const vm_float_t *z, const vm_float_t *m,
                             int i, const int *boundary, int nb,
                             vm_float_t r0, vm_float_t strength, int dim);

/**
 * @brief Uniform cell grid for SPH neighbor search.
 *
 * Origin is the lower corner. `cell` should be the kernel support (`2h`).
 * `ny == nz == 1` is 1-D; `nz == 1` is 2-D. Cell `(i, j, k)` covers
 * `[x0 + i cell, x0 + (i+1) cell)` and the same in y and z. A particle on
 * the far boundary is assigned to the last cell.
 */
typedef struct {
    vm_float_t x0;    /**< Lower corner, x. */
    vm_float_t y0;    /**< Lower corner, y. */
    vm_float_t z0;    /**< Lower corner, z. */
    vm_float_t cell;  /**< Cell size. */
    int nx;           /**< Cells in x. */
    int ny;           /**< Cells in y. */
    int nz;           /**< Cells in z. */
} vm_sph_grid;

/**
 * @brief Number of cells, `nx * ny * nz`.
 * @return 0 if the grid is NULL, a dimension is non-positive, or the product
 *         does not fit in `int` with room for `ncells + 1`.
 */
VEC_API int vm_sph_ncells(const vm_sph_grid *g);

/**
 * @brief Fit a grid that covers the particles.
 *
 * Origin is the minimum coordinate. Each axis has at least one cell.
 * Unused axes (`dim < 2` for y, `dim < 3` for z) are a single cell at 0.
 *
 * @param g Output grid.
 * @param x Particle x coordinates; length `n`.
 * @param y Particle y coordinates, or NULL below 2-D.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param n Number of particles.
 * @param cell Cell size. Must be positive and finite.
 * @param dim Dimension, 1, 2, or 3.
 *
 * @return false on invalid input, a non-finite cell, or an axis count that
 *         does not fit in `int`.
 */
VEC_API bool vm_sph_grid_fit(vm_sph_grid *g,
                             const vm_float_t *x, const vm_float_t *y,
                             const vm_float_t *z, int n,
                             vm_float_t cell, int dim);

/**
 * @brief Exclusive prefix sum.
 *
 * `offsets[0] = 0`, `offsets[i+1] = offsets[i] + counts[i]`.
 *
 * @param offsets Output; length `n + 1`.
 * @param counts Input counts; length `n`.
 * @param n Number of counts.
 *
 * @return `offsets[n]`, or -1 on invalid input or if the sum does not fit in `int`.
 */
VEC_API int vm_sph_prefix(int *offsets, const int *counts, int n);

/**
 * @brief Bin particles into cells.
 *
 * `cell_of[i]` is the linear cell of particle `i`, or -1 if it is outside
 * the grid or a coordinate is non-finite. `cell_offsets` / `cell_particles`
 * is the CSR of particles per cell: cell `c` holds
 * `cell_particles[cell_offsets[c] .. cell_offsets[c+1])`, in increasing
 * particle index. Particles outside the grid are omitted.
 *
 * @param cell_of Output cell per particle; length `n`.
 * @param cell_offsets Output; length `vm_sph_ncells(g) + 1`.
 * @param cell_particles Output; length `n`.
 * @param x Particle x coordinates; length `n`.
 * @param y Particle y coordinates, or NULL below 2-D.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param n Number of particles.
 * @param g Grid.
 * @param dim Dimension, 1, 2, or 3.
 *
 * @return false on invalid input.
 */
VEC_API bool vm_sph_bin(int *cell_of, int *cell_offsets, int *cell_particles,
                        const vm_float_t *x, const vm_float_t *y,
                        const vm_float_t *z, int n,
                        const vm_sph_grid *g, int dim);

/**
 * @brief Count neighbors inside the support, excluding self.
 *
 * A neighbor is a different particle in the 3^dim stencil of cells with
 * separation strictly less than `support`. Particles outside the grid have
 * a count of 0.
 *
 * @param nn Output counts; length `n`.
 * @param x Particle x coordinates; length `n`.
 * @param y Particle y coordinates, or NULL below 2-D.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param n Number of particles.
 * @param g Grid.
 * @param cell_offsets Cell prefix from `vm_sph_bin`; length `vm_sph_ncells(g) + 1`.
 * @param cell_particles Particles per cell from `vm_sph_bin`.
 * @param support Kernel support, typically `2h`.
 * @param dim Dimension, 1, 2, or 3.
 *
 * @return Total neighbor count, or -1 on invalid input or if the total does
 *         not fit in `int`.
 */
VEC_API int vm_sph_neighbor_count(int *nn,
                                  const vm_float_t *x, const vm_float_t *y,
                                  const vm_float_t *z, int n,
                                  const vm_sph_grid *g,
                                  const int *cell_offsets,
                                  const int *cell_particles,
                                  vm_float_t support, int dim);

/**
 * @brief Fill CSR neighbor lists.
 *
 * `offsets` is the exclusive prefix of the counts from
 * `vm_sph_neighbor_count`. `neighbors` has length `offsets[n]`. Self is
 * excluded. Order is cell-stencil order, particles within a cell in index
 * order.
 *
 * @param neighbors Output indices; length `offsets[n]`.
 * @param offsets Exclusive prefix; length `n + 1`.
 * @param x Particle x coordinates; length `n`.
 * @param y Particle y coordinates, or NULL below 2-D.
 * @param z Particle z coordinates, or NULL below 3-D.
 * @param n Number of particles.
 * @param g Grid.
 * @param cell_offsets Cell prefix from `vm_sph_bin`; length `vm_sph_ncells(g) + 1`.
 * @param cell_particles Particles per cell from `vm_sph_bin`.
 * @param support Kernel support, typically `2h`.
 * @param dim Dimension, 1, 2, or 3.
 *
 * @return false on invalid input, or if `offsets` is not a non-negative
 *         exclusive prefix whose last entry bounds every write.
 */
VEC_API bool vm_sph_neighbor_fill(int *neighbors, const int *offsets,
                                  const vm_float_t *x, const vm_float_t *y,
                                  const vm_float_t *z, int n,
                                  const vm_sph_grid *g,
                                  const int *cell_offsets,
                                  const int *cell_particles,
                                  vm_float_t support, int dim);

#endif /* VECMAT_SPH_H */
