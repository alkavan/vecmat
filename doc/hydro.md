# Hydrodynamics

One-cell primitives. The caller owns the mesh and the time step.

## Equations of state

Four closures. Energy is per reference volume.

- `vm_eos_ideal` is ideal gas
- `vm_eos_stiffened` is stiffened gas
- `vm_eos_mie` is Mie–Grüneisen
- `vm_eos_jwl` is JWL

Each fills a `vm_eos_state` with pressure, sound speed, and internal energy.
A non-positive density returns false.

## Cell primitives

- `vm_hydro_viscous` is the Newtonian stress `σ = 2 μ D + λ (tr D) I`
- `vm_hydro_q` is the von Neumann–Richtmyer artificial viscosity
- `vm_hydro_rusanov` is the face flux from left and right states
- `vm_hydro_cfl` is the cell time-step limit

Artificial viscosity is zero in expansion. Pure spin gives zero stress.
Symmetric states give zero mass flux.

## Projection

Incompressible step. Reuses the existing Laplacian and `vm_cg`.

- `vm_project_residual` is the MAC divergence
- `vm_project_laplacian` fills a caller-owned CSR with the variable-density
  operator. Constant density 1 matches the assembled grid Laplacian.

## MAC momentum

Grid operators for one incompressible step. `nz <= 1` is 2-D and `w` is
NULL. The same calls take `nz > 1` for 3-D. There is no time loop.

- `vm_mac_curl` is the cell-centered curl. Its z component matches
  `vm_mac_curl_z`. In 2-D, `cx` and `cy` are NULL.
- `vm_mac_sample` is bilinear in 2-D and trilinear in 3-D. The origin is
  the corner of cell `(0,0,0)`. A point outside the grid returns false.
- `vm_mac_laplacian` is the staggered viscous Laplacian. The caller adds
  `dt * ν * lu`.
- `vm_mac_advect` is first-order upwind of `(u·∇)u`. The caller subtracts
  `dt * au`.

`solid` is a caller-owned byte per cell, or NULL when every cell is fluid.
A nonzero byte is solid. Domain-boundary faces stay as the caller left
them. A face that touches a solid cell is written 0, and a missing
neighbor there is 0.

AVX2, AVX-512, NEON, and SVE, in f32 and f64, cover the Laplacian and the
advection. Curl and sample stay scalar.

## SPH

Cubic spline and Wendland C2, both supported on `r < 2 h` and normalized so
the integral is 1.

- `vm_sph_w` and `vm_sph_dw` in 1, 2, or 3-D
- `vm_sph_density` sums over a caller-supplied neighbor list. The self term is
  included. An empty list returns the self term only.
- `vm_sph_pressure_grad` is the symmetric pressure gradient
- `vm_sph_continuity` is the density rate; the caller integrates it
- `vm_sph_viscosity` is laminar viscosity (Morris form)
- `vm_sph_pi` / `vm_sph_artvisc` are the Monaghan pair term and acceleration
- `vm_sph_forces` writes the pressure gradient and artificial viscosity in
  one neighbor walk
- `vm_sph_xsph`, `vm_sph_tensile`, `vm_sph_wall`, and `vm_sph_boundary`
  are the velocity filter, tensile correction, and wall / boundary repulsion

Neighbor lists are arrays of indices. The caller owns every buffer.
`vm_sph_grid_fit` fits a uniform grid, `vm_sph_bin` bins particles, and
`vm_sph_neighbor_count` / `vm_sph_neighbor_fill` build CSR neighbor lists
from the 3^dim cell stencil. Self is excluded from those lists.
