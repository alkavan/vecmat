# Bernoulli

Steady, inviscid, constant density, along a streamline. Gravity is a
parameter on every call that uses it. A domain error returns a quiet NaN.

## Continuity

- `vm_continuity_velocity` is `v2 = A1 v1 / A2`. The sign of `v1` is kept.
- `vm_flow_speed` is `v = Q / A`
- `vm_flow_area` is `A = Q / v`

A non-positive area returns a quiet NaN. `vm_flow_area` does the same when
the speed is non-positive.

## Bernoulli

- `vm_dynamic_pressure` is `½ ρ v²`
- `vm_pitot_speed` is `v = √(2 (p0 − p) / ρ)`
- `vm_torricelli` is `v = √(2 g h)`. A siphon, or a free discharge set by
  an elevation drop, is this call with that drop in place of the depth.
- `vm_fountain_height` is `h = v0² / (2 g)`
- `vm_bernoulli_pressure` is
  `p2 = p1 + ½ ρ (v1² − v2²) + ρ g (z1 − z2)`

A non-positive density returns a quiet NaN. A non-positive height, or a
non-positive pressure difference under the square root, does the same.
A non-positive `g` does the same for Torricelli and the fountain height.
`g = 0` on `vm_bernoulli_pressure` drops the elevation term.

## Cases

A Venturi tube or a hose nozzle is continuity plus `vm_bernoulli_pressure`.
A diffuser is continuity alone. A Pitot probe is `vm_pitot_speed`.
A tank drain, a siphon, and a free discharge are `vm_torricelli`.
A fountain is `vm_fountain_height`. An atomizer or a Bunsen intake is the
pressure drop from `vm_bernoulli_pressure` where the speed is higher.
