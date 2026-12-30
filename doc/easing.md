# Easing

Easing remaps a normalized time `f` in `[0, 1]` to another value in that
range, or past it for the overshooting curves. `0` stays `0` and `1` stays
`1`. Position along a curve is in [Numerics extras](numerics.md).

Include `vecmat/easing.h`, or the umbrella header. Public names are `vm_*`.

```c
#include <vecmat.h>

const vm_float_t t = 0.25f;
const vm_float_t u = vm_quadratic_ease_in(t);
```

## Polynomial family

`vm_poly_ease_in` is `f^n`. `vm_poly_ease_out` is `1 - (1-f)^n`.
`vm_poly_ease_in_out` uses the ease-in half, then the ease-out half.

The named degrees are those polynomials:

| Degree | Ease-in | Ease-out | Ease-in-out |
|--------|---------|----------|-------------|
| 2 | `vm_quadratic_ease_in` | `vm_quadratic_ease_out` | `vm_quadratic_ease_in_out` |
| 3 | `vm_cubic_ease_in` | `vm_cubic_ease_out` | `vm_cubic_ease_in_out` |
| 4 | `vm_quartic_ease_in` | `vm_quartic_ease_out` | `vm_quartic_ease_in_out` |
| 5 | `vm_quintic_ease_in` | `vm_quintic_ease_out` | `vm_quintic_ease_in_out` |

## Other curves

Each family has `_ease_in`, `_ease_out`, and `_ease_in_out`:

- `vm_sine_ease_*` — quarter-wave sine
- `vm_circular_ease_*` — quarter-circle
- `vm_exponential_ease_*` — powers of two
- `vm_elastic_ease_*` — damped sine. `vm_elastic_oscillation` is the helper
  those three curves share.
- `vm_back_ease_*` — overshoot past the end, then settle
- `vm_bounce_ease_*` — decaying bounce into the end

```c
vector3 from = vec3(0.0f, 0.0f, 0.0f);
vector3 to   = vec3(4.0f, 0.0f, 0.0f);
const vm_float_t u = vm_cubic_ease_in_out(0.5f);
vector3 p = vec3_add(from, vec3_mul_scalar(vec3_sub(to, from), u));
```

## Smoothstep

`vm_smoothstep` and `vm_smootherstep` take edges, not a normalized `f`.
They return `0` at or below `edge0`, `1` at or above `edge1`, and a Hermite
blend in between. Smoothstep is the cubic `3t^2 - 2t^3` (first derivative
zero at both edges). Smootherstep is the quintic `6t^5 - 15t^4 + 10t^3`
(first and second derivatives zero at both edges).

`vm_lerp` is `a + t * (b - a)` and does not clamp `t`. `vm_fade` is
`vm_smootherstep(0, 1, t)` after clamping `t` to `[0, 1]`.
`vm_fade_deriv` and `vm_smootherstep_deriv` are the matching derivatives.

```c
const vm_float_t fade = vm_smoothstep(0.2f, 0.8f, 0.5f);
const vm_float_t unit = vm_fade(0.5f);
```
