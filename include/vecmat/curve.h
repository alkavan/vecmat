// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_CURVE_H
#define VECMAT_CURVE_H

/**
 * @file
 * @brief One-segment curves, polyline arc-length, knot spans, and multi-span paths.
 * @ingroup vecmat_extras
 *
 * `t` is not clamped. `0` and `1` are the segment ends. Easing stays the
 * 1D remap; these functions evaluate a position. Bézier, Hermite, and
 * Catmull-Rom stay one segment. A polyline uses caller-owned points.
 * A cubic knot span takes six knots and four controls. A multi-span path
 * reads caller-owned points or a knot vector and does not copy them.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Quadratic Bézier. `t = 0` is `p0`, `t = 1` is `p2`.
 */
VEC_API vm_float_t vm_bezier2(vm_float_t p0, vm_float_t p1, vm_float_t p2, vm_float_t t);

/**
 * @brief Cubic Bézier. `t = 0` is `p0`, `t = 1` is `p3`.
 */
VEC_API vm_float_t vm_bezier3(vm_float_t p0, vm_float_t p1, vm_float_t p2, vm_float_t p3,
                              vm_float_t t);

/**
 * @brief Cubic Hermite from endpoints `p0`, `p1` and tangents `m0`, `m1`.
 *
 * `t = 0` returns `p0` and `t = 1` returns `p1`.
 */
VEC_API vm_float_t vm_hermite(vm_float_t p0, vm_float_t p1, vm_float_t m0, vm_float_t m1,
                              vm_float_t t);

/**
 * @brief Uniform Catmull-Rom segment from `p1` to `p2`.
 *
 * `p0` and `p3` are the neighboring samples. `t = 0` returns `p1` and
 * `t = 1` returns `p2`.
 */
VEC_API vm_float_t vm_catmull_rom(vm_float_t p0, vm_float_t p1, vm_float_t p2, vm_float_t p3,
                                  vm_float_t t);

/** @brief Quadratic Bézier on `vector2`. Component-wise, same polynomial as `vm_bezier2`. */
VEC_API vector2 vec2_bezier2(vector2 p0, vector2 p1, vector2 p2, vm_float_t t);

/** @brief Cubic Bézier on `vector2`. */
VEC_API vector2 vec2_bezier3(vector2 p0, vector2 p1, vector2 p2, vector2 p3, vm_float_t t);

/** @brief Cubic Hermite on `vector2`. */
VEC_API vector2 vec2_hermite(vector2 p0, vector2 p1, vector2 m0, vector2 m1, vm_float_t t);

/** @brief Uniform Catmull-Rom on `vector2`. */
VEC_API vector2 vec2_catmull_rom(vector2 p0, vector2 p1, vector2 p2, vector2 p3, vm_float_t t);

/** @brief Quadratic Bézier on `vector3`. */
VEC_API vector3 vec3_bezier2(vector3 p0, vector3 p1, vector3 p2, vm_float_t t);

/** @brief Cubic Bézier on `vector3`. */
VEC_API vector3 vec3_bezier3(vector3 p0, vector3 p1, vector3 p2, vector3 p3, vm_float_t t);

/** @brief Cubic Hermite on `vector3`. */
VEC_API vector3 vec3_hermite(vector3 p0, vector3 p1, vector3 m0, vector3 m1, vm_float_t t);

/** @brief Uniform Catmull-Rom on `vector3`. */
VEC_API vector3 vec3_catmull_rom(vector3 p0, vector3 p1, vector3 p2, vector3 p3, vm_float_t t);

/**
 * @brief Arc length of a polyline through caller-owned points.
 *
 * `n < 2` or a null pointer returns `0`.
 *
 * @param points Caller-owned vertices.
 * @param n Vertex count.
 *
 * @return Sum of the segment lengths.
 */
VEC_API vm_float_t vm_polyline_length(const vector3 *points, int n);

/**
 * @brief Point on a polyline at arc-length `distance`.
 *
 * `distance` is clamped to `[0, length]`. A single point returns that
 * point. Zero-length segments are skipped.
 *
 * @param out Sampled position.
 * @param points Caller-owned vertices.
 * @param n Vertex count.
 * @param distance Arc length from the first vertex.
 *
 * @return false if `out` or `points` is null, or `n < 1`.
 */
VEC_API bool vm_polyline_sample(vector3 *out, const vector3 *points, int n, vm_float_t distance);

/**
 * @brief One cubic B-spline span from six knots and four controls.
 *
 * The span interval is `[knots[2], knots[3]]`. `t` is not clamped.
 * Bézier, Hermite, and Catmull-Rom stay the one-segment evaluators.
 *
 * @param knots Six consecutive knots.
 * @param ctrl Four controls of the span.
 * @param t Parameter on the span.
 *
 * @return Position on the span. Null input returns `0`.
 */
VEC_API vm_float_t vm_knot_cubic(const vm_float_t *knots, const vm_float_t *ctrl, vm_float_t t);

/**
 * @brief One cubic knot span on `vector2`.
 *
 * @param knots Six consecutive knots.
 * @param ctrl Four controls of the span.
 * @param t Parameter on the span.
 *
 * @return Position on the span. Null input returns the zero vector.
 */
VEC_API vector2 vec2_knot_cubic(const vm_float_t *knots, const vector2 *ctrl, vm_float_t t);

/**
 * @brief One cubic knot span on `vector3`.
 *
 * @param knots Six consecutive knots.
 * @param ctrl Four controls of the span.
 * @param t Parameter on the span.
 *
 * @return Position on the span. Null input returns the zero vector.
 */
VEC_API vector3 vec3_knot_cubic(const vm_float_t *knots, const vector3 *ctrl, vm_float_t t);

/**
 * @brief Source of a multi-span path.
 *
 * `VM_PATH_POINTS` is a uniform Catmull-Rom through `points`.
 * `VM_PATH_KNOTS` is a cubic B-spline on `knots` and `points` as controls.
 */
typedef enum {
    VM_PATH_POINTS = 0,  /**< Catmull-Rom through caller-owned points. */
    VM_PATH_KNOTS = 1    /**< Cubic B-spline on caller-owned knots. */
} vm_path_kind;

/**
 * @brief Multi-span spline on caller-owned points or knots.
 *
 * The arrays stay with the caller. Polyline length and sample, and one
 * cubic knot span, stay the existing functions.
 */
typedef struct {
    vm_path_kind kind;         /**< Points or knots. */
    const vector3 *points;     /**< Path points, or B-spline controls. */
    int n;                     /**< Point or control count. */
    const vm_float_t *knots;   /**< Knot vector. Unused for `VM_PATH_POINTS`. */
    int knot_n;                /**< Knot count. Unused for `VM_PATH_POINTS`. */
} vm_path;

/**
 * @brief Position on a multi-span path at parameter `t`.
 *
 * `t` is not clamped. For points, `t = 0` is the first point and `t = 1`
 * is the last. For knots, `t` is the knot-vector parameter. A knot path
 * needs `n >= 4` controls and `knot_n == n + 4`.
 *
 * @param out Sampled position.
 * @param path Caller-owned path view.
 * @param t Path parameter.
 *
 * @return false if `out` or `path` is null, or the arrays are incomplete.
 */
VEC_API bool vm_path_eval(vector3 *out, const vm_path *path, vm_float_t t);

/**
 * @brief Arc length of a multi-span path.
 *
 * The length is the chord sum of a fixed sample of each span. A failed
 * path returns `0`.
 *
 * @param path Caller-owned path view.
 *
 * @return Approximate arc length.
 */
VEC_API vm_float_t vm_path_length(const vm_path *path);

/**
 * @brief Point on a multi-span path at arc-length `distance`.
 *
 * `distance` is clamped to `[0, length]`. The walk uses the same span
 * samples as `vm_path_length`.
 *
 * @param out Sampled position.
 * @param path Caller-owned path view.
 * @param distance Arc length from the start of the path.
 *
 * @return false if `out` or `path` is null, or the arrays are incomplete.
 */
VEC_API bool vm_path_sample(vector3 *out, const vm_path *path, vm_float_t distance);

#endif /* VECMAT_CURVE_H */
