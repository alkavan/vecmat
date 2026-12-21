// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>
#include "vecmat/curve.h"

vm_float_t vm_bezier2(const vm_float_t p0, const vm_float_t p1, const vm_float_t p2, const vm_float_t t)
{
    const vm_float_t u = VM_F(1.0) - t;
    return u * u * p0 + VM_F(2.0) * u * t * p1 + t * t * p2;
}

vm_float_t vm_bezier3(const vm_float_t p0, const vm_float_t p1, const vm_float_t p2, const vm_float_t p3,
                      const vm_float_t t)
{
    const vm_float_t u = VM_F(1.0) - t;
    const vm_float_t uu = u * u;
    const vm_float_t tt = t * t;
    return uu * u * p0 + VM_F(3.0) * uu * t * p1 + VM_F(3.0) * u * tt * p2 + tt * t * p3;
}

vm_float_t vm_hermite(const vm_float_t p0, const vm_float_t p1, const vm_float_t m0, const vm_float_t m1,
                      const vm_float_t t)
{
    const vm_float_t t2 = t * t;
    const vm_float_t t3 = t2 * t;
    const vm_float_t h00 = VM_F(2.0) * t3 - VM_F(3.0) * t2 + VM_F(1.0);
    const vm_float_t h10 = t3 - VM_F(2.0) * t2 + t;
    const vm_float_t h01 = VM_F(-2.0) * t3 + VM_F(3.0) * t2;
    const vm_float_t h11 = t3 - t2;
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
}

vm_float_t vm_catmull_rom(const vm_float_t p0, const vm_float_t p1, const vm_float_t p2, const vm_float_t p3,
                          const vm_float_t t)
{
    const vm_float_t t2 = t * t;
    const vm_float_t t3 = t2 * t;
    return VM_F(0.5) * ((VM_F(2.0) * p1)
                        + (-p0 + p2) * t
                        + (VM_F(2.0) * p0 - VM_F(5.0) * p1 + VM_F(4.0) * p2 - p3) * t2
                        + (-p0 + VM_F(3.0) * p1 - VM_F(3.0) * p2 + p3) * t3);
}

vector2 vec2_bezier2(const vector2 p0, const vector2 p1, const vector2 p2, const vm_float_t t)
{
    return vec2(vm_bezier2(p0.x, p1.x, p2.x, t), vm_bezier2(p0.y, p1.y, p2.y, t));
}

vector2 vec2_bezier3(const vector2 p0, const vector2 p1, const vector2 p2, const vector2 p3, const vm_float_t t)
{
    return vec2(vm_bezier3(p0.x, p1.x, p2.x, p3.x, t),
                vm_bezier3(p0.y, p1.y, p2.y, p3.y, t));
}

vector2 vec2_hermite(const vector2 p0, const vector2 p1, const vector2 m0, const vector2 m1, const vm_float_t t)
{
    return vec2(vm_hermite(p0.x, p1.x, m0.x, m1.x, t),
                vm_hermite(p0.y, p1.y, m0.y, m1.y, t));
}

vector2 vec2_catmull_rom(const vector2 p0, const vector2 p1, const vector2 p2, const vector2 p3, const vm_float_t t)
{
    return vec2(vm_catmull_rom(p0.x, p1.x, p2.x, p3.x, t),
                vm_catmull_rom(p0.y, p1.y, p2.y, p3.y, t));
}

vector3 vec3_bezier2(const vector3 p0, const vector3 p1, const vector3 p2, const vm_float_t t)
{
    return vec3(vm_bezier2(p0.x, p1.x, p2.x, t),
                vm_bezier2(p0.y, p1.y, p2.y, t),
                vm_bezier2(p0.z, p1.z, p2.z, t));
}

vector3 vec3_bezier3(const vector3 p0, const vector3 p1, const vector3 p2, const vector3 p3, const vm_float_t t)
{
    return vec3(vm_bezier3(p0.x, p1.x, p2.x, p3.x, t),
                vm_bezier3(p0.y, p1.y, p2.y, p3.y, t),
                vm_bezier3(p0.z, p1.z, p2.z, p3.z, t));
}

vector3 vec3_hermite(const vector3 p0, const vector3 p1, const vector3 m0, const vector3 m1, const vm_float_t t)
{
    return vec3(vm_hermite(p0.x, p1.x, m0.x, m1.x, t),
                vm_hermite(p0.y, p1.y, m0.y, m1.y, t),
                vm_hermite(p0.z, p1.z, m0.z, m1.z, t));
}

vector3 vec3_catmull_rom(const vector3 p0, const vector3 p1, const vector3 p2, const vector3 p3, const vm_float_t t)
{
    return vec3(vm_catmull_rom(p0.x, p1.x, p2.x, p3.x, t),
                vm_catmull_rom(p0.y, p1.y, p2.y, p3.y, t),
                vm_catmull_rom(p0.z, p1.z, p2.z, p3.z, t));
}

vm_float_t vm_polyline_length(const vector3 *points, const int n)
{
    if (!points || n < 2) {
        return VM_F(0.0);
    }

    vm_float_t length = VM_F(0.0);
    for (int i = 1; i < n; ++i) {
        length += vec3_distance(points[i - 1], points[i]);
    }

    return length;
}

bool vm_polyline_sample(vector3 *out, const vector3 *points, const int n, const vm_float_t distance)
{
    if (!out || !points || n < 1) {
        return false;
    }

    if (n == 1) {
        *out = points[0];
        return true;
    }

    const vm_float_t length = vm_polyline_length(points, n);
    vm_float_t s = distance;
    if (s < VM_F(0.0)) {
        s = VM_F(0.0);
    }
    if (s > length) {
        s = length;
    }

    if (s <= VM_F(0.0) || length <= VM_F(0.0)) {
        *out = points[0];
        return true;
    }

    vm_float_t walked = VM_F(0.0);
    for (int i = 1; i < n; ++i) {
        const vm_float_t seg = vec3_distance(points[i - 1], points[i]);
        if (seg <= VM_F(0.0)) {
            continue;
        }

        if (walked + seg >= s || i == n - 1) {
            vm_float_t t = (s - walked) / seg;
            if (t < VM_F(0.0)) {
                t = VM_F(0.0);
            }
            if (t > VM_F(1.0)) {
                t = VM_F(1.0);
            }
            *out = vec3_add(points[i - 1], vec3_mul_scalar(vec3_sub(points[i], points[i - 1]), t));
            return true;
        }

        walked += seg;
    }

    *out = points[n - 1];
    return true;
}

vm_float_t vm_knot_cubic(const vm_float_t *knots, const vm_float_t *ctrl, const vm_float_t t)
{
    if (!knots || !ctrl) {
        return VM_F(0.0);
    }

    vm_float_t d[4] = { ctrl[0], ctrl[1], ctrl[2], ctrl[3] };
    for (int r = 1; r <= 3; ++r) {
        for (int j = 3; j >= r; --j) {
            const vm_float_t denom = knots[j + 3 - r] - knots[j - 1];
            vm_float_t alpha = VM_F(0.0);
            if (VECMAT_FABS(denom) > VECMAT_EPSILON) {
                alpha = (t - knots[j - 1]) / denom;
            }
            d[j] = (VM_F(1.0) - alpha) * d[j - 1] + alpha * d[j];
        }
    }

    return d[3];
}

vector2 vec2_knot_cubic(const vm_float_t *knots, const vector2 *ctrl, const vm_float_t t)
{
    if (!knots || !ctrl) {
        return vec2_zero();
    }

    const vm_float_t cx[4] = { ctrl[0].x, ctrl[1].x, ctrl[2].x, ctrl[3].x };
    const vm_float_t cy[4] = { ctrl[0].y, ctrl[1].y, ctrl[2].y, ctrl[3].y };
    return vec2(vm_knot_cubic(knots, cx, t), vm_knot_cubic(knots, cy, t));
}

vector3 vec3_knot_cubic(const vm_float_t *knots, const vector3 *ctrl, const vm_float_t t)
{
    if (!knots || !ctrl) {
        return vec3_zero();
    }

    const vm_float_t cx[4] = { ctrl[0].x, ctrl[1].x, ctrl[2].x, ctrl[3].x };
    const vm_float_t cy[4] = { ctrl[0].y, ctrl[1].y, ctrl[2].y, ctrl[3].y };
    const vm_float_t cz[4] = { ctrl[0].z, ctrl[1].z, ctrl[2].z, ctrl[3].z };
    return vec3(vm_knot_cubic(knots, cx, t),
                vm_knot_cubic(knots, cy, t),
                vm_knot_cubic(knots, cz, t));
}

enum { VM_PATH_SPAN_SAMPLES = 16 };

static bool path_ready(const vm_path *path)
{
    if (!path || !path->points) {
        return false;
    }

    if (path->kind == VM_PATH_POINTS) {
        return path->n >= 1;
    }

    if (path->kind == VM_PATH_KNOTS) {
        return path->knots && path->n >= 4 && path->knot_n == path->n + 4;
    }

    return false;
}

static int path_span_count(const vm_path *path)
{
    if (path->kind == VM_PATH_POINTS) {
        return path->n > 1 ? path->n - 1 : 1;
    }

    int spans = 0;
    const int last = path->n;
    for (int i = 3; i < last; ++i) {
        if (path->knots[i + 1] > path->knots[i]) {
            ++spans;
        }
    }

    return spans > 0 ? spans : 1;
}

static vector3 path_catmull(const vector3 *points, const int n, const vm_float_t t)
{
    if (n == 1) {
        return points[0];
    }

    const int spans = n - 1;
    const vm_float_t u = t * (vm_float_t)spans;
    int i = 0;
    vm_float_t local = u;
    if (u >= (vm_float_t)spans) {
        i = spans - 1;
        local = u - (vm_float_t)i;
    } else if (u > VM_F(0.0)) {
        i = (int)u;
        if (i >= spans) {
            i = spans - 1;
        }
        local = u - (vm_float_t)i;
    }

    const vector3 p0 = points[i == 0 ? 0 : i - 1];
    const vector3 p1 = points[i];
    const vector3 p2 = points[i + 1];
    const vector3 p3 = points[i + 2 < n ? i + 2 : n - 1];
    return vec3_catmull_rom(p0, p1, p2, p3, local);
}

static int path_knot_span(const vm_path *path, const vm_float_t t)
{
    const int last = path->n - 1;
    if (t <= path->knots[3]) {
        return 3;
    }
    if (t >= path->knots[path->n]) {
        int i = last;
        while (i > 3 && path->knots[i] >= path->knots[path->n]) {
            --i;
        }
        return i;
    }

    for (int i = 3; i < path->n; ++i) {
        if (t >= path->knots[i] && t < path->knots[i + 1]) {
            return i;
        }
    }

    return last;
}

static vector3 path_knots(const vm_path *path, const vm_float_t t)
{
    const int span = path_knot_span(path, t);
    const vm_float_t local_knots[6] = {
        path->knots[span - 2], path->knots[span - 1], path->knots[span],
        path->knots[span + 1], path->knots[span + 2], path->knots[span + 3]
    };
    const vector3 ctrl[4] = {
        path->points[span - 3], path->points[span - 2],
        path->points[span - 1], path->points[span]
    };
    return vec3_knot_cubic(local_knots, ctrl, t);
}

static bool path_eval_unchecked(vector3 *out, const vm_path *path, const vm_float_t t)
{
    if (path->kind == VM_PATH_POINTS) {
        *out = path_catmull(path->points, path->n, t);
        return true;
    }

    *out = path_knots(path, t);
    return true;
}

static vm_float_t path_param_at(const vm_path *path, const int span, const int sample, const int samples)
{
    const vm_float_t u = (vm_float_t)sample / (vm_float_t)samples;
    if (path->kind == VM_PATH_POINTS) {
        const int spans = path->n > 1 ? path->n - 1 : 1;
        return ((vm_float_t)span + u) / (vm_float_t)spans;
    }

    int seen = 0;
    for (int i = 3; i < path->n; ++i) {
        if (path->knots[i + 1] <= path->knots[i]) {
            continue;
        }
        if (seen == span) {
            return path->knots[i] + u * (path->knots[i + 1] - path->knots[i]);
        }
        ++seen;
    }

    return path->knots[path->n];
}

bool vm_path_eval(vector3 *out, const vm_path *path, const vm_float_t t)
{
    if (!out || !path_ready(path)) {
        return false;
    }

    return path_eval_unchecked(out, path, t);
}

vm_float_t vm_path_length(const vm_path *path)
{
    if (!path_ready(path)) {
        return VM_F(0.0);
    }

    const int spans = path_span_count(path);
    vector3 prev;
    if (!path_eval_unchecked(&prev, path, path_param_at(path, 0, 0, VM_PATH_SPAN_SAMPLES))) {
        return VM_F(0.0);
    }

    vm_float_t length = VM_F(0.0);
    for (int span = 0; span < spans; ++span) {
        for (int s = 1; s <= VM_PATH_SPAN_SAMPLES; ++s) {
            vector3 cur;
            path_eval_unchecked(&cur, path, path_param_at(path, span, s, VM_PATH_SPAN_SAMPLES));
            length += vec3_distance(prev, cur);
            prev = cur;
        }
    }

    return length;
}

bool vm_path_sample(vector3 *out, const vm_path *path, const vm_float_t distance)
{
    if (!out || !path_ready(path)) {
        return false;
    }

    const vm_float_t length = vm_path_length(path);
    vm_float_t s = distance;
    if (s < VM_F(0.0)) {
        s = VM_F(0.0);
    }
    if (s > length) {
        s = length;
    }

    if (s <= VM_F(0.0) || length <= VM_F(0.0)) {
        return path_eval_unchecked(out, path, path_param_at(path, 0, 0, VM_PATH_SPAN_SAMPLES));
    }

    const int spans = path_span_count(path);
    vector3 prev;
    path_eval_unchecked(&prev, path, path_param_at(path, 0, 0, VM_PATH_SPAN_SAMPLES));
    vm_float_t walked = VM_F(0.0);
    vm_float_t prev_t = path_param_at(path, 0, 0, VM_PATH_SPAN_SAMPLES);

    for (int span = 0; span < spans; ++span) {
        for (int i = 1; i <= VM_PATH_SPAN_SAMPLES; ++i) {
            const vm_float_t t = path_param_at(path, span, i, VM_PATH_SPAN_SAMPLES);
            vector3 cur;
            path_eval_unchecked(&cur, path, t);
            const vm_float_t seg = vec3_distance(prev, cur);
            if (seg <= VM_F(0.0)) {
                prev = cur;
                prev_t = t;
                continue;
            }

            if (walked + seg >= s || (span == spans - 1 && i == VM_PATH_SPAN_SAMPLES)) {
                vm_float_t local = (s - walked) / seg;
                if (local < VM_F(0.0)) {
                    local = VM_F(0.0);
                }
                if (local > VM_F(1.0)) {
                    local = VM_F(1.0);
                }
                const vm_float_t u = prev_t + local * (t - prev_t);
                return path_eval_unchecked(out, path, u);
            }

            walked += seg;
            prev = cur;
            prev_t = t;
        }
    }

    return path_eval_unchecked(out, path, path_param_at(path, spans - 1, VM_PATH_SPAN_SAMPLES,
                                                        VM_PATH_SPAN_SAMPLES));
}
