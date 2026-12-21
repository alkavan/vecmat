// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

#include "unitest.h"

TEST_CASE(curve_bezier_endpoints_and_midpoint, "[curve]") {
    REQUIRE(VECMAT_EQ(vm_bezier2(VM_F(2.0), VM_F(8.0), VM_F(4.0), VM_F(0.0)), VM_F(2.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_bezier2(VM_F(2.0), VM_F(8.0), VM_F(4.0), VM_F(1.0)), VM_F(4.0), EPSILON));
    /* 0.25*2 + 0.5*8 + 0.25*4 = 5.5 */
    REQUIRE(VECMAT_EQ(vm_bezier2(VM_F(2.0), VM_F(8.0), VM_F(4.0), VM_F(0.5)), VM_F(5.5), EPSILON * VM_F(8.0)));
    /* t is not clamped: u = -1, result = 4 * p2 when p0 = p1 = 0. */
    REQUIRE(VECMAT_EQ(vm_bezier2(VM_F(0.0), VM_F(0.0), VM_F(1.0), VM_F(2.0)), VM_F(4.0), EPSILON));

    REQUIRE(VECMAT_EQ(vm_bezier3(VM_F(1.0), VM_F(9.0), VM_F(-3.0), VM_F(5.0), VM_F(0.0)), VM_F(1.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_bezier3(VM_F(1.0), VM_F(9.0), VM_F(-3.0), VM_F(5.0), VM_F(1.0)), VM_F(5.0), EPSILON));
    /* (1 + 27 - 9 + 5) / 8 = 3 */
    REQUIRE(VECMAT_EQ(vm_bezier3(VM_F(1.0), VM_F(9.0), VM_F(-3.0), VM_F(5.0), VM_F(0.5)), VM_F(3.0),
                      EPSILON * VM_F(8.0)));
}

TEST_CASE(curve_hermite_and_catmull, "[curve]") {
    REQUIRE(VECMAT_EQ(vm_hermite(VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(0.0), VM_F(0.0)), VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_hermite(VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(0.0), VM_F(1.0)), VM_F(1.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_hermite(VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(0.0), VM_F(0.5)), VM_F(0.5),
                      EPSILON * VM_F(8.0)));

    REQUIRE(VECMAT_EQ(vm_catmull_rom(VM_F(4.0), VM_F(1.0), VM_F(2.0), VM_F(-3.0), VM_F(0.0)), VM_F(1.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_catmull_rom(VM_F(4.0), VM_F(1.0), VM_F(2.0), VM_F(-3.0), VM_F(1.0)), VM_F(2.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_catmull_rom(VM_F(0.0), VM_F(0.0), VM_F(1.0), VM_F(1.0), VM_F(0.5)), VM_F(0.5),
                      EPSILON * VM_F(8.0)));
}

TEST_CASE(curve_vector_matches_scalar, "[curve]") {
    const vector2 a2 = vec2(VM_F(2.0), VM_F(-1.0));
    const vector2 b2 = vec2(VM_F(8.0), VM_F(3.0));
    const vector2 c2 = vec2(VM_F(4.0), VM_F(0.5));
    const vector2 d2 = vec2(VM_F(5.0), VM_F(7.0));
    const vector2 q2 = vec2_bezier2(a2, b2, c2, VM_F(0.5));
    REQUIRE(VECMAT_EQ(q2.x, vm_bezier2(a2.x, b2.x, c2.x, VM_F(0.5)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(q2.y, vm_bezier2(a2.y, b2.y, c2.y, VM_F(0.5)), EPSILON * VM_F(8.0)));

    const vector2 c3 = vec2_bezier3(a2, b2, c2, d2, VM_F(0.25));
    REQUIRE(VECMAT_EQ(c3.x, vm_bezier3(a2.x, b2.x, c2.x, d2.x, VM_F(0.25)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(c3.y, vm_bezier3(a2.y, b2.y, c2.y, d2.y, VM_F(0.25)), EPSILON * VM_F(8.0)));

    const vector3 a3 = vec3(VM_F(0.0), VM_F(1.0), VM_F(2.0));
    const vector3 b3 = vec3(VM_F(3.0), VM_F(-1.0), VM_F(4.0));
    const vector3 c3v = vec3(VM_F(5.0), VM_F(2.0), VM_F(-2.0));
    const vector3 d3 = vec3(VM_F(1.0), VM_F(0.0), VM_F(6.0));
    const vector3 m0 = vec3(VM_F(1.0), VM_F(0.0), VM_F(-1.0));
    const vector3 m1 = vec3(VM_F(0.5), VM_F(2.0), VM_F(0.0));
    const vector3 h = vec3_hermite(a3, b3, m0, m1, VM_F(0.5));
    REQUIRE(VECMAT_EQ(h.x, vm_hermite(a3.x, b3.x, m0.x, m1.x, VM_F(0.5)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(h.y, vm_hermite(a3.y, b3.y, m0.y, m1.y, VM_F(0.5)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(h.z, vm_hermite(a3.z, b3.z, m0.z, m1.z, VM_F(0.5)), EPSILON * VM_F(8.0)));

    const vector3 cr = vec3_catmull_rom(a3, b3, c3v, d3, VM_F(0.5));
    REQUIRE(VECMAT_EQ(cr.x, vm_catmull_rom(a3.x, b3.x, c3v.x, d3.x, VM_F(0.5)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(cr.y, vm_catmull_rom(a3.y, b3.y, c3v.y, d3.y, VM_F(0.5)), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(cr.z, vm_catmull_rom(a3.z, b3.z, c3v.z, d3.z, VM_F(0.5)), EPSILON * VM_F(8.0)));

    const vector2 cr2 = vec2_catmull_rom(a2, b2, c2, d2, VM_F(0.0));
    REQUIRE(VECMAT_EQ(cr2.x, b2.x, EPSILON));
    REQUIRE(VECMAT_EQ(cr2.y, b2.y, EPSILON));
    const vector2 end = vec2_hermite(a2, b2, c2, d2, VM_F(1.0));
    REQUIRE(VECMAT_EQ(end.x, b2.x, EPSILON));
    REQUIRE(VECMAT_EQ(end.y, b2.y, EPSILON));
}

TEST_CASE(curve_polyline_length_and_sample, "[curve]") {
    const vector3 pts[3] = {
        vec3(VM_F(0.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(3.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(3.0), VM_F(4.0), VM_F(0.0))
    };
    REQUIRE(VECMAT_EQ(vm_polyline_length(pts, 3), VM_F(7.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_polyline_length(pts, 1), VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_polyline_length(NULL, 3), VM_F(0.0), EPSILON));

    vector3 p;
    REQUIRE(vm_polyline_sample(&p, pts, 3, VM_F(0.0)));
    REQUIRE(VECMAT_EQ(p.x, VM_F(0.0), EPSILON));
    REQUIRE(vm_polyline_sample(&p, pts, 3, VM_F(3.0)));
    REQUIRE(VECMAT_EQ(p.x, VM_F(3.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(p.y, VM_F(0.0), EPSILON * VM_F(8.0)));
    REQUIRE(vm_polyline_sample(&p, pts, 3, VM_F(5.0)));
    REQUIRE(VECMAT_EQ(p.x, VM_F(3.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(p.y, VM_F(2.0), EPSILON * VM_F(8.0)));
    REQUIRE(vm_polyline_sample(&p, pts, 3, VM_F(20.0)));
    REQUIRE(VECMAT_EQ(p.y, VM_F(4.0), EPSILON * VM_F(8.0)));
    REQUIRE(!vm_polyline_sample(&p, pts, 0, VM_F(0.0)));
}

TEST_CASE(curve_knot_cubic_matches_bezier, "[curve]") {
    const vm_float_t knots[6] = {
        VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(1.0), VM_F(1.0), VM_F(1.0)
    };
    const vm_float_t ctrl[4] = { VM_F(1.0), VM_F(9.0), VM_F(-3.0), VM_F(5.0) };
    REQUIRE(VECMAT_EQ(vm_knot_cubic(knots, ctrl, VM_F(0.0)), VM_F(1.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_knot_cubic(knots, ctrl, VM_F(1.0)), VM_F(5.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_knot_cubic(knots, ctrl, VM_F(0.5)),
                      vm_bezier3(ctrl[0], ctrl[1], ctrl[2], ctrl[3], VM_F(0.5)),
                      EPSILON * VM_F(8.0)));

    const vector3 c3[4] = {
        vec3(VM_F(0.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(1.0), VM_F(2.0), VM_F(0.0)),
        vec3(VM_F(2.0), VM_F(2.0), VM_F(1.0)),
        vec3(VM_F(3.0), VM_F(0.0), VM_F(1.0))
    };
    const vector3 mid = vec3_knot_cubic(knots, c3, VM_F(0.5));
    const vector3 bez = vec3_bezier3(c3[0], c3[1], c3[2], c3[3], VM_F(0.5));
    REQUIRE(VECMAT_EQ(mid.x, bez.x, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(mid.y, bez.y, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(mid.z, bez.z, EPSILON * VM_F(8.0)));

    const vector2 c2[4] = {
        vec2(ctrl[0], VM_F(0.0)),
        vec2(ctrl[1], VM_F(1.0)),
        vec2(ctrl[2], VM_F(2.0)),
        vec2(ctrl[3], VM_F(3.0))
    };
    const vector2 mid2 = vec2_knot_cubic(knots, c2, VM_F(0.25));
    REQUIRE(VECMAT_EQ(mid2.x, vm_knot_cubic(knots, ctrl, VM_F(0.25)), EPSILON * VM_F(8.0)));
}

TEST_CASE(curve_path_points_catmull, "[curve]") {
    const vector3 pts[4] = {
        vec3(VM_F(0.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(1.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(2.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(3.0), VM_F(0.0), VM_F(0.0))
    };
    vm_path path;
    path.kind = VM_PATH_POINTS;
    path.points = pts;
    path.n = 4;
    path.knots = NULL;
    path.knot_n = 0;

    vector3 p;
    REQUIRE(vm_path_eval(&p, &path, VM_F(0.0)));
    REQUIRE(vec3_near(p, pts[0], EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_eval(&p, &path, VM_F(1.0)));
    REQUIRE(vec3_near(p, pts[3], EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_eval(&p, &path, VM_F(1.0) / VM_F(3.0)));
    REQUIRE(vec3_near(p, pts[1], EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_eval(&p, &path, VM_F(0.5)));
    REQUIRE(VECMAT_EQ(p.y, VM_F(0.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(p.z, VM_F(0.0), EPSILON * VM_F(8.0)));

    REQUIRE(VECMAT_EQ(vm_path_length(&path), VM_F(3.0), VM_F(0.05)));
    REQUIRE(vm_path_sample(&p, &path, VM_F(0.0)));
    REQUIRE(vec3_near(p, pts[0], EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_sample(&p, &path, vm_path_length(&path)));
    REQUIRE(vec3_near(p, pts[3], VM_F(0.05)));
    REQUIRE(!vm_path_eval(&p, NULL, VM_F(0.0)));
    REQUIRE(VECMAT_EQ(vm_polyline_length(pts, 4), VM_F(3.0), EPSILON * VM_F(8.0)));
}

TEST_CASE(curve_path_knots_matches_span, "[curve]") {
    const vm_float_t knots[8] = {
        VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0),
        VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0)
    };
    const vector3 ctrl[4] = {
        vec3(VM_F(0.0), VM_F(0.0), VM_F(0.0)),
        vec3(VM_F(1.0), VM_F(2.0), VM_F(0.0)),
        vec3(VM_F(2.0), VM_F(2.0), VM_F(1.0)),
        vec3(VM_F(3.0), VM_F(0.0), VM_F(1.0))
    };
    vm_path path;
    path.kind = VM_PATH_KNOTS;
    path.points = ctrl;
    path.n = 4;
    path.knots = knots;
    path.knot_n = 8;

    const vm_float_t span_knots[6] = {
        VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(1.0), VM_F(1.0), VM_F(1.0)
    };
    vector3 p;
    REQUIRE(vm_path_eval(&p, &path, VM_F(0.5)));
    const vector3 span = vec3_knot_cubic(span_knots, ctrl, VM_F(0.5));
    REQUIRE(vec3_near(p, span, EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_eval(&p, &path, VM_F(0.0)));
    REQUIRE(vec3_near(p, ctrl[0], EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_eval(&p, &path, VM_F(1.0)));
    REQUIRE(vec3_near(p, ctrl[3], EPSILON * VM_F(8.0)));

    const vm_float_t two_knots[9] = {
        VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.5),
        VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0)
    };
    const vector3 two_ctrl[5] = {
        ctrl[0], ctrl[1], ctrl[2], ctrl[3],
        vec3(VM_F(4.0), VM_F(0.0), VM_F(0.0))
    };
    path.points = two_ctrl;
    path.n = 5;
    path.knots = two_knots;
    path.knot_n = 9;
    REQUIRE(vm_path_eval(&p, &path, VM_F(0.25)));
    const vm_float_t first_span[6] = {
        two_knots[1], two_knots[2], two_knots[3],
        two_knots[4], two_knots[5], two_knots[6]
    };
    const vector3 first_ctrl[4] = { two_ctrl[0], two_ctrl[1], two_ctrl[2], two_ctrl[3] };
    REQUIRE(vec3_near(p, vec3_knot_cubic(first_span, first_ctrl, VM_F(0.25)), EPSILON * VM_F(8.0)));
    REQUIRE(vm_path_length(&path) > VM_F(0.0));
    REQUIRE(vm_path_sample(&p, &path, VM_F(0.0)));
}
