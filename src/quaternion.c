// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

quaternion quat_identity(void)
{
    quaternion res;
    quat_identity_ptr(&res);
    return res;
}

quaternion quat_mul(const quaternion a, const quaternion b)
{
    quaternion res;
    quat_mul_ptr(&res, &a, &b);
    return res;
}

quaternion quat_normalize(const quaternion q)
{
    quaternion res;
    quat_normalize_ptr(&res, &q);
    return res;
}

quaternion quat_from_euler(const vector3 euler)
{
    quaternion res;
    quat_from_euler_ptr(&res, &euler);
    return res;
}

quaternion quat_from_euler_deg(const vector3 euler_deg)
{
    quaternion res;
    quat_from_euler_deg_ptr(&res, &euler_deg);
    return res;
}

matrix4 quat_to_mat4(const quaternion q)
{
    matrix4 res;
    quat_to_mat4_ptr(&res, &q);
    return res;
}

quaternion quat_conjugate(const quaternion q)
{
    quaternion res;
    quat_conjugate_ptr(&res, &q);
    return res;
}

quaternion quat_inverse(const quaternion q)
{
    quaternion res;
    quat_inverse_ptr(&res, &q);
    return res;
}

quaternion quat_from_axis_angle(const vector3 axis, const vm_float_t radians)
{
    quaternion res;
    quat_from_axis_angle_ptr(&res, &axis, radians);
    return res;
}

quaternion quat_from_axis_angle_deg(const vector3 axis, const vm_float_t degrees)
{
    quaternion res;
    quat_from_axis_angle_deg_ptr(&res, &axis, degrees);
    return res;
}

quaternion quat_from_mat3(const matrix3 m)
{
    quaternion res;
    quat_from_mat3_ptr(&res, &m);
    return res;
}

quaternion quat_from_mat4(const matrix4 m)
{
    quaternion res;
    quat_from_mat4_ptr(&res, &m);
    return res;
}

quaternion quat_slerp(const quaternion a, const quaternion b, const vm_float_t t)
{
    quaternion res;
    quat_slerp_ptr(&res, &a, &b, t);
    return res;
}

quaternion quat_nlerp(const quaternion a, const quaternion b, const vm_float_t t)
{
    quaternion res;
    quat_nlerp_ptr(&res, &a, &b, t);
    return res;
}

vector3 quat_rotate_vec3(const quaternion q, const vector3 v)
{
    vector3 res;
    quat_rotate_vec3_ptr(&res, &q, &v);
    return res;
}

vector3 quat_to_euler(const quaternion q)
{
    vector3 res;
    quat_to_euler_ptr(&res, &q);
    return res;
}

vector3 quat_to_euler_deg(const quaternion q)
{
    vector3 res;
    quat_to_euler_deg_ptr(&res, &q);
    return res;
}

vector3 quat_to_axis_angle(const quaternion q, vm_float_t *radians)
{
    vector3 axis;
    quat_to_axis_angle_ptr(&axis, radians, &q);
    return axis;
}

vector3 quat_to_axis_angle_deg(const quaternion q, vm_float_t *degrees)
{
    vector3 axis;
    quat_to_axis_angle_deg_ptr(&axis, degrees, &q);
    return axis;
}

matrix3 quat_to_mat3(const quaternion q)
{
    matrix3 res;
    quat_to_mat3_ptr(&res, &q);
    return res;
}

vm_float_t quat_dot(const quaternion a, const quaternion b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

bool quat_near(const quaternion a, const quaternion b, const vm_float_t eps)
{
    return VECMAT_FABS(a.x - b.x) <= eps
        && VECMAT_FABS(a.y - b.y) <= eps
        && VECMAT_FABS(a.z - b.z) <= eps
        && VECMAT_FABS(a.w - b.w) <= eps;
}

quaternion quat_integrate(const quaternion q, const vector3 omega, const vm_float_t dt)
{
    quaternion res;
    quat_integrate_ptr(&res, &q, &omega, dt);
    return res;
}

quaternion quat_look(const vector3 direction, const vector3 up)
{
    quaternion res;
    quat_look_ptr(&res, &direction, &up);
    return res;
}

quaternion quat_look_clip(const vector3 direction, const vector3 up, const vm_clip_t clip)
{
    quaternion res;
    quat_look_clip_ptr(&res, &direction, &up, clip);
    return res;
}

quaternion quat_from_to(const vector3 from, const vector3 to)
{
    quaternion res;
    quat_from_to_ptr(&res, &from, &to);
    return res;
}

static quaternion quat_add(const quaternion a, const quaternion b)
{
    quaternion r;
    r.x = a.x + b.x;
    r.y = a.y + b.y;
    r.z = a.z + b.z;
    r.w = a.w + b.w;
    return r;
}

static quaternion quat_scale(const quaternion q, const vm_float_t s)
{
    quaternion r;
    r.x = q.x * s;
    r.y = q.y * s;
    r.z = q.z * s;
    r.w = q.w * s;
    return r;
}

dual_quaternion dquat_from_rt(const quaternion rotation, const vector3 translation)
{
    dual_quaternion q;
    q.real = quat_normalize(rotation);
    const quaternion t = { .x = translation.x, .y = translation.y, .z = translation.z, .w = VM_F(0.0) };
    q.dual = quat_scale(quat_mul(t, q.real), VM_F(0.5));
    return q;
}

dual_quaternion dquat_mul(const dual_quaternion a, const dual_quaternion b)
{
    dual_quaternion q;
    q.real = quat_mul(a.real, b.real);
    q.dual = quat_add(quat_mul(a.real, b.dual), quat_mul(a.dual, b.real));
    return q;
}

dual_quaternion dquat_normalize(const dual_quaternion q)
{
    const vm_float_t mag = VECMAT_SQRT(quat_dot(q.real, q.real));
    if (mag <= VM_F(0.0)) {
        return q;
    }

    dual_quaternion n;
    const vm_float_t inv = VM_F(1.0) / mag;
    n.real = quat_scale(q.real, inv);
    n.dual = quat_scale(q.dual, inv);
    n.dual = quat_add(n.dual, quat_scale(n.real, -quat_dot(n.real, n.dual)));
    return n;
}

vector3 dquat_transform_point(const dual_quaternion q, const vector3 p)
{
    const dual_quaternion n = dquat_normalize(q);
    const quaternion tq = quat_scale(quat_mul(n.dual, quat_conjugate(n.real)), VM_F(2.0));
    const vector3 rotated = quat_rotate_vec3(n.real, p);
    return vec3(rotated.x + tq.x, rotated.y + tq.y, rotated.z + tq.z);
}

static dual_quaternion dquat_identity(void)
{
    dual_quaternion q;
    q.real = quat_identity();
    q.dual.x = VM_F(0.0);
    q.dual.y = VM_F(0.0);
    q.dual.z = VM_F(0.0);
    q.dual.w = VM_F(0.0);
    return q;
}

static dual_quaternion dquat_negate(const dual_quaternion q)
{
    dual_quaternion n;
    n.real.x = -q.real.x;
    n.real.y = -q.real.y;
    n.real.z = -q.real.z;
    n.real.w = -q.real.w;
    n.dual.x = -q.dual.x;
    n.dual.y = -q.dual.y;
    n.dual.z = -q.dual.z;
    n.dual.w = -q.dual.w;
    return n;
}

static dual_quaternion dquat_scale(const dual_quaternion q, const vm_float_t s)
{
    dual_quaternion n;
    n.real = quat_scale(q.real, s);
    n.dual = quat_scale(q.dual, s);
    return n;
}

static dual_quaternion dquat_add(const dual_quaternion a, const dual_quaternion b)
{
    dual_quaternion q;
    q.real = quat_add(a.real, b.real);
    q.dual = quat_add(a.dual, b.dual);
    return q;
}

dual_quaternion dquat_blend(const dual_quaternion *qs, const vm_float_t *weights, const int n)
{
    if (!qs || !weights || n < 1) {
        return dquat_identity();
    }

    dual_quaternion acc = dquat_identity();
    acc.real.w = VM_F(0.0);
    quaternion pivot = quat_identity();
    bool have_pivot = false;
    vm_float_t weight_sum = VM_F(0.0);

    for (int i = 0; i < n; ++i) {
        if (weights[i] == VM_F(0.0)) {
            continue;
        }

        dual_quaternion qi = dquat_normalize(qs[i]);
        if (!have_pivot) {
            pivot = qi.real;
            have_pivot = true;
        } else if (quat_dot(qi.real, pivot) < VM_F(0.0)) {
            qi = dquat_negate(qi);
        }

        acc = dquat_add(acc, dquat_scale(qi, weights[i]));
        weight_sum += weights[i];
    }

    if (!have_pivot || VECMAT_FABS(weight_sum) <= VECMAT_EPSILON) {
        return dquat_identity();
    }

    return dquat_normalize(acc);
}

bool dquat_to_screw(dquat_screw *out, const dual_quaternion q)
{
    if (!out) {
        return false;
    }

    out->ok = false;
    out->axis = vec3(VM_F(1.0), VM_F(0.0), VM_F(0.0));
    out->angle = VM_F(0.0);
    out->pitch = VM_F(0.0);
    out->point = vec3_zero();

    const vm_float_t mag = VECMAT_SQRT(quat_dot(q.real, q.real));
    if (mag <= VM_F(0.0)) {
        return false;
    }

    dual_quaternion n = dquat_normalize(q);
    if (n.real.w < VM_F(0.0)) {
        n = dquat_negate(n);
    }

    const quaternion tq = quat_scale(quat_mul(n.dual, quat_conjugate(n.real)), VM_F(2.0));
    const vector3 translation = vec3(tq.x, tq.y, tq.z);
    const vm_float_t v_len = VECMAT_SQRT(n.real.x * n.real.x + n.real.y * n.real.y + n.real.z * n.real.z);
    const vm_float_t angle = VM_F(2.0) * VECMAT_ATAN2(v_len, n.real.w);

    vector3 axis = vec3(VM_F(1.0), VM_F(0.0), VM_F(0.0));
    if (v_len > VECMAT_EPSILON) {
        axis = vec3(n.real.x / v_len, n.real.y / v_len, n.real.z / v_len);
    }

    if (v_len <= VECMAT_EPSILON) {
        const vm_float_t t_len = vec3_length(translation);
        out->ok = true;
        out->angle = VM_F(0.0);
        out->point = vec3_zero();
        if (t_len <= VECMAT_EPSILON) {
            out->axis = vec3(VM_F(1.0), VM_F(0.0), VM_F(0.0));
            out->pitch = VM_F(0.0);
        } else {
            out->axis = vec3_mul_scalar(translation, VM_F(1.0) / t_len);
            out->pitch = t_len;
        }
        return true;
    }

    const vm_float_t pitch = vec3_dot(translation, axis);
    const vector3 t_perp = vec3_sub(translation, vec3_mul_scalar(axis, pitch));
    const vm_float_t half = angle * VM_F(0.5);
    const vm_float_t s = VECMAT_SIN(half);
    vector3 point = vec3_mul_scalar(t_perp, VM_F(0.5));

    if (VECMAT_FABS(s) > VECMAT_EPSILON) {
        const vm_float_t cot = VECMAT_COS(half) / s;
        point = vec3_add(point, vec3_mul_scalar(vec3_cross(axis, t_perp), VM_F(0.5) * cot));
    }

    out->ok = true;
    out->axis = axis;
    out->angle = angle;
    out->pitch = pitch;
    out->point = point;
    return true;
}
