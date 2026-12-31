// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

vm_float_t vm_simplex_skew_factor(const int n)
{
    if (n < 2 || n > 4) {
        return VM_F(0.0);
    }
    return (VECMAT_SQRT((vm_float_t)(n + 1)) - VM_F(1.0)) / (vm_float_t)n;
}

vm_float_t vm_simplex_unskew_factor(const int n)
{
    if (n < 2 || n > 4) {
        return VM_F(0.0);
    }
    return (VM_F(1.0) - VM_F(1.0) / VECMAT_SQRT((vm_float_t)(n + 1))) / (vm_float_t)n;
}

void vm_simplex_skew2_ptr(vector2 *res, const vector2 *p)
{
    const vm_float_t s = (p->x + p->y) * vm_simplex_skew_factor(2);
    res->x = p->x + s;
    res->y = p->y + s;
}

vector2 vm_simplex_skew2(const vector2 p)
{
    vector2 res;
    vm_simplex_skew2_ptr(&res, &p);
    return res;
}

void vm_simplex_skew3_ptr(vector3 *res, const vector3 *p)
{
    const vm_float_t s = (p->x + p->y + p->z) * vm_simplex_skew_factor(3);
    res->x = p->x + s;
    res->y = p->y + s;
    res->z = p->z + s;
}

vector3 vm_simplex_skew3(const vector3 p)
{
    vector3 res;
    vm_simplex_skew3_ptr(&res, &p);
    return res;
}

void vm_simplex_skew4_ptr(vector4 *res, const vector4 *p)
{
    const vm_float_t s = (p->x + p->y + p->z + p->w) * vm_simplex_skew_factor(4);
    res->x = p->x + s;
    res->y = p->y + s;
    res->z = p->z + s;
    res->w = p->w + s;
}

vector4 vm_simplex_skew4(const vector4 p)
{
    vector4 res;
    vm_simplex_skew4_ptr(&res, &p);
    return res;
}

void vm_simplex_unskew2_ptr(vector2 *res, const vector2 *p)
{
    const vm_float_t s = (p->x + p->y) * vm_simplex_unskew_factor(2);
    res->x = p->x - s;
    res->y = p->y - s;
}

vector2 vm_simplex_unskew2(const vector2 p)
{
    vector2 res;
    vm_simplex_unskew2_ptr(&res, &p);
    return res;
}

void vm_simplex_unskew3_ptr(vector3 *res, const vector3 *p)
{
    const vm_float_t s = (p->x + p->y + p->z) * vm_simplex_unskew_factor(3);
    res->x = p->x - s;
    res->y = p->y - s;
    res->z = p->z - s;
}

vector3 vm_simplex_unskew3(const vector3 p)
{
    vector3 res;
    vm_simplex_unskew3_ptr(&res, &p);
    return res;
}

void vm_simplex_unskew4_ptr(vector4 *res, const vector4 *p)
{
    const vm_float_t s = (p->x + p->y + p->z + p->w) * vm_simplex_unskew_factor(4);
    res->x = p->x - s;
    res->y = p->y - s;
    res->z = p->z - s;
    res->w = p->w - s;
}

vector4 vm_simplex_unskew4(const vector4 p)
{
    vector4 res;
    vm_simplex_unskew4_ptr(&res, &p);
    return res;
}

static void rank_axes(const vm_float_t *f, int *order, const int n)
{
    for (int i = 0; i < n; ++i) {
        order[i] = i;
    }
    for (int i = 1; i < n; ++i) {
        const int axis = order[i];
        int j = i;
        while (j > 0 && f[axis] > f[order[j - 1]]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = axis;
    }
}

void vm_simplex_rank2(const vector2 f, int order[2])
{
    if (!order) {
        return;
    }
    rank_axes(f.v, order, 2);
}

void vm_simplex_rank3(const vector3 f, int order[3])
{
    if (!order) {
        return;
    }
    rank_axes(f.v, order, 3);
}

void vm_simplex_rank4(const vector4 f, int order[4])
{
    if (!order) {
        return;
    }
    rank_axes(f.v, order, 4);
}

int vm_simplex_vertices2(const vector2 f, vector2i out[3])
{
    int order[2];
    if (!out) {
        return 0;
    }
    rank_axes(f.v, order, 2);
    out[0] = (vector2i){.x = 0, .y = 0};
    out[1] = out[0];
    out[1].v[order[0]] = 1;
    out[2] = out[1];
    out[2].v[order[1]] = 1;
    return 3;
}

int vm_simplex_vertices3(const vector3 f, vector3i out[4])
{
    int order[3];
    if (!out) {
        return 0;
    }
    rank_axes(f.v, order, 3);
    out[0] = (vector3i){.x = 0, .y = 0, .z = 0};
    out[1] = out[0];
    out[1].v[order[0]] = 1;
    out[2] = out[1];
    out[2].v[order[1]] = 1;
    out[3] = out[2];
    out[3].v[order[2]] = 1;
    return 4;
}

int vm_simplex_vertices4(const vector4 f, vector4i out[5])
{
    int order[4];
    if (!out) {
        return 0;
    }
    rank_axes(f.v, order, 4);
    out[0] = (vector4i){.x = 0, .y = 0, .z = 0, .w = 0};
    out[1] = out[0];
    out[1].v[order[0]] = 1;
    out[2] = out[1];
    out[2].v[order[1]] = 1;
    out[3] = out[2];
    out[3].v[order[2]] = 1;
    out[4] = out[3];
    out[4].v[order[3]] = 1;
    return 5;
}
