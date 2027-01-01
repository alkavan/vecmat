// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef EXCEPT_H
#define EXCEPT_H

/**
 * @file
 * @brief setjmp / longjmp helpers used by the unit tests.
 *
 * Define `jmp_buf _except_buf` in the global scope. `TRY` / `CATCH` /
 * `END_TRY` wrap a test body, and `THROW` jumps back to that buffer.
 */

#include <setjmp.h>

/** Jump buffer used by `TRY` and `THROW`. */
extern jmp_buf _except_buf;

#define TRY do { \
    if (setjmp(_except_buf) == 0) {

#define CATCH } else {

#define END_TRY } } while (0)

#define THROW longjmp(_except_buf, 1)

#endif /* EXCEPT_H */
