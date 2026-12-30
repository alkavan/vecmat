// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdio.h>
#include <string.h>

#include <vecmat.h>
#include <vecmat/feature/example.h>
#include <vecmat/fp16.h>
#include <vecmat_example_backend.h>
#include <vecmat_example_device.h>
#include <vecmat_example_fp16.h>

int main(void)
{
    vm_device_info info;
    int found = 0;

    if (vm_example_scale(VM_F(3.0)) != VM_F(6.0)) {
        fprintf(stderr, "feature scale failed\n");
        return 1;
    }
    if (vm_example_tag() != 7) {
        fprintf(stderr, "feature tag failed\n");
        return 1;
    }

    if (vm_example_backend_register() != VM_BACKEND_OK) {
        fprintf(stderr, "backend register failed\n");
        return 1;
    }
    vm_cpu_init();
    if (vm_cpu_selected_features() != VM_CPU_BACKEND
            || strcmp(vm_cpu_name(vm_cpu_selected_features()), "example-backend") != 0) {
        fprintf(stderr, "backend was not selected\n");
        return 1;
    }

    vm_fp16_init();
    if (!vm_fp16_note() || strcmp(vm_fp16_note(), "fp16=example") != 0) {
        fprintf(stderr, "fp16 note is %s\n", vm_fp16_note() ? vm_fp16_note() : "(null)");
        return 1;
    }

    if (vm_example_device_register() != VM_DEVICE_OK) {
        fprintf(stderr, "device register failed\n");
        return 1;
    }
    for (int i = 0; i < vm_device_count(); ++i) {
        if (vm_device_info_get(vm_device_get(i), &info) == VM_DEVICE_OK
                && strcmp(info.name, "example-device") == 0) {
            found = 1;
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "example-device was not registered\n");
        return 1;
    }

    return 0;
}
