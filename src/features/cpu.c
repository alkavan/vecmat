// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"

#include <vecmat.h>

#include <stdlib.h>
#include <string.h>

#if defined(VECMAT_RUNTIME_DISPATCH)
#if defined(VECMAT_HAVE_ABI_32)
void vm_dispatch_init32(void);
const vm_backend *vm_backend_best32(void);
#endif
#if defined(VECMAT_HAVE_ABI_64)
void vm_dispatch_init64(void);
const vm_backend *vm_backend_best64(void);
#endif
#if defined(VECMAT_HAVE_ABI_32)
#define VM_CPU_BACKEND_BEST vm_backend_best32
#elif defined(VECMAT_HAVE_ABI_64)
#define VM_CPU_BACKEND_BEST vm_backend_best64
#endif
#endif

#if !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__) || \
    defined(__i386__) || defined(_M_IX86)
#define VECMAT_ARCH_X86 1
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define VECMAT_ARCH_AARCH64 1
#endif

#if defined(VECMAT_ARCH_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1u << 1)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1u << 22)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1u << 1)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1u << 10)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1u << 14)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1u << 13)
#endif
#endif

static vm_cpu_features_t runtime_cache;
static vm_cpu_x86_ext_t runtime_x86_ext_cache;
static const char *module_note;
#if !defined(__STDC_NO_ATOMICS__)
static atomic_int runtime_cached;
static atomic_flag runtime_lock = ATOMIC_FLAG_INIT;
#else
static volatile int runtime_cached;
#endif

#if defined(VECMAT_ARCH_X86)
#if defined(_MSC_VER)
/**
 * @brief CPUID wrapper (MSVC).
 *
 * @param leaf CPUID leaf.
 * @param sub CPUID subleaf.
 * @param eax EAX result.
 * @param ebx EBX result.
 * @param ecx ECX result.
 * @param edx EDX result.
 *
 * @return 1 on success.
 */
static int cpuid(unsigned leaf, unsigned sub,
                    unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx)
{
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)sub);
    *eax = (unsigned)regs[0];
    *ebx = (unsigned)regs[1];
    *ecx = (unsigned)regs[2];
    *edx = (unsigned)regs[3];
    return 1;
}

/**
 * @brief Reads an XCR register (MSVC).
 * @param idx XCR index (`0` for XCR0).
 * @return Low 32 bits of the XCR value.
 */
static unsigned xgetbv(unsigned idx)
{
    return (unsigned)_xgetbv(idx);
}
#else
/**
 * @brief CPUID wrapper (GCC/Clang).
 *
 * @param leaf CPUID leaf.
 * @param sub CPUID subleaf.
 * @param eax EAX result.
 * @param ebx EBX result.
 * @param ecx ECX result.
 * @param edx EDX result.
 *
 * @return Non-zero on success.
 */
static int cpuid(const unsigned leaf, const unsigned sub,
                    unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx)
{
    const unsigned max = __get_cpuid_max(leaf & 0x80000000u, 0);
    if (max < leaf)
        return 0;
    return (int)__get_cpuid_count(leaf, sub, eax, ebx, ecx, edx);
}

/**
 * @brief Reads an XCR register (GCC/Clang).
 * @param idx XCR index (`0` for XCR0).
 * @return Low 32 bits of the XCR value.
 */
static unsigned xgetbv(unsigned idx)
{
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(idx));
    return eax;
}
#endif

/**
 * @brief Probes AVX plus OSXSAVE / YMM state.
 * @return Non-zero if AVX is usable.
 */
static int cpu_probe_avx(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpuid(1, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    /* OSXSAVE (27) and AVX (28) */
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0)
        return 0;
    return (xgetbv(0) & 0x6u) == 0x6u; /* XMM+YMM state */
}

/**
 * @brief Probes AVX2 (requires usable AVX).
 * @return Non-zero if AVX2 is usable.
 */
static int cpu_probe_avx2(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ebx & (1u << 5)) != 0; /* AVX2 */
}

/**
 * @brief Probes FMA3 (requires usable AVX / YMM state).
 * @return Non-zero if FMA3 is usable.
 */
static int cpu_probe_fma(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx())
        return 0;
    if (!cpuid(1, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ecx & (1u << 12)) != 0; /* FMA */
}

/**
 * @brief Probes AVX-512F plus required XCR0 state.
 * @return Non-zero if AVX-512F is usable.
 */
static int cpu_probe_avx512f(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpuid(1, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    if ((ecx & (1u << 27)) == 0)
        return 0;
    /* XMM+YMM (bits 1-2) and opmask+ZMM_Hi256+Hi16_ZMM (bits 5-7) */
    if ((xgetbv(0) & 0xe6u) != 0xe6u)
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ebx & (1u << 16)) != 0; /* AVX512F */
}

/**
 * @brief Probes F16C (requires usable AVX / YMM state).
 * @return Non-zero if F16C is usable.
 */
static int cpu_probe_f16c(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx())
        return 0;
    if (!cpuid(1, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ecx & (1u << 29)) != 0; /* F16C */
}

/**
 * @brief Probes AVX-512BW (requires usable AVX-512F state).
 * @return Non-zero if AVX-512BW is usable.
 */
static int cpu_probe_avx512bw(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ebx & (1u << 30)) != 0; /* AVX512BW */
}

/**
 * @brief Probes AVX-512VL (requires usable AVX-512F state).
 * @return Non-zero if AVX-512VL is usable.
 */
static int cpu_probe_avx512vl(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ebx & (1u << 31)) != 0; /* AVX512VL */
}

/**
 * @brief Probes AVX-512 BF16 (requires usable AVX-512F state).
 * @return Non-zero if AVX-512 BF16 is usable.
 */
static int cpu_probe_avx512bf16(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 1, &eax, &ebx, &ecx, &edx))
        return 0;
    return (eax & (1u << 5)) != 0; /* AVX512_BF16 */
}

/**
 * @brief Probes AVX-512 FP16 (requires usable AVX-512F state).
 * @return Non-zero if AVX-512 FP16 is usable.
 */
static int cpu_probe_avx512fp16(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (edx & (1u << 23)) != 0; /* AVX512_FP16 */
}

/**
 * @brief Probes AVX-512 VPOPCNTDQ (requires usable AVX-512F state).
 * @return Non-zero if AVX-512 VPOPCNTDQ is usable.
 */
static int cpu_probe_avx512vpopcntdq(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ecx & (1u << 14)) != 0; /* AVX512_VPOPCNTDQ */
}

/**
 * @brief Probes AVX-512 VNNI (requires usable AVX-512F state).
 * @return Non-zero if AVX-512 VNNI is usable.
 */
static int cpu_probe_avx512vnni(void)
{
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!cpu_probe_avx512f())
        return 0;
    if (!cpuid(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return (ecx & (1u << 11)) != 0; /* AVX512_VNNI */
}
#endif /* VECMAT_ARCH_X86 */

static vm_cpu_features_t force_isa(void)
{
    const char *name = getenv("VECMAT_FORCE_ISA");

    if (!name || name[0] == '\0')
        return 0;
    if (strcmp(name, "scalar") == 0)
        return VM_CPU_SCALAR;
    if (strcmp(name, "avx") == 0)
        return VM_CPU_AVX;
    if (strcmp(name, "avx2") == 0)
        return VM_CPU_AVX2;
    if (strcmp(name, "avx512f") == 0 || strcmp(name, "avx512") == 0)
        return VM_CPU_AVX512F;
    if (strcmp(name, "neon") == 0)
        return VM_CPU_NEON;
    if (strcmp(name, "sve") == 0)
        return VM_CPU_SVE;
    if (strcmp(name, "sve2") == 0)
        return VM_CPU_SVE2;
    return 0;
}

/**
 * @brief Probes AArch64 Advanced SIMD (NEON).
 *
 * ASIMD is mandatory on AArch64, so non-Linux targets (Apple, BSD, Windows)
 * report it as present. Linux still consults AT_HWCAP.
 *
 * @return Non-zero if NEON / ASIMD is usable.
 */
static int cpu_probe_neon(void)
{
#if defined(VECMAT_ARCH_AARCH64)
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
    return 1;
#endif
#else
    return 0;
#endif
}

/**
 * @brief Probes SVE via Linux AT_HWCAP.
 * @return Non-zero if SVE is usable.
 */
static int cpu_probe_sve(void)
{
#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
    if ((getauxval(AT_HWCAP) & HWCAP_SVE) == 0)
        return 0;
    /*
     * Kernels load a whole vec4/mat4-column in one predicate
     * (`svwhilelt(..., 4)`). That needs VL >= 16 B for F32 and
     * VL >= 32 B for F64. 128-bit SVE (common on Neoverse N2)
     * must not be selected for the F64 build.
     */
    {
        unsigned long vl_bytes;
        __asm__ volatile(".arch_extension sve\n\trdvl %0, #8"
                         : "=r"(vl_bytes));
#if defined(VECMAT_USE_F64)
        if (vl_bytes < 32ul)
            return 0;
#else
        if (vl_bytes < 16ul)
            return 0;
#endif
    }
    return 1;
#else
    return 0;
#endif
}

/**
 * @brief Probes SVE2 via Linux AT_HWCAP2.
 * @return Non-zero if SVE2 is usable.
 */
static int cpu_probe_sve2(void)
{
#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
    if (!cpu_probe_sve())
        return 0;
    return (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0;
#else
    return 0;
#endif
}

/**
 * @brief Probes AArch64 vector FP16 (HWCAP_ASIMDHP).
 * @return Non-zero if Advanced SIMD half-precision is usable.
 */
static int cpu_probe_arm_fp16(void)
{
#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDHP) != 0;
#else
    return 0;
#endif
}

/**
 * @brief Probes AArch64 BF16 (HWCAP2_BF16).
 * @return Non-zero if BF16 is usable.
 */
static int cpu_probe_arm_bf16(void)
{
#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
    return (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
#else
    return 0;
#endif
}

/**
 * @brief Probes AArch64 I8MM (HWCAP2_I8MM).
 * @return Non-zero if integer 8-bit matrix multiply is usable.
 */
static int cpu_probe_i8mm(void)
{
#if defined(VECMAT_ARCH_AARCH64) && defined(__linux__)
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#else
    return 0;
#endif
}

/**
 * @brief ISA bits compiled into this binary.
 * @return Feature mask of enabled backends.
 */
vm_cpu_features_t vm_cpu_compiled_features(void)
{
    vm_cpu_features_t f = VM_CPU_SCALAR;
#if defined(VECMAT_ENABLE_AVX) || defined(__AVX__)
    f |= VM_CPU_AVX;
#endif
#if defined(VECMAT_ENABLE_AVX2) || defined(__AVX2__)
    f |= VM_CPU_AVX2;
#endif
#if defined(VECMAT_ENABLE_AVX512F) || defined(__AVX512F__)
    f |= VM_CPU_AVX512F;
#endif
    /* The AVX2 and AVX-512F kernels are built with -mfma. */
#if defined(VECMAT_ENABLE_AVX2) || defined(VECMAT_ENABLE_AVX512F) || defined(__FMA__)
    f |= VM_CPU_FMA;
#endif
#if defined(VECMAT_ENABLE_NEON)
    f |= VM_CPU_NEON;
#endif
#if defined(VECMAT_ENABLE_SVE) || defined(__ARM_FEATURE_SVE)
    f |= VM_CPU_SVE;
#endif
#if defined(VECMAT_ENABLE_SVE2) || defined(__ARM_FEATURE_SVE2)
    f |= VM_CPU_SVE2;
#endif
    return f;
}

/**
 * @brief ISA bits detected on this CPU (cached).
 * @return Feature mask of usable backends.
 */
vm_cpu_features_t vm_cpu_runtime_features(void)
{
#if !defined(__STDC_NO_ATOMICS__)
    if (atomic_load_explicit(&runtime_cached, memory_order_acquire))
        return runtime_cache;
#else
    if (runtime_cached)
        return runtime_cache;
#endif

    vm_cpu_features_t f = VM_CPU_SCALAR;
#if defined(VECMAT_ARCH_X86)
    if (cpu_probe_avx())
        f |= VM_CPU_AVX;
    if (cpu_probe_avx2())
        f |= VM_CPU_AVX2;
    if (cpu_probe_avx512f())
        f |= VM_CPU_AVX512F;
    if (cpu_probe_fma())
        f |= VM_CPU_FMA;
    if (cpu_probe_f16c())
        f |= VM_CPU_F16C;
    if (cpu_probe_avx512bw())
        f |= VM_CPU_AVX512BW;
    if (cpu_probe_avx512vl())
        f |= VM_CPU_AVX512VL;
    if (cpu_probe_avx512bf16())
        f |= VM_CPU_AVX512BF16;
    if (cpu_probe_avx512fp16())
        f |= VM_CPU_AVX512FP16;
#endif
    if (cpu_probe_neon())
        f |= VM_CPU_NEON;
    if (cpu_probe_sve())
        f |= VM_CPU_SVE;
    if (cpu_probe_sve2())
        f |= VM_CPU_SVE2;
    if (cpu_probe_arm_fp16())
        f |= VM_CPU_ARM_FP16;
    if (cpu_probe_arm_bf16())
        f |= VM_CPU_ARM_BF16;
    if (cpu_probe_i8mm())
        f |= VM_CPU_I8MM;

    vm_cpu_x86_ext_t ext = 0;
#if defined(VECMAT_ARCH_X86)
    /* VPOPCNTDQ and VNNI have consumers. Other assigned bits stay unprobed. */
    if (cpu_probe_avx512vpopcntdq())
        ext |= VM_CPU_X86_AVX512VPOPCNTDQ;
    if (cpu_probe_avx512vnni())
        ext |= VM_CPU_X86_AVX512VNNI;
#endif

#if !defined(__STDC_NO_ATOMICS__)
    while (atomic_flag_test_and_set_explicit(&runtime_lock, memory_order_acquire)) {
        /* spin */
    }
    if (!atomic_load_explicit(&runtime_cached, memory_order_relaxed)) {
        runtime_cache = f;
        runtime_x86_ext_cache = ext;
        atomic_store_explicit(&runtime_cached, 1, memory_order_release);
    }
    atomic_flag_clear_explicit(&runtime_lock, memory_order_release);
    return runtime_cache;
#else
    runtime_cache = f;
    runtime_x86_ext_cache = ext;
    runtime_cached = 1;
    return f;
#endif
}

/**
 * @brief x86 extension bits detected on this CPU (cached).
 * @return Extension mask of probed x86 extras.
 */
vm_cpu_x86_ext_t vm_cpu_runtime_x86_ext(void)
{
    (void)vm_cpu_runtime_features();
    return runtime_x86_ext_cache;
}

/**
 * @brief Tiers in priority order: the first level fully present wins.
 *
 * AVX2 needs FMA (its files are built with -mfma); without it it falls to
 * the next row. AVX-512F is also built with -mfma but implies FMA. RISC-V V will add a VM_LEVEL_RVV row.
 */
static const struct {
    vm_cpu_features_t level;
    vm_cpu_features_t tier;
} cpu_ladder[] = {
    {.level = VM_LEVEL_SVE2,   .tier = VM_CPU_SVE2 },
    {.level = VM_LEVEL_SVE,    .tier = VM_CPU_SVE },
    {.level = VM_LEVEL_NEON,   .tier = VM_CPU_NEON },
    {.level = VM_LEVEL_AVX512, .tier = VM_CPU_AVX512F },
    {.level = VM_LEVEL_AVX2,   .tier = VM_CPU_AVX2 },
    {.level = VM_LEVEL_AVX,    .tier = VM_CPU_AVX },
};

/**
 * @brief Highest-priority ISA that is both compiled and present.
 * @return Single selected feature bit (or scalar).
 */
vm_cpu_features_t vm_cpu_selected_features(void)
{
#if defined(VECMAT_RUNTIME_DISPATCH)
    const vm_backend *backend = VM_CPU_BACKEND_BEST();

    if (backend) {
        const vm_cpu_features_t bits =
            (vm_cpu_features_t)(backend->features & 0xffffffffu);
        return bits != 0 ? bits : VM_CPU_BACKEND;
    }
#endif
    {
        const vm_cpu_features_t compiled = vm_cpu_compiled_features();
        const vm_cpu_features_t forced = force_isa();
        const vm_cpu_features_t have = compiled & vm_cpu_runtime_features();

        /* A registered backend already returned. Force wins over the picker. */
        if (forced != 0 && (forced & compiled) == forced)
            return forced;

        for (size_t i = 0; i < sizeof cpu_ladder / sizeof cpu_ladder[0]; ++i) {
            if ((have & cpu_ladder[i].level) == cpu_ladder[i].level)
                return cpu_ladder[i].tier;
        }
        return VM_CPU_SCALAR;
    }
}

/**
 * @brief Short name of the highest bit set in `features`.
 * @param features Feature mask.
 * @return Stable string such as `avx2` or `scalar`.
 */
const char *vm_cpu_name(const vm_cpu_features_t features)
{
#if defined(VECMAT_RUNTIME_DISPATCH)
    {
        const vm_backend *backend = VM_CPU_BACKEND_BEST();
        if (backend) {
            vm_cpu_features_t bits =
                (vm_cpu_features_t)(backend->features & 0xffffffffu);
            if (bits == 0)
                bits = VM_CPU_BACKEND;
            if (features == bits)
                return backend->name;
        }
    }
#endif
    if (features & VM_CPU_SVE2)
        return "sve2";
    if (features & VM_CPU_SVE)
        return "sve";
    if (features & VM_CPU_NEON)
        return "neon";
    if (features & VM_CPU_AVX512F)
        return "avx512f";
    if (features & VM_CPU_AVX2)
        return "avx2";
    if (features & VM_CPU_AVX)
        return "avx";
    if (features & VM_CPU_FMA)
        return "fma";
    if (features & VM_CPU_BACKEND)
        return "backend";
    if (features & VM_CPU_SCALAR)
        return "scalar";
    return "none";
}

const char *vm_cpu_note(void)
{
    return module_note;
}

void vm_cpu_set_note(const char *note)
{
    module_note = note;
}

unsigned vm_compiled_float_bits(void)
{
    unsigned bits = 0;
#if defined(VECMAT_HAVE_ABI_32)
    bits |= 32u;
#endif
#if defined(VECMAT_HAVE_ABI_64)
    bits |= 64u;
#endif
    if (bits == 0)
        bits = (unsigned)VECMAT_FLOAT_BITS;
    return bits;
}

void vm_cpu_init(void)
{
    (void)vm_cpu_runtime_features();
#if defined(VECMAT_RUNTIME_DISPATCH)
#if defined(VECMAT_HAVE_ABI_32)
    vm_dispatch_init32();
#endif
#if defined(VECMAT_HAVE_ABI_64)
    vm_dispatch_init64();
#endif
#endif
}

#if !defined(VECMAT_RUNTIME_DISPATCH)
#if defined(VECMAT_HAVE_ABI_32)
int vm_backend_register32(const vm_backend *backend)
{
    (void)backend;
    return VM_BACKEND_ERR_NODISPATCH;
}
#endif
#if defined(VECMAT_HAVE_ABI_64)
int vm_backend_register64(const vm_backend *backend)
{
    (void)backend;
    return VM_BACKEND_ERR_NODISPATCH;
}
#endif
#endif
