#pragma once

#if defined(COLITE_ENABLE_AVX2)
#if defined(__GNUC__) || defined(__clang__)
#define COLITE_AVX2_FUNCTION __attribute__((target("avx2,fma"), noinline))
#define COLITE_AVX2_INLINE inline __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER)
// MSVC emits explicit intrinsics even at the baseline ISA. Keep them out
// of scalar callers until the runtime capability check has passed.
#pragma warning(disable : 4752)
#define COLITE_AVX2_FUNCTION __declspec(noinline)
#define COLITE_AVX2_INLINE inline
#endif
#endif

namespace colite::cpu_internal {

bool Avx2FmaAvailable();

}  // namespace colite::cpu_internal
