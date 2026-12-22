#pragma once

#include <cstdint>

#if defined(__CUDA_ARCH__)
#include <cuda_runtime_api.h>
#endif

namespace mespdec {

#ifndef MESD_HD
#if defined(__CUDACC__)
#define MESD_HD __host__ __device__ __forceinline__
#else
#define MESD_HD inline
#endif
#endif

struct Philox4x32State {
    uint32_t ctr[4]{};
    uint32_t key[2]{};
    uint32_t bank[4]{};
    uint32_t consumed = 4;
};

namespace detail {

MESD_HD void MulHiLo32(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) noexcept {
#if defined(__CUDA_ARCH__)
    hi = __umulhi(a, b);
    lo = a * b;
#else
    const uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    hi = static_cast<uint32_t>(prod >> 32);
    lo = static_cast<uint32_t>(prod & 0xFFFFFFFFULL);
#endif
}

MESD_HD void PhiloxRound(uint32_t ctr[4], const uint32_t key[2]) noexcept {
    constexpr uint32_t kPhiloxM0 = 0xD2511F53U;
    constexpr uint32_t kPhiloxM1 = 0xCD9E8D57U;

    uint32_t hi0 = 0, lo0 = 0, hi1 = 0, lo1 = 0;
    MulHiLo32(kPhiloxM0, ctr[0], hi0, lo0);
    MulHiLo32(kPhiloxM1, ctr[2], hi1, lo1);

    ctr[0] = hi1 ^ ctr[1] ^ key[0];
    ctr[1] = lo1;
    ctr[2] = hi0 ^ ctr[3] ^ key[1];
    ctr[3] = lo0;
}

} // namespace detail

class Philox4x32 {
public:
    static constexpr uint32_t kW0 = 0x9E3779B9U;
    static constexpr uint32_t kW1 = 0xBB67AE85U;

    MESD_HD static Philox4x32State MakeState(uint64_t seed,
                                             uint64_t step_counter,
                                             int32_t row_idx,
                                             uint32_t sub_idx = 0U) noexcept {
        Philox4x32State st{};
        st.ctr[0] = static_cast<uint32_t>(step_counter & 0xFFFFFFFFULL);
        st.ctr[1] = static_cast<uint32_t>(step_counter >> 32);
        st.ctr[2] = static_cast<uint32_t>(row_idx);
        st.ctr[3] = sub_idx;
        st.key[0] = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
        st.key[1] = static_cast<uint32_t>(seed >> 32);

        GenerateBlock(st);
        return st;
    }

    MESD_HD static float Uniform01(Philox4x32State& st) noexcept {
        if (st.consumed >= 4U) {
            st.ctr[3] += 1U;
            GenerateBlock(st);
        }
        const uint32_t bits = st.bank[st.consumed++];
        // Matches GPU PhiloxUniform01 in (0, 1) using 24 mantissa bits
        constexpr float kInv2Pow24 = 1.0f / 16777216.0f;
        return (static_cast<float>(bits >> 8) + 0.5f) * kInv2Pow24;
    }

private:
    MESD_HD static void GenerateBlock(Philox4x32State& st) noexcept {
        uint32_t tmp[4] = {st.ctr[0], st.ctr[1], st.ctr[2], st.ctr[3]};
        uint32_t rk[2]  = {st.key[0], st.key[1]};

        for (int r = 0; r < 10; ++r) {
            detail::PhiloxRound(tmp, rk);
            rk[0] += kW0;
            rk[1] += kW1;
        }
        for (int i = 0; i < 4; ++i) {
            st.bank[i] = tmp[i];
        }
        st.consumed = 0U;
    }
};

} // namespace mespdec
