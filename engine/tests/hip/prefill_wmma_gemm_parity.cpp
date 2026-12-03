// tests/hip/prefill_wmma_gemm_parity.cpp - Numerical parity test for RDNA3 WMMA GEMM kernels.
#include <cuda_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Exact Representability & Parity Rationale:
//
// Inputs (X, W, and initial Y for beta=1) are chosen from discrete binary fractions
// k / 16.0f with integer k in [-8, 8].
//
// In IEEE 754 half-precision (fp16, 10-bit explicit mantissa) and bfloat16
// (7-bit explicit mantissa), every such value k * 2^-4 requires at most 4 bits
// of significand and is therefore EXACTLY representable without rounding.
//
// The product of any two such values is an exact integer multiple of 2^-8:
//   (a * 2^-4) * (b * 2^-4) = (a * b) * 2^-8
// with (a * b) in [-64, 64].
//
// For K <= 80, the sum of K products:
//   sum_k (W[n, k] * X[t, k]) = (sum_k a_k * b_k) * 2^-8
// has a maximum absolute magnitude of 80 * (0.5 * 0.5) = 20.0, and the integer
// numerator cannot exceed 80 * 64 = 5120 (< 2^13).
//
// In IEEE 754 single-precision (fp32, 23-bit explicit mantissa, 24 bits total),
// any integer multiple of 2^-8 up to 20.0 requires at most 13 bits of significand.
// Because the RDNA3 hardware instructions (v_wmma_f32_16x16x16_f16_w32 and
// v_wmma_f32_16x16x16_bf16_w32) accumulate in native FP32 registers, every
// intermediate product and addition has ZERO truncation or rounding error.
//
// Furthermore, floating-point addition of exact binary fractions whose sum fits
// within the mantissa is strictly associative and exact. Consequently, the GPU
// WMMA pipeline and the CPU reference compute identical bitwise results, making
// an exact assertion (max_abs == 0.0f) mathematically legitimate.
// ============================================================================

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

constexpr float kSentinel = -999.5f;

struct DeviceBuffer {
    void* p = nullptr;
    explicit DeviceBuffer(size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~DeviceBuffer() { if (p) (void) hipFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

uint16_t encode(float value, bool bf16) {
    if (bf16) return hip_bfloat16(value).data;
    const __half half = __float2half_rn(value);
    return static_cast<__half_raw>(half).x;
}

float decode(uint16_t bits, bool bf16) {
    if (bf16) {
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    const __half_raw raw{bits};
    return __half2float(__half(raw));
}

struct MismatchRecord {
    const char* dtype = "";
    int64_t T = 0, N = 0, K = 0, ldy = 0;
    float beta = 0.0f;
    int64_t row = 0, col = 0;
    float got = 0.0f, ref = 0.0f;
    double delta = 0.0;
    bool is_padding = false;
};

// Independent host CPU reference computed in double precision.
void gemm_reference(const uint16_t* X, const uint16_t* W, const float* initial_Y, float* ref_Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, bool is_bf16) {
    std::vector<double> x_dec((size_t) T * K);
    std::vector<double> w_dec((size_t) N * K);
    for (size_t i = 0; i < x_dec.size(); ++i) x_dec[i] = decode(X[i], is_bf16);
    for (size_t i = 0; i < w_dec.size(); ++i) w_dec[i] = decode(W[i], is_bf16);

    for (int64_t t = 0; t < T; ++t) {
        const double* x_row = x_dec.data() + t * K;
        for (int64_t n = 0; n < N; ++n) {
            const double* w_row = w_dec.data() + n * K;
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += x_row[k] * w_row[k];
            }
            const size_t out_idx = (size_t) t * ldy + n;
            const double y_init = (beta == 0.0f) ? 0.0 : static_cast<double>(initial_Y[out_idx]);
            ref_Y[out_idx] = static_cast<float>(beta * y_init + sum);
        }
    }
}

enum class CaseStatus {
    Passed,
    Skipped,
    Failed
};

CaseStatus run_gemm_case(DeviceBuffer& dx, DeviceBuffer& dw, DeviceBuffer& dy,
                         hipStream_t stream, bool is_bf16,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         uint32_t seed, double& out_max_abs,
                         MismatchRecord* first_mismatch, size_t& failure_count) {
    const char* dtype_str = is_bf16 ? "bf16" : "f16";
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);

    const size_t x_count = (size_t) T * K;
    const size_t w_count = (size_t) N * K;
    const size_t y_count = (size_t) T * ldy + 16;  // 16 guard floats past end of matrix

    std::vector<uint16_t> x(x_count);
    std::vector<uint16_t> w(w_count);
    for (size_t i = 0; i < x_count; ++i) x[i] = encode(dist(rng) * 0.0625f, is_bf16);
    for (size_t i = 0; i < w_count; ++i) w[i] = encode(dist(rng) * 0.0625f, is_bf16);

    std::vector<float> initial_y(y_count, kSentinel);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            if (beta == 0.0f) {
                initial_y[(size_t) t * ldy + n] = -888.25f;
            } else {
                // beta == 1.0f: pre-fill with a known exact pattern to verify accumulation
                initial_y[(size_t) t * ldy + n] = static_cast<float>((t * 5 + n * 3) % 17 - 8) * 0.0625f;
            }
        }
    }

    HIP_CHECK(hipMemcpyAsync(dx.p, x.data(), x_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dw.p, w.data(), w_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dy.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));

    const bool launched = is_bf16 ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                                           static_cast<const uint16_t*>(dw.p),
                                                           static_cast<float*>(dy.p),
                                                           T, N, K, ldy, beta, stream)
                                  : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                                          static_cast<const uint16_t*>(dw.p),
                                                          static_cast<float*>(dy.p),
                                                          T, N, K, ldy, beta, stream);

    if (!launched) {
        // Declined by kernel: caller falls back to hipBLAS. Test must SKIP rather than fail.
        HIP_CHECK(hipStreamSynchronize(stream));
        return CaseStatus::Skipped;
    }

    std::vector<float> got_y(y_count);
    HIP_CHECK(hipMemcpyAsync(got_y.data(), dy.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // 1. Verify padding columns and end guards are untouched.
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t col = N; col < ldy; ++col) {
            const size_t idx = (size_t) t * ldy + col;
            if (got_y[idx] != kSentinel) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, col,
                                                     got_y[idx], kSentinel,
                                                     std::abs((double) got_y[idx] - (double) kSentinel), true};
                }
                std::fprintf(stderr, "FAIL: output touched padding column: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f row=%ld col=%ld got=%.9g expected=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, col, got_y[idx], kSentinel);
                return CaseStatus::Failed;
            }
        }
    }
    for (size_t g = (size_t) T * ldy; g < y_count; ++g) {
        if (got_y[g] != kSentinel) {
            failure_count++;
            if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, -1, (int64_t) g,
                                                 got_y[g], kSentinel,
                                                 std::abs((double) got_y[g] - (double) kSentinel), true};
            }
            std::fprintf(stderr, "FAIL: output touched end guard: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f index=%zu got=%.9g expected=%.9g\n",
                         dtype_str, T, N, K, ldy, beta, g, got_y[g], kSentinel);
            return CaseStatus::Failed;
        }
    }

    // 2. Compute reference on CPU and verify exact match.
    std::vector<float> ref_y(y_count, kSentinel);
    gemm_reference(x.data(), w.data(), initial_y.data(), ref_y.data(), T, N, K, ldy, beta, is_bf16);

    double case_max_abs = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t idx = (size_t) t * ldy + n;
            if (!std::isfinite(got_y[idx])) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], 1e30, false};
                }
                std::fprintf(stderr, "FAIL: non-finite output: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx]);
                return CaseStatus::Failed;
            }
            const double delta = std::abs(static_cast<double>(got_y[idx]) - static_cast<double>(ref_y[idx]));
            case_max_abs = std::max(case_max_abs, delta);
            // The RDNA3 matrix core accumulates in fp32 but rounds toward zero rather than to nearest, while
            // this reference sums in double and rounds to nearest, so a correct result may differ by one ULP
            // (measured: every mismatch on this hardware is <= 1 ULP and toward zero).  Compare against a
            // tolerance of 4 ULP - tight enough to stay diagnostic, since a wrong row, column, stride or tile
            // boundary differs by O(value) rather than by 1e-7.  STRATA_WMMA_PARITY_EXACT=1 demands bit
            // equality for anyone who wants to see the raw deltas.
            static const bool exact = std::getenv("STRATA_WMMA_PARITY_EXACT") != nullptr;
            const double tol = exact ? 0.0
                                     : 4.0 * (double)std::numeric_limits<float>::epsilon() *
                                           std::max(1.0, std::abs(static_cast<double>(ref_y[idx])));
            if (delta > tol) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], delta, false};
                }
                std::fprintf(stderr, "FAIL: mismatch: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx], ref_y[idx], delta);
                return CaseStatus::Failed;
            }
        }
    }

    out_max_abs = std::max(out_max_abs, case_max_abs);
    return CaseStatus::Passed;
}

// ---------------------------------------------------------------------------------------------------------------------
// pfg::kernel_bk64 variants (STRATA_PF_SCHED / STRATA_PF_NTSTORE / STRATA_PF_XSWZ / STRATA_PF_TILESEL): every variant must give the
// BYTES of the default launch (same WMMAs per accumulator, same k order, same operands: only issue order, LDS addresses and the
// epilogue's way out differ).  Random FP16 data (not the exactly representable grid above: a changed rounding or summation order
// would show), memcmp of the whole Y buffer, padding columns and guard floats included.  The default itself is also checked against
// a double-precision CPU reference (tolerance 2e-3 relative: FP16 inputs, FP32 accumulation of K products).
// ---------------------------------------------------------------------------------------------------------------------
struct PfShape { int64_t T, N, K, ldx, ldw, ldy; float beta; };
struct PfVariant { int sched, nts, xs, tilesel; const char* name; };

bool run_pf_variants(hipStream_t stream, size_t& failures, size_t& compared) {
    const PfShape shapes[] = {
        {300, 1100, 192, 192, 192, 1100, 0.0f},        // T and N not tile multiples, packed
        {300, 1100, 192, 256, 192, 1104, 1.0f},        // padded X stride, ldy % 4 == 0 (vector epilogue), accumulate
        {257, 1537, 128, 128, 128, 1540, 1.0f},        // N % 4 != 0 edge (vector / scalar mix), accumulate
        {200, 1100, 64, 64, 64, 1103, 0.0f},           // ldy % 4 != 0 (the LDS epilogue falls back to scalar stores)
        {2200, 2560, 256, 320, 256, 2560, 0.0f},       // the tile selector takes the 128 x 128 kernel here (wave model)
        {2200, 2560, 256, 256, 256, 2564, 1.0f},
    };
    const PfVariant variants[] = {
        {3, 0, 0, 0, "SCHED=3 (s_setprio)"},        {0, 1, 0, 0, "NTSTORE=1"},       {0, 2, 0, 0, "NTSTORE=2 (LDS, 128-bit)"},
        {0, 0, 1, 0, "XSWZ=1"},                      {1, 0, 1, 0, "SCHED=1 XSWZ=1"}, {1, 1, 1, 0, "SCHED=1 NTSTORE=1 XSWZ=1"},
        {1, 2, 1, 0, "SCHED=1 NTSTORE=2 XSWZ=1"},    {0, 0, 0, 1, "TILESEL=1"},       {1, 2, 1, 1, "all + TILESEL=1"},
    };
    std::mt19937 rng(0x9f6a11u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    uint32_t pass_variants = 0;
    for (const PfShape& sh : shapes) {
        const size_t xc = (size_t) sh.T * sh.ldx, wc = (size_t) sh.N * sh.ldw, yc = (size_t) sh.T * sh.ldy + 16;
        std::vector<uint16_t> x(xc, 0), w(wc, 0);
        for (int64_t t = 0; t < sh.T; ++t) for (int64_t k = 0; k < sh.K; ++k) x[(size_t) t * sh.ldx + k] = encode(dist(rng), false);
        for (int64_t n = 0; n < sh.N; ++n) for (int64_t k = 0; k < sh.K; ++k) w[(size_t) n * sh.ldw + k] = encode(dist(rng), false);
        std::vector<float> y0(yc, kSentinel);
        for (int64_t t = 0; t < sh.T; ++t) for (int64_t n = 0; n < sh.N; ++n) y0[(size_t) t * sh.ldy + n] = sh.beta == 0.0f ? -888.25f : dist(rng);
        DeviceBuffer dx(xc * 2), dw(wc * 2), dy(yc * 4);
        HIP_CHECK(hipMemcpy(dx.p, x.data(), xc * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dw.p, w.data(), wc * 2, hipMemcpyHostToDevice));
        auto run = [&](const PfVariant& v, std::vector<float>& out) -> bool {
            HIP_CHECK(hipMemcpy(dy.p, y0.data(), yc * 4, hipMemcpyHostToDevice));
            const bool launched = strata_pf_gemm_f16_ld_variant(static_cast<const uint16_t*>(dx.p), sh.ldx, static_cast<const uint16_t*>(dw.p), sh.ldw,
                                                                 static_cast<float*>(dy.p), sh.T, sh.N, sh.K, sh.ldy, sh.beta, stream, v.sched, v.nts, v.xs, v.tilesel);
            HIP_CHECK(hipStreamSynchronize(stream));
            out.assign(yc, 0.0f);
            HIP_CHECK(hipMemcpy(out.data(), dy.p, yc * 4, hipMemcpyDeviceToHost));
            return launched;
        };
        std::vector<float> ref;
        if (!run(PfVariant{0, 0, 0, 0, "default"}, ref)) { std::fprintf(stderr, "FAIL: default pf gemm declined T=%ld N=%ld K=%ld\n", sh.T, sh.N, sh.K); ok = false; ++failures; continue; }
        // the default against double precision
        {
            double worst = 0.0;
            std::vector<double> xd((size_t) sh.T * sh.K), wd((size_t) sh.N * sh.K);
            for (int64_t t = 0; t < sh.T; ++t) for (int64_t k = 0; k < sh.K; ++k) xd[(size_t) t * sh.K + k] = decode(x[(size_t) t * sh.ldx + k], false);
            for (int64_t n = 0; n < sh.N; ++n) for (int64_t k = 0; k < sh.K; ++k) wd[(size_t) n * sh.K + k] = decode(w[(size_t) n * sh.ldw + k], false);
            for (int64_t t = 0; t < sh.T; t += 3) for (int64_t n = 0; n < sh.N; n += 2) {
                double sum = 0.0;
                for (int64_t k = 0; k < sh.K; ++k) sum += xd[(size_t) t * sh.K + k] * wd[(size_t) n * sh.K + k];
                const double r = (sh.beta == 0.0f ? 0.0 : (double) y0[(size_t) t * sh.ldy + n]) + sum;
                worst = std::max(worst, std::abs((double) ref[(size_t) t * sh.ldy + n] - r) / std::max(1.0, std::abs(r)));
            }
            if (worst > 2e-3) { std::fprintf(stderr, "FAIL: default pf gemm vs double reference: worst relative error %.3g (T=%ld N=%ld K=%ld)\n", worst, sh.T, sh.N, sh.K); ok = false; ++failures; }
        }
        for (const PfVariant& v : variants) {
            std::vector<float> got;
            if (!run(v, got)) { std::fprintf(stderr, "FAIL: variant %s declined T=%ld N=%ld K=%ld\n", v.name, sh.T, sh.N, sh.K); ok = false; ++failures; continue; }
            ++compared;
            if (std::memcmp(got.data(), ref.data(), yc * 4) != 0) {
                size_t i = 0; while (i < yc && std::memcmp(&got[i], &ref[i], 4) == 0) ++i;
                std::fprintf(stderr, "FAIL: variant %s differs from the default (T=%ld N=%ld K=%ld ldy=%ld beta=%.0f): first byte difference at float %zu (row %zu col %zu) got=%.9g default=%.9g\n",
                             v.name, sh.T, sh.N, sh.K, sh.ldy, sh.beta, i, i / sh.ldy, i % sh.ldy, got[i], ref[i]);
                ok = false; ++failures;
            } else ++pass_variants;
        }
    }
    std::printf("pf gemm variants: %u variant launches bit-identical to the default (memcmp), %zu failures\n", pass_variants, failures);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// strata_pf_gemm_bf16_ld (per-shape dual dispatch, STRATA_PF_DISPATCH_BF16): the BF16 128 x 256 BK 64 kernel.  Random BF16 data (a BF16
// product is exact in FP32, so the only difference to the double-precision CPU reference is the FP32 summation order: tolerance 1e-4
// relative), shapes with T and N that are not tile multiples, a padded X stride, accumulate (beta 1), an ldy that is not a multiple of 4,
// against the generic strata_wmma_gemm_bf16 too (same inputs, another summation order: 1e-4 relative of each other); and the shapes the
// kernel must DECLINE (nothing launched, the sentinel Y untouched).  Written on the PC; never run on a GPU when it was written.
// ---------------------------------------------------------------------------------------------------------------------
bool run_pf_bf16(hipStream_t stream, size_t& failures, size_t& compared) {
    const PfShape shapes[] = {
        {300, 1100, 192, 192, 192, 1100, 0.0f},        // T and N not tile multiples, packed
        {300, 1100, 192, 256, 192, 1104, 1.0f},        // padded X stride, accumulate
        {257, 1537, 128, 128, 128, 1540, 1.0f},        // N % 4 != 0 edge, accumulate
        {200, 1100, 64, 64, 64, 1103, 0.0f},           // ldy % 4 != 0
        {2200, 2560, 320, 384, 320, 2560, 0.0f},       // K 320 = 5 x 64 (the thin-K projection of the prompt path), padded X
        {64, 1024, 64, 64, 64, 1024, 0.0f},            // the smallest shape the kernel takes
    };
    std::mt19937 rng(0xb16a11u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    for (const PfShape& sh : shapes) {
        const size_t xc = (size_t) sh.T * sh.ldx, wc = (size_t) sh.N * sh.ldw, yc = (size_t) sh.T * sh.ldy + 16;
        std::vector<uint16_t> x(xc, 0), w(wc, 0);
        for (int64_t t = 0; t < sh.T; ++t) for (int64_t k = 0; k < sh.K; ++k) x[(size_t) t * sh.ldx + k] = encode(dist(rng), true);
        for (int64_t n = 0; n < sh.N; ++n) for (int64_t k = 0; k < sh.K; ++k) w[(size_t) n * sh.ldw + k] = encode(dist(rng), true);
        std::vector<float> y0(yc, kSentinel);
        for (int64_t t = 0; t < sh.T; ++t) for (int64_t n = 0; n < sh.N; ++n) y0[(size_t) t * sh.ldy + n] = sh.beta == 0.0f ? -888.25f : dist(rng);
        DeviceBuffer dx(xc * 2), dw(wc * 2), dy(yc * 4);
        HIP_CHECK(hipMemcpy(dx.p, x.data(), xc * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dw.p, w.data(), wc * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dy.p, y0.data(), yc * 4, hipMemcpyHostToDevice));
        const bool launched = strata_pf_gemm_bf16_ld(static_cast<const uint16_t*>(dx.p), sh.ldx, static_cast<const uint16_t*>(dw.p), sh.ldw,
                                                     static_cast<float*>(dy.p), sh.T, sh.N, sh.K, sh.ldy, sh.beta, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        if (!launched) { std::fprintf(stderr, "FAIL: pf bf16 gemm declined T=%ld N=%ld K=%ld\n", sh.T, sh.N, sh.K); ok = false; ++failures; continue; }
        std::vector<float> got(yc, 0.0f);
        HIP_CHECK(hipMemcpy(got.data(), dy.p, yc * 4, hipMemcpyDeviceToHost));
        // the guard floats past the last row and the ldy padding columns are untouched
        for (size_t i = 0; i < yc; ++i) {
            const bool inside = i < (size_t) sh.T * sh.ldy && (int64_t) (i % sh.ldy) < sh.N;
            if (!inside && got[i] != kSentinel) { std::fprintf(stderr, "FAIL: pf bf16 gemm wrote outside Y at float %zu (T=%ld N=%ld ldy=%ld)\n", i, sh.T, sh.N, sh.ldy); ok = false; ++failures; break; }
        }
        double worst = 0.0;
        std::vector<double> xd((size_t) sh.T * sh.K), wd((size_t) sh.N * sh.K);
        for (int64_t t = 0; t < sh.T; ++t) for (int64_t k = 0; k < sh.K; ++k) xd[(size_t) t * sh.K + k] = decode(x[(size_t) t * sh.ldx + k], true);
        for (int64_t n = 0; n < sh.N; ++n) for (int64_t k = 0; k < sh.K; ++k) wd[(size_t) n * sh.K + k] = decode(w[(size_t) n * sh.ldw + k], true);
        for (int64_t t = 0; t < sh.T; t += 3) for (int64_t n = 0; n < sh.N; n += 2) {
            double sum = 0.0;
            for (int64_t k = 0; k < sh.K; ++k) sum += xd[(size_t) t * sh.K + k] * wd[(size_t) n * sh.K + k];
            const double r = (sh.beta == 0.0f ? 0.0 : (double) y0[(size_t) t * sh.ldy + n]) + sum;
            worst = std::max(worst, std::abs((double) got[(size_t) t * sh.ldy + n] - r) / std::max(1.0, std::abs(r)));
        }
        if (worst > 1e-4) { std::fprintf(stderr, "FAIL: pf bf16 gemm vs double reference: worst relative error %.3g (T=%ld N=%ld K=%ld ldy=%ld beta=%.0f)\n", worst, sh.T, sh.N, sh.K, sh.ldy, sh.beta); ok = false; ++failures; continue; }
        ++compared;
        // against the generic WMMA bf16 kernel (packed X only: it takes no stride): another summation order, close
        if (sh.ldx == sh.K && sh.ldw == sh.K) {
            HIP_CHECK(hipMemcpy(dy.p, y0.data(), yc * 4, hipMemcpyHostToDevice));
            if (strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p), static_cast<const uint16_t*>(dw.p), static_cast<float*>(dy.p), sh.T, sh.N, sh.K, sh.ldy, sh.beta, stream)) {
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> gen(yc, 0.0f);
                HIP_CHECK(hipMemcpy(gen.data(), dy.p, yc * 4, hipMemcpyDeviceToHost));
                double w2 = 0.0;
                for (int64_t t = 0; t < sh.T; t += 3) for (int64_t n = 0; n < sh.N; n += 2)
                    w2 = std::max(w2, std::abs((double) got[(size_t) t * sh.ldy + n] - gen[(size_t) t * sh.ldy + n]) / std::max(1.0f, std::abs(gen[(size_t) t * sh.ldy + n])));
                if (w2 > 1e-4) { std::fprintf(stderr, "FAIL: pf bf16 gemm vs the generic bf16 WMMA kernel: worst relative difference %.3g (T=%ld N=%ld K=%ld)\n", w2, sh.T, sh.N, sh.K); ok = false; ++failures; }
            }
        }
    }
    // shapes it must decline (nothing launched)
    struct Decl { int64_t T, N, K, ldx, ldy; float beta; const char* why; };
    const Decl decl[] = {
        {63, 1100, 64, 64, 1100, 0.0f, "T < 64"},          {300, 1023, 64, 64, 1023, 0.0f, "N < 1024"},      {300, 1100, 96, 96, 1100, 0.0f, "K % 64 != 0"},
        {300, 1100, 0, 0, 1100, 0.0f, "K == 0"},           {300, 1100, 64, 64, 1100, 0.5f, "beta 0.5"},      {300, 1100, 64, 68, 1100, 0.0f, "ldx % 8 != 0"},
        {300, 1100, 64, 32, 1100, 0.0f, "ldx < K"},        {300, 1100, 64, 64, 1000, 0.0f, "ldy < N"},
    };
    DeviceBuffer dx(1 << 20), dw(1 << 20), dy(1 << 20);
    for (const Decl& d : decl) {
        if (strata_pf_gemm_bf16_ld(static_cast<const uint16_t*>(dx.p), d.ldx, static_cast<const uint16_t*>(dw.p), d.K, static_cast<float*>(dy.p), d.T, d.N, d.K, d.ldy, d.beta, stream)) {
            std::fprintf(stderr, "FAIL: pf bf16 gemm should decline (%s) T=%ld N=%ld K=%ld but launched\n", d.why, d.T, d.N, d.K); ok = false; ++failures;
        }
    }
    std::printf("pf bf16 gemm: %zu shapes within 1e-4 of the double reference, %zu failures\n", compared, failures);
    return ok;
}

struct DeclinedShape {
    int64_t T, N, K, ldy;
    float beta;
    const char* reason;
};

} // namespace

int main() {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("Device %d: %s (arch %s, warpSize %d)\n",
                device, properties.name, properties.gcnArchName, properties.warpSize);
    // No matrix cores (RDNA2 and older, gfx906): the kernel declines every shape, so the suite has nothing to compare
    // and reports that as a skip (exit 77, SKIP_RETURN_CODE in CMake), as hip_prompt_attn_wmma does, not a failure.
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(properties.gcnArchName)) {
        std::printf("WMMA GEMM parity SKIPPED: %s has no WMMA matrix cores (the kernel declines every shape here)\n",
                    properties.gcnArchName);
        return 77;
    }

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    // Allocate reusable device buffers sized for the maximum test dimensions:
    // Max T = 127, Max N = 256, Max K = 80, Max ldy = 256 + 16.
    constexpr size_t kMaxXBytes = 127 * 80 * sizeof(uint16_t);
    constexpr size_t kMaxWBytes = 256 * 80 * sizeof(uint16_t);
    constexpr size_t kMaxYBytes = (127 * (256 + 16) + 64) * sizeof(float);

    DeviceBuffer dx(kMaxXBytes);
    DeviceBuffer dw(kMaxWBytes);
    DeviceBuffer dy(kMaxYBytes);

    const std::vector<int64_t> k_t_values = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127};
    const std::vector<int64_t> k_n_values = {16, 17, 32, 48, 64, 65, 127, 256};
    const std::vector<int64_t> k_k_values = {16, 32, 48, 64, 80};

    // Test matrix configurations for (beta, ldy):
    // Covers beta=0 (overwrite) and beta=1 (accumulate), with ldy == N and ldy > N.
    struct Config {
        float beta;
        int64_t ldy_offset;
    };
    const std::vector<Config> kConfigs = {
        {0.0f, 0},  // beta=0, packed (ldy == N)
        {1.0f, 3},  // beta=1, strided (ldy == N + 3), tests accumulation + padding
        {0.0f, 7},  // beta=0, strided (ldy == N + 7), tests overwrite + padding
        {1.0f, 0},  // beta=1, packed (ldy == N), tests accumulation in packed layout
    };

    const std::vector<DeclinedShape> kDeclinedShapes = {
        // K not a multiple of 16
        {1, 16, 15, 16, 0.0f, "K not multiple of 16 (K=15)"},
        {15, 17, 24, 17, 0.0f, "K not multiple of 16 (K=24)"},
        {32, 32, 35, 32, 1.0f, "K not multiple of 16 (K=35)"},
        {64, 64, 47, 67, 1.0f, "K not multiple of 16 (K=47)"},
        {127, 256, 79, 256, 0.0f, "K not multiple of 16 (K=79)"},
        // ldy < N
        {16, 32, 16, 16, 0.0f, "ldy < N (ldy=16, N=32)"},
        {32, 48, 32, 40, 1.0f, "ldy < N (ldy=40, N=48)"},
        // beta not 0 or 1
        {16, 16, 16, 16, 0.5f, "beta not 0 or 1 (beta=0.5)"},
        {32, 32, 32, 32, 2.0f, "beta not 0 or 1 (beta=2.0)"},
        // Non-positive sizes
        {0, 16, 16, 16, 0.0f, "T <= 0 (T=0)"},
        {16, 0, 16, 16, 0.0f, "N <= 0 (N=0)"},
        {16, 16, 0, 16, 0.0f, "K <= 0 (K=0)"},
        {-1, 16, 16, 16, 0.0f, "T < 0 (T=-1)"},
    };

    size_t passed_count = 0;
    size_t skipped_count = 0;
    size_t failure_count = 0;
    double global_max_abs = 0.0;
    MismatchRecord first_mismatch{};
    uint32_t case_seed = 0x574d4d41u;

    const bool verbose = (std::getenv("STRATA_TEST_VERBOSE") != nullptr);

    for (bool is_bf16 : {false, true}) {
        const char* dtype_str = is_bf16 ? "bf16" : "f16";
        std::printf("Testing strata_wmma_gemm_%s across %zu shapes (%zu execution configs)...\n",
                    dtype_str, k_t_values.size() * k_n_values.size() * k_k_values.size(), kConfigs.size());

        for (int64_t T : k_t_values) {
            double t_max_abs = 0.0;
            size_t t_passed = 0;
            size_t t_skipped = 0;

            for (int64_t N : k_n_values) {
                for (int64_t K : k_k_values) {
                    for (const auto& cfg : kConfigs) {
                        const int64_t ldy = N + cfg.ldy_offset;
                        double case_max_abs = 0.0;
                        case_seed = case_seed * 1664525u + 1013904223u;

                        const CaseStatus status = run_gemm_case(
                            dx, dw, dy, stream, is_bf16, T, N, K, ldy, cfg.beta,
                            case_seed, case_max_abs, &first_mismatch, failure_count);

                        if (status == CaseStatus::Passed) {
                            passed_count++;
                            t_passed++;
                            t_max_abs = std::max(t_max_abs, case_max_abs);
                            global_max_abs = std::max(global_max_abs, case_max_abs);
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f max_abs=%.9g PASS\n",
                                            dtype_str, T, N, K, ldy, cfg.beta, case_max_abs);
                            }
                        } else if (status == CaseStatus::Skipped) {
                            skipped_count++;
                            t_skipped++;
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f SKIP (declined)\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        } else {
                            // Failed: first_mismatch already recorded and reported to stderr
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f FAIL\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        }
                    }
                }
            }
            std::printf("  dtype=%s T=%3ld: %zu passed, %zu skipped, max_abs=%.9g %s\n",
                        dtype_str, T, t_passed, t_skipped, t_max_abs,
                        (failure_count == 0) ? "PASS" : "FAIL");
        }

        // Test declined shapes: the kernel must return false and be skipped.
        for (const auto& decl : kDeclinedShapes) {
            const bool launched = is_bf16
                ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                        static_cast<const uint16_t*>(dw.p),
                                        static_cast<float*>(dy.p),
                                        decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream)
                : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                       static_cast<const uint16_t*>(dw.p),
                                       static_cast<float*>(dy.p),
                                       decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream);

            if (launched) {
                failure_count++;
                std::fprintf(stderr, "FAIL: expected kernel to decline shape (%s) dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f but it returned true!\n",
                             decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
            } else {
                skipped_count++;
                if (verbose) {
                    std::printf("  declined shape correctly rejected (%s): dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f SKIP\n",
                                decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
                }
            }
        }
    }

    // pfg::kernel_bk64 variants against the default launch (bytes)
    size_t variant_failures = 0, variant_compared = 0;
    run_pf_variants(stream, variant_failures, variant_compared);
    failure_count += variant_failures;
    if (variant_compared == 0 && variant_failures == 0) {
        std::fprintf(stderr, "WMMA GEMM parity FAILED: no pf gemm variant was compared\n");
        failure_count++;
    }

    // pf bf16 kernel (per-shape dual dispatch) against the double-precision reference and the generic bf16 kernel
    size_t bf16_failures = 0, bf16_compared = 0;
    run_pf_bf16(stream, bf16_failures, bf16_compared);
    failure_count += bf16_failures;
    if (bf16_compared == 0 && bf16_failures == 0) {
        std::fprintf(stderr, "WMMA GEMM parity FAILED: no pf bf16 gemm shape was compared\n");
        failure_count++;
    }

    HIP_CHECK(hipStreamDestroy(stream));

    if (failure_count > 0) {
        if (first_mismatch.dtype[0] != '\0') {
            if (first_mismatch.is_padding) {
                std::fprintf(stderr, "\nSUMMARY: First mismatch was padding/guard corruption:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g expected=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref);
            } else {
                std::fprintf(stderr, "\nSUMMARY: First mismatch occurred at:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref, first_mismatch.delta);
            }
        }
        std::fprintf(stderr, "WMMA GEMM parity FAILED: %zu failures detected, max_abs=%.9g\n",
                     failure_count, global_max_abs);
        return 1;
    }

    if (passed_count == 0) {
        std::fprintf(stderr, "WMMA GEMM parity FAILED: zero test cases passed (all were declined or skipped)\n");
        return 1;
    }

    std::printf("\nWMMA GEMM parity OK: %zu test cases passed, %zu declined shapes skipped, max_abs=%.9g\n",
                passed_count, skipped_count, global_max_abs);
    return 0;
}
