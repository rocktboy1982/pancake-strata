// hl_h2h_pfg_stubs.cpp - the three symbols wmma_gemm.cu references outside itself (strata/kernels/hip_unsloth_wmma.hpp declares them; the engine
// implements them in src/kernels/hip/hip_unsloth_wmma.cu).  hl_h2h links wmma_gemm.cu WITHOUT the engine, so these answer "no": on gfx11 (the only card
// this harness is built for) wmma_gemm.cu never takes the branches that call them (strata_wmma_gfx11_device() is true there).
// Build (stage hlh2h / dmh2h): hipcc ... -DH2H_WITH_PFG hl_h2h.cpp wmma_gemm.o hl_h2h_pfg_stubs.o -lhipblas -lhipblaslt -lrocblas
#include <cstdint>

namespace strata::kernels::hip_unsloth {
bool hip_wmma_device_available() { return false; }
bool hip_unsloth_wmma_gemm_f16(const uint16_t*, int64_t, const uint16_t*, int64_t, float*, int64_t, int64_t, int64_t, int64_t, float, void*) { return false; }
bool hip_unsloth_wmma_gemm_bf16(const uint16_t*, int64_t, const uint16_t*, int64_t, float*, int64_t, int64_t, int64_t, int64_t, float, void*) { return false; }
}  // namespace strata::kernels::hip_unsloth
