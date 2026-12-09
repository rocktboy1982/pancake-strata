// include/strata/core/xtx_fuse.hpp - STRATA_XTX_FUSE=<bits>: fewer GPU launches in a decode window and in the MTP draft step (HIP).
//
// Ported from routhjim/Strata (branch xtx-qwen4, MIT), written there for Qwen4-35B-A3B on an RX 7900 XTX.  Off by default (0): without the
// switch every path is the one it was.  Each bit is one fusion and is taken only where the tensors have the types and shapes it was written
// for; anything else keeps its own launches.  The matrix-vector bits use the row-per-wave kernels of rdna_mmvq.cu, so they also need
// rdna_q6k_enabled() (STRATA_HIP_FAST_DEC=1, STRATA_RDNA_Q6K=1 or STRATA_RDNA23=1).
//
//          2  the shared expert reads the experts' q8_1 image of the same rows
//          8  the GDN qkv and z projections in one launch (both Q8_0)
//         16  the shared expert's gate / up in one launch
//         32  every other Q8_0 projection on the row-per-wave kernel
//         64  the QSA q, k and v projections in one launch
#pragma once

#include <cstdlib>

namespace strata::core {

inline long xtx_fuse() {
#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
    static const long v = [] { const char* e = std::getenv("STRATA_XTX_FUSE"); return e != nullptr ? std::strtol(e, nullptr, 0) : 0L; }();
    return v;
#else
    return 0;
#endif
}

}  // namespace strata::core
