// include/strata/core/xtx_fuse.hpp - STRATA_XTX_FUSE=<bits>: fewer GPU launches in a decode window and in the MTP draft step (HIP).
//
// Ported from routhjim/Strata (branch xtx-qwen4, MIT), written there for Qwen4-35B-A3B on an RX 7900 XTX.  Off by default (0): without the
// switch every path is the one it was.  Each bit is one fusion and is taken only where the tensors have the types and shapes it was written
// for; anything else keeps its own launches.  The matrix-vector bits use the row-per-wave kernels of rdna_mmvq.cu, so they also need
// rdna_q6k_enabled() (STRATA_HIP_FAST_DEC=1, STRATA_RDNA_Q6K=1 or STRATA_RDNA23=1).
//
//          1  the shared expert's gate row in the router's launch without all experts resident (with STRATA_LFUSE=1)
//          2  the shared expert reads the experts' q8_1 image of the same rows
//          4  the VRAM experts write their rows of the parts directly
//          8  the GDN qkv and z projections in one launch (both Q8_0, or both the same K-quant)
//         16  the shared expert's gate / up in one launch
//         32  every other Q8_0 projection on the row-per-wave kernel
//         64  the QSA q, k and v projections in one launch
//        128  the VRAM-hit plan and the doorbell in one launch
//        256  the router, the shared expert's gate row and its gate / up in one launch (with 2)
//        512  the draft layer's step: int8 hyper-connections, fewer launches (mtp.cpp)
//       1024  the GDN gates (alpha / beta) in the qkv + z launch (with 8, Q8_0 qkv / z)
//       2048  the indexer's key / query projections in the q + k + v launch (with 64)
//       4096  the router's top-8 and the all-resident plan in one launch
//       8192  the expert kernels compiled for at most 120 registers (iq_xtx_fused.cuh)
//      32768  the shared expert's SwiGLU and down projection inside the experts' launches (with 256)
//     131072  the norm + rotation of the keys, the queries and the indexer's queries in one launch (with 64 and 2048)
//     262144  the QSA gate and the q8_1 image of its rows in one launch
//    1048576  the combine inside the experts' down launch (with 32768)
//    2097152  the router's launch plans the layer as well (with 256 and 4096)
//    4194304  the hyper-connection read with its memory loads side by side (rdna_gr.cu)
//   33554432  the draft layer's input projections, norms and Q4_0 head on fused kernels (with 512)
//   67108864  4 rows a wave instead of 2 in 4194304's down launch
//  134217728  the indexer tail's snapshot inside 131072's launch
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
