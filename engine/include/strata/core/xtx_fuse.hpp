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

/// How the engine is set up, as far as the bits depend on it.
struct XtxFuseSetup {
    bool mmvq = false;        ///< rdna_q6k_enabled(): the row-per-wave matrix kernels
    bool gr = false;          ///< rdna_gr_enabled(): the RDNA3 hyper-connection read
    bool lfuse = false;       ///< STRATA_LFUSE=1
    bool sh_stream = false;   ///< STRATA_SH_STREAM=1: the shared expert runs on a branch of the window
    int side_mixer = 0;       ///< STRATA_SIDE_MIXER: 1 = the mixers' gates and the indexer on a branch, 2 = projections too
};

/// The bits of `b` that can still run.  A branch and a joined launch want the same programs, and the branch goes first.  verify.cpp and
/// mtp.cpp test the same things where they launch; this is for the start-up line.  (Bits 4 and 128 also need
/// STRATA_VERIFY_DEVICE_HITS=1, and bits 4096, 32768, 1048576 and 2097152 every expert in VRAM; that can change while the server runs.)
constexpr long xtx_fuse_left(long b, const XtxFuseSetup& s) {
    if (s.side_mixer >= 2) b &= ~(8L | 64L);
    if (s.side_mixer >= 1) b &= ~(1024L | 2048L);
    if (s.sh_stream) b &= ~(2L | 256L);
    if (!s.lfuse) b &= ~(1L | 256L);
    if (!s.mmvq) b &= ~(8L | 16L | 32L | 64L | 256L);
    if (!s.gr) b &= ~(512L | 4194304L);
    // a bit goes with the one it builds on
    if ((b & 8) == 0) b &= ~1024L;
    if ((b & 64) == 0) b &= ~2048L;
    if ((b & 2048) == 0) b &= ~131072L;
    if ((b & 131072) == 0) b &= ~134217728L;
    if ((b & 2) == 0) b &= ~256L;
    if ((b & 256) == 0) b &= ~(32768L | 2097152L);
    if ((b & 4096) == 0) b &= ~2097152L;
    if ((b & 32768) == 0) b &= ~1048576L;
    if ((b & 512) == 0) b &= ~33554432L;
    if ((b & 4194304) == 0) b &= ~67108864L;
    return b;
}
static_assert(xtx_fuse_left(7782399, {true, true, true, false, 0}) == 7782399);    // nothing on branches: the author's set as it is
static_assert(xtx_fuse_left(7782399, {true, true, true, true, 2}) == 4469429);     // both branches on
static_assert(xtx_fuse_left(7782399, {true, true, true, true, 0}) == 4603645);     // only the shared expert on a branch
static_assert(xtx_fuse_left(1048576, {true, true, true, false, 0}) == 0);          // a bit alone, without the ones it builds on

}  // namespace strata::core
