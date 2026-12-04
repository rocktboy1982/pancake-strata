#pragma once
// STRATA_RDNA_UNR (default off): the unroll count of the K loop of the RDNA dense decode GEMVs in rdna_mmvq.cu (rdna_q6k_kernel, rdna_kq_kernel).
// The tree's own counts are rdna_unr_default (5 for 1..2 columns, 3 for 3..4, 2 for 5..8, 1 above, IQ3_S always 2); STRATA_RDNA_UNR=1 / 2 / 4 / 8 runs
// every launch of up to 8 columns with that count instead.  Exact (E0): the loop is `acc[c] = fmaf(..., acc[c])` over the super-blocks of a row, one
// chain a column, and `#pragma unroll N` copies the body without reordering the chain, so every output is bitwise the one of the default count
// (ctest rdna_unr_parity compares the bytes on the card).  What can change is how many weight loads are in flight before the first FMA waits for one
// (latency, not bandwidth: the small dense GEMVs reach about 190 GB/s, TEST_LEDGER T-2061).  This header is the table, so the host test can check it.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_UNR_FN __host__ __device__ constexpr
#else
#define STRATA_UNR_FN constexpr
#endif
namespace strata::kernels {
// the count the kernels had before the switch: fmt = the ggml type (21 = IQ3_S; 12, 13, 23 and 14 = Q6_K take the column rule)
STRATA_UNR_FN int rdna_unr_default(int fmt, int nc) { return fmt == 21 ? 2 : (nc <= 2 ? 5 : nc <= 4 ? 3 : nc <= 8 ? 2 : 1); }
STRATA_UNR_FN bool rdna_unr_valid(int n) { return n == 1 || n == 2 || n == 4 || n == 8; }
// the count a launch of `nc` columns uses when the switch holds `ovr` (0 = off); more than 8 columns keep the default.  8 with 7 or 8 columns is taken
// as 4: those instances spilled on ROCm SDK 10.2 (Q4_K x 8 columns 14 spills, Q5_K x 7 / 8 columns 3 / 33; 256 VGPRs) and are not built
STRATA_UNR_FN int rdna_unr_pick(int fmt, int nc, int ovr) { return !rdna_unr_valid(ovr) || nc > 8 ? rdna_unr_default(fmt, nc) : (ovr == 8 && nc >= 7 ? 4 : ovr); }
// test hook (tests: rdna_unr_parity): replaces STRATA_RDNA_UNR for the whole process; -1 = the environment again; a no-op where the kernels are not built
void rdna_unr_test_override(int ovr);
}  // namespace strata::kernels
#undef STRATA_UNR_FN
