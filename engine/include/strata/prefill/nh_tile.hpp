#pragma once
// STRATA_NH_TILE (192 / 256): the work-item arithmetic of native_h11p_kernel's tile groups, in one place for the kernel (moe_fused_iq.cu) and its host
// model (src/prefill/nh_tile_sim_test.cpp).  An expert with `tiles` tiles of kTileRows (64) rows is cut into groups of G consecutive tiles (G = 2: the pair
// kernel, 128 tokens; 3: 192; 4: 256); the last group of an expert may hold fewer tiles.  A group is one work item (times the weight-row blocks): it starts
// at the first tile of the group and covers min(64 G, rows left of the expert) rows.  The sum of one output element never depends on G (the K stages
// and the WMMA run in the same order for every column), so only this bookkeeping has to be right: every row of every expert in exactly one group.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_NHT_FN __host__ __device__ constexpr
#else
#define STRATA_NHT_FN constexpr
#endif
namespace strata::prefill::fused::nht {
STRATA_NHT_FN int groups(int tiles, int g) { return g == 2 ? ((tiles + 1) >> 1) : ((tiles + g - 1) / g); }   // groups of an expert with `tiles` tiles
STRATA_NHT_FN int first_tile(int ts_e, int g, int p, int groups_before) { return ts_e + g * (p - groups_before); }   // item p, `groups_before` groups of earlier experts
STRATA_NHT_FN int group_rows(int g, int tile_rows, int row0, int off_next) {   // rows of the group that starts at row0 in an expert that ends at off_next
    return g * tile_rows < off_next - row0 ? g * tile_rows : off_next - row0;
}
}  // namespace strata::prefill::fused::nht
#undef STRATA_NHT_FN
