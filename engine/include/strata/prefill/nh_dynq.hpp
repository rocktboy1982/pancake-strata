#pragma once
// STRATA_NH_DYNQ: the claim protocol of native_h11p_kernel's dynamic item queue, in one place for the kernel (moe_fused_iq.cu) and its host model
// (src/prefill/nh_dynq_sim_test.cpp).  A launch has a persistent grid of `grid` blocks and `nwork` items.  Block b starts with item b.  When it is
// done with an item it takes a ticket from the launch's claim counter (counter[0], zero at the start of a launch; a fetch-add returns the old
// value) and runs item ticket + grid; a block whose item is >= nwork leaves.  Every item below `grid` is a first item, every later one is
// claimed exactly once, so each of the nwork items runs once, in increasing order of claim.  On leaving, a block adds one to counter[1] (blocks
// finished): the one that saw grid - 1 zeroes both counters, so the next launch on the same slot starts from zero without a memset.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_NHQ_FN __host__ __device__ constexpr
#else
#define STRATA_NHQ_FN constexpr
#endif
namespace strata::prefill::fused::nhq {
STRATA_NHQ_FN int first_item(int block) { return block; }
STRATA_NHQ_FN int item_of_ticket(int ticket, int grid) { return ticket + grid; }
STRATA_NHQ_FN bool is_last_block(int finished_before, int grid) { return finished_before == grid - 1; }
}  // namespace strata::prefill::fused::nhq
#undef STRATA_NHQ_FN
