Fragment for the coordinator (branch tx-q3k, off origin/q20-r2 5e1541b0d). Not a doc; the coordinator merges it into MOD_PLAN.md / TEST_LEDGER.md / LEADS.md.

PLAN row: Q3_K wave32 decode GEMV, five items, all default off (owner 2026-12-04 "yes do all 5 start coding").
  STRATA_RDNA_Q3K = 1 (fast order, unchanged kernel) | exact (generic summation order reproduced)
  STRATA_RDNA_Q3K_REPACK=1 (aligned 112-byte second copy), _HOIST=1 (scales from three words), _FUSE=1 (shared expert gate+up in one launch).
LEDGER rows to take ids for (all OFFLINE, no GPU run):
  - host test rdna_q3k_decode_test part 2 (MSVC): exact model == generic model in 1200 random rows (nsb 1..20), repack/hoist/scale_w 0 differences, control (fast order differs from generic) 904 of 1200 rows. PASS.
  - gfx1100 compile (ROCm 10.2 clang, hipc_check): rdna_mmvq.cu 97 existing kernels byte-identical (sha1), 56 new kernels, 0 spills, 0 scratch, 0 LDS (table in the commit message).
  - q3k_census.py tests 3 passed.
  - NOT RUN: rdna_q3k_exact_parity (GPU), q3kcensus and q3kmake stages (box).
NOTE (owner message): STRATA_RDNA_MMVQ_WAVE=3, STRATA_Q2_FAST=1 and EXP9_DOWN each gave DIFFERENT text from the reference on the Q2_0 pack (q20kern), although the wave kernel is bitwise the generic one in rdna_wave_parity. A synthetic bitwise parity does not establish end-to-end text identity; STRATA_RDNA_Q3K=exact carries the same caveat until the box shows it.
LEADS: AE items for REPACK as a second copy (the prompt path reads the 110-byte GGUF layout, so an in-place repack is not possible without touching every Q3_K consumer).
