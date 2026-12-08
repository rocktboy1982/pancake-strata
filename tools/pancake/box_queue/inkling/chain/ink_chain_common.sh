# ink_chain_common.sh - sourced by the Inkling chain scripts (stages inkbuildall .. inkp1triage) INSTEAD of ink_common.sh.  Sources the baseline ink_common.sh unchanged, then
# re-points the two things that tied the old chain to p24wt / build-p24:
#   BIN       the Inkling engine binary of the chain: env INK_BIN, default $D/bin/ink-all.bin (a copy of build-ink/src/inkling2/strata-inkling made by stage inkbuildall)
#   STOCK_BIN the shipped baseline binary, a stable copy: $D/bin/stock-inkling.bin (sha256 = results/ink/ink_bin.sha256 of stage inkbuild; same bytes as strata-inkling.before-port1)
#   WT        the source tree for the Python front end / corpus / tokenizer tool: env INK_WT, default $D/inkwt (the chain's own clone). terminal/serve and bench/corpus are identical to p24wt's.
# NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
BIN=${INK_BIN:-$D/bin/ink-all.bin}
STOCK_BIN=${INK_STOCK_BIN:-$D/bin/stock-inkling.bin}
WT=${INK_WT:-$D/inkwt}
IKC=$IK/chain
export BIN STOCK_BIN WT IKC
