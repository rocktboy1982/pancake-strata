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
IKC=$IK/chain2
export BIN STOCK_BIN WT IKC
# chain2 (2026-12-03): after stage inkpark the pack, vision file and drafter may be symlinks to the HDD (/mnt/hdd1/archive-pancake); stage inkunpark copies them back.  pack_where sets HDDPACK=1 and
# says so when any of them is still a symlink: speed stages (bench, http) refuse then unless INK_ALLOW_HDD=1 (the numbers would include HDD reads), parity / trace only note it.
HDDPACK=0
pack_where() { for _pf in "$MODEL" "$VISION" "$DF2"; do if [ -L "$_pf" ]; then say "NOTE: $_pf is a symlink to $(readlink -f "$_pf") (HDD): cold loads, page-cache dependent"; HDDPACK=1; fi; done; }
