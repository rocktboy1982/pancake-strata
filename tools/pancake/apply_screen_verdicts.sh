#!/bin/sh
# apply_screen_verdicts.sh VERDICT_FILE : the drop mechanism of the main delivery. VERDICT_FILE lines: 'ITEM_ID PASS|FLAT-KEPT-AS-OPTIN|NEGATIVE [text]'.
# Reverts exactly the commits of the NEGATIVE items (newest first), updates terminal/data/main-manifest.json and the manifest table of MOD_PLAN.md,
# regenerates plan.html and tier-chooser.html, and re-runs the fast host-side checks. Run in a clean worktree of the candidate; commit the result.
set -e
cd "$(dirname "$0")/../.."
V="${1:?usage: apply_screen_verdicts.sh VERDICT_FILE}"
test -z "$(git status --porcelain)" || { echo "worktree not clean"; exit 2; }
python tools/pancake/apply_screen_verdicts.py --verdicts "$V" --execute || test $? -eq 3
python tools/pancake/plan_page.py
python tools/pancake/gen_tier_page.py
python tools/settings_register.py --check
python tools/check_no_mmq.py --sources
python tools/check_no_ggml.py --sources
python tools/pancake/doc_check.py | tail -3
python tools/check_links.py --anchors
python tools/pancake/gen_tier_page.py --check
STRATA_MANIFEST_FINAL=1 python -m pytest -q terminal/tests/terminal/test_main_manifest.py terminal/tests/terminal/test_install_tiers.py tools/pancake/test_gen_tier_page.py
git status --short
echo "OK: review, then 'git add -A && git commit' with the two trailers"
