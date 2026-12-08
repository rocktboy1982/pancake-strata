#!/bin/sh
# apply_screen_verdicts.sh VERDICT_FILE [--execute] : the drop mechanism of the main delivery (v2). Run it from inside the candidate worktree
# (branch rel41-local); the script files may live anywhere (they are copied to the scratchpad rel41 folder as well).
# VERDICT_FILE: the box file results/inkx1-verdicts.txt ('<NAME> <PASS|FLAT|NEGATIVE|TOOL-OK|BROKEN|UNSCREENED> <numbers>') or lines
# 'ITEM_ID PASS|PASS-OPTIN|FLAT-KEPT-AS-OPTIN|NEGATIVE [text]'. NEGATIVE / BROKEN / UNSCREENED cherry-pick the excision commit [excise <tag>] of the branch rel41x
# (local, built on rel41-local), then the manifest, register, SETTINGS.md, MOD_PLAN table, README list and plan.html are regenerated and the fast host checks run.
# Without --execute it is a dry run (prints the plan only).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
V="${1:?usage: apply_screen_verdicts.sh VERDICT_FILE [--execute]}"
MODE="$2"
cd "$(git rev-parse --show-toplevel)"
if [ "$MODE" != "--execute" ]; then
  python "$HERE/apply_screen_verdicts.py" --verdicts "$V"
  exit 0
fi
test -z "$(git status --porcelain)" || { echo "worktree not clean"; exit 2; }
python "$HERE/apply_screen_verdicts.py" --verdicts "$V" --execute
python tools/pancake/plan_page.py
python tools/pancake/gen_tier_page.py
test -z "$(git status --porcelain)" || { git add -A; git commit -q -m "[Docs] plan.html and tier-chooser.html regenerated after the screen verdicts

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01N9ZeVnsLYhZMQ1eyQdbbDH"; }
python tools/settings_register.py --check
python tools/check_no_mmq.py --sources
python tools/check_no_ggml.py --sources
python tools/pancake/doc_check.py | tail -3
python tools/check_links.py --anchors
python tools/pancake/gen_tier_page.py --check
python -m pytest -q terminal/tests/terminal/test_main_manifest.py terminal/tests/terminal/test_install_tiers.py tools/pancake/test_gen_tier_page.py
echo "host checks OK. Remaining: build the Inkling host tests (ctest -R ink_) and run STRATA_MANIFEST_FINAL=1 pytest terminal/tests/terminal/test_main_manifest.py; then re-create the bundle."
