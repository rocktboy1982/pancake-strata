#!/bin/sh
# read-only collector: python3 copies result summaries into hl/blcp
python3 /home/dan/clone-of-d/pancake-box/leads-test/hl/bl_collect_ro.py /home/dan/clone-of-d/pancake-box/leads-test
ls /home/dan/clone-of-d/pancake-box/leads-test/hl/blcp | wc -l
