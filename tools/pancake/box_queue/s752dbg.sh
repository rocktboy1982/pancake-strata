#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== results/s752.stdout"; cat $D/results/s752.stdout 2>&1 | head -30 | cut -c1-200
echo "== out log"; cat $D/out/s752.log 2>&1 | head -5
echo "== pipwt head"; git -C $D/pipwt log --oneline -1 | cut -c1-80
echo "== followups in tool"; grep -c "followups" $D/pipwt/tools/pancake/replay_turns.py
echo "== spec arms"; python3 -c "
import json
d=json.load(open('$D/pipwt/bench/specs/752-v0223-follow-up-read-size-floor.json'))
print(list(d['arms'])); print(d['replay'].get('arms')); print(d['replay'].get('synthetic'))"
echo "== stage line"; grep '^s752|' $D/stages.txt | cut -c1-400
