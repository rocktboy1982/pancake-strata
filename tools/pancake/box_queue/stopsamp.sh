#!/bin/sh
for p in $(pgrep -f 'iowatch\.py'); do kill -TERM $p; done
for p in $(pgrep -f 'nvlog\.sh'); do kill -TERM $p; done
sleep 2
pgrep -f 'iowatch\.py|nvlog\.sh' || echo stopped
