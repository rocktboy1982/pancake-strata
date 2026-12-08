#!/bin/sh
ps -eo args | grep -c 'replay_tur[n]s.py bench/specs/752'
