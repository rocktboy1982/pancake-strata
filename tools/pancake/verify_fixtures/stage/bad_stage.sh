# DELIBERATELY BAD (lint-stage test fixture): unguarded rm, unset variable, gate word in an ssh line, pkill -f, no rc write
cd $WORKDIR
rm -rf $WORKDIR/results/*
ssh box "python3 tools/pancake/abtest.py spec.json"
pkill -f strata
if [ "$1" = "x" ]; then echo ok; fi
