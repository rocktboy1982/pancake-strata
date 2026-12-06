R=/home/dan/clone-of-d/pancake-box/leads-test/results/pf27tim
grep -a -E 'layout checked|hybrid experts|route census|prompt experts|flash|tuning enabled|prefill timing.*3[0-9]{4} tokens' $R/tim-fa-r0-a0.engine.log | cut -c1-260
echo ===; grep -a -E 'hybrid experts|prompt experts' $R/tim-late-r0-a0.engine.log | cut -c1-260
ls /home/dan/clone-of-d/pancake-box/leads-test/pf27wt/bench/corpus/src | head -3
ls /home/dan/clone-of-d/pancake-box/leads-test/pf27wt/terminal/tools/qwen35/q36_harness.py /home/dan/clone-of-d/pancake-box/leads-test/pf27wt/terminal/tools/strata_tokenizer.py
