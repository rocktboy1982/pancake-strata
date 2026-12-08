D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== qwen36 pack"; ls -laL /home/dan/clone-of-d/S*/packs/qwen36-ud-q4_k_xl | head; cat /home/dan/clone-of-d/S*/packs/qwen36-ud-q4_k_xl/*.json 2>/dev/null | head -c 1500
echo; echo "== models dir"; ls -la /home/dan/clone-of-d/models | head -20
echo "== qwen36-35b-7900xt"; ls -la /home/dan/clone-of-d/qwen36-35b-7900xt | head -20
echo "== find gguf qwen3.6"; find /home/dan/clone-of-d/models /home/dan/clone-of-d/qwen36-35b-7900xt /home/dan/clone-of-d/moved-from-home -maxdepth 4 -iname '*.gguf' 2>/dev/null | head -20
echo "== hdd"; ls /mnt/hdd1; ls /mnt/hdd1/archive-pancake 2>/dev/null; find /mnt/hdd1 -maxdepth 4 -iname '*.gguf' -size +1G 2>/dev/null | head -30
echo "== stage lines"; grep -E '^(q20base|q20flags|q20kern|q20r2ecap|q20r2trace|inkparityall2|inkbenchall2|hlauto|tune1d)\|' $D/stages.txt | cut -c1-700
echo "== waiter"; sed -n '1,80p' $D/leads-run.v3.sh | cut -c1-200
