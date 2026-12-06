#!/bin/sh
# READ-ONLY box probe. Writes nothing except stdout.
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== host"; uname -a; date
echo "== which"; for c in opencode node npm npx bun deno python3 curl git; do printf '%s: ' $c; command -v $c || echo none; done
echo "== versions"; node --version 2>&1 | head -1; npm --version 2>&1 | head -1; bun --version 2>&1|head -1; python3 --version 2>&1
echo "== opencode dirs"; ls -d "$HOME/.opencode" "$HOME/.config/opencode" "$HOME/.local/share/opencode" "$HOME/.npm" "$HOME/.nvm" 2>&1 | head
echo "== D top"; ls "$D" | head -150
echo "== builds"; ls -d "$D"/build-* 2>/dev/null
for b in "$D"/build-*; do printf '%s ' "$b"; ls -ld "$b/bin" 2>/dev/null | wc -l; done
echo "== results/ count"; ls "$D/results" 2>/dev/null | wc -l
echo "== hl"; ls "$D/hl" 2>/dev/null | head -50
echo "== free/mem"; free -g; df -h "$D" /home 2>&1 | head
echo "== gpu"; ls /opt/rocm* -d 2>&1; rocm-smi --showproductname 2>&1 | head -5
echo "== stages"; ls "$D"/stages* "$D"/*.go 2>&1 | head
