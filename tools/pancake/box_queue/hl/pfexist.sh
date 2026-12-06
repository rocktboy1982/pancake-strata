#!/bin/sh
# read-only: prints "F path size" / "D path" for each path of $1 that exists; nothing written
while IFS= read -r p; do
  if [ -d "$p" ]; then echo "D $p"; elif [ -e "$p" ]; then echo "F $p $(stat -c %s "$p" 2>/dev/null)"; fi
done < "$1"
