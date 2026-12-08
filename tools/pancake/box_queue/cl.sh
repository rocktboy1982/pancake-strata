#!/bin/sh
ps -eo pid,etimes,rss,comm,args | grep -E "clang[d]|7968" | cut -c1-140 | head -5
for p in $(ps -eo pid,comm | awk '$2 ~ /clangd/{print $1}'); do echo "pid $p"; cat /proc/$p/io 2>&1 | grep -E "read_bytes|write_bytes"; sleep 5; cat /proc/$p/io 2>&1 | grep -E "read_bytes|write_bytes"; done
