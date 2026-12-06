import re, datetime, collections
LOG = "/home/dan/clone-of-d/pancake-box/leads-test/run.log"
pat = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (START|END|FAIL|INTERRUPT)\s*(\S*)(?: rc=(\d+))?')
ev = []
for l in open(LOG, errors="replace"):
    m = pat.match(l)
    if m: ev.append((datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2), m.group(3), m.group(4)))
T0 = datetime.datetime(2026, 12, 5, 0, 0, 0)
st = []; op = {}
for t, k, n, rc in ev:
    if k == "START": op[n] = t
    elif k in ("END", "FAIL") and n in op:
        st.append((op.pop(n), t, n, k, rc))
st = [s for s in st if s[0] >= T0]
st.sort()
tot = collections.Counter(); cnt = collections.Counter()
rows = []
for a, b, n, k, rc in st:
    d = (b - a).total_seconds() / 60.0
    if k == "END" and rc == "0": cat = "ok"
    elif k == "FAIL" and rc == "7": cat = "VOID(proof 10.0)"
    elif k == "FAIL" and d < 3: cat = "fail<3min (setup)"
    elif k == "FAIL": cat = "fail-long"
    else: cat = "end-rc%s" % rc
    tot[cat] += d; cnt[cat] += 1
    rows.append((d, n, cat))
gaps = 0.0; ng = 0; big = []
for i in range(1, len(st)):
    g = (st[i][0] - st[i - 1][1]).total_seconds()
    if g > 0: gaps += g; ng += 1
span = (st[-1][1] - st[0][0]).total_seconds() / 3600.0
print("window since 12-05 00:00: %d stages, span %.1f h" % (len(st), span))
for c in sorted(tot, key=lambda c: -tot[c]): print("  %-20s %3d stages %7.1f min (%.1f h)" % (c, cnt[c], tot[c], tot[c] / 60))
print("  gaps between stages: %.1f min total over %d gaps (median-ish %.0f s)" % (gaps / 60, ng, gaps / max(ng, 1)))
print("TOP 12 longest stages:")
for d, n, c in sorted(rows, reverse=True)[:12]: print("  %6.1f min  %-28s %s" % (d, n, c))
print("VOID / fail-long list:")
for d, n, c in rows:
    if c.startswith("VOID") or c == "fail-long": print("  %6.1f min  %-28s %s" % (d, n, c))
print("short fails (<3 min):")
for d, n, c in rows:
    if c.startswith("fail<3"): print("  %5.1f min  %s" % (d, n))
