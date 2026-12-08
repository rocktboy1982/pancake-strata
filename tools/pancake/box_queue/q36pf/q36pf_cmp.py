# q36pf_cmp.py DIR REF ARM... : compares the float32 logit dumps DIR/<name>.bin and the 'gen:' lines.  The first name of each model prefix is the reference
# (orn-def for orn-*, qw-def for qw-*).  rc 0 = report written (the verdict is read by a person); rc 1 = a file is missing / sizes differ.  Pure python, no numpy.
import array, math, os, sys
d = sys.argv[1]; names = sys.argv[2:]
def load(n):
    a = array.array('f'); p = os.path.join(d, n + '.bin')
    with open(p, 'rb') as f: a.frombytes(f.read())
    g = [l for l in open(os.path.join(d, n + '.out')).read().splitlines() if l.startswith('gen:')]
    return a, (g[0] if g else '')
def kl(p, q, off, V):
    mp = max(p[off:off + V]); mq = max(q[off:off + V])
    sp = sum(math.exp(x - mp) for x in p[off:off + V]); sq = sum(math.exp(x - mq) for x in q[off:off + V])
    lsp = math.log(sp) + mp; lsq = math.log(sq) + mq
    k = 0.0
    for i in range(off, off + V):
        lp = p[i] - lsp
        k += math.exp(lp) * (lp - (q[i] - lsq))
    return k
STEPS = 12
rc = 0
data = {}
for n in names:
    try: data[n] = load(n)
    except Exception as e: print('MISSING', n, e); rc = 1
for n in names:
    if n not in data: continue
    ref = names[0] if n.startswith('orn') else [m for m in names if m.startswith('qw')][0]
    if ref not in data: continue
    a, ga = data[n]; b, gb = data[ref]
    if len(a) != len(b) or len(a) % STEPS: print(n, 'SIZE MISMATCH', len(a), len(b)); rc = 1; continue
    V = len(a) // STEPS
    mx = 0.0; agree = 0; kls = []
    for s in range(STEPS):
        o = s * V
        sa = a[o:o + V]; sb = b[o:o + V]
        mx = max(mx, max(abs(x - y) for x, y in zip(sa, sb)))
        agree += (max(range(V), key=sa.__getitem__) == max(range(V), key=sb.__getitem__))
        kls.append(kl(b, a, o, V) if n != ref else 0.0)
    print('%-9s vs %-8s vocab %d: gen_equal=%s bit_identical=%s max|dlogit|=%.6g argmax_agree=%d/%d meanKL=%.3g' %
          (n, ref, V, ga == gb, a == b, mx, agree, STEPS, sum(kls) / STEPS))
sys.exit(rc)
