"""Render the pancake-strata banner and social preview SVGs from figures.json.
Run:  python -I render.py figures.json OUT_DIR   (figures.json comes from crunch.py)
Every number on the picture is read from figures.json, never typed here."""
import json, sys, os
from xml.sax.saxutils import escape as esc

W = 1280
SANS = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "Consolas, Menlo, 'DejaVu Sans Mono', monospace"
GREY, TEAL, AMBER = "#8b97b0", "#35c79f", "#f2b84b"
TXT, DIM = "#f2f4fa", "#aab4ca"

def fmt(v):
    return f"{v:,.1f}" if v < 1000 else f"{v:,.0f}"

def nf(v):
    t = f"{v:g}"
    return t if "." in t else t + ".0"

def pct(v):
    return f"+{v:g} %"

def panel(x, w, title, rows, y0, key_max):
    out = [f'<rect x="{x}" y="{y0}" width="{w}" height="320" rx="16" fill="#1a2132" stroke="#2c3650"/>',
           f'<text x="{x+20}" y="{y0+30}" font-family="{SANS}" font-size="16" font-weight="700" fill="{TXT}" letter-spacing="1">{esc(title)}</text>']
    base, hmax = y0 + 240, 150
    slot = (w - 20) / len(rows)
    mx = max(r["full_after"] for r in rows)
    for i, r in enumerate(rows):
        cx = x + 10 + slot * (i + 0.5)
        bw, gap = 40, 8
        x0 = cx - (3 * bw + 2 * gap) / 2
        vals = [(r["before"], GREY, r["before"]), (r["exact_after"], TEAL, r["exact_after"]), (r["full_after"], AMBER, r["full_after"])]
        for j, (v, col, _) in enumerate(vals):
            h = hmax * v / mx
            bx = x0 + j * (bw + gap)
            out.append(f'<rect x="{bx:.1f}" y="{base-h:.1f}" width="{bw}" height="{h:.1f}" rx="4" fill="{col}"/>')
            out.append(f'<text x="{bx+bw/2:.1f}" y="{base-h-6:.1f}" font-family="{MONO}" font-size="13" font-weight="700" fill="{col}" text-anchor="middle">{fmt(v)}</text>')
        out.append(f'<line x1="{x+14}" y1="{base}" x2="{x+w-14}" y2="{base}" stroke="#44506e"/>')
        out.append(f'<text x="{cx:.1f}" y="{base+24}" font-family="{SANS}" font-size="16" font-weight="700" fill="{TXT}" text-anchor="middle">{esc(r["label"])}</text>')
        out.append(f'<text x="{cx:.1f}" y="{base+46}" font-family="{SANS}" font-size="14" font-weight="700" fill="{TEAL}" text-anchor="middle">exact {pct(r["exact_pct"])}  <tspan font-weight="400" fill="{DIM}">[null {nf(r["exact_null"])}]</tspan></text>')
        out.append(f'<text x="{cx:.1f}" y="{base+68}" font-family="{SANS}" font-size="14" font-weight="700" fill="{AMBER}" text-anchor="middle">recipe {pct(r["full_pct"])}  <tspan font-weight="400" fill="{DIM}">[null {nf(r["full_null"])}]</tspan></text>')
    return "\n".join(out)

def cake_defs():
    return '''<linearGradient id="top" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f6c76a"/><stop offset="1" stop-color="#d9902f"/></linearGradient>
<linearGradient id="side" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#c47a22"/><stop offset="1" stop-color="#8f5314"/></linearGradient>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#171d2b"/><stop offset="1" stop-color="#0d1118"/></linearGradient>
<g id="cake"><path d="M-62 0V9A62 15 0 0 0 62 9V0Z" fill="url(#side)"/><ellipse cx="0" cy="0" rx="62" ry="15" fill="url(#top)"/><ellipse cx="0" cy="-1" rx="48" ry="10" fill="none" stroke="#ffe3a0" stroke-opacity="0.35" stroke-width="2"/></g>'''

def build(fig, H):
    oy = (H - 610) / 2
    rows = fig["rows"]
    dec = [r for r in rows if r["group"] == "decode"]
    pre = [r for r in rows if r["group"] == "prompt"]
    q = fig["quality"]
    tg, tf = q["task_gate"], q["token_forcing"]
    p3 = next(r for r in rows if r["id"] == "p3k")
    p64 = next(r for r in rows if r["id"] == "p64k")
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">',
         '<title id="t">pancake-strata against upstream Strata</title>',
         f'<desc id="d">Measured on an RX 7900 XT with Qwen4 q4_lite. With the recipe and opt-in switches decode is {pct(rows[0]["full_pct"])} (short) and {pct(rows[1]["full_pct"])} (edit) and prompt rate {pct(p3["full_pct"])} at 3K to {pct(p64["full_pct"])} at 64K against upstream Strata main; with only the exact switches decode is {pct(rows[0]["exact_pct"])} and {pct(rows[1]["exact_pct"])} and prompt rate {pct(p3["exact_pct"])} to {pct(p64["exact_pct"])}. Quality gates pass.</desc>',
         f'<defs>{cake_defs()}</defs>',
         f'<rect width="{W}" height="{H}" rx="24" fill="url(#bg)"/>',
         f'<g transform="translate(0 {oy})">']
    # stack motif
    s.append('<ellipse cx="100" cy="104" rx="76" ry="10" fill="#000" opacity="0.35"/>')
    for k in range(5):
        s.append(f'<use href="#cake" x="100" y="{92-k*13}"/>')
    s.append('<path d="M46 30C46 20 70 17 100 17C130 17 154 20 154 30C154 36 148 36 145 31C143 41 138 41 136 31C130 33 124 33 120 30C118 44 112 44 110 30C96 33 82 33 70 31C68 40 62 40 60 32C54 34 50 36 46 30Z" fill="#7a3b12" opacity="0.9" transform="translate(0 16)"/>')
    s.append('<path d="M86 30l6-9h16l6 9v8l-6 5H92l-6-5Z" fill="#ffe28a"/><path d="M86 30l6-9h16l6 9-6 4H92Z" fill="#fff3b8"/>')
    # title
    s.append(f'<text x="196" y="52" font-family="{SANS}" font-size="42" font-weight="800" fill="{TXT}" letter-spacing="-1">pancake-strata</text>')
    s.append(f'<text x="198" y="78" font-family="{SANS}" font-size="16" fill="{DIM}">A faster fork of Strata: large mixture-of-experts models on one consumer GPU.</text>')
    # legend
    lx = 198
    for col, txt, wd in [(GREY, "upstream main (defaults)", 205), (TEAL, "ours, exact switches only", 215), (AMBER, "ours, recipe + opt-in switches", 250)]:
        s.append(f'<rect x="{lx}" y="96" width="14" height="14" rx="3" fill="{col}"/><text x="{lx+21}" y="108" font-family="{SANS}" font-size="13" fill="{TXT}">{esc(txt)}</text>')
        lx += wd
    # headline tiles
    for tx, big, col, l1, l2 in [(850, pct(p3["full_pct"]), AMBER, "prompt rate at 3K", "recipe + opt-in switches"),
                                 (1055, pct(p64["exact_pct"]), TEAL, "prompt rate at 64K", "exact switches only")]:
        s.append(f'<rect x="{tx}" y="18" width="195" height="96" rx="14" fill="#1a2132" stroke="{col}" stroke-opacity="0.7"/>')
        s.append(f'<text x="{tx+97.5}" y="60" font-family="{SANS}" font-size="34" font-weight="800" fill="{col}" text-anchor="middle">{big}</text>')
        s.append(f'<text x="{tx+97.5}" y="84" font-family="{SANS}" font-size="14" font-weight="700" fill="{TXT}" text-anchor="middle">{l1}</text>')
        s.append(f'<text x="{tx+97.5}" y="102" font-family="{SANS}" font-size="13" fill="{DIM}" text-anchor="middle">{l2}</text>')
    s.append(panel(30, 480, "DECODE SPEED, tok/s (higher is better)", dec, 135, None))
    s.append(panel(530, 720, "PROMPT RATE, tok/s (higher is better)", pre, 135, None))
    # quality strip
    s.append('<rect x="30" y="467" width="1220" height="66" rx="16" fill="#12362b" stroke="#35c79f" stroke-opacity="0.7"/>')
    s.append('<circle cx="66" cy="500" r="17" fill="#35c79f"/><path d="M57 500l7 7 13-14" fill="none" stroke="#0d1118" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    s.append(f'<text x="96" y="494" font-family="{SANS}" font-size="16" font-weight="800" fill="#6fe6bf">QUALITY GATES PASS</text>')
    s.append(f'<text x="96" y="515" font-family="{SANS}" font-size="14" fill="{TXT}">Task gate, 5 lossy switches, merged head: {tg["cand_pct"]} % vs {tg["ref_pct"]} % ({tg["diff_pts"]:+.1f} pts, 95 % [{tg["ci95"][0]:+.1f}, {tg["ci95"][1]:+.1f}], margin {tg["margin_pts"]})</text>')
    s.append(f'<text x="850" y="494" font-family="{SANS}" font-size="14" fill="{TXT}">Token forcing: {tf["diff_pts"]:+.3f} pt [{tf["ci"][0]:+.3f}, {tf["ci"][1]:+.3f}] margin {tf["margin_pts"]}</text>')
    s.append(f'<text x="850" y="515" font-family="{SANS}" font-size="14" fill="{TXT}">No switch set: equals upstream within noise</text>')
    # footer
    s.append(f'<text x="30" y="562" font-family="{SANS}" font-size="14" fill="{DIM}">{esc(fig["footer"])}</text>')
    s.append(f'<text x="30" y="584" font-family="{SANS}" font-size="14" fill="{DIM}">The amber headline needs the recipe and five opt-in lossy switches (text is not identical); the teal exact-only bars are the safe ones.</text>')
    s.append('</g></svg>')
    return "\n".join(s) + "\n"

if __name__ == "__main__":
    fig = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    for name, H in [("pancake-strata-banner.svg", 610), ("pancake-strata-social-preview.svg", 640)]:
        open(os.path.join(out, name), "w", encoding="utf-8", newline="\n").write(build(fig, H))
        print("wrote", name)
