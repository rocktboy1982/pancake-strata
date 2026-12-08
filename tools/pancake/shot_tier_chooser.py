#!/usr/bin/env python3
"""Screenshots of the generated tier chooser (tier-chooser.html), one PNG per model, for the README.

Rule (owner, 2026-12-08): the README shows one chooser screenshot for EACH model on RDNA 3 (the measured card), and the
screenshots are regenerated whenever terminal/data/install-tiers.json (and so tier-chooser.html) changes.

    python tools/pancake/shot_tier_chooser.py            # write docs/media/tier-chooser-<engine>.png for every engine
    python tools/pancake/shot_tier_chooser.py --check    # exit 1 when a screenshot is missing or older than the data / the page

How: the page keeps its state in one `var state = {...}` line; for every engine a temporary copy with that line set to
(engine, gpu amd, workload agent, tier exact) is rendered by headless Chrome or Edge (--screenshot), then the empty strip
under the page is trimmed with Pillow.  Nothing is written outside docs/media and the system temp folder.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "tier-chooser.html"
DATA = ROOT / "terminal" / "data" / "install-tiers.json"
OUT = ROOT / "docs" / "media"
STATE_RE = re.compile(r"var state = \{engine:'[^']*', gpu:'[^']*', work:'[^']*', tier:'[^']*'\};")
WIDTH = 1180
HEIGHT = 2600

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/microsoft-edge",
]


def engines():
    """The engine keys of the page, in page order (var ENGINES = { key: { name: ... }, ... })."""
    text = PAGE.read_text(encoding="utf-8")
    start = text.index("var ENGINES = {")
    found = re.findall(r"(?m)^\s{0,4}['\"]?([a-z0-9_-]+)['\"]?\s*:\s*\{\s*(?:\n\s*)?['\"]?name['\"]?\s*:", text[start:start + 400000])
    seen = []
    for key in found:
        if key not in seen:
            seen.append(key)
    return seen


def out_path(engine):
    return OUT / ("tier-chooser-%s.png" % engine)


def browser():
    for cand in BROWSERS:
        if os.path.exists(cand):
            return cand
    return shutil.which("chrome") or shutil.which("chromium") or shutil.which("msedge")


def stale(engine):
    p = out_path(engine)
    if not p.exists():
        return True
    mt = p.stat().st_mtime
    return mt < DATA.stat().st_mtime or mt < PAGE.stat().st_mtime


def shoot(engine, exe, tmp):
    text = PAGE.read_text(encoding="utf-8")
    new, n = STATE_RE.subn("var state = {engine:'%s', gpu:'amd', work:'agent', tier:'exact'};" % engine, text, count=1)
    if n != 1:
        raise SystemExit("the page has no `var state = {...}` line in the expected form")
    # a fresh profile has no saved choice, but the page also reads localStorage: switch that read off for the render
    new = new.replace("localStorage.getItem('pancake-tier')", "null")
    page = tmp / ("chooser-%s.html" % engine)
    page.write_text(new, encoding="utf-8")
    raw = tmp / ("raw-%s.png" % engine)
    cmd = [exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
           "--user-data-dir=%s" % (tmp / "profile"), "--force-device-scale-factor=1",
           "--window-size=%d,%d" % (WIDTH, HEIGHT), "--virtual-time-budget=4000",
           "--screenshot=%s" % raw, page.as_uri()]
    try:
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    except subprocess.TimeoutExpired:
        pass
    # the launcher exits at once and a background Chrome process writes the file a few seconds later: wait for it to appear and stop growing
    import time
    deadline, last = time.time() + 60, -1
    while time.time() < deadline:
        if raw.exists():
            size = raw.stat().st_size
            if size > 5000 and size == last:
                break
            last = size
        time.sleep(1.5)
    if not raw.exists() or raw.stat().st_size < 5000:
        raise SystemExit("no screenshot written for %s (browser %s)" % (engine, exe))
    from PIL import Image, ImageChops
    im = Image.open(raw).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((5, im.size[1] - 5)))
    box = ImageChops.difference(im, bg).getbbox()
    bottom = min(im.size[1], (box[3] + 24) if box else im.size[1])
    im = im.crop((0, 0, im.size[0], bottom))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(out_path(engine), optimize=True)
    return out_path(engine), im.size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when a screenshot is missing or older than the data / the page")
    args = ap.parse_args(argv)
    keys = engines()
    if not keys:
        raise SystemExit("no engines found in %s" % PAGE)
    if args.check:
        bad = [k for k in keys if stale(k)]
        for k in bad:
            print("missing or older than the tier data: %s" % out_path(k).relative_to(ROOT))
        print("tier-chooser screenshots: %d engines, %d stale" % (len(keys), len(bad)))
        return 1 if bad else 0
    exe = browser()
    if not exe:
        raise SystemExit("no Chrome / Edge / Chromium found")
    with tempfile.TemporaryDirectory(prefix="chooser-shot-", ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        for k in keys:
            p, size = shoot(k, exe, tmp)
            print("wrote %s (%dx%d)" % (p.relative_to(ROOT), size[0], size[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
