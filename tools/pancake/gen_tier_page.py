#!/usr/bin/env python3
"""gen_tier_page.py - write tier-chooser.html (the interactive tier chooser) next to plan.html, and check that it is not stale.

    python tools/pancake/gen_tier_page.py            write tier-chooser.html at the repository root
    python tools/pancake/gen_tier_page.py --check    exit 1 when the committed tier-chooser.html differs from what this script generates

The page is one self-contained file (inline CSS and script; only a Google Fonts stylesheet link is external).  ALL numbers come from the installer's
tier data file terminal/data/install-tiers.json (the same file the install wizard reads), so the page, the wizard and the README tier table cannot drift
apart without the check failing.  Never edit tier-chooser.html by hand: change install-tiers.json, run this script, commit both.
Tests: python -m pytest -q tools/pancake/test_gen_tier_page.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tier-chooser.html"
TIERS_JSON = ROOT / "terminal" / "data" / "install-tiers.json"

# data-file metric key -> chooser metric key
MKEY = {"decode_short": "short", "edit": "edit", "decode_4k": "dec4k", "decode_32k": "dec32k", "prefill_3k": "p3k",
        "prefill_4k": "p4k", "prefill_32k": "p32k", "prefill_64k": "p64k"}
SHORT_NAME = {"qwen4": "Qwen4 35B-A3B", "qwen36": "Qwen3.6 35B-A3B", "inkling": "Inkling-2-Mini",
              "flashnext-iq2xs": "Flash-Next IQ2_XS", "flashnext-iq3s": "Flash-Next IQ3_S", "flashnext-q20": "Flash-Next Q2_0"}
ORDER = ["qwen4", "qwen36", "inkling", "flashnext-iq2xs", "flashnext-iq3s", "flashnext-q20"]


def convert(j):
    """install-tiers.json -> the JS text that defines KLREF / KLMAX / KLBAL, STOCK and ENGINES for the page."""
    stock, engines = {}, {}
    for key in ORDER + [k for k in j["engines"] if k not in ORDER]:
        e = j["engines"].get(key)
        if not e:
            continue
        stock[key] = {MKEY[m]: v for m, v in (e.get("reference", {}).get("tok_s") or {}).items() if v is not None and m in MKEY}
        tiers = {}
        for tn, t in e["tiers"].items():
            gains = {MKEY[m]: v for m, v in (t.get("gains_pct") or {}).items() if m in MKEY}
            note = t.get("gains_note") or ""
            together = bool(gains) and ("not measured as one arm" not in note and "UNVERIFIED" not in note and "only" not in note)
            members = [t.get("summary", "")] + ["%s: %s%s" % (x["switch"], x["numbers"], " (%s)" % x["ledger"] if x.get("ledger") else "")
                                               for x in t.get("evidence", [])]
            if t.get("lossy"):
                q = t.get("text_note") or "Text differs from the default; see the evidence."
                if t.get("kl") is not None:
                    q = "KL %s against the default. %s" % (t["kl"], t.get("text_note") or "")
            else:
                q = "Same answers as stock Strata (within the run-to-run noise)." if t.get("status") != "pending-data" else "Pending data: nothing is applied."
            sn = "; ".join(filter(None, [t.get("stack_measured") or "", note]))
            tiers[tn] = {"metrics": gains, "together": together, "members": [m for m in members if m], "quality": q, "kl": t.get("kl"),
                         "status": t.get("status", "provisional"), "statusNote": sn or "see the evidence list"}
        engines[key] = {"name": SHORT_NAME.get(key, e["title"]), "note": e.get("measured_on", ""), "model": e.get("plan_model_name", key),
                        "exactNote": e.get("exact_note", ""), "tiers": tiers}
    out = ["/* generated from terminal/data/install-tiers.json by tools/pancake/gen_tier_page.py */",
           "var KLREF = 0.0010, KLMAX = 0.0040, KLBAL = %s;" % j["kl_balanced_max"],
           "var STOCK = %s;" % json.dumps(stock, indent=1, sort_keys=True),
           "var ENGINES = %s;" % json.dumps(engines, indent=1)]
    hw = j.get("hardware", {})
    out.append("var HW = %s;" % json.dumps({"headline": hw.get("headline", ""), "other": hw.get("other_gpus", ""), "get": hw.get("get_tiers_for_your_gpu", "")}))
    return "\n".join(out) + "\n"


def data_js():
    return convert(json.loads(TIERS_JSON.read_text(encoding="utf-8")))


TEMPLATE = r'''<title>Pancake Tier Chooser</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap">
<style>
/* layout: control strip on top, three tier columns that fill left to right, evidence and command underneath */
:root{
  --bg:#f5f6f8; --surface:#ffffff; --surface2:#eceef2; --fg:#16181d; --muted:#5a6270; --line:#d6dae1;
  --exact:#0f8a6a; --balanced:#b7791f; --max:#c2410c; --bar:#cfd5de; --accent:#2f5bd8;
  --font-body:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif;
  --font-head:'Space Grotesk','Inter',system-ui,-apple-system,'Segoe UI',Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0f1115; --surface:#171a21; --surface2:#1f232c; --fg:#e8eaee; --muted:#9aa3b2; --line:#2b303b;
  --exact:#35c79f; --balanced:#e3a847; --max:#f2784a; --bar:#2c3240; --accent:#7f9cf5; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f1115; --surface:#171a21; --surface2:#1f232c; --fg:#e8eaee; --muted:#9aa3b2; --line:#2b303b;
  --exact:#35c79f; --balanced:#e3a847; --max:#f2784a; --bar:#2c3240; --accent:#7f9cf5; color-scheme:dark}
*{box-sizing:border-box}
html,body{height:auto}
body{background:var(--bg);color:var(--fg);font-family:var(--font-body);font-size:15px;line-height:1.5;
  padding-block:24px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1080px;margin:0 auto;display:flex;flex-direction:column;gap:20px}
h1{font-family:var(--font-head);font-size:28px;line-height:1.15;margin:0 0 4px;text-wrap:balance}
h2{font-family:var(--font-head);font-size:18px;margin:0 0 8px}
.sub{color:var(--muted);margin:0;max-width:65ch}
.controls{display:flex;flex-wrap:wrap;gap:16px;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.ctl{display:flex;flex-direction:column;gap:6px;min-width:0}
.ctl label,.ctl .lab{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.seg{display:flex;flex-wrap:wrap;gap:6px}
.seg button{font:inherit;font-size:14px;color:var(--fg);background:var(--surface2);border:1px solid var(--line);border-radius:7px;padding:7px 12px;cursor:pointer}
.seg button[aria-pressed="true"]{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);font-weight:600}
.seg button:focus-visible,.copy:focus-visible,.tier:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tiers{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
@media (max-width:1020px){.tiers{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.tiers{grid-template-columns:minmax(0,1fr)}}
.stockcard{background:var(--surface2);border:1px dashed var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:12px;min-width:0}
.stockcard .tname{color:var(--muted)}
.abs{display:block;font-size:11px;color:var(--muted)}
.tier{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:12px;text-align:left;cursor:pointer;color:inherit;font:inherit;min-width:0}
.tier[aria-pressed="true"]{border-color:var(--tc);box-shadow:inset 0 0 0 2px var(--tc)}
.tier[disabled]{opacity:.55;cursor:not-allowed}
.thead{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap}
.tname{font-family:var(--font-head);font-size:20px;font-weight:700;color:var(--tc)}
.chip{font-size:11px;letter-spacing:.05em;text-transform:uppercase;border:1px solid var(--line);border-radius:999px;padding:2px 8px;color:var(--muted);white-space:nowrap}
.chip.ok{color:var(--exact);border-color:var(--exact)}
.chip.warn{color:var(--balanced);border-color:var(--balanced)}
.tag{margin:0;color:var(--muted);font-size:14px}
.head{font-family:var(--font-head);font-size:34px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums}
.head small{font-size:13px;font-weight:500;color:var(--muted);font-family:var(--font-body);display:block;margin-top:4px;line-height:1.3}
.bars{display:flex;flex-direction:column;gap:7px}
.row{display:grid;grid-template-columns:84px minmax(0,1fr) 78px;gap:8px;align-items:center;font-size:13px}
.row .k{color:var(--muted)}
.track{height:10px;background:var(--bar);border-radius:3px;position:relative;overflow:hidden}
.fill{position:absolute;left:0;top:0;bottom:0;background:var(--tc);border-radius:3px}
.val{text-align:right;font-variant-numeric:tabular-nums}
.na{color:var(--muted)}
.kl{display:flex;flex-direction:column;gap:5px;font-size:13px}
.klbar{position:relative;height:12px;background:var(--bar);border-radius:3px}
.klfill{position:absolute;left:0;top:0;bottom:0;background:var(--tc);border-radius:3px}
.tick{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--fg);opacity:.55}
.ticklab{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
ul.members{margin:0;padding-left:18px;font-size:13px;color:var(--fg);display:flex;flex-direction:column;gap:3px}
ul.members .q{color:var(--muted)}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.cmd{display:flex;gap:8px;align-items:stretch;flex-wrap:wrap}
.cmd code{flex:1 1 280px;min-width:0;font-family:var(--mono);font-size:13px;background:var(--surface2);border:1px solid var(--line);border-radius:7px;padding:9px 11px;overflow-x:auto;white-space:nowrap}
.copy{font:inherit;font-size:14px;background:var(--accent);color:#fff;border:0;border-radius:7px;padding:0 16px;cursor:pointer;min-height:38px}
.note{font-size:13px;color:var(--muted);margin:0;max-width:75ch}
.warnbox{border-left:3px solid var(--balanced);background:var(--surface2);padding:8px 12px;border-radius:0 7px 7px 0;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500}
.scroll{overflow-x:auto}
</style>

<div class="wrap">
  <header>
    <h1>Pancake Tier Chooser</h1>
    <p class="sub"><strong>Optimised for AMD RDNA 3</strong> (gfx1100: RX 7900 XT and XTX). Stock Strata next to our three install tiers: exact, balanced and max. Every number was measured on one AMD box against the upstream Strata v0.2.27 defaults, shown in tokens per second as well as in percent, and each one says how it was measured.</p>
  </header>

  <section class="controls" aria-label="Your setup">
    <div class="ctl"><span class="lab">Model</span>
      <div class="seg" id="engineSeg" role="group" aria-label="Model"></div></div>
    <div class="ctl"><span class="lab">Graphics card</span>
      <div class="seg" id="gpuSeg" role="group" aria-label="Graphics card"></div></div>
    <div class="ctl"><span class="lab">What you mostly do</span>
      <div class="seg" id="workSeg" role="group" aria-label="Workload"></div></div>
  </section>

  <div id="gpuNote"></div>

  <section class="tiers" id="tiers" aria-label="Tiers"></section>

  <section class="panel" id="detail"></section>

  <section class="panel">
    <h2>Your install command</h2>
    <div class="cmd"><code id="cmdText"></code><button class="copy" id="copyBtn" type="button">Copy</button></div>
    <p class="note" id="cmdNote"></p>
  </section>

  <section class="panel">
    <h2>Why RDNA 3</h2>
    <p class="note">RDNA 3 has matrix instructions (WMMA) but no FP8 matrix cores, 20 to 24 GB of memory on the 7900 cards and a ROCm stack we could test on. The speed-ups follow from that: the fp8 cache code is removed from the RDNA 3 build (decode gets faster because that code can only cost time on this chip), the attention, fused-expert and dense int8 kernels are written for its WMMA and int8 instructions, and the hipBLASLt tuning table is tuned for gfx1100. A different chip needs its own measurements; we have none, so other cards get Exact only.</p>
    <h2>How these were measured</h2>
    <p class="note">Box: Ryzen 9 5950X, RX 7900 XT (gfx1100, 20 GB), 64 GB RAM, PCIe 4.0, ROCm 10.2, Linux. Reference = upstream Strata v0.2.27 defaults, same binary or stock build, same harness (not another engine). Cold prefill and decode after the read, 3 starts per arm with 95% intervals unless marked screen. Quality cost: KL against the default (lower is closer), and how many test prompts change their text compared with the default run repeated (the null). The shipped KV-width option, already accepted as lossy, sits at KL 0.0009 to 0.0010.</p>
    <p class="note">Missing on purpose: no comparison with llama.cpp or other engines, no end-to-end task accuracy for the lossy tiers yet (task gates are queued), no measurements on NVIDIA or Windows.</p>
  </section>
</div>

<script>
/*__DATA__*/
var METRICS = [['short','Short decode'],['edit','Edit decode'],['dec4k','Decode at 4K'],['dec32k','Decode at 32K'],['p3k','Prefill 3K'],['p4k','Prefill 4K'],['p32k','Prefill 32K'],['p64k','Prefill 64K']];
var WORK = {
 chat:{label:'Chat and short prompts', key:['short','edit','dec32k'], text:'decode speed'},
 docs:{label:'Long documents', key:['p64k','p32k','p3k','p4k'], text:'prefill speed at long context'},
 agent:{label:'Coding agent', key:['p32k','p3k','p4k','edit','short'], text:'prompt processing and edits'}
};
var GPUS = {amd:{label:'AMD RDNA 3 (RX 7900 XT / XTX)', measured:true}, other:{label:'Other card (NVIDIA, RDNA 2, RDNA 4)', measured:false}};
var state = {engine:'qwen4', gpu:'amd', work:'agent', tier:'exact'};
try{var s=JSON.parse(localStorage.getItem('pancake-tier')||'{}'); for(var k in s){ if(k in state) state[k]=s[k]; }}catch(e){}

function el(t,c,x){var e=document.createElement(t); if(c) e.className=c; if(x!=null) e.textContent=x; return e;}
function segs(id,map,key){
  var box=document.getElementById(id); box.textContent='';
  Object.keys(map).forEach(function(k){
    var b=el('button',null,map[k].label||map[k].name); b.type='button'; b.setAttribute('aria-pressed',state[key]===k?'true':'false');
    b.onclick=function(){state[key]=k; if(key==='gpu'&&!GPUS[k].measured) state.tier='exact'; render();};
    box.appendChild(b);
  });
}
function pct(v){return (v>=0?'+':'')+v.toFixed(1)+'%';}
function headline(t){
  var keys=WORK[state.work].key, m=t.metrics;
  for(var i=0;i<keys.length;i++){ if(m[keys[i]]!=null){ var lab=METRICS.filter(function(x){return x[0]===keys[i];})[0][1]; return {v:m[keys[i]],lab:lab}; } }
  return null;
}
function render(){
  try{localStorage.setItem('pancake-tier',JSON.stringify(state));}catch(e){}
  var eng=ENGINES[state.engine], gpu=GPUS[state.gpu];
  var engMap={}; Object.keys(ENGINES).forEach(function(k){engMap[k]={label:ENGINES[k].name};});
  segs('engineSeg',engMap,'engine'); segs('gpuSeg',GPUS,'gpu');
  var wm={}; Object.keys(WORK).forEach(function(k){wm[k]={label:WORK[k].label};}); segs('workSeg',wm,'work');
  var gn=document.getElementById('gpuNote'); gn.textContent='';
  if(!gpu.measured){ var w=el('div','warnbox','This build is optimised for AMD RDNA 3. Nothing here was measured on other cards. Exact is today’s behaviour and is the only tier offered. Balanced and Max use kernels written and measured for RDNA 3 (gfx1100): wave32 matrix instructions (WMMA), int8 paths and a tuning table made for that chip.'); gn.appendChild(w); }
  var box=document.getElementById('tiers'); box.textContent='';
  var sc=el('div','stockcard'); var sh=el('div','thead'); sh.appendChild(el('span','tname','Stock Strata')); sh.appendChild(el('span','chip','reference')); sc.appendChild(sh);
  sc.appendChild(el('p','tag','Upstream v0.2.27 defaults on the same box. Every gain here is measured against these speeds.'));
  var shd=el('div','head','1.0×'); shd.appendChild(el('small',null,'the yardstick')); sc.appendChild(shd);
  var sbars=el('div','bars'); var sst=STOCK[state.engine]||{};
  METRICS.forEach(function(m){ if(sst[m[0]]==null) return; var row=el('div','row'); row.appendChild(el('span','k',m[1]));
    var tr=el('div','track'), f=el('div','fill'); f.style.background='var(--muted)'; f.style.width='38%'; tr.appendChild(f); row.appendChild(tr);
    row.appendChild(el('span','val',sst[m[0]].toFixed(1))); sbars.appendChild(row); });
  sc.appendChild(sbars); sc.appendChild(el('p','note','Tokens per second: decode rows are generation speed, prefill rows are prompt-processing speed.'));
  box.appendChild(sc);
  var order=[['exact','Exact (ours)','Same answers as stock Strata, plus our exact speed-ups.'],['balanced','Balanced','Exact plus the lossy parts with a small measured cost.'],['max','Max','Every faster part that does not conflict.']];
  order.forEach(function(o){
    var t=eng.tiers[o[0]], disabled=!gpu.measured&&o[0]!=='exact';
    var b=el('button','tier'); b.type='button'; b.style.setProperty('--tc','var(--'+o[0]+')'); b.disabled=disabled;
    b.setAttribute('aria-pressed',state.tier===o[0]?'true':'false');
    b.onclick=function(){state.tier=o[0]; render();};
    var hd=el('div','thead'); hd.appendChild(el('span','tname',o[1]));
    var st=el('span','chip '+(t.status==='measured'?'ok':'warn'), t.status); hd.appendChild(st); b.appendChild(hd);
    b.appendChild(el('p','tag',o[2]));
    var h=headline(t), hb=el('div','head');
    if(h&&!disabled){ hb.textContent=pct(h.v); var sm=el('small',null,h.lab+(t.together?'':' (parts measured separately)')); hb.appendChild(sm); }
    else { hb.textContent=o[0]==='exact'?'1.0×':'n/m'; hb.appendChild(el('small',null,o[0]==='exact'?'today’s speed':(disabled?'not measured on this card':'no measured gain for this workload'))); }
    b.appendChild(hb);
    var bars=el('div','bars');
    METRICS.forEach(function(m){ if(t.metrics[m[0]]==null||disabled) return;
      var v=t.metrics[m[0]], row=el('div','row'); row.appendChild(el('span','k',m[1]));
      var tr=el('div','track'), f=el('div','fill'); f.style.width=Math.min(100,v/120*100)+'%'; tr.appendChild(f); row.appendChild(tr);
      var vv=el('span','val',pct(v)), sb=(STOCK[state.engine]||{})[m[0]];
      if(sb!=null){ vv.appendChild(el('small','abs',Math.round(sb)+' → '+Math.round(sb*(1+v/100)))); }
      row.appendChild(vv); bars.appendChild(row); });
    b.appendChild(bars);
    var kl=el('div','kl');
    if(t.kl!=null&&!disabled){ kl.appendChild(el('span',null,'Quality cost: KL '+t.kl)); var kb=el('div','klbar'), kf=el('div','klfill'); kf.style.width=Math.min(100,t.kl/KLMAX*100)+'%'; kb.appendChild(kf);
      [[KLREF,'accepted option'],[KLBAL,'Balanced limit']].forEach(function(r){var tk=el('div','tick'); tk.style.left=(r[0]/KLMAX*100)+'%'; tk.title=r[1]; kb.appendChild(tk);});
      kl.appendChild(kb); var tl=el('div','ticklab'); tl.appendChild(el('span',null,'0')); tl.appendChild(el('span',null,'ticks: 0.001 accepted option, 0.0025 Balanced limit')); kl.appendChild(tl); }
    else { kl.appendChild(el('span','na', o[0]==='exact'?'Quality cost: none':'Quality cost: no KL measurement for this model')); }
    b.appendChild(kl);
    box.appendChild(b);
  });
  var t=eng.tiers[state.tier], d=document.getElementById('detail'); d.textContent='';
  d.appendChild(el('h2',null,eng.name+' – '+state.tier.charAt(0).toUpperCase()+state.tier.slice(1)+' contains'));
  var ul=el('ul','members'); t.members.forEach(function(m){ul.appendChild(el('li',null,m));}); d.appendChild(ul);
  d.appendChild(el('p','note','Quality: '+t.quality)); d.appendChild(el('p','note','Evidence: '+t.statusNote)); if(state.tier==='exact'&&eng.exactNote){ d.appendChild(el('p','note',eng.exactNote)); }
  d.appendChild(el('p','note','For '+WORK[state.work].label.toLowerCase()+' the numbers that matter are '+WORK[state.work].text+'.'));
  var cmd='python terminal/setup.py --install-tier '+state.tier+' --tune small --model '+eng.model;
  document.getElementById('cmdText').textContent=cmd;
  document.getElementById('cmdNote').textContent='Run the installer without options and it asks these questions one by one (add --dry-run to print the plan and change nothing). It only changes anything on an AMD RDNA 3 card. Tune-up: small takes minutes; large takes hours, is opt-in and its per-tier measurement is not shipped yet.';
}
document.getElementById('copyBtn').onclick=function(){
  var txt=document.getElementById('cmdText').textContent, b=this;
  function done(m){b.textContent=m; setTimeout(function(){b.textContent='Copy';},1400);}
  try{ navigator.clipboard.writeText(txt).then(function(){done('Copied');},function(){sel(); done('Select and copy');}); }catch(e){ sel(); done('Select and copy'); }
  function sel(){var r=document.createRange(); r.selectNodeContents(document.getElementById('cmdText')); var s=window.getSelection(); s.removeAllRanges(); s.addRange(r);}
};
render();
</script>
'''


def render():
    body = TEMPLATE.replace("/*__DATA__*/", data_js())
    head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<!-- GENERATED by tools/pancake/gen_tier_page.py from terminal/data/install-tiers.json; do not edit by hand -->\n')
    return head + body + "\n</body>\n</html>\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when the committed page is stale")
    a = ap.parse_args(argv)
    page = render()
    if a.check:
        cur = OUT.read_bytes().decode("utf-8").replace(chr(13) + chr(10), chr(10)) if OUT.is_file() else None  # autocrlf-safe
        if cur != page:
            print("tier-chooser.html is stale or missing: run python tools/pancake/gen_tier_page.py and commit it")
            return 1
        print("tier-chooser.html is up to date")
        return 0
    OUT.write_bytes(page.encode("utf-8"))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
