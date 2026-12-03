#!/usr/bin/env python3
"""q20_hybrid_plan.py - layer-granular mixed-precision plan for the Q2_0 pack (Q2_0 program round 2, branch q20-r2).

QUALITY technology, offline, PC side: nothing here runs the engine.  The Q2_0 pack stores every routed expert as type 42
(1,382,400 B).  The IQ2_XS and IQ3_S packs of the same model carry a per-layer type mix with other blob sizes (their
native_experts.txt tables), so a HYBRID pack - some layers from a donor pack, the rest Q2_0 - changes only the per-layer
(gu_type, d_type, blob_bytes) the engine already supports per layer.  This tool picks WHICH layers to take from the donor under
a byte budget and writes the hybrid manifest rows.  It does not copy expert bytes (tools/iq_pack.py on the box does).

Why layers and not hot experts: on the real weighted routing trace the profile's top 2,000 experts (8% of 24,576) carry only
20.6% of the routed weight (21.4% of the squared weight): routing is flat, so an expert-granular upgrade buys little per VRAM byte
(see the Q2_0 round-2 report).  A layer has a known bytes cost (512 x (donor blob - Q2_0 blob)) and a measurable sensitivity.

Inputs
  --base  native_experts.txt of the Q2_0 pack (or any pack)      --donor native_experts.txt of the better pack
  --sens  JSON {"<layer>": kl_gain} : the KL (or any quality cost) removed per layer by taking the donor's layer, measured by the
          box (one layer swapped at a time, window-forcing KL); without it every layer counts the same (the plan is then only
          'cheapest bytes per layer first', labelled so)
  --extra-gib  extra expert bytes allowed (RAM arena headroom; IQ3_S pack arena 46.9 GiB vs Q2_0 31.64 GiB leaves ~15 GiB on 64 GB)
Output: JSON plan on stdout, optional --manifest OUT with the hybrid rows (the shard column names the donor file when --donor-shard
is given).  Unverified premise (box check q20r2 compat stage): the donor's experts live in the SAME channel basis as the base's
router and dense weights (GSQ-RCO may permute); until that check passes the plan is a proposal.
"""
import argparse
import json
import sys

NE = 512


def parse_manifest(text):
    rows = {}
    head = []
    for line in text.splitlines():
        if line.startswith("#"):
            head.append(line)
            continue
        f = line.split()
        if len(f) < 8:
            continue
        layer, gu, d, off, blob, go, uo, do = (int(x) for x in f[:8])
        rows[layer] = dict(gu=gu, d=d, off=off, blob=blob, gate_off=go, up_off=uo, down_off=do, shard=f[8] if len(f) > 8 else None)
    return head, rows


def plan(base, donor, sens=None, extra_bytes=0, ne=NE):
    """Greedy by quality gain per added byte (a fractional knapsack over whole layers).  Layers whose donor blob is not larger are
    free upgrades only when their sensitivity says so; layers missing from either table are skipped."""
    cand = []
    for l, b in sorted(base.items()):
        if l not in donor:
            continue
        add = ne * (donor[l]["blob"] - b["blob"])
        gain = 1.0 if sens is None else float(sens.get(str(l), sens.get(l, 0.0)))
        if gain <= 0.0:
            continue
        cand.append((gain / max(add, 1) if add > 0 else float("inf"), l, add, gain))
    cand.sort(key=lambda c: (-c[0], c[1]))
    taken, used, total_gain = [], 0, 0.0
    for _, l, add, gain in cand:
        if add > 0 and used + add > extra_bytes:
            continue
        taken.append(l)
        used += max(add, 0) if add > 0 else add   # a donor layer that is smaller frees bytes
        total_gain += gain
    return dict(layers=sorted(taken), extra_bytes=used, gain=total_gain, uniform_sensitivity=sens is None,
                n_layers=len(taken), base_total=sum(ne * b["blob"] for b in base.values()))


def hybrid_rows(base, donor, taken, donor_shard=None):
    """Hybrid manifest rows: the donor's (gu, d, blob, offsets) for taken layers, the base's otherwise.  Offsets of a taken layer
    stay the donor GGUF's (the pack builder rewrites the arena offsets); the shard column names the donor file."""
    out, off = [], 0
    for l in sorted(base):
        r = dict(donor[l] if l in taken else base[l])
        r["off"] = off
        off += NE * r["blob"]
        shard = (donor_shard if l in taken and donor_shard else r.get("shard"))
        out.append("%d %d %d %d %d %d %d %d%s" % (l, r["gu"], r["d"], r["off"], r["blob"], r["gate_off"], r["up_off"], r["down_off"],
                                                  " " + shard if shard else ""))
    return out, off


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--sens")
    ap.add_argument("--extra-gib", type=float, default=4.0)
    ap.add_argument("--manifest")
    ap.add_argument("--donor-shard")
    a = ap.parse_args(argv)
    _, base = parse_manifest(open(a.base, encoding="utf-8").read())
    head, donor = parse_manifest(open(a.donor, encoding="utf-8").read())
    sens = json.load(open(a.sens, encoding="utf-8")) if a.sens else None
    p = plan(base, donor, sens, int(a.extra_gib * (1 << 30)))
    p["extra_gib"] = p["extra_bytes"] / (1 << 30)
    p["note"] = ("PROPOSAL (lossy vs the pure Q2_0 pack: a different quant of those layers); premise unverified: donor experts share the "
                 "base's channel basis; gate by KL against the donor-only (IQ3_S) pack and the Q2_0 pack")
    if a.manifest:
        rows, total = hybrid_rows(base, donor, set(p["layers"]), a.donor_shard)
        with open(a.manifest, "w", encoding="utf-8", newline="\n") as f:
            f.write("# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
                    "(n_expert 512, total %d; HYBRID PLAN of q20_hybrid_plan.py, not a built pack)\n" % total)
            f.write("\n".join(rows) + "\n")
        p["manifest"] = a.manifest
    json.dump(p, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
