#!/usr/bin/env python3
"""layer_sens.py - per-layer SENSITIVITY of the expert quant, measured with hybrid packs (branch dm-quant, 2026-12-03).

Cheap definition (HAWQ-style 'what does this layer cost', measured instead of a Hessian proxy): take the REFERENCE pack (IQ3_S), swap ONE GROUP of layers to the
lower quant (Q2_0 experts, offsets from the Q2_0 pack: tools/pancake/hybrid_pack.py), teacher-force the SAME text (written by the reference) through it and
compare with the reference scored twice (the noise).  Per arm:
  mismatch      share of positions where the arm's argmax is not the forced token (the token-forcing gate's own number)
  agree_ref     share where the arm's argmax equals the REFERENCE arm's argmax at the same position
  nll_gap       mean( logp_ref(forced) - logp_arm(forced) ) over the common positions, nats/token: a first-order stand-in for KL(ref || arm) on the forced
                text (E over the reference's greedy text, not over its distribution: biased, monotone; the TSVs carry only the top-2 logprobs, so a true
                full-vocabulary KL cannot be computed from them)
  ppl_ratio     exp(nll_gap): perplexity of the arm on the reference text relative to the reference's
The noise is the same numbers for ref-a vs ref-b (token forcing noise 0.011 pt on mismatch, T-qgiq3s).  A group whose nll_gap and mismatch delta are inside
the noise is 'free' to downgrade.  Layer values: a group's measured value is shared equally by its layers (ADDITIVITY IS AN ASSUMPTION; round 2 'refine' re-measures
the top groups layer by layer).  Output sens.json {"<layer>": damage} feeds q20_hybrid_plan.py --sens (its 'gain' = what upgrading that layer removes) and the
downgrade planner below.
Cost (ESTIMATE, not measured): one arm = one engine start + 48 prompts (~9K tokens) = ~9 min (qgiq3s: 6 starts in 52 min).  48 layers: groups of 4 = 12 arms ~1.8 h;
single layers = 48 arms ~7 h.  Perplexity gate (Avalon README, 8 x 4096 tokens en/fr/code) needs a corpus set: see box-quant/README.

usage
  layer_sens.py arms   --template SPEC.json [--template-arm ref] --group 4 --n-layers 48 --ref-name iq3 --low-name q20 --out-spec OUT.json --out-script build.sh
                       --src iq3 PACKDIR SHARD1 --src q20 PACKDIR SHARD1 --data DIR --hybrid-tool PATH [--layers 0-3,8]  [--tag dmsens] [--explicit NAME=LAYERS ...]
  layer_sens.py analyze --out DIR --ref-a ref-a.tsv --ref-b ref-b.tsv --arm NAME:LAYERS ... [--json sens.json]   (arms found as DIR/NAME.tsv)
  layer_sens.py refine  --sens sens.json --top 3 --group 4  -> layers of the top groups to measure one by one
  layer_sens.py prior --ref-table N.txt --low-table L.txt   -> engine-free prior from the author's per-layer bit allocation
  layer_sens.py downgrade --sens sens.json --ref-table N.txt --low-table L.txt --budget-gib 8 [--noise-nll 0.0005]  -> layers to take from the low pack (cheapest damage per GiB saved)
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accept_model as AM  # noqa: E402
import hybrid_pack as HP  # noqa: E402


def group_layers(n_layers, group, only=None):
    layers = sorted(only) if only is not None else list(range(n_layers))
    return [layers[i:i + group] for i in range(0, len(layers), group)]


def fmt_layers(ls):
    """[0,1,2,3,8] -> '0-3,8'"""
    out, i = [], 0
    ls = sorted(ls)
    while i < len(ls):
        j = i
        while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
            j += 1
        out.append(str(ls[i]) if i == j else "%d-%d" % (ls[i], ls[j]))
        i = j + 1
    return ",".join(out)


def arm_tag(tag, ls):
    return "%s-L%s" % (tag, fmt_layers(ls).replace(",", "_"))


def cmd_arms(a):
    tpl = json.load(open(a.template))
    base_arm = tpl["arms"][a.template_arm]
    src = {n: (p, s) for n, p, s in a.src}
    only = HP.parse_layers(a.layers, a.n_layers) if a.layers else None
    groups = group_layers(a.n_layers, a.group, only)
    names = {}
    for ex in a.explicit or []:        # --explicit NAME=LAYERS: named hybrids (the gate of a chosen plan), instead of the group sweep
        nm, _, ls = ex.partition("=")
        groups = [] if not names else groups
        names[nm] = sorted(HP.parse_layers(ls, a.n_layers))
    if names:
        groups = list(names.values())
    spec = {k: v for k, v in tpl.items() if k != "arms"}
    spec["note"] = ("per-layer sensitivity by layer_sens.py: arm 'ref' = pure %s pack, every other arm = the %s pack with the layers of its name taken from the %s pack "
                    "(hybrid_pack.py). NOT RUN. " % (a.ref_name, a.ref_name, a.low_name)) + spec.get("note", "")[:300]
    spec["arms"] = {"ref": json.loads(json.dumps(base_arm))}
    script = ["#!/bin/sh", "# built by layer_sens.py arms: one hybrid pack per arm (new directories only; links, no expert bytes copied)", "set -u"]
    data = a.data.rstrip("/")
    prim = os.path.basename(src[a.ref_name][1])
    for ls in groups:
        tag = next((n for n, v in names.items() if v == ls), None) or arm_tag(a.tag, ls)
        pack, models = "%s/packs/%s" % (data, tag), "%s/models/%s" % (data, tag)
        arm = json.loads(json.dumps(base_arm))
        args = arm["args"]
        args["--pack"] = pack
        args["--native"] = "%s/%s" % (models, prim)
        args["--ple-gguf"] = "%s/%s" % (models, prim.replace("-00001-of-", "-00002-of-"))
        arm["config"]["tokenizer"] = pack + "/tokenizer"
        arm["config"]["log"] = arm["config"]["log"].replace("engine-ref.log", "engine-%s.log" % tag)
        spec["arms"][tag] = arm
        script.append("${DM_PY:-python3} %s build --out-pack %s --out-models %s --source %s %s %s --source %s %s %s --default %s --take %s %s --dense-from %s --native-source %s --link ${DM_LINK:-symlink} "
                      "|| echo FAILED %s" % (a.hybrid_tool, pack, models, a.ref_name, *src[a.ref_name], a.low_name, *src[a.low_name], a.ref_name, a.low_name,
                                             fmt_layers(ls), a.ref_name, a.ref_name, tag))
    json.dump(spec, open(a.out_spec, "w"), indent=1)
    open(a.out_script, "w", newline="\n").write("\n".join(script) + "\n")
    print("%d arms (+ ref): %s" % (len(groups), ", ".join(fmt_layers(g) for g in groups)))
    return 0


def metrics(ref, arm):
    """-> dict for one arm TSV (as loaded by accept_model.load_tsv) against the reference scoring"""
    n = mis = same = 0
    gap = 0.0
    for rid, rows in arm.items():
        rr = {p: (t, lp, am) for p, t, lp, am in ref.get(rid, [])}
        for pos, tgt, lp, am in rows:
            if pos not in rr:
                continue
            n += 1
            mis += am != tgt
            same += am == rr[pos][2]
            gap += rr[pos][1] - lp
    if not n:
        raise ValueError("no common positions")
    g = gap / n
    return dict(positions=n, mismatch_pct=round(100.0 * mis / n, 4), agree_ref_pct=round(100.0 * same / n, 4), nll_gap=round(g, 6), ppl_ratio=round(math.exp(g), 6))


def analyze(ref_a, ref_b, arms):
    """arms: {name: (layers, tsv dict)} -> (noise, per-arm metrics, sens {layer: damage})"""
    noise = metrics(ref_a, ref_b)
    base_mis = metrics(ref_a, ref_a)["mismatch_pct"]
    per, sens = {}, {}
    for name, (layers, t) in arms.items():
        m = metrics(ref_a, t)
        m["mismatch_delta_pt"] = round(m["mismatch_pct"] - base_mis, 4)
        m["layers"] = layers
        m["above_noise"] = bool(m["nll_gap"] > 2 * abs(noise["nll_gap"]) or m["mismatch_delta_pt"] > 2 * abs(noise["mismatch_pct"] - base_mis))   # either column
        per[name] = m
        for l in layers:     # additivity assumption: the group's damage shared equally
            sens[str(l)] = round(max(m["nll_gap"], 0.0) / len(layers), 8)
    return noise, per, sens


def cmd_analyze(a):
    ref_a, ref_b = AM.load_tsv(a.ref_a), AM.load_tsv(a.ref_b)
    arms = {}
    for spec in a.arm:
        name, _, ls = spec.partition(":")
        arms[name] = (sorted(HP.parse_layers(ls, 10 ** 6)), AM.load_tsv(os.path.join(a.out, name + ".tsv")))
    noise, per, sens = analyze(ref_a, ref_b, arms)
    print("noise (ref-b vs ref-a): %s" % json.dumps(noise))
    for name, m in sorted(per.items(), key=lambda kv: -kv[1]["nll_gap"]):
        print("%-28s layers %-14s nll_gap %.5f ppl x%.4f mismatch %.3f%% (delta %+.3f pt) agree_ref %.2f%% %s" % (
            name, fmt_layers(m["layers"]), m["nll_gap"], m["ppl_ratio"], m["mismatch_pct"], m["mismatch_delta_pt"], m["agree_ref_pct"],
            "ABOVE NOISE" if m["above_noise"] else "inside noise"))
    if a.json:
        json.dump(sens, open(a.json, "w"), indent=1, sort_keys=True)
    print("LAYER_SENS_DONE")
    return 0


def cmd_refine(a):
    sens = json.load(open(a.sens))
    groups = {}
    for l, v in sens.items():
        groups.setdefault(int(l) // a.group, []).append((int(l), v))
    ranked = sorted(groups.values(), key=lambda g: -sum(v for _, v in g))
    print(fmt_layers([l for g in ranked[:a.top] for l, _ in g]))
    return 0


def parse_tables(ref_table, low_table):
    _, _, r = HP.parse_manifest(open(ref_table).read())
    _, _, l = HP.parse_manifest(open(low_table).read())
    return r, l


def downgrade_plan(sens, ref_rows, low_rows, budget_bytes, ne=512, noise=0.0):
    """take layers from the LOW pack to free `budget_bytes` of arena at the least damage: greedy by damage per freed byte (a layer whose damage is <= noise is free)."""
    cand = []
    for l, r in ref_rows.items():
        if l not in low_rows:
            continue
        freed = ne * (r["blob"] - low_rows[l]["blob"])
        if freed <= 0:
            continue
        d = float(sens.get(str(l), 0.0))
        cand.append((0.0 if d <= noise else d / freed, l, freed, d))
    cand.sort()
    taken, freed_tot, dmg = [], 0, 0.0
    for _, l, f, d in cand:
        if freed_tot >= budget_bytes:
            break
        taken.append(l)
        freed_tot += f
        dmg += d
    return dict(layers=sorted(taken), freed_bytes=freed_tot, damage_nll_sum=round(dmg, 6), additive=True)


def cmd_downgrade(a):
    r, l = parse_tables(a.ref_table, a.low_table)
    p = downgrade_plan(json.load(open(a.sens)), r, l, int(a.budget_gib * 2 ** 30), noise=a.noise_nll)
    p["freed_gib"] = round(p["freed_bytes"] / 2 ** 30, 3)
    p["take"] = fmt_layers(p["layers"])
    print(json.dumps(p, indent=1))
    return 0


def prior_from_tables(ref_rows, low_rows):
    """FREE PRIOR, no engine: the pack author's own per-layer bit allocation (IQ3_S pack: IQ4_XS/IQ3_S/IQ3_XXS layers vs IQ2_S) is a sensitivity ranking.  damage prior =
    the bytes the reference spends above the low pack in that layer, normalised to a sum of 1 (0 where the reference is not larger).  Use only to order the first sweep or as
    the tie-break of the planner; the measured table replaces it."""
    d = {l: max(r["blob"] - low_rows[l]["blob"], 0) for l, r in ref_rows.items() if l in low_rows}
    t = sum(d.values()) or 1
    return {str(l): round(v / t, 8) for l, v in sorted(d.items())}


def cmd_prior(a):
    r, l = parse_tables(a.ref_table, a.low_table)
    print(json.dumps(prior_from_tables(r, l), indent=1, sort_keys=True))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("arms")
    p.add_argument("--template", required=True)
    p.add_argument("--template-arm", default="ref")
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=48)
    p.add_argument("--layers")
    p.add_argument("--ref-name", default="iq3")
    p.add_argument("--low-name", default="q20")
    p.add_argument("--src", nargs=3, action="append", metavar=("NAME", "PACKDIR", "SHARD1"), required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--hybrid-tool", required=True)
    p.add_argument("--tag", default="dmsens")
    p.add_argument("--explicit", action="append", help="NAME=LAYERS: a named hybrid (gate of a plan) instead of the group sweep")
    p.add_argument("--out-spec", required=True)
    p.add_argument("--out-script", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--out", required=True)
    p.add_argument("--ref-a", required=True)
    p.add_argument("--ref-b", required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--json")
    p = sub.add_parser("refine")
    p.add_argument("--sens", required=True)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--group", type=int, default=4)
    p = sub.add_parser("downgrade")
    p.add_argument("--sens", required=True)
    p.add_argument("--ref-table", required=True)
    p.add_argument("--low-table", required=True)
    p.add_argument("--budget-gib", type=float, required=True)
    p.add_argument("--noise-nll", type=float, default=0.0)
    p = sub.add_parser("prior")
    p.add_argument("--ref-table", required=True)
    p.add_argument("--low-table", required=True)
    a = ap.parse_args(argv)
    return {"prior": cmd_prior, "arms": cmd_arms, "analyze": cmd_analyze, "refine": cmd_refine, "downgrade": cmd_downgrade}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
