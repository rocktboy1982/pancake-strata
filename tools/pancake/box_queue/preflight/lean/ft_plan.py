#!/usr/bin/env python3
"""ft_plan.py - the FLAG-TUNING screen plan as DATA (stacks, slices, arms) + the abtest spec renderer.  PC-written 2026-12-05, NOT RUN on the box, stdlib only.

One source for: the spec generator (ft_gen_specs.py), SCREEN-PLAN.md numbers, the queue script (ft_queue.py) and the stack/profile step.
Everything here is a SCREEN (speed first).  Labels: SRC = where the arm comes from (register note / ledger id / LEADS id / spec id, read 2026-12-05); EST = quoted from a doc or marked ESTIMATE;
PROOF = a regex of an engine log line that was READ IN THE SOURCE of origin/dev-v0227 (file named in the note), or 'environ' (the harness passed the variable: checked by ft_envsample.sh) .
Class = register exactness class E0 / E1 / LOSSY, or UNKNOWN (no class in the register: the screen must not be read as an exactness claim; the text-hash check of ft_sum.py reports it).
"""
import copy, json, os

D = "/home/dan/clone-of-d/pancake-box/leads-test"
DATA = "<STRATA_DATA>"

# --------------------------------------------------------------------------- stacks
ROCM102 = {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2", "ROCM_PATH": "/opt/rocm/core-10.2"}      # abtest reads STRATA_ROCM_ROOT per arm (abtest.py rocm_root_for_config): a 10.2 binary without it is run on core-10.0 libs = VOID
TABLE102 = {"STRATA_HIPBLASLT_TUNING": D + "/dev27wt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"}   # 73-row retuned table (MOD_PLAN: no table = -23% prefill on 10.2); the preset's own 100401 path would be wrong for 10.2
TABLE_PROOF = r"prefill gemm: hipBLASLt tuning enabled \(\d+ rows, gfx1100, version 100500\)"      # proof line of spec 1110 (rocm102-tuned)
ENV_STACK = {"STRATA_DECODE_TIMING": "1", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4", "STRATA_DF2_GEMM_NCOLS": "1"}
ARGS_STACK = {"--adapt-every": "1", "--adapt-swaps": "32"}
IQ3_ARGS = {"--pack": DATA + "/packs/iq3_s", "--native": DATA + "/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "--ple-gguf": DATA + "/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"}
IQ3_CFG = {"tokenizer": DATA + "/packs/iq3_s/tokenizer", "model_name": "qwen3.8-flash-next-iq3_s"}
Q36_CFG = {"tokenizer": DATA + "/packs/qwen36-ud-q4_k_xl/tokenizer"}

STACKS = {
    "iq2xs": dict(title="IQ2_XS daily stack (exact tier stack of spec 1600: ADAPT_SWAPS_AUTO + PROMPT_TAIL W64 + KMISS 2,4 + DF2_GEMM_NCOLS 1, --adapt-every 1 --adapt-swaps 32)",
                  preset="configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json", env=ENV_STACK, args=ARGS_STACK, config={}, engine="flashnext", cap=None, rocm="102", table=True,
                  cases=["short", "edit", "longdec32k"], binary="build-dev27-102", min_per_start=2.3),
    "iq3s": dict(title="IQ3_S exact arena recipe (pancake-iq3: stack + STRATA_RAM_KEEP_GIB=2 + STRATA_ADAPT_OVERLAP=1, 58G scope cap)",
                 preset="configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json", env=dict(ENV_STACK, STRATA_RAM_KEEP_GIB="2", STRATA_ADAPT_OVERLAP="1"),
                 args=dict(IQ3_ARGS, **ARGS_STACK), config=IQ3_CFG, engine="flashnext", cap="58G", rocm="102", table=True,
                 cases=["short", "edit", "longdec32k"], binary="build-dev27-102", min_per_start=3.0),
    "q36q4": dict(title="Qwen3.6 UD-Q4_K_XL on the q36 engine (spec 1600 base: --mtp 2, --max-context 131072)",
                  preset="configs/pancake/qwen36-ud-q4_k_xl-q36-box.json", env={"STRATA_DECODE_TIMING": "1"},
                  args={"--native": "/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "--max-context": "131072", "--mtp": "2"},
                  config=dict(Q36_CFG, model_name="qwen3.6-35b-a3b"), engine="q36", cap=None, rocm="102", table=False, cases=["short", "edit", "longdec32k"], binary="build-dev27-102", min_per_start=2.5),
    "q36orn": dict(title="Ornith-1.5-35B Q4_K_M on the q36 engine (spec 1462 base)",
                   preset="configs/pancake/qwen36-ud-q4_k_xl-q36-box.json", env={"STRATA_DECODE_TIMING": "1"},
                   args={"--native": "/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf", "--max-context": "131072", "--mtp": "2"},
                   config=dict(Q36_CFG, model_name="ornith-1.5-35b-a3b"), engine="q36", cap=None, rocm="102", table=False, cases=["short", "edit", "longdec32k"], binary="build-dev27-102", min_per_start=2.5),
    "ink": dict(title="Inkling-2-Mini SQ-10 on bin/ink-dev27.bin (engine --bench harness of the ink packages; abtest cannot drive strata-inkling)", preset="", env={}, args={}, config={}, engine="ink", cap=None,
                cases=["prefill4k", "prefill32k", "decode4k", "decode32k"], binary="bin/ink-dev27.bin", min_per_start=0.75),
    # Qwen4: base is the preset + exe of the q4 package (newdev\qwen4box q4_spec.py writes DIR/q4-preset-<route>.json); this generator only adds arms (env / args / config overrides)
    "q4": dict(title="Qwen4-35B-A3B IQ4_XS on the generic engine at -DSTRATA_GEOMETRY=q4_lite (preset of newdev\\qwen4box q4_spec.py; MTP proof first)",
               preset="<Q4_PRESET>", env={}, args={}, config={}, engine="q4", cap=None, cases=["short", "edit", "longdec32k"], binary="build-q4l-102", min_per_start=3.0),
}

# --------------------------------------------------------------------------- arm helper
def A(name, env=None, args=None, cls="UNKNOWN", proof=None, penv=None, src="", est=None, note="", ref=None, needs=None, lossy=False, config=None, control=False):
    """penv = environ-proof pairs (default: the env items of the arm); proof = engine-log regexes (empty list + penv = environ proof only)"""
    return dict(name=name, env=env or {}, args=args or {}, cls=cls, proof=proof or [], penv=(penv if penv is not None else dict(env or {})), src=src,
                est=est or ("no number in the docs; screen band -5..+5 (ESTIMATE: single-run noise 3-5%, T-2122)"), note=note, ref=ref, needs=needs or [], lossy=lossy, config=config or {}, control=control)


def S(sid, stack, title, arms, cases=None, prefill=False, est_min=None, follow="the ONE follow-up per winner (owner 2026-12-04): confirm n>=3 + text/KL check, queued only after the screen shows PROMOTE", lossy=False, depends=None, kind="abtest"):
    return dict(id=sid, stack=stack, title=title, arms=arms, cases=cases, prefill=prefill, est_min=est_min, follow=follow, lossy=lossy, depends=depends or [], kind=kind)


LANE = "strata ctx-gate: "
SLICES = []

# ----------------------------- IQ2_XS decode (exact members, runtime env, CPU kernel schedules, context gates)
SLICES.append(S("iq2-d1", "iq2xs", "decode: runtime env, context gates, CPU row schedules, KV hold, event wait", [
    A("hsa-int0", env={"HSA_ENABLE_INTERRUPT": "0"}, cls="E0", src="LEADS E1 (spec 540 written, NOT RUN)", est="LEADS E1: 'guess 0 to +1.5% decode at the cost of one spinning core' [unverified]",
      note="runtime scheduling only; a spinning core: judge short/edit first, longdec32k must not lose (LEADS E1 screen rule)"),
    A("kmiss8k", env={"STRATA_ADAPT_KMISS_MAX_CTX": "8192"}, cls="E1", proof=[r"strata ctx-gate: KMISS gated off \d+ windows"], src="register note + spec 1031 (ctx-gate), no ledger row measures it",
      note="placement only (register); the gate acts only past request position 8192, so judge longdec32k; the proof line prints at the end of a gated request"),
    A("swaps8k", env={"STRATA_ADAPT_SWAPS_AUTO_MAX_CTX": "8192"}, cls="E1", src="register note + spec 1031", note="placement only; acts past position 8192 (longdec32k); no known log line: environ proof only"),
    A("kvhold", env={"STRATA_KV_GROW_HOLD": "1"}, cls="UNKNOWN", src="register note ([checked] opt-in)", note="memory policy: keeps K/V as long as the longest parked conversation; effect expected on edit / after long, no log line known (environ proof)"),
    A("gupair", env={"STRATA_IQ2XS_GUPAIR": "1"}, cls="E0", proof=[r"strata cpu: IQ2_XS gate/up rows: scale table (on|off) \(STRATA_IQ2XS_SCTAB\), gate\+up pair on \(STRATA_IQ2XS_GUPAIR\)"], src="T-1906 (host parity PASS only; no speed row), iq_avx2.cpp proof line",
      est="Amdahl: CPU pool exposed = 12.4% of the decode period (T-2008); a 10% faster CPU row kernel is <= +1.2% end to end (ESTIMATE from that row)", note="bitwise equal to the default per the register note: the text hash must match the base"),
    A("sctab", env={"STRATA_IQ2XS_SCTAB": "1"}, cls="E0", proof=[r"strata cpu: IQ2_XS gate/up rows: scale table on \(STRATA_IQ2XS_SCTAB\)"], src="T-1906 (host parity PASS only)", est="same Amdahl bound as gupair (<= +1.2%)"),
    A("ew-ref", args={"--draft": "auto"}, cls="UNKNOWN", src="control for ew", note="CONTROL ARM: --draft auto without the switch (EVENT_WAIT acts only with --draft auto); compare ew against THIS arm, not against base", needs=["owner check: the preset drafts with --spec/--mtp; --draft auto is accepted by the engine (register note)"], control=True),
    A("ew", env={"STRATA_EVENT_WAIT": "1"}, args={"--draft": "auto"}, cls="UNKNOWN", ref=["ew-ref"], src="register note (MOD_PLAN section 6 item 17, stage s_untested_c_eventwait): untested",
      note="the next window's device stream waits on an event instead of a host sync of the drafter stream; no log line: environ proof"),
], est_min=28, lossy=False))

# ----------------------------- IQ2_XS prefill A: dense GEMM variants + expert kernel queue (all claimed bit-identical)
SLICES.append(S("iq2-p1", "iq2xs", "prefill: dense GEMM variants (kernel_bk64) and the native_h11p dynamic item queue", [
    A("xswz", env={"STRATA_PF_XSWZ": "1"}, cls="E0", proof=[r"strata prefill: STRATA_PF_XSWZ=1 on: kernel_bk64 LDS tile XOR-swizzled"], src="T-2018 (QUEUED, NOT RUN; spec 1062)", est="T-2018 verdict column: 'PENDING TEST: low prospects'", note="isolates XSWZ (needed by SCHED 1/2): bit-identical per hip_prefill_wmma_gemm_parity"),
    A("sched1", env={"STRATA_PF_XSWZ": "1", "STRATA_PF_SCHED": "1"}, cls="E0", ref=["xswz"], proof=[r"strata prefill: STRATA_PF_SCHED=1 on: kernel_bk64"], src="T-2018", est="T-2018: low prospects"),
    A("sched3", env={"STRATA_PF_SCHED": "3"}, cls="E0", proof=[r"strata prefill: STRATA_PF_SCHED=3 on: kernel_bk64"], src="T-2018", est="T-2018: low prospects", note="SCHED 3 = s_setprio during the WMMA phase (register: no XSWZ needed)"),
    A("nts1", env={"STRATA_PF_NTSTORE": "1"}, cls="E0", proof=[r"strata prefill: STRATA_PF_NTSTORE=1 on: kernel_bk64 epilogue"], src="T-2018", est="T-2018: low prospects"),
    A("nts2", env={"STRATA_PF_NTSTORE": "2"}, cls="E0", proof=[r"strata prefill: STRATA_PF_NTSTORE=2 on: kernel_bk64 epilogue"], src="T-2018", est="T-2018: low prospects"),
    A("tilesel", env={"STRATA_PF_TILESEL": "1"}, cls="E0", proof=[r"strata prefill: STRATA_PF_TILESEL=1 on: 128 x 128 tile"], src="T-2018", est="T-2018: low prospects"),
], cases=["short", "edit", "long64k"], prefill=True, est_min=33))
SLICES.append(S("iq2-p3", "iq2xs", "prefill: native_h11p dynamic item queue, hipBLASLt descriptor cache, hipBLASLt-vs-dense dispatch", [
    A("dynq", env={"STRATA_NH_DYNQ": "1"}, cls="E0", proof=[r"strata: native_h11p dynamic item queue on \(STRATA_NH_DYNQ=1\)"], src="T-2019 (QUEUED, NOT RUN; spec 1063)", est="T-2019 verdict column: 'expected DYNQ +0.2..0.7% end to end' (the register note says +1..3% of the kernel)",
      note="needs STRATA_PF_F16=2 prompt experts (the gfx1100 default per the kn spec note); the proof line says whether the kernel ran"),
    A("desccache", env={"STRATA_HIPBLASLT_DESC_CACHE": "1"}, cls="E0", proof=[r"prefill gemm: hipBLASLt descriptor cache on, at most \d+ shapes"], src="register note (fork default, 'no measured gain recorded'); LEADS 1552", est="no gain recorded anywhere (register note); prompt GEMM launches only"),
    A("pfdisp-table", env={"STRATA_PF_DISPATCH": "table"}, cls="E1", src="T-2093 / MOD_PLAN dm-disp row (CODED; library vs OUR dense kernel per shape NOT measured)", est="MOD_PLAN dm-disp row: 'ceiling about 0..1.5% prefill'", note="needs the bf16 dense kernel of dm-disp in the binary: proof = no 'cannot open STRATA_PF_DISPATCH_TABLE' line"),
    A("pfdisp-auto", env={"STRATA_PF_DISPATCH": "auto"}, cls="E1", src="MOD_PLAN dm-disp row", est="MOD_PLAN dm-disp row: 'ceiling about 0..1.5% prefill'"),
], cases=["short", "edit", "long64k"], prefill=True, est_min=26))

# ----------------------------- IQ2_XS prefill B: prompt attention fragments, lend, dispatch
SLICES.append(S("iq2-p2", "iq2xs", "prefill: prompt attention fragments (control arm first), VRAM lend share", [
    A("pa-ref", env={"STRATA_HIP_WMMA": "1", "STRATA_PA_TRIM": "2", "STRATA_PA_RPF": "1"}, cls="UNKNOWN", src="control for pa-vfrag / pa-kcvt (register: both need PA_TRIM >= 2 and PA_RPF on, and HIP_WMMA=1)",
      note="CONTROL ARM; HIP_WMMA tested MUDDY earlier (T-2095): this arm is only the reference of the two fragment arms; it is also a screen of the WMMA attention path itself", control=True),
    A("pa-vfrag", env={"STRATA_HIP_WMMA": "1", "STRATA_PA_TRIM": "2", "STRATA_PA_RPF": "1", "STRATA_PA_VFRAG": "1"}, cls="E0", ref=["pa-ref"], proof=[r"strata: the prompt attention fragment variants: STRATA_PA_VFRAG on"], src="T-2017 (QUEUED, NOT RUN; spec 1061)", est="T-2017: attn-tests first; no gain number in the docs"),
    A("pa-kcvt", env={"STRATA_HIP_WMMA": "1", "STRATA_PA_TRIM": "2", "STRATA_PA_RPF": "1", "STRATA_PA_KCVT": "1"}, cls="E0", ref=["pa-ref"], proof=[r"STRATA_PA_KCVT on"], src="T-2017", est="T-2017: no gain number"),
    A("lend70", env={"STRATA_PREFILL_LEND_PCT": "70"}, cls="E1", src="register (default 85, tunable); LEADS B10 'already PREFILL_LEND_PCT + TIER_REWARM'", note="placement: the share of resident decode cache lent to the prompt buffers; no log line known (environ proof)"),
    A("lend100", env={"STRATA_PREFILL_LEND_PCT": "100"}, cls="E1", src="register", note="as lend70; judge the edit case after the long prompt too"),
], cases=["short", "edit", "long64k"], prefill=True, est_min=29))

# ----------------------------- IQ2_XS lossy (screen speed only; a gate only if a lossy arm wins)
SLICES.append(S("iq2-l1", "iq2xs", "LOSSY members (speed screen only): ECAP context cap, vector silu exp", [
    A("ecap-ref", env={"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}, cls="LOSSY", lossy=True, src="positives: ECAP lowered gate (T-1887 T-1889 T-1896)", note="CONTROL ARM of ecap-ctx8k (the lossy base)", control=True),
    A("ecap-ctx8k", env={"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_VERIFY_ECAP_MAX_CTX": "8192"}, cls="LOSSY", lossy=True, ref=["ecap-ref"], src="register note + spec 1031: no cap in verify windows from position 8192",
      proof=[r"strata ctx-gate: ECAP gated off \d+ windows"], note="the proof regex is UNVERIFIED (the register names the member 'ECAP'); a miss = environ proof only", est="no number in the docs; expected to cost the long-context ECAP gain and buy quality at long context"),
    A("vexp", env={"STRATA_IQ_SILU_VEXP": "1"}, cls="LOSSY", lossy=True, proof=[r"strata cpu: gate/up rows: vectorised silu exp on"], src="T-1774 (compile + bound test only)", est="same Amdahl bound as gupair (<= +1.2% end to end, ESTIMATE)", note="not bitwise, rel bound 4e-7 (register): tiny; kept as the one cheap CPU-kernel lossy arm"),
], est_min=20, lossy=True))

# ----------------------------- Qwen3.6 (q36 engine) Q4_K_XL: decode + prefill/TTFT
SLICES.append(S("q36-d1", "q36q4", "q36 decode: MTP width, CPU threads, hybrid rows, expert VRAM", [
    A("mtp1", args={"--mtp": "1"}, cls="E0", src="engine arg (q36_engine.cu:5935); T-2131 base uses 2", est="no number in the docs for this card (T-2131 has acceptance 0.75 short / 0.95 edit at width 2)", proof=[r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU"]),
    A("mtp3", args={"--mtp": "3"}, cls="E0", src="engine arg", proof=[r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU"]),
    A("mtp4", args={"--mtp": "4"}, cls="E0", src="engine arg", proof=[r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU"]),
    A("cpu8", args={"--cpu-threads": "8"}, cls="E0", src="engine arg (q36_engine.cu:5947); box CPU = 5950X 16C/32T", note="CPU pool of the hybrid placement; default is the engine's own (not read: UNVERIFIED)"),
    A("cpu24", args={"--cpu-threads": "24"}, cls="E0", src="engine arg"),
    A("hrows64", args={"--hybrid-rows": "64"}, cls="E0", src="engine arg (q36_engine.cu:5954); T-2131 table: CPU batch rows <= 128 (Q4_K_XL)", note="rows per CPU batch: placement/batching only"),
    A("hrows256", args={"--hybrid-rows": "256"}, cls="E0", src="engine arg"),
    A("expvram+", args={"--expert-vram": "<EXPERT_VRAM_PLUS>"}, cls="E0", src="engine arg (GiB of routed experts in VRAM); T-2131/T-2132 logs: 74 resident experts at fp32 KV", note="VALUE UNVERIFIED: read the engine's current figure from the base arm's log (the 'tier' line) and set base+0.5 GiB; the arm is INERT-detected by the resident-expert count line", needs=["owner/PC: set the value from the base log"]),
], est_min=30))
SLICES.append(S("q36-p1", "q36q4", "q36 prefill / TTFT: prompt chunk, post-prompt swaps cap, GDN checkpoint interval", [
    A("chunk1024", env={"STRATA_Q36_CHUNK": "1024"}, cls="E1", src="q36_engine.cu:6079 (default 2048 in hybrid mode; 512 = old default)", est="no number in the docs"),
    A("chunk4096", env={"STRATA_Q36_CHUNK": "4096"}, cls="E1", src="q36_engine.cu:6079 (max 4096)"),
    A("pswaps0", env={"STRATA_Q36_PROMPT_SWAPS": "0"}, cls="E1", src="LEADS gputier 5f7c616102 (T-634 old line, 'untested' on this line); unset = 2048, 0 = no cap", note="cap of the hybrid rebalance after a prompt: judge edit and short after long64k"),
    A("pswaps512", env={"STRATA_Q36_PROMPT_SWAPS": "512"}, cls="E1", src="as pswaps0"),
    A("ckpt2k", env={"STRATA_Q36_CKPT_EVERY": "2048"}, cls="E0", src="q36_engine.cu:2646 (default 4096): GDN state checkpoints = warm prefix reuse", note="effect on edit/TTFT only; costs state copies"),
    A("ckpt8k", env={"STRATA_Q36_CKPT_EVERY": "8192"}, cls="E0", src="as ckpt2k"),
], cases=["short", "edit", "long64k"], prefill=True, est_min=26))

# ----------------------------- Inkling (own bench harness: abtest cannot drive strata-inkling): slices are ft_ink_run.sh arm tables
INK_PROOF = "[ink-hip] dispatch guard: max_prefill_chunk"
SLICES.append(S("ink-p1", "ink", "Inkling prefill (engine --bench): TOPUP_MOE int8 grouped MoE for small chunks, HIP_MOE_I8", [
    A("topup", env={"STRATA_INK_TOPUP_MOE": "1"}, cls="UNKNOWN", src="register #7009 (author: bit-identical to the BM=128 kernels); untested here", proof=[], note="no log line known: environ proof; prefill rows 64..256 only"),
    A("topup1k", env={"STRATA_INK_TOPUP_MOE": "1", "STRATA_INK_TOPUP_MAXB": "1024"}, cls="UNKNOWN", src="register #7009", note="widens the chunk range of the int8 kernels"),
    A("moei8", env={"STRATA_HIP_MOE_I8": "1"}, cls="UNKNOWN", src="register: default ON on RDNA4, OFF on RDNA3; env overrides", note="exactness class unknown: text/KL check before anything"),
], kind="ink", cases=["prefill4k", "prefill32k"], prefill=True, est_min=20, depends=["nbink-dev27 (bin/ink-dev27.bin)", "nbink-unpark"]))
SLICES.append(S("ink-d1", "ink", "Inkling decode (engine --bench, drafter off): exact fusion set, CPU split rollback, PCIe share", [
    A("fuse31", env={"STRATA_INK_DEC_FUSE": "31"}, cls="E0", src="T-2116 (tokens + ctx hash PASS for bits 1-16 = 31); MOD_PLAN: 'FUSE=31 has no bench arm yet'", est="MOD_PLAN: 'about +2..+4% at short context: LOW VALUE'"),
    A("cpusplit0", env={"STRATA_HIP_CPU_SPLIT": "0"}, cls="E1", src="register: default on (rollback)", note="flip arm: expected slower; keeps the default honest"),
    A("pcie0", env={"STRATA_INK_DEC_PCIE_SHARE": "0"}, cls="E1", src="register (-1 auto, 0 off, 0..1 fixed share)"),
    A("pcie50", env={"STRATA_INK_DEC_PCIE_SHARE": "0.5"}, cls="E1", src="register"),
    A("gqa-ref", env={"STRATA_INK_GQA_SHARED": "1"}, cls="UNKNOWN", src="T-2117 / T-2119 (measured; control of the two sub-knob arms)", note="CONTROL ARM for gqa-c64 / gqa-s32", control=True),
    A("gqa-c64", env={"STRATA_INK_GQA_SHARED": "1", "STRATA_INK_GQA_CHUNK": "64"}, cls="UNKNOWN", ref=["gqa-ref"], src="register (ink-cap sub-knob 64..8192, default 256)"),
    A("gqa-s32", env={"STRATA_INK_GQA_SHARED": "1", "STRATA_INK_GQA_SPLITS": "32"}, cls="UNKNOWN", ref=["gqa-ref"], src="register (4..32, default 16)"),
], kind="ink", cases=["decode4k", "decode32k"], est_min=24, depends=["nbink-dev27", "nbink-unpark"]))

# ----------------------------- Qwen4 (AFTER q4dl / q4make / q4proof / q4base; exe + preset are parameters)
Q4P = [r"strata serve: prompt [0-9]+ tokens"]
SLICES.append(S("q4-d1", "q4", "Qwen4 decode: MTP width / min-p, traced profile, state of HIP_FAST_DEC", [
    A("spec2", config={"qwen4_mtp_spec": 2}, cls="E0", proof=Q4P, src="QWEN4-PROGRAM F rank 3 (3090/4080 evidence says 2 best); q4base arm spec3 is the vendor default", penv={}),
    A("spec4", config={"qwen4_mtp_spec": 4}, cls="E0", proof=Q4P, src="F rank 3", penv={}),
    A("minp35", args={"--spec-min-p": "0.35"}, cls="E0", proof=Q4P, src="F rank 3 (vendor default 0.5)", penv={}),
    A("minp70", args={"--spec-min-p": "0.7"}, cls="E0", proof=Q4P, src="F rank 3", penv={}),
    A("fastdec0", env={"STRATA_HIP_FAST_DEC": "0"}, cls="UNKNOWN", src="PR 7774 smashdog (workaround of #7852); F rank 7: keep as a CONTROL arm only", note="the q4proof stage already runs this control; here it is the decode-state arm"),
    A("hcsplit0", env={"STRATA_HC_SPLIT": "0"}, cls="UNKNOWN", src="#7852 (Cayaf89: HC_SPLIT=0 no change)", note="register: research, class unknown"),
    A("trace", args={"--expert-profile": "<Q4_TRACED_PROFILE>"}, cls="E0", needs=["a traced STRP from the q4trace stage (path = --q4-traced-profile)"], proof=Q4P, src="F rank 1 (traced profile instead of uniform 40x256)", est="QWEN4-PROGRAM: 'at 59% resident decode +5..+25% (wide)', ~0..+5 at 89% (ESTIMATE of the report)", penv={}),
], est_min=36, depends=["q4dl", "q4make", "q4proof (drafts accepted > 0)", "q4base"]))
SLICES.append(S("q4-p1", "q4", "Qwen4 prefill: prompt chunk sweep, HC projection switches", [
    A("pf1024", args={"--prefill": "1024"}, cls="E0", proof=Q4P, src="F rank 4 (HIP default 1024 in q4-lite)", penv={}),
    A("pf2048", args={"--prefill": "2048"}, cls="E0", proof=Q4P, src="F rank 4", penv={}),
    A("pf8192", args={"--prefill": "8192"}, cls="E0", proof=Q4P, src="F rank 4 (5070 Ti: 8192 vs 32768 +12..+34%)", penv={}),
    A("hcdown", env={"STRATA_PF_HCDOWN": "1"}, cls="UNKNOWN", src="F rank 7 (#7920: PF_HCDOWN aborts on CUDA, believed HIP-only)", note="read the startup log for the default state first; INERT unless a proof line", needs=["the q4base log shows the default state"]),
    A("hcq8", env={"STRATA_HC_Q8": "1"}, cls="UNKNOWN", src="F rank 7; register: default ON on CUDA for UD files, gfx12/gfx1151 own rule, gfx1100 not stated"),
], cases=["short", "long3k", "long64k"], prefill=True, est_min=36, depends=["q4dl", "q4make", "q4proof (drafts accepted > 0)", "q4base"]))
SLICES.append(S("q4-p2", "q4", "Qwen4 prefill: HC region, GDN chunked scan, hipBLASLt rows for the Qwen4 shapes", [
    A("hcregion", env={"STRATA_PF_HC_REGION": "1"}, cls="UNKNOWN", src="F rank 7"),
    A("gdnchunk", env={"STRATA_GDN_CHUNKED": "1"}, cls="UNKNOWN", src="F rank 8 (30 of 40 layers are GDN); same switch as the queued Flash-Next confirm", note="read after the Flash-Next GDN_CHUNKED result"),
    A("hlt-rows", env={"STRATA_HIPBLASLT_TUNING": "<Q4_TABLE>"}, cls="E1", needs=["tuner rows for the Qwen4 shapes (q4hlt, only if the dense share >= 10%)"], src="F rank 2: gfx1100 100401 = 43 rows, 0 q4_lite rows", penv={}),
], cases=["short", "long3k", "long64k"], prefill=True, est_min=27, depends=["q4dl", "q4make", "q4proof (drafts accepted > 0)", "q4base", "q4prof (dense share >= 10% before hlt-rows)"]))

SLICES.sort(key=lambda x: x["id"])
SLICE_BY_ID = {s["id"]: s for s in SLICES}
IQ3_SOURCE_SLICES = ["iq2-d1", "iq2-p1", "iq2-p2"]      # exact members whose IQ2_XS winners are re-screened on IQ3_S (lossy winners: one IQ3_S arm each only when the owner agrees)

# --------------------------------------------------------------------------- spec renderer
def arm_spec(stack, a, exe, extra_env=None):
    st = STACKS[stack]
    env = dict(st["env"])
    if st.get("rocm") == "102":
        env.update(ROCM102)
    if st.get("table"):
        env.update(TABLE102)
    env.update(a["env"]); env.update(extra_env or {})
    args = dict(st["args"]); args.update(a["args"])
    cfg = dict(st["config"]); cfg.update(a.get("config", {}))
    d = {"exe": exe, "env": env, "args": args}
    if cfg:
        d["config"] = cfg
    return d


def base_arm(name="base"):
    return dict(name=name, env={}, args={}, cls="E0", proof=[], penv={}, src="stack base", est="", note="", ref=None, needs=[], lossy=False)


def build_spec(sl, exe, log_dir, q4_preset=None, q4_profile=None, q4_table=None, arms_filter=None):
    st = STACKS[sl["stack"]]
    arms_in = [a for a in sl["arms"] if arms_filter is None or a["name"] in arms_filter]
    cases = list(sl.get("cases") or st["cases"])
    names = ["warmup", "base"] + [a["name"] for a in arms_in] + ["base-late"]
    # the arms of the slice that are controls of others must come with their controls
    for a in arms_in:
        for r in (a.get("ref") or []):
            if r not in names:
                raise ValueError("arm %s needs its control arm %s in the slice" % (a["name"], r))
    arms, proof, forbid, predict, compare = {}, {}, {}, [], []
    rep = {"<Q4_TRACED_PROFILE>": q4_profile or "<Q4_TRACED_PROFILE>", "<Q4_TABLE>": q4_table or "<Q4_TABLE>"}

    def fix(d):
        s = json.dumps(d)
        for k, v in rep.items():
            s = s.replace(k, v)
        return json.loads(s)
    for nm in names:
        if nm in ("warmup", "base", "base-late"):
            a = base_arm(nm)
        else:
            a = next(x for x in arms_in if x["name"] == nm)
        arms[nm] = fix(arm_spec(sl["stack"], a, exe))
        arms[nm]["config"] = dict(arms[nm].get("config", {}), log="%s/%s-%s.log" % (log_dir, sl["id"], nm))
        pr = list(a["proof"])
        if st.get("table"):
            pr = [TABLE_PROOF] + pr
        if st["engine"] == "q36":
            pr = [r"strata-q36: .*tensors \(layout checked\), [0-9.]+ GiB on the GPU", r"strata-q36: tier"] + pr
        if not pr and nm != "warmup":
            pr = [r"strata serve: prompt [0-9]+ tokens"]      # the engine served (abtest LINE regex); arms whose switch has no log line are checked by the environ sampler instead
        if pr:
            proof[nm] = pr
        if a["name"] not in ("warmup", "base", "base-late") and a["name"].startswith(("sched", "nts", "xswz", "tilesel")):
            forbid[nm] = [r"is not an instantiated kernel_bk64 variant"]
        if nm not in ("warmup", "base", "base-late"):
            refs = a["ref"] or ["base", "base-late"]
            compare.append({"arm": nm, "ref": refs})
            lo, hi = -5.0, 5.0
            predict.append({"arm": nm, "case": cases[-1] if sl["prefill"] else cases[0], "lo": lo, "hi": hi, "why": "ESTIMATE: single-run noise band; doc estimate: " + (a["est"] or "none")[:150]})
    compare.append({"arm": "base-late", "ref": ["base"]})
    spec = {
        "base": st["preset"] if sl["stack"] != "q4" else (q4_preset or "<Q4_PRESET>"),
        "drift_check": True, "lossy": bool(sl["lossy"]), "prefill": bool(sl["prefill"]), "reps": 1, "cases": cases,
        "note": ("FLAG-TUNING SCREEN %s (PC-written 2026-12-05, NOT RUN): %s. Stack: %s. ONE binary %s for every arm. Arms: warmup (not scored), base, %s, base-late (null test: > 5%% = ORDER EFFECT, judge against the mean of base and base-late). "
                 "Screen rule (owner 2026-11-28/29 + task): PROMOTE needs >= +0.2%% on a case and no case below -3%% and a clean proof; INERT arm (proof absent) = not a result; E0 arms must print the same text hash as base (text identity is NOT an exactness proof: parity ctest decides). "
                 "Then at most ONE follow-up per feature per model. Sources per arm are in the slice table of SCREEN-PLAN.md." % (sl["id"], sl["title"], st["title"], exe, ", ".join(a["name"] for a in arms_in))),
        "classes": {a["name"]: a["cls"] for a in arms_in}, "arms": arms, "proof": proof, "forbid": forbid, "compare": compare, "predict": predict,
        "stop": ["an arm whose required proof line is absent = INERT, not a result", "more than two slow-regime redos in a row: stop the stage and read the box", "free disk on the nvme below 25 GiB at any time: stop the stage",
                 "base-late differs from base by more than 5%: ORDER EFFECT, judge against the mean of both; no GAIN / LOSS claim on that case", "expert cache slot count differs between arms = VOID (a smaller cache is a false loss)",
                 "engine log without a line naming the intended binary = VOID", "a PROMOTE next to a base drift above 5% is unconfirmed"],
    }
    # LEAN (PREREAD=1): no warmup start, no late arm, drift_check False (pf_lean.py; owner order 2026-12-05).  LEAN_BLOCK=K (4..6): confirm tier with K passes per start.
    if os.environ.get("PREREAD") == "1":
        import sys as _sys
        _sys.path.insert(0, os.environ.get("PF_HERE", D + "/pf"))
        import pf_lean
        spec, _dropped = pf_lean.lean_spec(spec, int(os.environ.get("LEAN_BLOCK", "0") or 0))
    return spec


def slice_minutes(sl):
    st = STACKS[sl["stack"]]
    if sl["kind"] == "ink":
        return round((1 + len(sl["arms"])) * 2 * 2 * st["min_per_start"] + 4, 1)      # (stock + arms) x 2 lengths x 2 reps x 0.75 min (inkp1triage2 mean 56 s/run incl. 64K+; 4K/32K shorter) + stock-late
    n = 3 + len([a for a in sl["arms"]])
    per = st["min_per_start"] + (1.4 if sl["prefill"] else 0.0)
    return round(n * per, 1)


if __name__ == "__main__":
    for s in SLICES:
        print("%-8s %-7s arms=%2d est=%5.1f min (derived from %.1f min/start + %s) cap 45" % (s["id"], s["stack"], len(s["arms"]), slice_minutes(s), STACKS[s["stack"]]["min_per_start"], "prefill 1.4" if s["prefill"] else "no prefill"))
