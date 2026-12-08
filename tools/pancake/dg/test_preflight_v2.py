#!/usr/bin/env python3
"""Tests of preflight_v2.py on a MINI BOX built in a temp dir (real engine logs of the box in testdata/, synthetic scripts / sources that reproduce each void class).
Run:  python3 test_preflight_v2.py     (or pytest)"""
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C            # noqa: E402
import preflight_v2 as P    # noqa: E402

CANON = "/home/dan/clone-of-d"
D = CANON + "/pancake-box/leads-test"


def w(path, text="", binary=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if binary else "w", newline="") as fh:
        fh.write(text if binary else text)


class Box:
    """mini box: td/clone/{pancake-box/leads-test, Strata-data, models}; card paths under CANON resolve through Env maps"""

    def __init__(self):
        self.td = tempfile.mkdtemp(prefix="pfv2t-")
        self.clone = os.path.join(self.td, "clone")
        self.d = os.path.join(self.clone, "pancake-box", "leads-test")
        self.logs = os.path.join(HERE, "testdata", "results")
        for rel in ("build-dev27-102/strata", "build-pf27-102/strata"):
            w(os.path.join(self.d, rel), "ELF-binary-stub STRATA_DECODE_TIMING", False)
        for pack in ("Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf", "models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
                     "Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"):
            w(os.path.join(self.clone, pack), "gguf")
        for tree in ("dev27wt", "pf27wt"):
            t = os.path.join(self.d, tree)
            w(os.path.join(t, "engine", "src", "q36.cpp"), 'getenv("STRATA_DECODE_TIMING"); getenv("STRATA_Q36_PF_GROUPED"); getenv("STRATA_Q36_REQUANT_DOWN"); getenv("STRATA_Q36_FA"); '
                                                             'getenv("STRATA_Q36_ATT_GROUPED"); getenv("STRATA_Q36_FA_HEAVY_FIRST"); getenv("STRATA_ROUTE_TAIL_SKIP"); getenv("STRATA_ROUTE_TAIL_RENORM"); '
                                                             'getenv("STRATA_ADAPT_SWAPS_AUTO"); getenv("STRATA_PROMPT_TAIL"); getenv("STRATA_PROMPT_TAIL_W"); getenv("STRATA_ADAPT_KMISS"); getenv("STRATA_DF2_GEMM_NCOLS");\n')
            w(os.path.join(t, "tools/pancake/abtest.py"), "import os\nROOT = os.environ.get('STRATA_ROCM_ROOT')\n")
            w(os.path.join(t, "tools/pancake/quality_gate.py"), "import os\nenv = dict(os.environ, LD_LIBRARY_PATH=os.environ.get('STRATA_ROCM_ROOT', '') + '/lib')\n")
            w(os.path.join(t, "terminal/tools/force_check.py"), "x = 1\n")
            w(os.path.join(t, "configs/pancake/qwen36-ud-q4_k_xl-q36-box.json"), json.dumps({"lib_dirs": ["/opt/rocm/core-10.2/lib"], "env": {}}))
            w(os.path.join(t, "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"), json.dumps({"lib_dirs": ["/opt/rocm/core-10.2/lib"], "env": {}}))
        w(os.path.join(self.d, "env-dev27-102.sh"), "export STRATA_ROCM_ROOT=/opt/rocm/core-10.2\nexport ABTEST_PYTHON=%s/dev27wt/.venv/bin/python\n" % D)
        w(os.path.join(self.d, "dev27wt/.venv/bin/python"), "py")
        w(os.path.join(self.d, "nb102/rd_run.sh"), "#!/bin/sh\n# stub of the shim: build-pos27-102 | build-dev27-102 | build-up27-102\nexit 0\n")
        w(os.path.join(self.d, "nb102x/rd_run.sh"), "#!/bin/sh\n# stub of the extended shim: build-pos27-102 | build-dev27-102 | build-up27-102 | build-pf27-102\nexit 0\n")
        w(os.path.join(self.d, "dg/dg2.py"), "# writer: results/dg/<id>.json\nOUT = 'results/dg'\n")
        os.makedirs(os.path.join(self.d, "results"), exist_ok=True)
        os.makedirs(os.path.join(self.d, "state"), exist_ok=True)
        self.facts = {"nvme_free_gib": 67.0, "mem_available_gib": 57.9, "hdd_prefixes": ["/mnt/hdd"],
                      "realpaths": {CANON + "/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf": "/mnt/hdd1/models/Ornith-1.5-35B-Q4_K_M.gguf"}}

    def env(self, **kw):
        kw.setdefault("facts", self.facts)
        return P.Env(self.d, [(CANON, self.clone)], logs=self.logs, **kw)

    def close(self):
        shutil.rmtree(self.td, ignore_errors=True)


def card(name):
    return C.load(os.path.join(HERE, "cards", name + ".json"))


def levels(F, check):
    return [f.level for f in F if f.check == check]


def msgs(F, check, level=None):
    return " || ".join(f.msg for f in F if f.check == check and (level is None or f.level == level))


def test_example_cards_pass_on_the_mini_box():
    b = Box()
    try:
        for name in ("ornith-pf-route", "q36-fa-stack", "iq2xs-tail4", "canary-v1"):
            c = card(name)
            F = P.run(c, b.env(), only=None)
            fails = [f.line() for f in F if f.level == "FAIL"]
            assert not fails, (name, fails)
        # the Ornith pack lives on the HDD: WARN, not FAIL
        F = P.run(card("ornith-pf-route"), b.env())
        assert "WARN" in levels(F, "storage") and "cold read" in msgs(F, "storage", "WARN")
        assert set(levels(F, "proofs")) == {"PASS"}, msgs(F, "proofs")
    finally:
        b.close()


def test_inert_env_arm_is_caught_with_the_launcher_evidence():          # q2hpwr: STRATA_GPU_POWER_PROFILE is read by the python launcher, not the engine
    b = Box()
    try:
        w(os.path.join(b.d, "dev27wt/terminal/serve/gpu_power.py"), "import os\nos.environ.get('STRATA_GPU_POWER_PROFILE')\n")
        c = card("ornith-pf-route")
        c["arms"][1]["start_env"]["STRATA_GPU_POWER_PROFILE"] = "COMPUTE"
        F = P.run(c, b.env())
        m = msgs(F, "env_read", "FAIL")
        assert "STRATA_GPU_POWER_PROFILE" in m and "INERT" in m and "terminal/serve/gpu_power.py" in m, m
        assert P.verdict(F) == "FAIL"
    finally:
        b.close()


def test_env_read_falls_back_to_the_binary_strings():
    b = Box()
    try:
        c = card("ornith-pf-route")
        c["engine"]["src_dirs"] = []                       # no sources: the binary stub only carries STRATA_DECODE_TIMING
        F = P.run(c, b.env())
        assert any("STRATA_Q36_PF_GROUPED" in f.msg and f.level == "FAIL" for f in F if f.check == "env_read")
        assert any("STRATA_DECODE_TIMING" in f.msg and f.level == "PASS" and "binary" in f.msg for f in F if f.check == "env_read")
    finally:
        b.close()


def test_stale_proof_regex_is_caught_with_a_near_miss_line():         # spec 1915 q36-fa: '... flash kernel \(FP16-level lossy\)' vs the real engine line
    b = Box()
    try:
        c = card("q36-fa-stack")
        c["arms"][1]["proof"][1] = "strata-q36: STRATA_Q36_FA=1: prompt attention on the WMMA flash kernel \\(FP16-level lossy\\)"
        F = P.run(c, b.env())
        m = msgs(F, "proofs", "FAIL")
        assert "matches NOTHING" in m and "k_attn_fa2_wmma" in m, m
        # the corrected card regex passes
        assert not [f for f in P.run(card("q36-fa-stack"), b.env()) if f.check == "proofs" and f.level == "FAIL"]
        # spec 1912's REQUANT proof ('rewritten at load, type 12 -> 13') never appears in the real rq log
        c2 = card("ornith-pf-route")
        c2["arms"][2]["proof"][1] = "strata-q36: STRATA_Q36_REQUANT_DOWN=1: the routed down experts are rewritten at load, type 12 -> 13"
        assert "matches NOTHING" in msgs(P.run(c2, b.env()), "proofs", "FAIL")
    finally:
        b.close()


def test_proof_that_matches_the_base_log_is_flagged():
    b = Box()
    try:
        c = card("ornith-pf-route")
        c["arms"][1]["proof"].append("prefill gemm: hipBLASLt tuning enabled")      # a line every arm prints, also in the def log
        F = P.run(c, b.env())
        assert "also matches the BASE log" in msgs(F, "proofs", "WARN")
    finally:
        b.close()


def test_rocm_10_0_default_form_env_and_hardcoded_tool_by_shim_profile():          # gp-q20-qg voids 1 + 2
    b = Box()
    try:
        w(os.path.join(b.d, "wbg/wbg_qg.sh"), '#!/bin/sh\n[ -f "${WBG_ENVFILE:-%s/env-p24.sh}" ] || exit 2\n. "${WBG_ENVFILE:-%s/env-p24.sh}"\n' % (D, D))
        w(os.path.join(b.d, "env-p24.sh"), "export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib\n")
        w(os.path.join(b.d, "dev27wt/tools/pancake/quality_gate.py"), 'import os\nenv = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/core-10.0/lib", HIP_VISIBLE_DEVICES="0")\n')
        c = card("ornith-pf-route")
        c["preflight"]["reach"] = ["wbg/wbg_qg.sh"]
        F = P.run(c, b.env(shim="rd102-1205"))
        m = msgs(F, "rocm", "FAIL")
        assert "env-p24.sh" in m and "quality_gate.py:2" in m and "default form" in m, m
        assert any("mixed" in f.msg or "census" in f.msg for f in F if f.check == "rocm")
        F2 = P.run(c, b.env(shim="rd102-failfast"))
        assert not [f for f in F2 if f.check == "rocm" and f.level == "FAIL"], msgs(F2, "rocm")
        assert "rewritten at run time" in msgs(F2, "rocm", "WARN")
        F3 = P.run(c, b.env(shim="none"))
        assert levels(F3, "rocm")[0] == "FAIL"
    finally:
        b.close()


def test_stale_tuning_table_key():                                   # gp-q20-qg2: STRATA_HIPBLASLT_TUNING = ...-hipblaslt-100401.txt on 10.2 (key 100500)
    b = Box()
    try:
        p = os.path.join(b.d, "dev27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json")
        w(p, json.dumps({"lib_dirs": ["/opt/rocm/core-10.2/lib"], "env": {"STRATA_HIPBLASLT_TUNING": "terminal/tools/hip/gfx1100-hipblaslt-100401.txt"}}))
        c = card("ornith-pf-route")
        c["preflight"]["stage"]["shim"] = "none"
        F = P.run(c, b.env())
        assert "100401" in msgs(F, "tuning_key", "FAIL") and "100500" in msgs(F, "tuning_key", "FAIL")
        c["preflight"]["stage"]["shim"] = "rd102-failfast"
        F = P.run(c, b.env())
        assert levels(F, "tuning_key") == ["WARN"] and "empties it" in msgs(F, "tuning_key")
    finally:
        b.close()


def test_missing_python_interpreter_without_env_file():               # pfnoise rc 5: PF_ENVF unset, dev27wt has no .venv
    b = Box()
    try:
        shutil.rmtree(os.path.join(b.d, "dev27wt/.venv"))
        c = card("ornith-pf-route")
        c["preflight"]["env_file"] = None
        F = P.run(c, b.env())
        assert "does NOT exist" in msgs(F, "python", "FAIL") and ".venv/bin/python" in msgs(F, "python", "FAIL")
        c["preflight"]["env_file"] = "env-dev27-102.sh"                  # the env file names a python that is gone too
        assert levels(P.run(c, b.env()), "python") == ["FAIL"]
        w(os.path.join(b.d, "dev27wt/.venv/bin/python"), "py")
        assert levels(P.run(c, b.env()), "python") == ["PASS"]
    finally:
        b.close()


def test_script_directory_too_large_for_rd_patch():                   # ftval1: hl/ftval inside hl/ with 1965 files; llama-vk 8867 files
    b = Box()
    try:
        for i in range(620):
            w(os.path.join(b.d, "hl/ftval/f%d.txt" % i), "x")
        w(os.path.join(b.d, "hl/ftval/ftval_run.sh"), "#!/bin/sh\necho hi build-p24\n")   # a token (build-<fam>): rd_patch copies the directory
        c = card("ornith-pf-route")
        c["preflight"]["reach"] = ["hl/ftval/ftval_run.sh"]
        F = P.run(c, b.env())
        assert "REFUSED" in msgs(F, "dirsize", "FAIL") and "hl/ftval" in msgs(F, "dirsize", "FAIL"), msgs(F, "dirsize")
        # a script that references $D/llama-vk is fine (skip list); one that references an oversized other dir is not
        for i in range(620):
            w(os.path.join(b.d, "bigtree/g%d.txt" % i), "x")
        w(os.path.join(b.d, "hl/ftval/ftval_run.sh"), "#!/bin/sh\nls $D/bigtree $D/llama-vk build-p24\n")
        w(os.path.join(b.d, "bigtree/g0.txt"), "p24wt")
        for i in range(10):
            os.remove(os.path.join(b.d, "hl/ftval/f%d.txt" % i))
        for i in range(10, 620):
            os.remove(os.path.join(b.d, "hl/ftval/f%d.txt" % i))
        F = P.run(c, b.env())
        assert "bigtree" in msgs(F, "dirsize", "FAIL") and "llama-vk" not in msgs(F, "dirsize", "FAIL")
    finally:
        b.close()


def test_regime_floor_above_the_measured_default_speed():            # Ornith floor 100 vs measured 82.1 (74 at 64K)
    b = Box()
    try:
        c = card("ornith-pf-route")
        c["cases"][1]["regime_floor_tps"] = 100.0
        F = P.run(c, b.env())
        m = msgs(F, "regime", "FAIL")
        assert "100" in m and "82.1" in m and "Ornith floor 100" in m, m
        c["cases"][1]["regime_floor_tps"] = 5.0
        assert levels(P.run(c, b.env()), "regime") == ["WARN"]
    finally:
        b.close()


def test_results_clash_and_move_aside():                             # nbtrio-iq2xs 2nd/3rd run, nbs1-pwr2, nbcl-pass: results exist, never overwritten
    b = Box()
    try:
        w(os.path.join(b.d, "results/dg-ornith-pf-route.jsonl"), "{}")
        w(os.path.join(b.d, "results/dg-ornith-pf-route.jsonl.partial-0902"), "{}")
        c = card("ornith-pf-route")
        c["preflight"]["results"]["move_aside"] = False
        assert "never overwrites" in msgs(P.run(c, b.env()), "results", "FAIL")
        c["preflight"]["results"]["move_aside"] = True
        assert levels(P.run(c, b.env()), "results") == ["WARN"]
    finally:
        b.close()


def test_preset_conflict_and_post_checks():                          # nbs1-q36fl: a different preset exists in dev27wt; q2h false post-checks
    b = Box()
    try:
        w(os.path.join(b.d, "src/preset.json"), '{"a": 1}')
        w(os.path.join(b.d, "dev27wt/configs/pancake/q36-box.json"), '{"a": 2}')
        c = card("ornith-pf-route")
        c["preflight"]["presets_install"] = [{"dest": "dev27wt/configs/pancake/q36-box.json", "src": "src/preset.json"}]
        assert "DIFFERS" in msgs(P.run(c, b.env()), "presets", "FAIL")
        w(os.path.join(b.d, "dev27wt/configs/pancake/q36-box.json"), '{"a": 1}')
        assert levels(P.run(c, b.env()), "presets") == ["PASS"]
        # post-check: a log line that no known-good log carries
        c["preflight"]["post_check"].append({"kind": "log_line", "regex": "STRATA_GPU_POWER_PROFILE: COMPUTE active"})
        assert "no known-good engine log" in msgs(P.run(c, b.env()), "post_check", "FAIL")
        # post-check file whose writer never mentions it
        c = card("ornith-pf-route")
        c["preflight"]["post_check"] = [{"kind": "file", "path": "results/other/x-summary.txt", "written_by": "dg/dg2.py"}]
        assert "wrong file" in msgs(P.run(c, b.env()), "post_check", "FAIL")
        c["preflight"]["post_check"] = [{"kind": "file", "path": "results/dg/x.json", "written_by": "dg/missing.py"}]
        assert "does not exist" in msgs(P.run(c, b.env()), "post_check", "FAIL")
    finally:
        b.close()


def test_memory_hugepage_pool_vs_capped_wait():                      # mempol P2: 16907 x 2 MiB pages leave MemAvailable 24.9 < WAIT_GIB 48
    b = Box()
    try:
        c = card("ornith-pf-route")
        c["preflight"]["memory"] = {"hugepage_pool_pages": 16907, "quality_via_capped_sh": True, "wait_gib": 48}
        F = P.run(c, b.env())
        assert "WAIT_GIB 48" in msgs(F, "memory", "FAIL"), msgs(F, "memory")
        c["preflight"]["memory"]["quality_via_capped_sh"] = False
        assert levels(P.run(c, b.env()), "memory") == ["WARN"]
    finally:
        b.close()


def test_harness_args_screen_with_outlier_robust():                  # nb_trio.sh: --tier screen --reps 1 --outlier robust
    b = Box()
    try:
        w(os.path.join(b.d, "nb102/nb_trio.sh"), "#!/bin/sh\n$PY abtest.py --spec s.json \\\n  --tier screen --reps 1 --outlier robust\n")
        c = card("ornith-pf-route")
        c["preflight"]["reach"] = ["nb102/nb_trio.sh"]
        assert "rejects it" in msgs(P.run(c, b.env()), "harness_args", "FAIL")
        w(os.path.join(b.d, "nb102/nb_trio.sh"), "#!/bin/sh\n$PY abtest.py --spec s.json --tier confirm --reps 3 --outlier robust\n")
        assert levels(P.run(c, b.env()), "harness_args") == ["PASS"]
    finally:
        b.close()


def test_shim_whitelist_storage_floor_shard_gate_words_crlf_queue():
    b = Box()
    try:
        # shim whitelist
        c = card("q36-fa-stack")
        assert levels(P.run(c, b.env()), "shim") == ["PASS"]          # nb102x accepts pf27
        c["preflight"]["stage"]["runner"] = "nb102/rd_run.sh"
        assert "REFUSES" in msgs(P.run(c, b.env()), "shim", "FAIL")
        # storage: Qwen pack must not be on the HDD
        f = dict(b.facts, realpaths={CANON + "/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf": "/mnt/hdd1/q.gguf"})
        c = card("q36-fa-stack")
        assert "needs the NVMe" in msgs(P.run(c, b.env(facts=f)), "storage", "FAIL")
        # shard return headroom (nbtlret2: 56 free, 35 GiB shard, floor 25)
        c = card("ornith-pf-route")
        c["preflight"]["storage"]["shard"] = {"nvme_path": CANON + "/models/q20.shard", "size_gib": 35.0}
        f2 = dict(b.facts, nvme_free_gib=56.0)
        assert "return is refused" in msgs(P.run(c, b.env(facts=f2)), "storage", "FAIL")
        assert not [x for x in P.run(c, b.env(facts=dict(b.facts, nvme_free_gib=72.0))) if x.check == "storage" and x.level == "FAIL"]
        # gate words on the stage line: a card id that carries one
        c = card("ornith-pf-route")
        c["id"] = "ornith-ctest-route"
        assert "gate word" in msgs(P.run(c, b.env()), "gate_words", "FAIL")
        # CR in an LF-only file
        w(os.path.join(b.d, "nb102/rd_run.sh"), "#!/bin/sh\r\nexit 0\r\n")
        assert "nb102/rd_run.sh" in msgs(P.run(card("ornith-pf-route"), b.env()), "crlf", "FAIL")
        # queue: duplicate name / marker / edit lock
        w(os.path.join(b.d, "stages.txt"), "dg-ornith-pf-route|1|x\n")
        assert "already in the queue" in msgs(P.run(card("ornith-pf-route"), b.env(stages="stages.txt")), "queue", "FAIL")
        w(os.path.join(b.d, "stages.txt"), "other|1|x\n")
        w(os.path.join(b.d, "state/EDIT_LOCK"), "agent")
        assert "edit lock" in msgs(P.run(card("ornith-pf-route"), b.env(stages="stages.txt")), "queue", "FAIL")
    finally:
        b.close()


def test_results_globs_engine_log_dirstats_no_effect_and_stage_env():
    b = Box()
    try:
        # results globs (nbs1-pwr2: s1pwrA1.jsonl is not named by the label)
        w(os.path.join(b.d, "results/s1pwrA1.jsonl"), "{}")
        c = card("ornith-pf-route")
        c["preflight"]["results"] = {"labels": ["s1pwr"], "globs": ["s1pwr[AB]*.jsonl"], "dir": "results", "move_aside": False}
        assert "s1pwrA1.jsonl" in msgs(P.run(c, b.env()), "results", "FAIL")
        # engine_log post-check: the harness appends to the preset's 'log', not to results/q2h/engine.log
        w(os.path.join(b.d, "dev27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json"), json.dumps({"lib_dirs": ["/opt/rocm/core-10.2/lib"], "env": {}, "log": "<REPO>/terminal/strata-q2_0.log"}))
        c = card("ornith-pf-route")
        c["preflight"]["post_check"] = [{"kind": "engine_log", "path": "results/q2h/engine.log"}]
        assert "healthy stage fails" in msgs(P.run(c, b.env()), "post_check", "FAIL")
        c["preflight"]["post_check"] = [{"kind": "engine_log", "path": D + "/dev27wt/terminal/strata-q2_0.log"}]
        assert levels(P.run(c, b.env()), "post_check") == ["PASS"]
        # dir_stats facts (a directory too large to ship in a temp box): llama-vk 8867 files
        w(os.path.join(b.d, "nb102/oth.sh"), "#!/bin/sh\nls $D/llama-vk build-p24\n")
        c = card("ornith-pf-route")
        c["preflight"]["reach"] = ["nb102/oth.sh"]
        env = b.env(facts=dict(b.facts, dir_stats={D + "/llama-vk": [8867, 111488954]}))
        env.rd_skip_top = env.rd_skip_top - {"llama-vk"}
        assert "8867 files" in msgs(P.run(c, env), "dirsize", "FAIL")
        assert not [f for f in P.run(c, b.env(facts=dict(b.facts, dir_stats={D + "/llama-vk": [8867, 111488954]}))) if f.check == "dirsize" and f.level == "FAIL"]
        # the engine names the env but says it has no effect (dev27 STRATA_DENSE_MMQ)
        w(os.path.join(b.d, "dev27wt/engine/src/mmq_notice.hpp"), '// STRATA_DENSE_MMQ=1 does nothing here\nreturn "strata: STRATA_DENSE_MMQ has no effect in this engine";\n')
        c = card("ornith-pf-route")
        c["arms"][1]["start_env"]["STRATA_DENSE_MMQ"] = "1"
        assert "no effect" in msgs(P.run(c, b.env()), "env_read", "WARN")
        # a default-form env path the stage line overrides is not a 10.0 problem
        w(os.path.join(b.d, "wbg/wbg_qg.sh"), '#!/bin/sh\n. "${WBG_ENVFILE:-%s/env-p24.sh}"\n' % D)
        w(os.path.join(b.d, "env-p24.sh"), "export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib\n")
        c = card("ornith-pf-route")
        c["preflight"]["reach"] = ["wbg/wbg_qg.sh"]
        assert "FAIL" in levels(P.run(c, b.env(shim="rd102-1205")), "rocm")
        c["preflight"]["stage"]["env"] = {"WBG_ENVFILE": "env-dev27-102.sh"}
        assert "FAIL" not in levels(P.run(c, b.env(shim="rd102-1205")), "rocm"), msgs(P.run(c, b.env(shim="rd102-1205")), "rocm")
    finally:
        b.close()


def test_library_and_cli_and_budget():
    b = Box()
    try:
        out = os.path.join(b.td, "r.json")
        rc = P.main([os.path.join(HERE, "cards", "q36-fa-stack.json"), "--box", b.d, "--map", CANON + "=" + b.clone, "--logs", b.logs, "--facts", os.path.join(b.td, "f.json"), "--json", out]) if False else None
        json.dump(b.facts, open(os.path.join(b.td, "f.json"), "w"))
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = P.main([os.path.join(HERE, "cards", "q36-fa-stack.json"), "--box", b.d, "--map", CANON + "=" + b.clone, "--logs", b.logs, "--facts", os.path.join(b.td, "f.json"), "--json", out, "-v"])
        assert rc == 0 and "PREFLIGHT q36-fa-stack: " in buf.getvalue(), buf.getvalue()
        rec = json.load(open(out))
        assert rec["counts"]["FAIL"] == 0 and rec["findings"]
        import time
        t0 = time.time()
        P.run(card("ornith-pf-route"), b.env())
        assert time.time() - t0 < 120
    finally:
        b.close()


def main():
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            n += 1
            print("ok", k)
    print("preflight_v2 tests OK (%d)" % n)


if __name__ == "__main__":
    main()
