"""Main delivery guard (data-driven; host test, no GPU, no engine).

Single source: terminal/data/main-manifest.json (the MAIN DELIVERY MANIFEST 0.2.27 of MOD_PLAN.md is rendered from it).
Fails when
  - a switch of the settings register that is lossy / non-exact (exactness field LOSSY* / NEAR*, or LOSSY in the first 300 characters of
    its note) is not in the manifest, is not default OFF, has no 'default off' wording or exactness_evidence, or has no ledger id;
  - the install tiers list a member that is not registered, a lossy tier without evidence rows with a ledger/stage reference, a status
    that is not one of the file's own status words;
  - a member of the EXCLUDED list (the switches of the manifest items with verdict NEGATIVE, plus EXTRA_EXCLUDED below) is in any tier;
  - an item is carried (in_main starts with 'yes') with verdict NEGATIVE, or with SCREEN-PENDING when STRATA_MANIFEST_FINAL=1.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MAN = json.loads((ROOT / "terminal" / "data" / "main-manifest.json").read_text(encoding="utf-8"))
REG = json.loads((ROOT / "terminal" / "data" / "settings-register.json").read_text(encoding="utf-8"))
TIERS = json.loads((ROOT / "terminal" / "data" / "install-tiers.json").read_text(encoding="utf-8"))
LEDGER = (ROOT / "TEST_LEDGER.md").read_text(encoding="utf-8")

CARRIED_OK = {"PASS", "PASS-OPTIN", "FLAT-KEPT-AS-OPTIN"}
# measured negatives / flat-dropped names that must never be a tier member (the NEGATIVE manifest items add theirs)
EXTRA_EXCLUDED = {"STRATA_INK_TOPUP_MOE", "STRATA_INK_TOPUP_MAXB", "STRATA_PCIE_OFF", "STRATA_RDNA_Q6K", "STRATA_PF_HROWS256",
                  "STRATA_HY4_FLASH_MOE_MMQ", "STRATA_PLE_EARLY", "STRATA_INK_GFX11_CHUNK", "STRATA_INK_Q8_TRUNK", "STRATA_INK_Q8_UNEMBED",
                  "STRATA_INK_KV_INT8", "STRATA_INK_VERIFY_ECAP", "STRATA_INK_DF2_KV_COST"}
EXCLUDED_FILES = ("q36fd",)
ITEMS = {i["id"]: i for i in MAN["items"]}


def _sw(s):
    m = re.match(r"(STRATA_[A-Z0-9_]+)", s)
    return m.group(1) if m else None


def _manifest_switches():
    out = {}
    for i in MAN["items"]:
        for s in i["switches"]:
            n = _sw(s)
            if n:
                out.setdefault(n, []).append(i)
    return out


def _dev_line_names():
    """Dev line only (dev-v0227): the switches of LEADS.md 'Appendix: Dev-only switch list' are coded default off on the work line and are NOT in
    the main delivery, so the manifest does not list them; plus the register-note upgrades that only the dev line carries.  On main the register
    has none of them, so this exempts nothing there."""
    txt = (ROOT / "LEADS.md").read_text(encoding="utf-8")
    i = txt.find("## Appendix: Dev-only switch list")
    names = set(re.findall(r"`(STRATA_[A-Z0-9_]+)`", txt[i:])) if i >= 0 else set()
    return names | {"STRATA_ROUTE_TAIL_RENORM"}      # dev note says LOSSY (needs ROUTE_TAIL_SKIP > 0); main keeps the plain note


def _lossy_register_entries():
    dev_only = _dev_line_names()
    for e in REG["settings"]:
        if e.get("status") == "retired" or e["name"] in dev_only:
            continue
        ex = str(e.get("exactness") or "")
        if ex.startswith(("LOSSY", "NEAR")) or "LOSSY" in e.get("note", "")[:300]:
            yield e


def test_manifest_verdicts_are_consistent():
    assert set(MAN["verdicts"]) >= {i["verdict"] for i in MAN["items"]}
    final = os.environ.get("STRATA_MANIFEST_FINAL") == "1"
    for i in MAN["items"]:
        carried = i["in_main"].startswith("yes")
        assert i["evidence"], f"{i['id']}: no ledger evidence"
        if carried:
            assert i["verdict"] != "NEGATIVE", f"{i['id']} is carried but its verdict is NEGATIVE"
            assert i["verdict"] in CARRIED_OK | {"SCREEN-PENDING"}, i["id"]
            if final:
                assert i["verdict"] in CARRIED_OK, f"{i['id']}: SCREEN-PENDING at the final gate"
        else:
            assert i["verdict"] == "NEGATIVE", f"{i['id']} is not carried but its verdict is {i['verdict']}"


def test_manifest_ledger_ids_exist():
    for i in MAN["items"]:
        for t in i["evidence"]:
            assert re.search(rf"^\| {re.escape(t)} \|", LEDGER, re.M), f"{i['id']}: {t} is not a row of TEST_LEDGER.md"


def test_lossy_registered_switches_are_default_off_with_evidence():
    mans = _manifest_switches()
    bad = []
    for e in _lossy_register_entries():
        n = e["name"]
        its = mans.get(n)
        if not its:
            bad.append(f"{n}: lossy / non-exact in the register but not in the manifest")
            continue
        rc_exc = any(i["existing_rc"] for i in its)
        if e.get("default_state") not in (None, "off") and not rc_exc:
            bad.append(f"{n}: default_state {e.get('default_state')!r}, not off")
        note = e.get("note", "")
        if not rc_exc and not (re.search(r"default off|off unless", note, re.I) or e.get("exactness_evidence")):   # rc items are unchanged by this delivery
            bad.append(f"{n}: no 'DEFAULT OFF' wording and no exactness_evidence")
        if not any(i["evidence"] for i in its):
            bad.append(f"{n}: no ledger reference in the manifest")
    assert not bad, "\n".join(bad)


def _tier_members():
    for ek, eng in TIERS["engines"].items():
        for tk, t in eng["tiers"].items():
            yield ek, tk, t


def test_tier_members_are_registered_and_have_evidence():
    names = {e["name"] for e in REG["settings"]}
    words = set(TIERS["status_words"])
    bad = []
    for ek, tk, t in _tier_members():
        if t.get("status") not in words:
            bad.append(f"{ek}/{tk}: status {t.get('status')!r} is not a status word")
        for k in t.get("env", {}):
            n = _sw(k)
            if n and n not in names:
                bad.append(f"{ek}/{tk}: member {k} is not registered")
        if (t.get("env") or t.get("lossy")) and tk != "exact":
            if not t.get("evidence"):
                bad.append(f"{ek}/{tk}: lossy tier without evidence rows")
            for ev in t.get("evidence", []):
                if not str(ev.get("ledger", "")).strip():
                    bad.append(f"{ek}/{tk}: evidence {ev.get('switch')!r} has no ledger / stage reference")
    assert not bad, "\n".join(bad)


def test_excluded_names_are_in_no_tier():
    excluded = set(EXTRA_EXCLUDED)
    for i in MAN["items"]:
        if i["verdict"] == "NEGATIVE":
            excluded |= {n for n in map(_sw, i["switches"]) if n}
    bad = []
    for ek, tk, t in _tier_members():
        blob = json.dumps({k: t.get(k) for k in ("env", "args", "build", "files", "profile")})
        for n in excluded:
            if n in blob:
                bad.append(f"{ek}/{tk}: excluded member {n}")
        for f in EXCLUDED_FILES:
            if f in blob:
                bad.append(f"{ek}/{tk}: excluded file {f}")
    assert not bad, "\n".join(bad)


def test_carried_extras_with_negative_verdict_are_never_in_a_tier():
    neg = {n for i in MAN["items"] if i["verdict"] == "NEGATIVE" for n in map(_sw, i["switches"]) if n}
    text = json.dumps(TIERS["engines"])
    assert not [n for n in neg if n in text]
