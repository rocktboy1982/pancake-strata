# B4 built-in telemetry: fragments for the coordinator (not merged into MOD_PLAN / LEADS / TEST_LEDGER yet)

Branch `tx-b4-telemetry` (base origin/dev 48e50a926). Nothing ran on a GPU or the box.

## LEADS row (proposal)
| `STRATA_TELEMETRY` | E0 observe only | engine prints one `strata telemetry:` line per request (hit / pcie from the existing counters, tier shares, rows-per-window and expert-union by row count, CPU-critical windows, cap skips); DONE line gets `union_mean=` and `cpu_critical_pct=`; server history rows, GET /v1/status `telemetry`, status page rows | host tests only; overhead A/B and the IQ2_XS cpu_exposed cross-check are a proposal (spec 1470, not run) | coded, untested on the box |
| `STRATA_WINDOW_TRACE_TIMING` | E0 | window records of the STWT trace carry flags bit0 + wait / pool / run ms; `wtrace.py --cpu-critical` reads them (A-K decision input) | host test | coded, untested on the box |

## Definitions written down
* CPU-critical window: per-layer host (pool) time of the window >= its GPU-reach wait. cpu_exposed = pool time / decode time (the DECODE_TIMING "per-layer host / ms-per-window" figure).
* Expert union: distinct experts one layer routes for the rows of a verify window (per layer-window mean; per window = sum over layers).

## Ledger rows (research / host, not measured on the box)
* Host cost of RequestTelemetry::layer() on the PC (MSVC /O2, synthetic ids, 512 experts, top-10): 45 ns (1 row), 150 ns (4), 326 ns (8), 618 ns (16) per layer; x48 layers = 2 to 30 us per window against a 22 ms window. Off: one predictable branch per call site. Box overhead A/B is UNVERIFIED (spec 1470).
