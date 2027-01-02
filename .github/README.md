# pancake

**[Strata](https://github.com/Niko1221/Strata) v0.2.49, made faster for AMD Radeon RX 7000 cards (RDNA3).**

Strata runs large AI models on your own computer. pancake is the same program with extra speed work, built and measured on a Radeon RX 7900 XT.
Everything Strata can do still works: [Strata's own README](../README.md).

## How much faster

Tokens per second, higher is better. A token is about three quarters of a word.

- **Reading**: how fast the model takes in your text, files or chat.
- **Writing**: how fast the answer appears.

| Model | Reading: Strata | Reading: pancake | Writing: Strata | Writing: pancake |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | 3,337 | **5,977** (+79 %) | 168 | **195** (+16 %) |
| **Agnes 3.1 Flash** | 2,805 | **4,994** (+78 %) | 137 | **162** (+18 %) |
| **Qwen3.6-35B-A3B** ¹ | 1,086 | **2,304** (+112 %) | 46 | **66** (+41 %) |
| **Ornith 1.5 35B** ¹ | 1,040 | **2,191** (+111 %) | 52 | **77** (+46 %) |
| **Inkling 2 Mini** ² | 1,201 | **2,133** (+78 %) | 47 | **58** (+24 %) |
| **Qwen3.8-Flash-Next** | 2,136 | **2,328** (+9 %) | 51 | **80** (+55 %) |

¹ The quality check of this exact set is still to come.
² Since v0.2.49 Strata turns most of this on by itself. The work came from here.

**Changing a file you gave it** is where drafting helps most: Qwen4 writes 386 tokens per second instead of 345, Agnes 294 instead of 214.

<details>
<summary>How these numbers were measured</summary>

- Radeon RX 7900 XT 20 GB, Ryzen 9 5950X, 60 GB RAM, Linux, ROCm 10.2. Two starts per setting, the first pass left out.
- Taken on v0.2.48, the version before. pancake on v0.2.49, checked on 2027-01-02, reading / writing: Qwen4 5,926 / 190, Agnes 4,964 / 174, Inkling
  2,268 / 57, Flash-Next 2,345 / 81 (T-2559, T-2560, T-2562, T-2563). Plain Strata v0.2.49 is being measured; then the table moves to v0.2.49.
- "Strata" is v0.2.48 with its own settings. For Qwen4 reading that is its install level "exact"; for Agnes, which Strata does not offer yet, it is the
  same level of Qwen4.
- Reading: a text of about 30,000 tokens (Flash-Next: 58,000).
- Writing: program code for Qwen4 and Agnes, a changed file for Flash-Next, the answer after a 32,000-token text for the others.
- Files: Qwen4 and Agnes IQ4_XS, Qwen3.6 UD-Q4_K_XL, Ornith Q4_K_M, Inkling SQ-10, Flash-Next IQ2_XS.
- Qwen3.6, Ornith and Inkling were measured without drafting. Flash-Next differs by up to 30 % from start to start.
- Every figure has a row in [TEST_LEDGER.md](../TEST_LEDGER.md): T-2501, T-2503, T-2537, T-2539, T-2543, T-2545, T-2546, T-2553, T-2555, T-2557.

</details>

## Does the answer stay as good?

There are three levels:

| Level | What it means |
|---|---|
| **exact** | the same quality as plain Strata; only the speed changes |
| **balanced** | faster; the answers can differ a little in wording, the quality check is passed |
| **max** | everything that is faster and passes the quality check |

The quality check lets the model continue 48 texts and counts how often it picks another word than it should. The fast sets of Qwen4, Agnes and Inkling
passed it. The table above shows the fast sets, for Flash-Next the exact one.

The new levels are not in the installer yet, except for Qwen4, which still has the older sets.

## Get it

You need Linux, an RX 7000 card and ROCm. Build the engine from this repository:

```sh
git clone https://github.com/rocktboy1982/pancake-strata
cd pancake-strata
```

Then follow [the AMD guide](../docs/AMD_HIP.md). The speed switches are off until you set them; the sets used above are in
[PANCAKE-MAIN.md](../PANCAKE-MAIN.md). Strata's ready-made downloads do not contain pancake's extra work.

## Read more

- [PANCAKE-MAIN.md](../PANCAKE-MAIN.md): all levels and settings
- [All options](../bench/pancake/OPTIONS.md), one line each
- [TEST_LEDGER.md](../TEST_LEDGER.md): every measurement, the bad ones too
- [MOD_PLAN.md](../MOD_PLAN.md): what comes next

## Thanks

To [Niko1221](https://github.com/Niko1221) and everyone who works on Strata. Much of the speed here rests on ideas and code of other people; each one is
named in [Credits](../docs/HOW_IT_WORKS.md#credits). What holds up in our tests goes back to Strata as pull requests.

Two fixes for Qwen3.6 come from [D.L. AI - Strata](https://github.com/DamirLukina88/D.L.-AI---Strata), whose licence asks for this credit:
[Strata](https://github.com/Niko1221/Strata) and its contributors for the core engine, server, and architecture development; D.L. AI - Strata and
Damir Lukina for the fork development, features, and modifications.

License: [MIT](../LICENSE), as Strata. Parts from other projects keep their own licenses: [notices](../notices).
