# bonsai-cpu-inf

Hand-written NEON LUT matmul kernel for GGUF `Q1_0` (1-bit Bonsai 1.7B, Qwen3 base) — a fork-less
contribution against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tracking only the
files that change.

See the `bons` project root for the full plan (`PLAN.md`), design (`DESIGN.md`), and code map
(`REFS.md`).

## What's in this repo

Only the llama.cpp files that are modified or added for the LUT kernel experiment, placed at their
real path within the llama.cpp tree so diffs are easy to apply.

```
ggml/src/ggml-cpu/CMakeLists.txt                    ← modified: adds GGML_Q1_0_LUT option, wires new .c
ggml/src/ggml-cpu/arch/arm/quants.c                 ← modified: dispatch Q1_0 to LUT kernel when flag on
ggml/src/ggml-cpu/arch/arm/quants-lut.c             ← new:      the NEON LUT kernel itself
```

## How this stays in sync with llama.cpp

The files here are the **canonical copies**. In the local `bons/llama.cpp/` build tree they are
symlinks pointing back to this repo, so:

- You edit in either location — it's the same file.
- The build uses the edited file directly.
- Git history for just your changes lives here.
- The `bons/llama.cpp/` clone stays unmodified except for the symlinks + whatever branch you're on.

## Baseline

Initial commit = state of these files at upstream llama.cpp commit **4eac5b450** (2026-04-19).
Every commit after the initial is a kernel change.

Run `git diff <initial-sha>..HEAD -- ggml/src/ggml-cpu/arch/arm/quants.c` to see your cumulative
modifications to the dispatch.

## Reverting

```bash
# Revert one file to its upstream baseline
git checkout <initial-sha> -- ggml/src/ggml-cpu/arch/arm/quants.c

# Revert everything
git reset --hard <initial-sha>
```

## Building + benching

The `bons/llama.cpp/` workspace is where you build and bench. Instructions in the parent project's
`DESIGN.md`.

## Baseline benchmark — upstream Q1_0 CPU kernel (what we're trying to beat)

Date: 2026-04-19
Hardware: Apple M4 Pro (48 GB), macOS
Commit: `4eac5b450` (upstream llama.cpp master at clone time)
Model: `prism-ml/Bonsai-1.7B-gguf` → `Bonsai-1.7B-Q1_0.gguf` (231.13 MiB, 1.72B params, `qwen3 1.7B Q1_0`)
Build: `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`
Command: `./build-cpu/bin/llama-bench -m ...Bonsai-1.7B-Q1_0.gguf -p 512 -n 128 -r 5`

Three back-to-back runs, `-r 5 -t 8`, no changes between them:

| run | pp512 (tok/s)    | tg128 (tok/s)     |
|-----|------------------|-------------------|
| 1   | 152.57 ± 5.21    | 87.21 ± 23.15     |
| 2   | 158.81 ± 9.17    | 105.23 ± 2.20     |
| 3   | 151.38 ± 6.32    | 99.11 ± 1.73      |
| **mean (all 3)**    | **154.25**       | **97.18**         |
| **mean (runs 2–3)** | **155.10**       | **102.17**        |

Run 1 was noisy (TG128 stddev 26% of mean) — likely cold file-cache + first-run thermal/scheduling
transients. Runs 2–3 settled tight (~2 tok/s stddev, ~2%), so their mean is the reliable figure.

**Baseline to beat: ~155 tok/s PP512, ~102 tok/s TG128** (upstream Q1_0 kernel, 8 threads, M4 Pro CPU-only).

**Target for the LUT kernel:**
- TG128 ≥ 1.3× baseline → **≥ 133 tok/s** (stretch: ≥ 2× → ≥ 204 tok/s)
- PP512: no regression (≥ 155 tok/s)

Future runs should use `-r 10 -t 10` (match M4 Pro's P-core count) with laptop plugged in and
background apps closed — aim for stddev under 2% to make small kernel improvements visible.
