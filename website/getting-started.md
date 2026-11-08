---
title: "Get started"
description: "Configure the workflow, run your system, and understand the output."
---

::: {.status-note}
This is a usage guide for a source checkout. A public input package and verified end-to-end worked example are not available yet. Use your own GROMACS inputs; a complete public reproducibility package remains a separate deliverable.
:::

## Before you start

You need:

- **Conda/mamba** to create the pinned environment.
- **A GPU** (CUDA) for production runs; CPU works for the CI test subset and tiny
  smoke tests only.
- **GROMACS** (for its force-field include tree) if you build a system from
  `.gro/.top` for the first time.
- Input files for your system: GROMACS coordinates (`.gro`), topology (`.top` with its
  include tree), and the ligand residue name.

Environment files (both pinned; see the repository for exact contents):

| File | What it is | When to use |
|---|---|---|
| `environment.yml` | Full production environment: Python 3.12, OpenMM 8.5.2, `pymbar-core=4.2.0` (pinned), CUDA 12.9 toolchain, torch/MACE/JAX extras. | **Reference GPU environment.** Review its hardware-specific choices before use. |
| `environment-ci.yml` | Base CPU environment (no CUDA toolchain, no torch/MACE/JAX). | Reading code, CPU test subset, checks on a GPU-less machine. |

Two pins are deliberate, not suggestions: `openmm=8.5.2` and `pymbar-core=4.2.0`
(reported uncertainties must not change silently with a re-solved environment —
[source notes](assets/downloads/methods.md), "PyMBAR uncertainty protocol").

## Install and check the environment

```bash
conda env create -f environment.yml
conda activate openmm_dev

# import check — if this fails, the shell is not in a runnable environment:
python -c "import openmm, numpy, scipy, mdtraj, pymbar; print(openmm.__version__)"
```

Read-only diagnostics (no Context is built, nothing is written):

```bash
python runabfe.py doctor                       # environment check (versions, platforms, GPU, GROMACS, disk)
python runabfe.py doctor --output ./output     # also checks disk space at the output location
```

`doctor` warns if pymbar ≠ 4.2.0 and reports OpenMM platforms, GPUs, the GROMACS
include directory, and disk space; `validate-config` (used below) checks a
configuration before a run. Both are described in the
[Reference](reference.html#command-line). The release model is **clone-and-run** — no
packaging step.

## Create and understand a configuration

**Do not use the repository's `abfe_config.json` as a template** — it is a reference
configuration with options frozen for earlier runs. Generate a clean one:

```bash
python runabfe.py config-template > my_config.json
python runabfe.py config-template --all --out my.json     # includes experimental switches
```

Fill the input fields before running `python runabfe.py validate-config --config my_config.json`.

The template leaves `gro / top / ligand / gmx_path` empty for you to fill. Key fields
of a first config:

```json
{
  "platform": "CUDA",
  "output": "./runs/my-system/run-01",
  "temperature": 300.0,

  "gro": "./systems/<system-id>/inputs/system.gro",
  "top": "./systems/<system-id>/inputs/topol.top",
  "ligand": "<real ligand residue name>",
  "gmx_path": "/path/to/gromacs",

  "decoupling": "dual_lambda",
  "potential": "softcore",

  "n_steps_per_window": 250000
}
```

- `gmx_path` accepts either the install prefix or the full `share/gromacs/top`; if left
  empty, `GMXLIB` / `GMXDATA` / `PATH` are searched.
- **AIBS switch (off by default).** To enable adaptive rounds on stage 2, set:

  ```json
  {
    "decoupling": "dual_lambda",
    "n_steps_per_window": 250000,
    "stage2_uniform_lambda_states": 26,
    "stage2_window_ranges": [[0, 6], [5, 11], [10, 16], [15, 21], [20, 26]],
    "stage2_lcr_rounds": true
  }
  ```

  `stage2_lcr_rounds` without the layout keys stops the run with an error. The numbers
  above are the manuscript's neutral-benchmark layout (26 uniform λ states, five
  six-state windows with shared boundary states); `n_steps_per_window` is the length of
  **one segment** (250 000 steps = 0.5 ns at 2 fs).

- Optional AIBS parameters (round limit, deletion threshold, generator tilt, trust
  floor, burn-in) have defaults in `stage2_rounds.py`; the full table is in the
  [Reference](reference.html#aibs-stage-2-rounds-off-by-default).
- **Fixed-layout AIBS configuration above:** the 26 uniform λ states and five explicit
  window ranges determine the production layout. The pilot still supplies initial
  offset estimates and metric diagnostics; it does not choose or change those windows.
- **Automatic-path configuration (separate mode):** without the fixed-layout options,
  a Fisher probe can guide path and window construction. In that mode,
  `stage2_n_states` is the probe grid size, not the final production window count.
- Command-line arguments override config-file values. Full key reference: the
  [Reference](reference.html#configuration-keys) page,
  `python runabfe.py config-template --all`, or the source
  [README](assets/downloads/README.md).

## Run

First run of a new system (fresh output directory — never reuse another system's
checkpoints):

```bash
python runabfe.py \
  --config my_config.json \
  --gro /path/to/system.gro \
  --top /path/to/topol.top \
  --ligand LIG \
  --gmx-path /path/to/gromacs \
  --output ./runs/my-system/run-01 \
  --boresch --boresch-source simple
```

Resume an interrupted run (reuses caches, checkpoints, window energies, and the
pre-optimized path — read [source notes](assets/downloads/outputs-and-resume.md) **before** using `--resume`,
`--reset`, or `--analyze-only`):

```bash
python runabfe.py --config my_config.json --ligand LIG --resume
```

Re-analyze existing energies only (no dynamics):

```bash
python runabfe.py --config my_config.json --ligand LIG --analyze-only
```

CPU smoke test (tiny budget, verifies the machinery end-to-end):

```bash
python runabfe.py \
  --config my_config.json \
  --platform CPU \
  --n-steps-per-window 1000 \
  --n-states-per-stage 4 \
  --output ./smoke_output \
  --reset
```

Production wall-clock measurements on a reference GPU are not yet published.
Progress is visible in the chosen output directory’s `pipeline.log` and
`solvent_leg/pipeline.log`. Sampling durations are not wall-clock forecasts.

## Read the output

Results land in the `--output` directory:

| File | Content |
|---|---|
| `final_binding_results.json` | Final ΔG_bind summary |
| `run_provenance.json` | Configuration snapshot, command line, input fingerprints, software versions |
| `final_results.json` / `solvent_leg/final_results.json` | Per-leg results |
| `boresch_simple.json` | Boresch restraint parameters and diagnostics |
| `checkpoints/` | What `--resume` relies on |

Every output file is listed in the [Reference](reference.html#output-files).

Sign convention: `ΔG_bind = ΔG_solvent − ΔG_complex + ΔG_APBS`; for a genuinely binding
ligand, `ΔG_complex > ΔG_solvent` and ΔG_bind should be negative.

**A completed run is a computation, not a validated scientific result.** Before quoting
a number, check at least:

- `final_binding_results.json` timestamp matches this run;
- `provenance.hashes.code_sha256` matches the code version you intend to archive;
- `lj_long_range_dispersion_correction.status` is `implemented_analytic_mean_field`
  (old `not_implemented` outputs must not be mixed with new-protocol results);
- `stage_diagnostics.stage2.min_overlap_proxy` is not anomalously low;
- Boresch harmonicity check is `ok = true` and `force_constant_clipped` is not rampant;
- you have **independent repeats** — the repeat-to-repeat spread, not the reported σ
  alone, is what tells you whether the number is settled.

A downloadable annotated output example will accompany the public example package; it is not available yet.

## Next steps and common problems

- Moving to your own system: follow the migration guide ([source notes](assets/downloads/migration.md)):
  new directories, real ligand residue name, fresh output, `validate-config` first.
- Interrupted runs: [source notes](assets/downloads/outputs-and-resume.md) (when resume is safe, when to `--reset`).
- Failures: [source notes](assets/downloads/troubleshooting.md) (missing OpenMM, GROMACS include paths, plugin
  loading, Boresch estimation, legacy provenance fields).
- Full configuration reference: the [Reference](reference.html#configuration-keys)
  page and `python runabfe.py config-template --all`.

## Source documents and environment files

- [Reference production environment](assets/downloads/environment.yml)
- [CPU-CI environment](assets/downloads/environment-ci.yml)
- [Repository README](assets/downloads/README.md)
- [Full getting-started notes](assets/downloads/getting-started.md)
- [Outputs and resume](assets/downloads/outputs-and-resume.md)
- [Migration guide](assets/downloads/migration.md)
- [Troubleshooting](assets/downloads/troubleshooting.md)

These downloads preserve repository files. Relative links within them refer to the
original source tree. The commands above assume a source checkout, your own input
files, and a reviewed configuration; they were not executed as production simulations
while building this website.
