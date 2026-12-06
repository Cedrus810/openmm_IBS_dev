# ABFE-IBS

🌐 [**中文 →**](README_cn.md)　·　[Documentation site](website/index.md)

ABFE-IBS is an OpenMM-based absolute binding free-energy (ABFE) workflow. It reads
GROMACS `.gro/.top` systems, computes the decoupling free energies of the
protein-ligand complex and the bulk-solvent leg, and closes the thermodynamic cycle
with MBAR analysis, Boresch restraint accounting, and analytical long-range
corrections:

```text
Delta G_bind = Delta G_solvent - Delta G_complex + Delta G_APBS
```

The complex-leg van der Waals stage can be sampled with **adaptive integrated
Boltzmann sampling (AIBS)** — a segment-based formulation of IBS in which each
sampling potential is frozen for a whole segment, so completed segments can be
compared and uncertainty can absorb segment disagreement. The accompanying
manuscript uses AIBS as a controlled diagnostic framework for the origins of
repeat scatter in ABFE calculations, not as a replacement for standard production
protocols.

## Where to read what

The [website/](website/index.md) directory is the documentation surface (Quarto
source; public URL to be added at release). Start there:

| Topic | Page |
|---|---|
| Method: windows, generators, segments, diagnostics, estimator | [website/method.md](website/method.md) |
| Results: 34-system neutral benchmark, comparisons, limitations | [website/results.md](website/results.md) |
| Installation, configuration, first run, reading output | [website/getting-started.md](website/getting-started.md) |
| Reference: CLI, every config key, output files, layout, protocol versions | [website/reference.md](website/reference.md) |
| API: public functions and classes | [website/api.md](website/api.md) |
| Reproducibility and citation | [website/reproducibility.md](website/reproducibility.md) |

Per-step implementation notes and the Chinese user guides live in
[docs/](docs/README.md).

## Quick start

Release model is **clone-and-run**; Python 3.12, OpenMM 8.5.2, PyMBAR pinned to
`pymbar-core=4.2.0` (two deliberate pins — reported uncertainties must not change
with a re-solved environment).

```bash
conda env create -f environment.yml
python runabfe.py doctor                                # read-only environment check
python runabfe.py config-template > my_config.json      # fill gro/top/ligand/gmx_path
python runabfe.py validate-config --config my_config.json
python runabfe.py --config my_config.json --ligand LIG \
  --gro sys.gro --top topol.top --gmx-path /opt/gromacs \
  --output ./runs/run-01 --boresch --boresch-source simple
```

`--resume` reuses caches and checkpoints; `--analyze-only` re-analyzes without
dynamics. Details, AIBS activation keys, and output-file semantics:
[website/getting-started.md](website/getting-started.md) and
[website/reference.md](website/reference.md). **Never reuse one system's
checkpoints for another system.**

## What a run records

Every run writes `final_binding_results.json` (summary),
`run_provenance.json` (configuration snapshot, input fingerprints, protocol-version
constants in force), and `checkpoints/` (what `--resume` relies on). A completed
run is a computation, not a validated result: check convergence and, above all,
independent repeats — repeat-to-repeat spread, not the reported sigma alone, tells
you whether a number is settled.

## Testing

```bash
./tests/run_offline_tests.sh    # everything except needs_gpu
```

Passing tests establish software contracts; they do not validate a new scientific
result.

## Citation and data

If you use this code, please cite the manuscript (in preparation):

> *Origins of Repeat Scatter in Absolute Binding Free-Energy Calculations: Slow
> λ-State and Configurational Transitions Diagnosed with Adaptive Integrated
> Boltzmann Sampling* — reference to be added.

and the original IBS method: Lin, Xia, Zhang, Gao, *J. Chem. Theory Comput.* **2026**,
22(2). The benchmark data archive and analysis package will be linked from
[website/reproducibility.md](website/reproducibility.md) when released.

## License

[MIT](LICENSE), Copyright (c) 2026 Ruigeng Ji. Third-party attribution in
[NOTICE](NOTICE) — note **OpenMM is dual-licensed** (MIT for the API and CPU/reference
platforms, LGPL for the CUDA/HIP/OpenCL platforms, which the optional
local-residual plugin builds on).
