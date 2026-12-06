---
title: "ABFE–IBS"
description: "An OpenMM absolute binding free-energy workflow; adaptive integrated Boltzmann sampling as a controlled diagnostic framework for the origins of repeat scatter."
sidebar: false
toc: false
---

ABFE-IBS is an OpenMM-based absolute binding free-energy (ABFE) workflow. It reads
GROMACS `.gro/.top` systems, computes the decoupling free energies of the
protein–ligand complex and the bulk-solvent leg, and closes the thermodynamic cycle
with MBAR analysis, Boresch restraint accounting, and analytical long-range
corrections:

```text
Delta G_bind = Delta G_solvent - Delta G_complex + Delta G_APBS
```

AIBS (adaptive integrated Boltzmann sampling) is the adaptive sampling method used in
the van der Waals stage (stage 2). Neighboring λ states are grouped into windows; a
mixture potential with fixed energy offsets is a *generator*, and one trajectory under
it is a *segment*. Because each generator stays fixed within a segment, completed
segments can be compared before more sampling is requested: per-state effective sample
size, the top-weight fraction, and segment deletion decide which windows receive
additional segments, and segment disagreement enters the reported uncertainty. The
[Method](method.html) page explains the window and generator design in detail.

## Where to go next

- **[Method](method.html)** — how windows, generators, and segments are defined, how
  the diagnostic checks work, and how segments from different generators are analyzed
  together.
- **[Results](results.html)** — the 34-system neutral benchmark: repeat scatter
  exceeding reported errors, the two origins (λ-state collapse and configurational
  traps) separated by paired online-IBS runs and cross-restarts, what single-run
  diagnostics can and cannot see, and comparisons with GROMACS and OpenFE.
- **[Getting started](getting-started.html)** — installation, configuration, running a
  first calculation, and reading the output.
- **[Reference](reference.html)** — command-line entry points, every configuration key,
  every output file, and the repository layout.
- **[API](api.html)** — the public functions and classes of every module, one line each.
- **[Reproducibility](reproducibility.html)** — software and data versions, source
  materials, and citation.

## Scope and status

AIBS applies to stage 2 of `dual_lambda` decoupling and is off by default; the
reference layout uses 26 λ states in five overlapping windows. The benchmark covers 34
neutral protein–ligand systems, each with three independently prepared repeats of
AIBS, online IBS, and OpenFE; charged systems are excluded. The manuscript is
content-final (wording polish only); the code repository and the data archive will be
linked here once public.
