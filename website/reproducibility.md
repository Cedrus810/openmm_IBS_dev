---
title: "Reproducibility"
description: "Available source materials, version correspondence, and outstanding data releases."
---

::: {.status-note}
The manuscript and study data archive have not yet been released. The links below distinguish available source documents from materials still to be supplied; the current site is a local review version.
:::

## Paper–software–data version correspondence

Every published claim should be traceable to one code version, one environment, and one
data archive. The correspondence table will be filled when each artifact becomes
public:

| Artifact | Version / identifier | Public entry |
|---|---|---|
| Paper / preprint | In preparation | Not yet public |
| Code | ABFE-IBS v0.9.0 (git tag `v0.9.0`) | GitHub release `v0.9.0` |
| Environment | Reference environment: Python 3.12, OpenMM 8.5.2, `pymbar-core=4.2.0`, CUDA 12.9 | [Environment file](assets/downloads/environment.yml) |
| Data | Per-system results spreadsheet (Supporting Information) | With the published article |
| Figure/table analyses | Public analysis package not yet assembled | Not yet available |

Protocol identity is recorded in every run: `run_provenance.json` stores the
configuration snapshot, command line, input fingerprints, and the protocol-version
constants in force (`IBS_BIAS_PROTOCOL_VERSION`, `THERMODYNAMIC_PATH_PROTOCOL_VERSION`,
LJ-LRC, ESS-gate, and others — enumerated in [source notes](assets/downloads/methods.md)). Protocol-version
changes intentionally invalidate affected caches rather than silently mixing
incompatible artifacts.

## From archived data to manuscript figures

```text
Download the pinned data archive        (archive not yet released)
  → install the pinned analysis environment     (analysis environment to be supplied)
  → run the analysis scripts                    (public scripts to be supplied)
  → regenerate tables and figures
  → check numbers and statistics against the paper
```

To be documented at publication:

- the data-directory layout and what each file family contains;
- complete, verified commands for each figure/table;
- the input→output mapping per figure;
- checksums for the archive;
- **which steps are pure re-analysis** (no simulation) versus **which require
  re-running molecular simulations** — labeled explicitly, per the outline's rule.

The analysis package must be assembled into a public, self-contained release before these steps can be run by a reader.

## Citation, license, contact

- **Paper citation and BibTeX:** Full manuscript citation will be added when public.
- **Software citation:** if you use ABFE-IBS, cite the manuscript (title: *Origins
  of Repeat Scatter in Absolute Binding Free-Energy Calculations: Slow λ-State and
  Configurational Transitions Diagnosed with Adaptive Integrated Boltzmann
  Sampling*; reference to be added) and the original IBS method: [@Lin2026IBS].
- **Code license:** MIT (see the [license](assets/downloads/LICENSE.txt)). Third-party attribution and
  compliance notes are in the [notice](assets/downloads/NOTICE.txt) — note that OpenMM is dual-licensed (MIT for the
  public API/CPU/reference platform; LGPL for the CUDA/HIP/OpenCL platforms, which the
  optional local-residual plugin builds on).
- **Data license:** To be specified with the data archive.
- **Issues and questions:** Issue tracker link has not yet been specified.
- **Authors and contact:** Author and contact information will be added after confirmation.

## Source-level reproducibility

- The **software contracts**: the offline test suite (`./tests/run_offline_tests.sh`)
  pins physics numerics, protocol versions, and documentation-staleness contracts.
- The **environment**: reference environment files are supplied, and the code records
  what actually ran (`run_provenance.json`).
- The **analysis semantics**: estimator behavior under the pinned PyMBAR 4.2.0 is
  documented in [source notes](assets/downloads/methods.md), including the explicit statement that the pin
  stabilizes library behavior but does not by itself validate the uncertainty protocol
  for short or drifting runs (tracked as separate issues in the repository).

What is **not** yet reproducible publicly: the manuscript's data, figures, and
analysis scripts (pending the archive), and the example system used in the
[Getting Started](getting-started.html) tutorial (pending a publicly licensable
package).

## Bibliography

::: {#refs}
:::
