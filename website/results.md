---
title: "Results"
description: "Repeat scatter, its origins, and what single-run diagnostics can and cannot see."
---

::: {.status-note}
The manuscript is content-final; only wording polish is expected. Figures are local
review copies of the current manuscript assets; the study data archive and the public
analysis package have not yet been released.
:::

## Comparison design

The comparisons use the manuscript protocols and distinguish repeatability, reference
agreement, reported uncertainty, and computational cost.

| Item | Value |
|---|---|
| Systems | All **34 neutral** protein–ligand systems from Alibay et al. [@Alibay2022FragmentOptimization]: 9 CyclophilinD, 18 HSP90, 7 PWWP1. Charged systems excluded (manuscript §S1.1). |
| Repeats | AIBS, online IBS, and OpenFE: 3 independently prepared repeats per system from one input structure. GROMACS (published): 5, except two CyclophilinD systems with 20. |
| Sampling organizations | OpenFE Hamiltonian replica exchange [@Fukunishi2002HREX; @Baumann2026OpenFEBenchmark]; AIBS (segmented, fixed generators); online IBS [@Lin2026IBS] run from the same prepared structures and truncated to the paired AIBS per-window budget. |
| AIBS sampling | Stage 1 decharging: 12 states × 1.5 ns. Complex-leg Stage 2 segments of 0.5 ns (baseline) or 2 ns (paired follow-up, reusing every other cycle term). AMBER99SB-ILDN + GAFF2 + TIP3P, 300 K, 2 fs, HMR retained. |
| OpenFE sampling | 10 ns production per replica at 4 fs (its published protocol). |
| Budget accounting | Scheduled production per repeat excludes equilibration and preparation/analysis (§S7.7); integration-step totals including preparation are reported separately (Table S5B). Neither is a wall-clock comparison. |
| Statistics | System means over repeats; MSD / MUE / RMSE against experiment and references; repeat SD per system; deletion-flag association tests at system, window-position, and family level with Holm adjustment. Calibration reference for correctly sized uncertainties (n = 3): median SD/σ ≈ 0.83, median pairwise z ≈ 0.67, fraction z > 2 ≈ 0.05. |

## Repeat scatter exceeds reported errors

Independent repeats from one input structure disagree by more than their reported
uncertainties in both AIBS and OpenFE, at every production length. This holds even for
the complete complex leg, where the Boresch restraint terms cancel (manuscript §3.1).
Reported uncertainties built on picosecond energy decorrelation miss the nanosecond
fluctuations: in OpenFE, block standard errors of the vdW stage keep growing with block
length up to blocks of about 3 ns, and AIBS block errors likewise remain above the MBAR
σ at all segment durations. Adding the drift and deletion floors to AIBS errors narrows
the gap but does not close it.

**Table 1.** Repeat SD relative to reported uncertainty (median over 34 systems of
SD / RMS σ, three repeats per system) for the vdW component, the complete complex leg
(restraint terms cancel), and the complete binding free energy. Calibrated reference
for correctly sized uncertainties: median SD/σ ≈ 0.83.

| Quantity / method | Production | Pure MBAR | Drift floor | Both floors |
|------------|------------|------------|------------|------------|
| vdW, AIBS | 0.5 ns/segment | 4.45 | 2.05 | 1.67 |
| vdW, AIBS | 2 ns/segment | 4.50 | 1.74 | 1.31 |
| vdW, OpenFE | 0.5 ns/state | 4.21 | — | — |
| vdW, OpenFE | 1 ns/state | 5.49 | — | — |
| vdW, OpenFE | 10 ns/state | 14.30 | — | — |
| Complex leg, AIBS | 0.5 ns/segment | 5.09 | 2.57 | 1.90 |
| Complex leg, AIBS | 2 ns/segment | 4.63 | 1.81 | 1.47 |
| Complex leg, OpenFE | 0.5 ns/state | 3.14 | — | — |
| Complex leg, OpenFE | 1 ns/state | 4.48 | — | — |
| Complex leg, OpenFE | 10 ns/state | 8.50 | — | — |
| Binding, AIBS | 0.5 ns/segment | 3.84 | 2.33 | 1.75 |
| Binding, AIBS | 2 ns/segment | 3.16 | 1.75 | 1.41 |
| Binding, OpenFE | 0.5 ns/state | 2.46 | — | — |
| Binding, OpenFE | 1 ns/state | 3.09 | — | — |
| Binding, OpenFE | 10 ns/state | 5.73 | — | — |

![Reference agreement and repeat SD on the common 34-system set. (A) AIBS system means versus published GROMACS at 0.5 ns (open) and 2 ns (filled) segments. (B) Repeat SDs for GROMACS, OpenFE, and AIBS, grouped by protein family.](assets/figures/figure-02.png){#fig-binding fig-alt="Manuscript Figure 2: binding estimates against GROMACS and repeat scatter."}

![OpenFE time-block statistics at 10 ns per state. (A) Median vdW block standard error versus block length. (B) Repeat SD relative to the RMS block SE versus block length; dashed line: calibrated reference 0.83.](assets/figures/figure-03.png){#fig-blockse fig-alt="Manuscript Figure 3: OpenFE block statistics."}

Longer AIBS segments bring scatter and means closer to the reference: resampling the
complex leg at 2 ns instead of 0.5 ns lowers the median binding SD from 2.26 to
1.54 kcal/mol and reduces the deviation from GROMACS, while agreement with experiment
moves the other way — at 0.5 ns, residual sampling error partly offsets the overbinding
shared by all workflows. Even at 2 ns, AIBS repeat scatter remains about twice that of
the longer-production OpenFE and GROMACS references, so the production totals below
describe **sampling budgets, not efficiency at matched precision**.

**Table 2.** Deviations of system means on the same 34-system set, kcal/mol, no fitted
offset. MSD/MUE/RMSE against experiment and GROMACS; production sums all replicas or
segments, complex / solvent (ns).

| Method | $n$ systems | MSD vs experiment | MUE vs experiment | RMSE vs experiment | MUE vs GROMACS | RMSE vs GROMACS | Production, complex / solvent (ns) | Timestep (fs) |
|------|------|------|------|------|------|------|------|------|
| AIBS, 0.5 ns | 34 | −1.87 | 2.71 | 3.41 | 1.78 | 2.29 | 30.78 / 20.61 | 2 |
| AIBS, 2 ns | 34 | −2.29 | 2.91 | 3.57 | 1.54 | 1.91 | 57.75 / 20.61 | 2 |
| IBS, 0.5 ns | 34 | — | — | — | 2.24 | 3.02 | 30.78 / 20.61 | 2 |
| IBS, 2 ns | 34 | — | — | — | 1.91 | 2.65 | 57.75 / 20.61 | 2 |
| OpenFE | 34 | −3.03 | 3.11 | 3.58 | 0.75 | 0.95 | 300.00 / 140.00 | 4 |
| Published GROMACS | 34 | −2.53 | 2.68 | 3.12 | — | — | 880.00 / — | 4 |

All workflows share a systematic overbinding relative to experiment (MSD −1.9 to
−3.0 kcal/mol); repeat scatter and reference agreement are separate questions.

## The complex-leg vdW stage carries the scatter

Decomposing the cycle term by term, the vdW decoupling stage of the complex leg has
the largest repeat SD in about two thirds of systems or more, in every method and
budget (manuscript §3.2). HSP90 stands out among the three families. In OpenFE the
Boresch restraint-attachment term also scatters and does not cancel against the
analytical release; in AIBS both restraint terms have median SDs below 0.10 kcal/mol.

![Median repeat SD per cycle term for six method-budget combinations, including online IBS. The vdW term is the largest in roughly two thirds of systems in every method.](assets/figures/figure-04.png){#fig-components fig-alt="Manuscript Figure 4: component repeat SDs."}

## The scatter concentrates in one or two windows, most often w3

Within the vdW stage the scatter is localized, not diffuse. The dominant-scatter
window is most often **w3 (λ = 0.4 → 0.2)**: 14–20 of the 34 systems depending on
method and budget; that single window carries more than half of the variance summed
over the five windows. Per-window repeat SDs grow toward the decoupled end and shrink
with longer production. Online IBS concentrates scatter in the same windows, more
strongly (manuscript §3.3).

![Repeat SD per system and vdW window (w0-w4), one heat-map panel per method-budget combination; color scale shared, 0-1.5 kcal/mol.](assets/figures/figure-05.png){#fig-windows fig-alt="Manuscript Figure 5: per-window repeat SD heat maps."}

## Two origins: slow λ-state and slow configurational transitions

A mixture-potential window estimate can fail in two ways: the **λ states stop
interconverting**, so one end of the window loses sampled support; or the
**configurations stop interconverting**, so the estimate depends on where the run
started. The paired four-system HSP90 set shows both in miniature (manuscript §3.4):

**Table 3.** Paired four-system HSP90 set (4 ns per segment): λ-state classification
per window. IBS minimum state ESS and crossing rate; repeat SD of the window
estimate, IBS → AIBS (kcal/mol).

| Window | IBS min state ESS | IBS crossings /ns (longest stay, ns) | Repeat SD, IBS → AIBS | Class |
|---|---|---|---|---|
| HSP90-22, w3 (0.4→0.2) | 6,040, 678, 2 | 19.9, 9.9, 0.05 (rep3: 20 ns coupled) | 1.06 → 0.55 | λ state |
| HSP90-20, w3 | 139, 5,382, 161 | 3.4, 17.7, 2.4 (rep3: 7.1 ns decoupled) | 1.60 → 0.43 | λ state |
| HSP90-20, w2 (0.6→0.4) | 222, 80, 816 | 4.1, 2.1, 14.7 (rep2: 10.3 ns) | 0.71 → 0.33 | λ state |
| HSP90-22, w2 | ≥ 3,634 | 75–119 (≤ 0.64) | 1.44 → 0.97 | configuration |
| HSP90-28, w1 (0.8→0.6) | ≥ 2,071 | 79–180 (≤ 0.40) | 1.05 → 0.95 | configuration |
| HSP90-25, w3 | ≥ 3,737 | 8–22 (≤ 2.5) | 0.95 → 0.85 | configuration |
| HSP90-25, w2 | ≥ 2,193 | 44–126 | 1.40 → 0.29 | unclassified |
| HSP90-22, w0 (1.0→0.8) | ≥ 4,062 | 126–161 | 0.81 → 0.03 | unclassified |

At benchmark scale: across all 510 run-windows of the 2 ns online-IBS benchmark, 61
move slowly across the window, and **17 lose one end entirely** — after 4.8–10 ns at
one end, their minimum state ESS falls below 20, and the run can no longer determine
its window free energy (the most extreme case returns −28.8 kcal/mol against about −1
for the other two repeats). **AIBS, started from the same structures, restores state
support in all 17**, and the deviation from the other two repeats shrinks in 15 of 17.

Restoring λ-state support removes only part of the scatter. In 18 of the 34 systems,
the dominant-scatter window mixes rapidly across λ states yet still deviates across
repeats — configurational, not alchemical. In 11 of these 18 windows (against 6
expected by chance, one-sided binomial p = 0.014), the outlier repeat is the one whose
**pocket water count** differs most from the other two, and in all 11 the window
estimate moves opposite to the hydration (drier pockets give higher window free
energies; two-sided sign test p = 0.001) — consistent with water stabilizing the
decoupled end.

![λ-state support in paired IBS and AIBS runs: ESS of the six physical states of window w3 in (A) HSP90-28 repeat 1 and (B) HSP90-22 repeat 3. In panel B the IBS state ESS falls from about 18,000 to 2: the run stays at the coupled end for 20 ns and leaves the decoupled end unsupported.](assets/figures/figure-06.png){#fig-ess fig-alt="Manuscript Figure 6: IBS state ESS collapse and AIBS restoration."}

## Persistent configurational traps: cross-restarts and enhanced sampling

Screening the 170 system–windows for repeats that differ more than the segments within
each repeat, five windows were taken to **cross-restart tests**: run one repeat's
Hamiltonian (including its Boresch restraints) from another repeat's configuration
(manuscript §2.5). In all five, the deviation **travels with the starting
configuration, not with the Boresch geometry**. Three of the five contain persistent,
reproducible traps; in the other two the outlier relaxes back with a new seed
(manuscript §3.5).

**Table 4.** The three configurational traps. Production values are the outlier
repeat's three first-round 2 ns segments versus the other repeats' ranges (kcal/mol);
cross-restart values are the outlier Hamiltonian started from the majority versus its
own configuration; r is the correlation between the run-mean variable and the window
estimate over the nine cross-restart runs.

| Window | Variable followed | Outlier repeat, production / others | Outlier Hamiltonian, majority / own start | $r$ |
|---|---|---|---|---|
| HSP90-25 w3 (λ 0.4→0.2) | pocket water count | 3.4–4.4 / −1.0–0.8 | −1.29 / 0.57 | −0.96 |
| HSP90-29 w1 (λ 0.8→0.6) | ligand–Asp83 minimum distance | 3.4–3.5 / 4.8–6.0 | 6.22 / 4.11 | −0.90 |
| PWWP1-11 w3 (λ 0.4→0.2) | Gln47 $\chi_1$ rotamer (+63° vs −70°) | −1.7–0.5 / 1.0–2.3 | 1.48 / 0.42 | +0.81 |

![Structural markers of the three configurational traps: pocket overlays of a majority and an outlier configuration — (A) HSP90-25 pocket water, (B) HSP90-29 ligand-Asp83 contact and Asn95 rotamer, (C) PWWP1-11 Gln47 rotamer and C-terminal docking.](assets/figures/figure-07.png){#fig-markers fig-alt="Manuscript Figure 7: structural markers of the three traps."}

The free-energy deviation follows a single structural observable in each window
(|r| = 0.81–0.96), yet causal interventions reveal two different mechanisms:

- **HSP90-25 w3 — the pocket water count is the controlling slow variable.** OPES
  metadynamics [@Invernizzi2020OPES] along the water count at the decoupled end
  (λ = 0.2) fills the pocket from both starts, and both recover the same free-energy
  profile F(N) (RMS 0.14 kcal/mol): the dry pocket is a kinetic trap and the hydrated
  pocket is the equilibrium state. The coupled end (λ = 0.4) is only partly resolved —
  one start remains reproducibly offset by about 0.6 kcal/mol and a screen of more
  than 500 features finds no separating variable.
- **HSP90-29 w1 — the contact marks the trap but does not govern it.** Restoring the
  ligand–Asp83 contact, OPES on the contact coordination number, swapping the Asn95
  rotamer (necessary but not sufficient), and two-dimensional OPES on contact +
  rotamer together all fail to remove the offset between starts. An unidentified slow
  coordinate maintains the trap together with the rotamer.
- **PWWP1-11 w3 — rotamer, undocked C terminus, and ring hydration mark the trap.**
  OPES along the Gln47 χ1, steered (un)docking of the C-terminal segment, and
  400 K solvent re-equilibration all leave the start dependence in place; local
  hydration follows the solute state passively. The controlling variable remains
  unidentified.

Removing a trap makes the repeats agree with each other: replacing each outlier
repeat's window value by its cross-restart mean lowers the binding repeat SD in all
five systems tested — restoring **precision**, not accuracy. Hydration relaxation is
also a benchmark-wide background: within-segment drift of the window estimate is
anticorrelated with pocket water loss, and repeats whose prepared structures hold more
pocket water give more negative Stage 2 estimates (§S11.7).

![HSP90-25 w3 hydration. (A) Per-frame pocket water count for the three repeats; (B) per-segment window estimate versus segment-mean pocket water count (nine segments; r = −0.90).](assets/figures/figure-08.png){#fig-hydration fig-alt="Manuscript Figure 8: HSP90-25 pocket hydration versus window estimate."}

![HSP90-25 w3 at λ = 0.4: nine starts under one Hamiltonian, 10 ns each. F(N) per start and wet-dry ΔG per 2.5 ns block; only the repeat 3 w3 start is reproducibly offset.](assets/figures/figure-09.png){#fig-multistart fig-alt="Manuscript Figure 9: multistart OPES at the coupled end."}

![OPES along the identified slow variables, two starts per end state, 10 ns each: (A-C) HSP90-29 w1 ligand-Asp83 contact; (D-F) PWWP1-11 w3 Gln47 chi1. The two starts do not coincide in either system, against 0.14 kcal/mol for the resolved HSP90-25 case.](assets/figures/figure-10.png){#fig-opes fig-alt="Manuscript Figure 10: OPES along slow variables."}

## What single-run diagnostics can and cannot do

Deletion diagnostics computed from a single run often identify the problematic window
but not which repeat is the outlier (manuscript §3.6). Deletion sensitivity flags the
dominant-scatter window in 52–65% of single AIBS and online-IBS runs — only a 1.3– to
1.9-fold enrichment, since it also fires on 27–50% of all run-windows. Flagged windows
nonetheless disagree more across repeats. Matching by window position keeps the
contrast in AIBS and online IBS; matching by protein family as well leaves none — the
flag marks a difficult window of a difficult family.

**Table 5.** Single-run deletion diagnostics by method. Disagreement is the absolute
final difference between the other two repeats; contrasts are from permutation tests
across systems at the same window position (and additionally within family).

| Method, production | Flagged run-windows (of 510) | Dominant-scatter window flagged: runs (of 102) / systems (of 34) | Other-two disagreement, flagged / unflagged (kcal/mol) | Contrast within window position | Contrast within position and family |
|---|---|---|---|---|---|
| AIBS, 0.5 ns/segment | 254 (50%) | 66 / 32 | 0.76 / 0.42 | +0.29 (Holm $p$ = 0.012) | +0.09 (Holm $p$ = 1.0) |
| AIBS, 2 ns/segment | 183 (36%) | 59 / 31 | 0.68 / 0.31 | +0.33 (Holm $p$ = 0.0024) | +0.06 (Holm $p$ = 1.0) |
| Online IBS, 2 ns pairing | 137 (27%) | 53 / 29 | 0.95 / 0.37 | +0.40 ($p$ = 0.0006) | +0.25 ($p$ = 0.13) |
| OpenFE, 0.5 ns/state | 41 (8%) | — / 14 | 0.68 / 0.32 | $p$ = 0.74 | $p$ = 0.89 |
| OpenFE, 10 ns/state | 14 (3%) | — / 6 | 0.67 / 0.28 | $p$ = 0.55 | $p$ = 0.86 |

Deletion also detects dependence that weight checks miss: of the 45 first-round
development windows, 18 exceeded the deletion threshold while 17 of those passed both
the ESS and top-1% weight checks (manuscript §3.6; the worked BRD4 example ends at 6.7
times its decorrelated MBAR standard error with both weight checks passing). Three
limits remain: it fires on hard windows regardless; it cannot identify which repeat is
the outlier (within-cell permutation p = 0.24–0.70); and it cannot detect a repeat
that is internally consistent throughout but resides in a different configurational
basin — of the 170 system–window cells with large scatter, 15 (0.5 ns) and 27 (2 ns)
are flagged by no repeat, lying mostly in the coupled-end windows w0–w1.

![First-round deletion flags and final disagreement across repeats. (A) Final window SD for the 170 system-window cells at each duration, flagged versus unflagged. (B) Held-out disagreement (the other two repeats) for flagged versus unflagged repeats.](assets/figures/figure-11.png){#fig-flags fig-alt="Manuscript Figure 11: deletion flags versus repeat disagreement."}

![Deletion sensitivity complements weight concentration. (A) All 45 first-round complex-leg windows. (B) BRD4-1 repeat 1: nominal MBAR SE falls while deletion sensitivity rises to 6.7 times the final decorrelated SE.](assets/figures/figure-12.png){#fig-deletion fig-alt="Manuscript Figure 12: deletion sensitivity versus weight checks."}

![Deviating repeats and their own deletion diagnostics, four examples: each repeat's window estimate minus the three-repeat mean (top) and its in-run deletion sensitivity (bottom).](assets/figures/figure-13.png){#fig-examples fig-alt="Manuscript Figure 13: deletion diagnostic examples."}

Finally, **targeting flagged windows with extra sampling does not improve precision**:
at matched added budget, extending only flagged windows gives the same result as
uniform extension.

**Table 6.** Targeted versus uniform extension of the 2 ns first-round segments at two
matched additional budgets (both arms continue existing trajectories). SD over three
repeats, 34 systems; MSD is AIBS minus GROMACS; kcal/mol.

| Condition | Median binding SD | RMS SD | GROMACS MUE | MSD vs GROMACS | $p$ (SD / abs. dev.) |
|------|------|------|------|------|------|
| Pilot: 0.5 ns first-round prefixes (flag reference) | 1.84 | — | 1.97 | +1.10 | — |
| Uniform, +7,500 frames | 1.87 | 2.50 | 1.84 | +0.80 | 0.34 / 0.89 |
| Targeted, +7,500 frames | 1.82 | 2.48 | 1.85 | +0.83 | — |
| Uniform, +15,000 frames | 1.71 | 2.37 | 1.79 | +0.74 | 0.54 / 0.08 |
| Targeted, +15,000 frames | 1.65 | 2.45 | 1.84 | +0.64 | — |

Deletion diagnostics are therefore best used as **diagnostic markers of window-level
sensitivity**, not as an automated budget-allocation rule.

## Limitations and open questions

- **Complete workflows were compared** — parameters and preparation differ between
  AIBS, online IBS, OpenFE, and GROMACS; deviations are not attributable to sampling
  alone, and all workflows share a systematic overbinding relative to experiment.
- **The paired comparison changes offsets, tilts, restarts, and estimator together**;
  the observed gains in state support and repeat agreement cannot be assigned to any
  single element.
- **Three repeats per system** limit the statistical power of between-repeat
  comparisons; the five windows within a leg are not independent.
- **Online IBS was truncated to match AIBS budgets** from shared starting structures
  rather than optimized as a standalone protocol; A3FE, SAMS, and related adaptive
  frameworks were not evaluated.
- **Unidentified slow coordinates persist** in HSP90-29 w1, PWWP1-11 w3, and at the
  coupled end of HSP90-25 w3; grand-canonical Monte Carlo, nonequilibrium candidate
  Monte Carlo, and REST2-style solute tempering are natural untested extensions
  [@Ross2020GCMC; @Bergazin2021WaterNCMC; @Wang2011REST2].
- **The GROMACS comparison measures agreement with a computational reference**, not
  accuracy against experiment.
- Charged systems, membrane systems, and the experimental outer-λ local-residual arm
  are outside the benchmark (the latter is off by default in the code).

## Bibliography

::: {#refs}
:::
