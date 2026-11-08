---
title: "Results"
description: "Diagnostics, repeat scatter, matched-production controls, and reference comparisons."
---

::: {.status-note}
The manuscript is in preparation. Figures are local review copies of the current manuscript assets; the study data archive and public analysis package have not yet been released.
:::

## Comparison design

The following comparisons use the manuscript protocols. Results distinguish
repeatability, reference agreement, reported uncertainty, and computational cost.

| Item | Value |
|---|---|
| Systems | All **34 neutral** protein–ligand systems from Alibay et al. [@Alibay2022FragmentOptimization]: 9 CyclophilinD, 18 HSP90, 7 PWWP1. Charged systems excluded (manuscript §S7.2). |
| Repeats | AIBS: 3 independently prepared repeats per system. OpenFE: 3. GROMACS (published): 5, except two CyclophilinD systems with 20. |
| References | Published GROMACS results (Alibay et al. 2022) and OpenFE re-runs on the same set (OpenFE 2026 benchmark, GAFF-2.11 ligands); no fitted offset, system means weighted equally. |
| AIBS sampling | Stage 1 decharging: 12 states × 1.5 ns. Complex-leg Stage 2: segments 0.5 ns (baseline) or 2 ns (paired follow-up); the follow-up reuses the solvent leg and all other cycle terms. AMBER99SB-ILDN + GAFF2 + TIP3P, 300 K, 2 fs steps, input HMR retained. |
| OpenFE sampling | 10 ns production per replica at 4 fs (per its published protocol). |
| Budget accounting | **Scheduled production** per repeat excludes equilibration and preparation/analysis costs (manuscript §S7.7). Integration-step counts including preparation are reported separately (Table S5B). Neither is a measured wall-clock comparison. |
| Statistics | System means over repeats; MSD / MUE / RMSE against experiment and references; repeat SD per system (3 repeats); median SD / RMS-σ ratios and pairwise z values (102 dependent pairs) per manuscript §2.7. Diagnostic associations also use system-level paired tests with Holm adjustment (§2.8). |

## What the diagnostics found {#what-the-diagnostics-found}

**Weight checks and deletion check are not redundant.** Of the 45 first-round
complex-leg windows in the development set (BRD4 ligands 1–2, cyclodextrin ligand 1;
three repeats each), **18 exceeded the deletion threshold and 17 of those passed both
weight checks** (manuscript Figure 2A, Table S21). The controller's added sampling
raised the number of windows passing all checks from 27 → 38 → 40 of 45 over three
rounds, at 18.5% of the initial complex-leg stage-2 production; five windows in four
runs still exceeded a threshold and are reported as such.

![Deletion sensitivity versus weight concentration in 45 first-round development windows, with the BRD4 example. The deletion threshold is 0.36 kcal/mol; the final example has sensitivity 39.8 times its nominal standard error.](assets/figures/figure-02.png){#fig-deletion fig-alt="Manuscript Figure 2: segment deletion and weight checks identify different problems."}

**Deletion-marked windows identify larger final scatter.** In the 34-system benchmark,
windows flagged by deletion in at least one first-round repeat had larger final
three-repeat SDs than unflagged windows: medians 0.590 vs 0.259 kcal/mol at 0.5 ns and
0.572 vs 0.191 kcal/mol at 2 ns (manuscript §3.2, Figure 3A, Table S27B).

The association also holds when the flagging repeat's estimate is excluded from the
outcome: at 2 ns, the other two repeats differ by a median 0.680 kcal/mol for marked
flags (183 comparisons), versus 0.308 for unmarked flags (327). The system-level
paired test covers 32 systems containing both groups and gives Holm-adjusted
p = 0.000486 (manuscript §3.2, Figure 3B, Table S27C). This is an association across
preparations, not evidence that the allocation rule outperforms an equal-budget control.

![First-round flags and final disagreement across 34 systems. Panel A contains 170 system–window cells at each duration; panel B excludes the flagging repeat from the outcome. Paired tests use system-level summaries with Holm adjustment.](assets/figures/figure-03.png){#fig-preparations fig-alt="Manuscript Figure 3: deletion flags identify disagreement across preparations."}

**Uncertainty after deletion adjustment tracks repeat scatter.** At 2 ns per segment,
the median ratio of repeat SD to reported uncertainty across the 34 systems falls from
4.50 (MBAR errors alone) to 1.74 (with drift floor) to **1.31 (with deletion
adjustment)**; median pairwise z falls from 1.33 to 1.04. Point estimates are unchanged
by either adjustment (manuscript Table 1).

| Reported uncertainty | Production | Median z | Fraction z > 2 | Median SD / RMS σ | Median σ (kcal/mol) |
|---|---|---|---|---|---|
| AIBS, MBAR + drift + deletion floors | 0.5 ns/segment | 1.24 | 0.35 | 1.67 | 1.05 |
| AIBS, MBAR + drift floor | 0.5 ns/segment | 1.58 | 0.43 | 2.05 | 0.72 |
| AIBS, MBAR only | 0.5 ns/segment | 3.29 | 0.71 | 4.45 | 0.34 |
| AIBS, MBAR + drift + deletion floors | 2 ns/segment | 1.04 | 0.29 | 1.31 | 0.91 |
| AIBS, MBAR + drift floor | 2 ns/segment | 1.33 | 0.34 | 1.74 | 0.62 |
| AIBS, MBAR only | 2 ns/segment | 2.86 | 0.66 | 4.50 | 0.28 |
| OpenFE, MBAR | 0.5 ns/state | 3.18 | 0.71 | 4.21 | 0.28 |
| OpenFE, MBAR | 1 ns/state | 4.43 | 0.79 | 5.49 | 0.21 |
| OpenFE, MBAR | 10 ns/state | 10.77 | 0.93 | 14.30 | 0.07 |

*(manuscript Table 1; OpenFE's ratio rises as its reported errors shrink faster than
its observed repeat differences.)*

**Paired IBS comparison (context).** At equal final production on four HSP90 systems,
AIBS left no window below the ESS-20 cutoff (IBS: 1 of 60); six IBS windows had minimum
ESS of 2–271, below the observed final AIBS minimum of 675. Free-energy differences
had no consistent direction (mean IBS − AIBS = −0.42 kcal/mol) (manuscript §3.3).

![Minimum state ESS in 60 complex-leg windows on four HSP90 systems, three repeats and five windows. The operational cutoff is 20; the observed final AIBS minimum of 675 is descriptive.](assets/figures/figure-04.png){#fig-ibs fig-alt="Manuscript Figure 4: paired IBS and AIBS minimum ESS."}

## Do adaptive additions outperform an equal-budget control?

**No repeatability advantage was demonstrated at matched complex-leg Stage 2
production.** Two retrospective comparisons separate the effect of more data from
the allocation question (manuscript §3.6):

- **All segments versus the first round alone:** GROMACS MUE falls from 1.98 to
  1.78 kcal/mol, while median binding SD rises from 2.17 to 2.26 kcal/mol. Absolute
  GROMACS deviation and repeat SD decrease in 21 and 23 of 34 systems; paired Wilcoxon
  p values are 0.417 and 0.081, respectively (Table 2).
- **All segments versus uniformly longer first-round prefixes, at matched complex-leg
  Stage 2 production:** median binding SD is 2.26 versus 2.04 kcal/mol, RMS SD is
  2.55 versus 2.58, and GROMACS MUE is 1.78 versus 1.90. Paired Wilcoxon p values are
  0.736 for repeat SD and 0.532 for absolute GROMACS deviation (Table S14B).

These are reanalyses of the existing trajectories. The matching concerns complex-leg
Stage 2 production, not preparation or a newly executed full-cycle comparison.
The results support the diagnostic value of segment comparisons; they do not establish
superior allocation efficiency or statistical equivalence of the sampling policies.

## Does longer sampling reduce repeat scatter?

**Yes, where the scatter concentrates.** A paired follow-up resampled complex-leg
stage 2 at 2 ns per segment in all 34 systems, reusing every other cycle term and
rerunning the controller (manuscript §3.9):

- Median binding SD fell **2.26 → 1.54 kcal/mol**; RMS of system SDs 2.55 → 2.10;
  binding SD lower in 22 of 34 systems (RMS ratio 0.82, bootstrap 0.68–0.98).
- The reduction concentrates in HSP90: median complex-leg vdW SD 2.84 → 2.03 kcal/mol
  (systems above OpenFE: 14 → 11 of 18).
- **Not uniform:** CyclophilinD ligand 27's complex-leg Stage 2 SD *increased* from
  0.35 to 3.06 kcal/mol
  (consistent with longer segments reaching configurations short trajectories miss);
  HSP90 ligand 16 also increased.
- At 2 ns, stage 2 still has the largest component SD in 23 of 34 systems — the
  remaining dispersion is still largely vdW sampling.
- The duration study extends the trend with new preparations (4 ns, and 8 ns for two
  ligands): agreement *across calculations* improves while estimates move *farther
  from experiment* — the overbinding shared by all workflows suggests a contribution
  from the molecular model (manuscript §3.9, §4.4).

![Component repeat SDs and the response to 2 ns complex-leg segments across 34 systems. SDs use three repeats. Marginal component SDs do not add to the binding variance.](assets/figures/figure-06.png){#fig-components fig-alt="Manuscript Figure 6: component repeat SDs and the longer-segment response."}

## How do the workflows compare, and at what cost?

System means on the same 34 systems, kcal/mol, no fitted offset (manuscript Table 3):

| Method | MSD vs exp. | MUE vs exp. | RMSE vs exp. | MUE vs GROMACS | Production, complex / solvent (ns) | Timestep |
|---|---|---|---|---|---|---|
| AIBS, 0.5 ns | −1.87 | 2.71 | 3.41 | 1.78 | 30.78 / 20.61 | 2 fs |
| AIBS, 2 ns | −2.29 | 2.91 | 3.57 | 1.54 | 57.75 / 20.61 | 2 fs |
| OpenFE | −3.03 | 3.11 | 3.58 | 0.75 | 300.00 / 140.00 | 4 fs |
| Published GROMACS | −2.53 | 2.68 | 3.12 | — | 880.00 / — | 4 fs |

- Scheduled production per repeat: **51.39 ns (0.5 ns protocol)** and **78.35 ns (2 ns
  protocol)** vs OpenFE's 440 ns — factors of **8.6× and 5.6× less**.
- Including preparation, AIBS uses **39.8 and 53.2 million integration steps per
  repeat**, respectively, versus **at least 121 million for OpenFE**: step-count
  ratios of 3.0 and 2.3 (manuscript §3.7, Table S5B). Integration-step cost varies
  between workflows; neither these ratios nor the production totals establish a
  wall-clock speedup.
- Aggregate agreement with experiment is similar across workflows; repeatability
  differs (median binding SD: AIBS 2.26 → 1.54 kcal/mol at 2 ns, OpenFE 0.71, GROMACS
  0.73).
- Single-run RMSE (repeat scatter + systematic deviation combined): 4.00 / 3.96
  (AIBS 0.5 / 2 ns) vs 3.66 (OpenFE) and 3.21 (GROMACS). After removing repeat
  scatter, the systematic deviation from experiment is **3.1–3.5 kcal/mol for all
  four** — it dominates single-run error.

![Reference agreement and repeat SD on the 34-system set. Filled markers show the 2 ns complex-leg Stage 2 protocol; panel B separates protein families and workflows.](assets/figures/figure-05.png){#fig-binding fig-alt="Manuscript Figure 5: binding estimates against GROMACS and repeat scatter."}

## Limitations and open questions

- **Complete workflows were compared** — preparation, parameters, and schedules differ
  between AIBS, OpenFE, and GROMACS; deviations are not attributable to sampling alone.
- **Controller rerun confound:** in the 34-system follow-up, segment duration and the
  number of added segments change together (the controller is rerun).
- **Allocation efficiency remains unproven:** matched complex-leg Stage 2 production
  gives similar observed repeatability for deletion-guided additions and uniform
  first-round prefixes; the reported tests do not establish superiority or equivalence.
- **Selection in the duration study:** the 4/8 ns extension used four systems chosen
  for high baseline scatter, new preparations, and three repeats — changes combine
  duration, preparation, and selection.
- **Historical reruns are limited** by unrecorded random seeds.
- **No direct empirical comparison** with A3FE or SAMS in this benchmark.
- **Shared overbinding** relative to experiment persists across all three workflows.
  In the duration comparisons, closer computational-reference agreement alongside
  greater overbinding suggests a contribution from the molecular model; it does not
  isolate that contribution or rule out remaining sampling effects.
- Charged systems, membrane systems, and the experimental outer-λ local-residual arm
  are outside the benchmark (the latter is off by default in the code).


## Bibliography

::: {#refs}
:::
