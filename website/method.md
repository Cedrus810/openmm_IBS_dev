---
title: "Method"
description: "From fixed physical states to adaptive decisions and joint estimation."
---

## The thermodynamic cycle

ABFE-IBS computes absolute binding free energies from a double-decoupling cycle. The
ligand is decoupled from bulk solvent and from the restrained protein complex, each leg
going from coupled (λ = 1) to decoupled (λ = 0):

```text
ΔG_bind = ΔG_solvent − ΔG_complex + ΔG_APBS
```

- Electrostatics are removed before van der Waals interactions (`dual_lambda` decoupling)
  through a Beutler soft-core potential [@Beutler1994SoftCore]. Stage 1 = decharging;
  stage 2 = vdW decoupling. **AIBS operates on stage 2 of both legs.**
- `ΔG_complex` includes the Boresch restraint accounting: an attachment stage, the
  restrained decoupling, and the analytical release term [@Boresch2003Restraints]. The
  solvent leg uses no restraints.
- The ligand–environment LJ long-range (tail) correction is applied analytically, with
  pair-specific `sigma_ij` grouping consistent with the soft-core denominator
  (`TRADITIONAL_LJ_LRC_PROTOCOL_VERSION = 3`; [source notes](assets/downloads/methods.md)).
- `ΔG_APBS` is the finite-size electrostatic correction for **charged** ligands (Rocklin
  et al., 2013; implemented per Wu & Biggin, 2022). It is 0 unless explicitly supplied;
  the manuscript benchmark is all-neutral, so it does not enter the reported results.

Sign conventions and per-term definitions: [source notes](assets/downloads/outputs-and-resume.md).

The cycle combines the two legs with restraint and standard-state accounting;
the generator design below concerns the Stage 2 sampling within each leg.

## Four objects

AIBS keeps the **physical λ path fixed** and varies the **sampling potentials** along it.
Four terms recur throughout this site:

![Reference window layout and fixed-potential segment workflow.](assets/figures/figure-01.png){#fig-layout fig-alt="Manuscript Figure 1: AIBS window layout and segment workflow."}

| Object | Definition | Running example (reference protocol) |
|---|---|---|
| **λ state** | One point on the alchemical path: a physical target Hamiltonian `U_k(x) = V_k(x) + c_k`, where `c_k` is the (constant) dispersion-tail correction for that state. | Stage 2 has 26 states on a uniform grid, λ_i = 1 − i/25. |
| **Window** | A group of neighboring λ states. Adjacent windows share their boundary state, so summing window free-energy differences covers the full path exactly once. | Five six-state windows: `[0,6), [5,11), [10,16), [15,21), [20,26)` (half-open index ranges; 26 states, shared endpoints). |
| **Generator** | A mixture potential over the window's states with **fixed energy offsets** `b^(s)` — the potential the sampler actually runs under. A linear tilt added to the offsets biases sampling toward one end of the window. | Round 1 of each complex-leg window uses three generators: center (C) and left/right tilts (L/R) spanning 2 kT end-to-end. |
| **Segment** | One trajectory under one generator, started from the leg's saved pre-equilibrated coordinates with fresh velocities. Offsets stay fixed for the whole segment. | One baseline segment = 250 000 steps = 0.5 ns at 2 fs. |

A segment samples its window through the mixture potential (manuscript eq 1):

$$
U_s^{\mathrm{mix}}(x) = -\beta^{-1}\ln\sum_{k \in w}\exp\!\big[-\beta\,(V_k(x) - b_k^{(s)})\big],
\qquad q_s(x) \propto e^{-\beta U_s^{\mathrm{mix}}(x)}
$$

Because the offsets are held fixed within a segment, a completed segment is a
self-describing block of samples under a known potential — which is what makes the
diagnostic comparisons and the joint analysis below possible.

## How a window starts sampling {#how-a-window-starts-sampling}

**Pilot scan.** Energy derivatives are estimated at 22 coupling values; integration and
interpolation give initial offsets `a`. These estimates are approximate, and their
errors can share a direction across a window.

**Initial generator diversity (complex leg).** Each complex-leg window therefore starts
with three generators:

- **C** — the center mixture at the pilot offsets;
- **L / R** — the center offsets plus a linear tilt toward the left/right end of the
  window, spanning 2 kT end-to-end (`stage2_lcr_tilt_kT = 2.0`).

The two tilts sweep the pilot offsets in opposite directions, so a pilot error toward
either end is bracketed by one tilted segment, which carries the correction. Joint
reweighting retains the complementary contributions of all three; they are **not**
independent repeats of one generating ensemble. The fully decoupled-end window
additionally receives a 2 kT end-to-end shift.

**Solvent leg.** Solvent windows use C alone (one segment per window in round 1).

**Segment preparation.** Every segment (new or re-centered) starts from the leg's saved
pre-equilibrated coordinates with fresh velocities; preparation and the switch to a new
mixture are separate steps. The mixture bias is raised to full strength, then 25 ps at
1 fs is discarded (`stage2_lcr_burn_in_steps = 25000`) so the structure can respond to
the new forces before production is recorded. Production then runs at 2 fs for the
prescribed segment length, without automatic equilibration detection.

## What is checked after each round

After each round, every window is evaluated with three checks (plus segment-dependency
and seed-stream checks — full protocol: manuscript Table S4):

| Check | Question it answers | Threshold |
|---|---|---|
| **Per-state (Kish) ESS** `ESS_k = 1/Σ_n w_nk²` | Is the weight for state k supported by too few frames? | minimum ESS < 20 (fixed in code) |
| **Top-1% weight fraction** | How much weight do the heaviest 1% of frames carry? | fraction > 0.35 (fixed in code) |
| **Segment deletion** | How much does the window estimate change when each segment is omitted in turn and the estimate re-solved? | sensitivity > 1.5 kJ/mol = 0.36 kcal/mol (`stage2_lcr_sigma_tol_kJ`) |

The two weight checks and the deletion check answer different questions: ESS and
top-1% look at *concentrated weights*, deletion looks at *dependence on whole
trajectories*. Both matter — a worked example (BRD4 ligand 1): in one repeat, weight
checks passed throughout yet deletion sensitivity rose from 1.284 to 1.461 kcal/mol as
segments were added while the MBAR standard error fell, ending 39.8× the standard
error; in another repeat, one re-centered segment cut deletion sensitivity from 1.41 to
0.33 kcal/mol while the pooled estimate moved only 0.068 kcal/mol (manuscript §3.1;
the benchmark-scale view is on the [Results](results.html#what-single-run-diagnostics-can-and-cannot-do)
page).
Deletion thresholds are configurable; the ESS and top-1% thresholds are fixed in
`stage2_rounds.py` / `stage2_rounds_evidence.py`.

## Adding sampling and stopping

```text
Round 1: initial segments (complex leg: C+L+R per window; solvent leg: C)
   → merge all stored production frames, recompute diagnostics
   → all checks pass: stop and report
   → triggered windows remain and budget allows:
       each affected window gets at most ONE untilted segment this round,
       new seed, re-centered offsets from the pooled target free energies
   → round limit (stage2_lcr_max_rounds = 3) or budget cap reached:
       report, keeping the remaining threshold exceedances visible
```

Details that matter:

- **When updates happen.** Offsets change only *between* segments, never during one —
  this is the defining difference from reference IBS, which learns offsets during
  production.
- **Choosing the next potential.** The proposed offsets are the pooled physical-target
  free energies (mean-subtracted). Below ESS 50 an empirical clipping rule limits the
  change relative to the pilot offsets, except in the λ = 0 window.
- **Seeds and starts.** Each added segment gets a fresh seed and starts from the same
  saved pre-equilibrated coordinates as every other segment of the leg.
- **Budget caps.** `stage2_lcr_max_rounds` (default 3), the per-window block cap
  `stage2_max_production_blocks_per_window` (default 4), and the optional global
  `stage2_production_budget_steps` (default unset). Remaining threshold exceedances are
  reported, not hidden.

## Joint analysis of segments from different generators {#joint-analysis-of-segments-from-different-generators}

The estimator must distinguish two things: the potential that **generated** each frame
(a generator with its recorded offsets) and the physical **target** states being
estimated. Augmented MBAR treats generators as extra "states" whose free energies are
solved alongside the targets (manuscript eq 2) [@Shirts2008MBAR]:

$$
e^{-\widehat f_i} = \sum_n \frac{e^{-u_i(x_n)}}{\sum_s N_s\, e^{\widehat f_s - u_s(x_n)}},
\qquad
\widehat{\Delta F}_w = \beta^{-1}\big(\widehat f_{\mathrm{last}(w)} - \widehat f_{\mathrm{first}(w)}\big)
$$

- Targets have **zero** sample counts; each generator's count equals its retained-frame
  count.
- Generators are reconstructed from each segment's recorded offsets and mixture
  energies — no approximation of "which potential produced this frame" is involved.
- The stage-2 estimate is the sum of the five window differences.
- Controller decisions use all stored production frames; the final analysis additionally
  estimates PyMBAR statistical inefficiencies within each segment and applies them to
  the same selected frames for target and generator energies.

## What the reported uncertainty contains

Four quantities are reported separately — each answers a different question:

| Quantity | Question | Notes |
|---|---|---|
| **MBAR standard error** | Statistical error of the pooled estimate at the recorded potentials. | Asymptotic (`svd-ew`) covariance under the pinned PyMBAR 4.2.0 contract ([source notes](assets/downloads/methods.md)). |
| **Split-half drift floor** | Is the standard error smaller than the drift seen between halves of the data? | Raises the reported σ; point estimate unchanged. |
| **Deletion adjustment** | How much does the estimate depend on particular segments? | Raises σ where deletion sensitivity is large; the mechanism behind the 1.74 → 1.31 repeat-SD/σ ratio at 2 ns (manuscript Table 1; benchmark tables on the [Results](results.html#repeat-scatter-exceeds-reported-errors) page). |
| **Independent-repeat SD** | How much do *independently prepared* repeats disagree? | Reported separately; preparation differences (e.g. Boresch anchors) are beyond what within-run diagnostics can see (manuscript §4.3). |

The first three quantities concern a single prepared run. Independent-repeat SD
also reflects variation between preparations; a ratio near one alone is not a
coverage-calibration result.

## How the manuscript probes failures

The manuscript uses AIBS as a controlled diagnostic framework rather than as a
replacement for standard production protocols. Four probe families connect the
sampling objects above to the origins of repeat scatter ([Results](results.html)):

- **Window decomposition** — repeat SD per cycle term and per window (w0–w4)
  localizes the scatter to one or two vdW windows per system, most often w3.
- **Paired online-IBS runs** — continuous IBS trajectories from the same prepared
  structures and at matched per-window budget isolate what fixed generators change:
  λ-state support collapse (17 of 510 run-windows) versus configurational traps.
- **Cross-restarts** — running one repeat's Hamiltonian from another repeat's
  configuration tests whether a deviation travels with the Boresch geometry or with
  the starting configuration.
- **Enhanced sampling (OPES) and structural swaps** — biasing an identified slow
  variable (pocket water count, a contact, a rotamer) tests whether it governs the
  trap or merely marks it.

## Relation to the original IBS method

AIBS builds on integrated Boltzmann sampling [@Lin2026IBS]. The implementation
uses fixed production segments, explicit generator records, and controller diagnostics:

1. **Converge-then-freeze vs online weights.** The original IBS balances state weights
   during production; AIBS freezes each generator's offsets for a whole segment and
   adapts only between segments. Recording the fixed generators lets joint MBAR
   account for the potentials that produced the samples. MBAR's unbiasedness is an
   asymptotic property for equilibrium samples with sufficient support; freezing
   offsets alone does not make a finite, poorly equilibrated trajectory unbiased
   [@Shirts2008MBAR]. Empirically, continuous offset adaptation can enter a feedback
   loop with slow configurational relaxation and collapse state support; in the
   benchmark, segmented sampling restored support in every collapsed window
   ([Results](results.html#two-origins-slow-λ-state-and-slow-configurational-transitions)).
2. **Differentiable mixture.** The mixture potential runs inside OpenMM force
   evaluations, so the log-sum-exp mixing must be differentiable, not analysis-only.
3. **Controller diagnostics.** The controller considers per-state ESS, the
   top-1% weight fraction and segment-deletion sensitivity, alongside dependency
   and seed checks. Passing a weight check alone does not establish convergence.

The original reference implementation (SPONGE) and this repository's OpenMM
implementation are independent code bases sharing no numerical path.

## Bibliography

::: {#refs}
:::

Finite-size electrostatic corrections for charged ligands are outside the neutral
benchmark; the background reference is [Rocklin et al. (2013)](https://doi.org/10.1063/1.4826261).
Full per-step implementation notes are available as a [source-document download](assets/downloads/methods.md).
Relative links inside downloaded source documents refer to the original repository tree.
