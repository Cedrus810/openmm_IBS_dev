---
title: "API"
description: "Public functions and classes of every module, one line each."
---

Per-module catalog of the public functions and classes of the codebase. Each
one-liner is the module's own docstring (first sentence, original wording — many
are Chinese), extracted automatically by `website/tools/gen_reference.py`;
regenerate that script's output after code changes.
Generated 2026-11-15.

## Modules

| File | Role |
|---|---|
| `runabfe.py` | ABFE command-line entry (also `doctor` / `validate-config` / `config-template` / `prepare` / `refine-lambda-path`). |
| `abfe_core.py` | System construction and low-level physics components. |
| `abfe_pipeline.py` | Stage orchestration, quality gates, resume, result output. |
| `abfe_preoptimizer.py` | λ-path and window pre-optimization; stage-2 windowing and controller. |
| `ibs_engine.py` | IBS, MBAR/TMBAR, Boresch, long-range correction. |
| `free_energy_engine.py` | Sampling engine shared by ABFE and RBFE. |
| `abfe_diagnostics.py` | Implementation of the read-only diagnostic subcommands. |
| `stage2_rounds.py` | AIBS round controller (pure functions). |
| `stage2_rounds_evidence.py` | Per-window controller evidence: segment deletion, pooled ESS, top-1% weight. |
| `stage2_online_ibs.py` | Reference-IBS comparison arm: offsets learned online, time-aggregated MBAR (off unless configured). |
| `step_guard.py` | Small support module required by the entry points. |
| `lambda_path_versions.py` | Versioned λ-path records under checkpoints (insertion history and cache identity). |
| `multi_segment_analysis.py` | Small support module required by the entry points. |
| `apbs_correction.py` | Rocklin finite-size electrostatic correction (APBS toolchain). |
| `outer_lambda_neural_basis.py` | Outer-λ basis potential (dependency of `local_residual.openmm_plugin`). |
| `stage2_ab_report.py` | Post-run stage-2 report / two-run A/B comparison. |
| `runrbfe.py` | RBFE command-line entry (input validation and ΔΔG summary only). |
| `rbfe_core.py` | RBFE contracts, atom mapping, and the restricted hybrid builder. |
| `rbfe_pipeline.py` | RBFE orchestration layer. |

## Functions by module

Public functions of each module (`name` = what it does). Classes with their own
docstrings are listed first; undocumented internal helpers are omitted.

### `runabfe.py`

| Class | What it is |
|---|---|
| `RunConfig` | Unified runtime configuration; precedence: command line over config file over preset. |

| Function | What it does |
|---|---|
| `find_gmx_include_dir` | Locate the GROMACS force-field include directory automatically. |
| `charge_transfer_admission_error` | Decide whether charge-transfer may start; return `None` to admit or the error to raise. |
| `system_cache_exists` | Only accept a native cache bound to the complete current GROMACS input. |
| `solvent_cache_exists` | Only accept solvent caches built with the requested explicit salt. |
| `equilibrium_is_done` | Only completed, identity-matching DCD/checkpoint pairs may be reused. |
| `boresch_params_ready` | Check whether the Boresch parameter file has been generated. |
| `validate_openmm_cache_only` | Fail closed on a migrated native OpenMM cache without GROMACS inputs. |
| `resolve_ligand_ffxml` | Locate the ligand force-field XML: explicit user path first, then common names under the output directory. |
| `runtime_gromacs_top` | The `.top` copy that matches the runtime System. |
| `generate_ligand_xml_from_top` | Extract ligand parameters from a GROMACS `.top` into a ligand-only XML loadable by an OpenMM ForceField. |
| `diagnose_14_scaling` | Report the scaling factors of the true 1-4 pairs in the NonbondedForce. |
| `save_native_system` | Persist the native System XML and auxiliary data into the output directory (built-in conversion). |
| `build_and_cache_solvent_leg` | Build the solvent leg directly from the raw `.top` (ligand extracted, water added) and cache it. |
| `load_native_system` | Load the system from the output-directory cache, skipping GROMACS parsing. |
| `build_system_from_gromacs` | Build an OpenMM system from GROMACS files (first cache creation only). |
| `center_system_rigidly` | Rigid-body centering protocol with a no-wrap guarantee. |
| `run_self_tests` | Lightweight built-in tests for physics conventions and cache signatures. |
| `resolve_boresch_restraint` | Resolve Boresch parameters uniformly from the configured sources. |
| `build_parser` | Build and return the main argparse parser without parsing argv. |
| `parse_arguments` | Parse the main command line via the shared parser. |
| `run_post_analysis` | Post-processing mode: re-run the analysis stages on an existing output directory. |
| `run_prepare_command` | Simplified preparation command: build the system cache plus optional Boresch / DEXP estimation. |
| `run_traditional_mode` | Traditional two-stage λ-REMD: compute the complex and solvent legs and assemble the binding free energy. |
| `dispatch_diagnostic_command` | Run the diagnostic subcommand if argv[0] is one and return its exit code, else `None`. |
| `main` | CLI entry point of `runabfe.py`; dispatches read-only diagnostic subcommands first, then the main run modes. |

### `abfe_core.py`

| Class | What it is |
|---|---|
| `NumpyEncoder` | The globally shared JSON serializer (handles numpy types and arrays). |
| `BeutlerSoftcoreBuilder` | Traditional Beutler-type soft-core potential builder (CustomNonbondedForce + interaction group). |
| `DEXPSurrogatePotential` | LJ-matched, pair-specific double-exponential (DEXP) soft-core surrogate. |
| `FinalResultValidationError` | A leg-level final result failed the unified schema/sanity gate. |
| `OrbVacuumContext` | ORB vacuum force-field context (pocket-internal force calculations only). |
| `OrbBoreschEstimator` | Boresch estimator based on Orb pocket-force projections and three-stage anchor optimization. |
| `OnlineConvergenceMonitor` | Online ABFE convergence monitor (core physics component). |
| `ChunkedMBARAnalyzer` | MBAR analyzer that supports very large u_kn matrices. |
| `SolventLegRunner` | Automatically builds and runs the ligand-in-water decoupling leg. |
| `UnitFormatter` | Unit formatter: internal computation untouched; used for I/O conversion only. |
| `GeometricRestraintEstimator` | Boresch parameter estimator based on trajectory geometry fluctuations and chemical connectivity. |

| Function | What it does |
|---|---|
| `has_orb` | Report whether torch + openmmml are available; a module-level monkeypatch of `HAS_ORB` takes precedence. |
| `has_pymbar` | Report whether pymbar is available; a module-level monkeypatch of `HAS_PYMBAR` takes precedence. |
| `resolve_environment_type` | Normalize the `system_type` config key to an environment type; undeclared means soluble. |
| `count_lipid_residues` | Count putative lipid residues by residue name, for cross-checking only. |
| `resolve_membrane_protocol` | Validate the environment type together with the `membrane.*` keys and return the protocol record for fingerprints/provenance. |
| `detect_barostats` | List every barostat in the System as (force index, class name). |
| `ensure_barostat_for_protocol` | Ensure the System carries exactly one barostat of the correct type for the protocol. |
| `barostat_fingerprint_payload` | Barostat identity for the pre-equilibration fingerprint; `None` for the legacy soluble protocol. |
| `validate_charge_transfer_reservoir_correction` | Validate an externally measured co-ion restraint-release correction. |
| `charge_treatment_qualification_payload` | Return the single-source production-qualification payload. |
| `charge_transfer_result_markers` | Do-not-report markers attached to every artifact while charge-transfer is unclosed/unaccepted. |
| `resolve_charge_treatment` | Validate the net-charge treatment protocol and return the resolved record for fingerprints/provenance. |
| `co_alchemical_ion_restraint_wall_margin_nm` | How far beyond the flat region the co-ion may travel before paying `margin_kt` kT (nm). |
| `minimum_image_displacement_nm` | Minimum-image displacement for a triclinic box (row-vector box matrix, nm). |
| `box_vectors_to_nm_array` | Normalize a periodic box (Quantity, list-of-Vec3, or raw array) to a (3,3) nm array. |
| `unwrap_boresch_anchors_nm` | Unwrap the six Boresch anchors onto one periodic image, returning (6,3) as [H0,H1,H2,L0,L1,L2]. |
| `co_alchemical_ion_anchor_atom_index` | Pick the restraint anchor atom: the ligand heavy atom closest to the ligand centroid. |
| `co_alchemical_ion_restraint_spec` | Restraint description (enters the identity fingerprint — changing the form invalidates old specs/caches). |
| `validate_co_alchemical_ion_placement` | Constructively verify that the flat-bottom well keeps the co-ion at least 1.2 nm from the ligand at all times. |
| `co_alchemical_charge_offset_plan` | Compute which particle carries which λ-dependent charge as `{index: (base, scale)}` and prove total-charge conservation. |
| `charge_at_lambda` | OpenMM particle-parameter-offset charge model: `q(λ) = base + λ·scale`. |
| `build_co_alchemical_ion_identity` | Freeze the selected co-ion into a persistable, cross-process verifiable identity spec. |
| `co_alchemical_ion_identity_fingerprint` | Identity fingerprint over exactly the fields whose change must invalidate old caches. |
| `verify_co_alchemical_ion_identity` | Verify the current System/topology against the spec; return the pinned atom indices on success. |
| `co_alchemical_ion_cache_identity_payload` | Return the minimal frozen co-ion identity consumed by cache protocols. |
| `co_alchemical_ion_builder_identity_payload` | Recompute the coordinate-free identity of reserved co-ion dummies. |
| `pre_equilibration_frame_interval_ps` | Picoseconds per pre-equilibration DCD frame; the default equals the production setting (10000 × 2 fs = 20 ps). |
| `cross_repeat_precision` | Sample SD across independent repeats versus a 1 kcal/mol bar; returns `UNMEASURED` honestly when data is missing. |
| `acceptance_thresholds_payload` | Serializable snapshot of all acceptance thresholds for provenance. |
| `resolve_gromacs_include` | Resolve one GROMACS `#include` to its real path. |
| `parse_gromacs_topology` | Parse a GROMACS topology into the authoritative system composition. |
| `normalize_protein_residue_name` | Normalize N-/C-terminal variants such as `NTRP`/`CCYS` to standard three-letter codes; `None` for non-amino acids. |
| `molecule_atom_ranges` | Compute each molecule's atom range from the `[ molecules ]` order and per-moleculetype atom counts. |
| `preflight_physical_inputs` | Sanity-check the `.gro`/`.top` physical inputs before any run (ATT-24 / GitHub issue #64). |
| `classify_system_composition` | Classify each moleculetype as protein / lipid / water / ion / ligand. |
| `gromacs_topology_files` | Return the real paths of every file in the topology tree in include order (deduplicated, depth-first). |
| `convert_gromacs_pairs_funct2` | Rewrite `[ pairs ]` funct 2 as funct 1 into `out_dir`, leaving the original input untouched. |
| `gromacs_file_has_funct2_pairs` | Whether one single file itself contains `[ pairs ]` funct 2 (does not follow includes). |
| `gromacs_topology_has_funct2_pairs` | Whether any `[ pairs ]` funct 2 exists in the whole topology tree (decides compatibility conversion). |
| `openmm_compatible_gromacs_top` | Return `(OpenMM-ready .top path, conversion note or None)`; idempotent and cached by content. |
| `load_gromacs_topology_for_openmm` | The single GROMACS-topology loading entry: applies funct-2 conversion when needed, then hands over to OpenMM. |
| `load_amber_topology_for_openmm` | Load an AMBER topology (`.prmtop`/`.parm7` + optional `.inpcrd`/`.rst7`) into OpenMM objects. |
| `detect_forcefield_family_from_top` | Determine the force-field family from a GROMACS `.top`: primarily `[ defaults ]`, secondarily `#include`. |
| `resolve_forcefield_family` | Resolve the force-field family; unrecognized fails closed, explicit override allowed but recorded. |
| `resolve_dispersion_protocol` | Validate the LJ/dispersion route. |
| `resolve_leg_dispersion_implementation` | Decide how the alchemical ligand-environment long-range dispersion is handled for one leg. |
| `resolve_membrane_quality_gate_mode` | Normalize the membrane quality-gate mode; undeclared means `enforce` (strict by default). |
| `linear_drift_per_ns` | Fit a line to a time series and return the drift slope per ns. |
| `evaluate_membrane_quality_gate` | Evaluate the membrane quality gate from its observables. |
| `run_membrane_quality_gate` | The single implementation: trajectory → observables → verdict → record on disk. |
| `frames_per_chunk` | How many frames fit in one chunk: `budget_bytes // bytes_per_frame`, clamped to [minimum, maximum]. |
| `system_molecule_grouping` | Compute connected molecules from the System: `(molecules, sorted_bonds)`. |
| `prune_topology_bonds_unsupported_by_system` | Drop topology bonds the System does not know about and return a new `app.Topology`. |
| `image_molecules_by_system` | Whole-molecule imaging of a trajectory by System connectivity, re-checked pairwise afterwards; raises on failure. |
| `assert_starting_state_is_sane` | Measure potential energy and maximum force once and raise on anomalies; read-only. |
| `cluster_periodic_coordinate` | Cut a 1-D periodic coordinate at the largest gap and map it onto one image, keeping the coordinate origin. |
| `assign_lipid_leaflets` | Assign lipids to upper/lower leaflets by head-group reference atoms relative to the membrane midplane. |
| `verify_membrane_normal_axis` | Measure the membrane normal from coordinates and check it against the declared axis. |
| `validate_membrane_input` | Membrane input validation: structural consistency plus traceable provenance; any mismatch fails closed. |
| `membrane_observables_from_trajectory` | Turn a membrane trajectory into the observables and diagnostics required by the quality gate. |
| `print_once` | Print a given key at most once per log file. |
| `subsample_series_by_autocorrelation` | Estimate the statistical inefficiency g of a single-state (reduced) energy series and return approximately decorrelated frame indices. |
| `get_optimal_device_settings` | Choose the compute device for the optional ORB/ML path: CUDA when available (TF32 on Ampere+), otherwise CPU. |
| `get_global_device` | Return the resolved global torch device name (`cuda` or `cpu`) for the ML-based helpers. |
| `supports_tf32` | Report whether the resolved torch device supports TF32 (Ampere and newer). |
| `anchor_theta_in_window` | Per-element: θ within [30°, 150°] (collinearity window independent of force constants); single-frame anchor selection uses [45°, 135°]. |
| `circular_std_rad` | Circular standard deviation sqrt(-2 ln R) in radians, safe across the ±π boundary. |
| `local_rmsf_nm` | RMSF of an atom group after aligning it to its own frame 0 (openfe get_local_rmsf equivalent), in nm. |
| `openfe_angle_not_flat` | Per-element: both ½K·θ² and ½K·(θ−π)² are at least 10 kT (openfe check_angle_not_flat). |
| `openfe_ligand_anchor_pool` | Ligand-side anchor pool: heavy atoms on aromatic rings preferred (the openfe approach). |
| `ligand_conformer_metrics` | Per-frame ligand conformer metrics; `xyz_nm` has shape (n_frames, n_ligand_atoms, 3). |
| `ligand_conformer_summary` | Aggregate per-frame metrics into a persistable summary comparable across legs. |
| `ligand_conformer_fingerprint` | Fingerprint of the ligand's starting conformer; enters the solvent-leg cache identity. |
| `evaluate_cross_leg_conformer_consistency` | Whether the ligand conformer distributions of the two legs overlap; no overlap blocks the ΔG_bind summary. |
| `assert_cross_leg_conformer_consistency` | Gate: raise on non-overlap; an unevaluable check (`evaluated=False`) does not block but is recorded as such. |
| `validate_boresch_attachment_result` | Require a converged, finite A′→A contribution before cache/cycle use. |
| `validate_final_leg_result` | Unified schema/sanity gate for final leg-level results. |
| `combine_binding_free_energy` | The single implementation of thermodynamic-cycle closure. |
| `boresch_dihedral_rad` | Four-point dihedral in radians within [-π, π] using the standard (IUPAC) sign convention. |
| `calculate_boresch_analytical_correction` | Compute the Boresch analytical release correction. |
| `create_ghost_ion_force` | Build the ghost co-ion force used in charged-ligand decharging (scaled charges at a controlled distance). |
| `calculate_constraint_jacobian_correction` | Compatibility shim for the retired constraint-Jacobian correction. |
| `constraint_identity_fingerprint` | Describe the ligand constraint/mass identity used by an ABFE leg. |
| `calc_boresch_from_last_frame` | Compute the Boresch geometry from the last frame, accepting Quantity-wrapped values, NumPy arrays, and Vec3 lists. |
| `assess_boresch_harmonicity` | Model-free check of the harmonic/Gaussian assumption behind |
| `auto_select_boresch_anchors_rmsf` | Select Boresch anchor atoms from a trajectory by RMSF filtering and geometric criteria. |
| `water_model_parameters_from_topology` | Extract water O/H charges and the oxygen σ/ε from a parsed GROMACS topology. |
| `openmm_water_model_parameters` | Fetch the same parameter set from OpenMM's bundled water-model XMLs for topology comparison. |
| `identify_water_model_by_parameters` | Identify the water model from its actual parameters (O/H charges + oxygen σ/ε + site count). |
| `resolve_water_model_xml` | Resolve the water model from the complex `.top` includes; returns `(OpenMM XML, matched itp)`. |
| `solvent_box_edge_nm` | Cubic solvent box edge in the `gmx editconf -d` sense: longest ligand axis + 2 × padding. |
| `ensure_owned_system` | Force Python ownership of the System to protect it from SWIG garbage collection. |
| `sync_all_exclusions` | Production-grade exclusion-table synchronization. |
| `bake_global_parameter_into_fixed_nonbonded_force` | Bake a global parameter's value at a given endpoint into fixed NonbondedForce parameters. |
| `collect_ligand_internal_exclusions` | Collect the ligand's internal 1-2/1-3/1-4 exclusion pairs (bonds/angles/constraints/NB exceptions/reference tables). |
| `create_ligand_internal_force` | Build the ligand-internal nonbonded force (standard LJ + Coulomb) and the 1-4 restoration force. |
| `create_ligand_internal_coulomb_force` | Explicit per-pair, untruncated Coulomb term for ligand-internal pairs at ≥1-5; returns a CustomBondForce or `None`. |

### `abfe_pipeline.py`

| Class | What it is |
|---|---|
| `TerminationRequested` | SIGTERM/SIGINT received; an exception rather than `sys.exit`, so the `finally` chain runs. |
| `NumpyEncoder` | JSON encoder supporting numpy arrays and types. |
| `Stage2OnlineIBSSamplingComplete` | Online-IBS comparison arm: the normal completion signal after all complex stage-2 windows are sampled (not an error). |
| `ABFEPipeline` | ABFE calculation pipeline manager. |
| `TraditionalABFEPipeline` | Traditional REMD + offline-MBAR two-stage ABFE pipeline. |

| Function | What it does |
|---|---|
| `boresch_committed_deviation_sigma` | Per degree of freedom, how many σ apart the committed equilibrium values are from the currently measured geometry. |
| `graceful_termination` | Turn SIGTERM/SIGINT into a recorded, cleanup-running exit (ATT-23 / issue #142). |
| `install_termination_handlers` | Install SIGTERM/SIGINT handlers and return the replaced ones for restoration. |
| `guard_run_directory` | Take over SIGTERM/SIGINT so the existing cleanup chain runs to completion. |
| `estimate_stage_trajectory_bytes` | Estimate how many bytes one stage's DCD will occupy. |
| `ensure_free_disk_for_stage` | Check free disk before a stage starts; fail before burning GPU time if insufficient (ATT-23 / issue #142). |
| `attach_simulation_reporters` | Attach trajectory, energy, and checkpoint reporters uniformly to any Simulation. |
| `load_checkpoint_with_platform_migration` | Load a checkpoint into `simulation`, migrating across platforms when necessary. |
| `cleanup_temp_files` | Remove corrupted temporary files (.tmp). |
| `partitioner_default_state_bounds` | Union of the (min, max) per-window state-count defaults from both partitioners' signatures (widest legal range). |
| `tail_window_max_states` | Execution-layer cap for the tail (overflow-slot) window; this criterion exists exactly once. |
| `uniform_vanishing_lambda_path` | Uniform λ_vdw table: λ_i = 1 − i/(N−1). |

### `abfe_preoptimizer.py`

| Class | What it is |
|---|---|
| `Stage2RepairController` | The unified stage-2 controller: inspect state → choose one action → hand to the executor → re-inspect. |
| `ABFEPreOptimizer` | ABFE pre-sampling optimizer, ACES path-optimization edition. |
| `DualLambdaPreOptimizer` | Dual-λ pre-sampling optimizer (full-chain debug edition). |

| Function | What it does |
|---|---|
| `validate_single_shared_boundary_ranges` | Validate the actual state/edge sets of half-open IBS window ranges. |
| `human_vanishing_initial_lambdas` | Return the conventional *probe* input grid (default: 17 points). |
| `quadratic_vanishing_base_lambdas` | Metric-free fallback path ``lambda=x^2`` (dense near lambda=0). |
| `vanishing_max_lambda_gap_bound` | Provable per-edge \|Delta lambda\| ceiling of the blended placement. |
| `blended_metric_vanishing_lambdas` | Place production lambdas by equipartitioning a metric/geometry blend. |
| `densify_lambdas_by_free_energy` | [THERMODYNAMIC_PATH_PROTOCOL_VERSION=22] Insert ``n_extra`` states into |
| `edge_free_energy_kJ_mol` | Per-edge \|Delta F\| (kJ/mol) of a lambda path, from the pilot TI gradients. |
| `validate_vanishing_lambda_path_invariants` | Structural invariants every production vanishing path must satisfy. |
| `vanishing_subdomain_ranges_from_lambdas` | Partition an adaptive lambda path into few-state IBS subintervals. |
| `redistribute_lambda_by_thermodynamic_length` | Place states uniformly in cumulative thermodynamic length. |
| `rebuild_window_dependent_allocation` | Rebuild every per-window field of `subdomain_allocation` under new `window_ranges`. |
| `recompute_vanishing_path_from_cached_pilot` | Recompute the λ path and window layout offline from persisted pilot measurements; runs no MD. |
| `redistribute_vanishing_lambda_subdomains` | Place the production vanishing lambdas from the measured Fisher metric. |
| `partition_windows_by_thermodynamic_length` | Partition a path by cumulative thermodynamic distance, not state count. |
| `split_window_from_ibs_lse_failure` | Split an LSE-unstable IBS ensemble without changing the lambda grid. |
| `metric_integral_cumulative` | Accumulate the pilot's ∫g^power dλ onto a given λ table (`power=0.5` is the thermodynamic length ∫√g). |
| `partition_windows_by_metric_integral` | Partition IBS windows to equalize ∫g dλ (in production use via the abfe_pipeline partitioning entry). |
| `partition_tail_by_arclength` | Re-partition the not-yet-sampled tail into few-state IBS windows by thermodynamic length. |
| `read_sealed_candidates` | Read the ledger of statistically refuted f_k candidates that are never re-validated; empty list if unreadable. |
| `seal_refuted_candidate` | Seal a refuted f_k candidate: never validated again. |
| `relearn_epoch_used` | Whether this (path_version, window) has already spent its single relearn-epoch opportunity. |
| `mark_relearn_epoch_consumed` | Record that the single alternative-candidate epoch has been used, back-filling a seal record if missing. |
| `frames_growth_headroom` | How many more times the frame count could grow if the whole remaining frame quota were spent; `None` if unreadable. |
| `n_eff_over_g_reachable_by_frames` | Under the most optimistic assumption, can spending the whole remaining frame quota push `N_eff/g` over the gate? |
| `eta_lever_can_reach` | Can a weights-profile-only action (the η lever) plausibly push `N_eff/g` over the gate? |
| `support_failure_is_skew` | Is this self-check failure support/skew-type (more frames won't help) or sample-size-type (more frames are the right cure)? |
| `support_failure_attribution` | Four-way attribution of a support failure; `None` when there is no failure. |
| `structural_action_history` | How often an action has been applied to a window under the current layout, with the acceptance measures at each application. |
| `structural_action_refused` | Whether this layout-changing action should still be issued for this window; `None` = allowed, otherwise the infeasibility reason. |
| `marginal_gain_stalled` | Is adding frames still useful? Returns `(refuted, diagnostics)`. |
| `stage_quality_gate_failures` | Which quality gates a stage result failed, each with measured value, threshold, scientific classification, and worst window. |
| `classify_layout_evidence` | Classify per-window evidence under the current layout; the single implementation shared by both view constructors. |
| `action_noop_fingerprint` | Fingerprint of a window's current board state, used to remember that an action was a no-op on this board. |
| `relearn_epoch_required_steps` | Minimum steps to reserve for a brand-new f_k epoch: LEARN + burn-in + the first validation tier. |
| `segment_dirs_for_evidence` | Translate evidence-source segment names into (output dir, checkpoint dir); the base segment yields (None, None). |
| `windows_by_segment` | Group windows needing more sampling by the segment their evidence lives in: `{segment: {window: new target steps}}`. |
| `lambdas_from_version_record` | The persisted path version is the single authority for λ. |
| `segment_index_of_dir` | `<stage_dir>_<N>` → N; the base segment → 1; a non-sampling directory → `None`. |
| `existing_segment_names` | Existing sampling-segment directory names (including the base segment), ordered by segment number. |
| `repartition_tail_from_anchor` | Re-partition the tail only: windows before the anchor are frozen verbatim; only from the anchor on are they reassigned. |
| `record_tail_repartition_version` | Register one tail repartition as an event in the path-version chain; prerequisite of the execute path. |
| `render_tail_repartition_preview` | Human-readable preview; read this before deciding to spend GPU. |
| `tail_overflow_exemption_active` | Whether the tail window's overflow-slot exemption is still active. |
| `vanishing_rescue_ranges` | Replace a failed ensemble with several smaller overlapping sub-ensembles (no λ state moves). |
| `feasible_repair_actions` | Which structural repair actions are feasible under the current layout; pure computation, zero GPU. |
| `insert_lambda_in_failed_ibs_window` | Insert λ inside the failed window to shrink its span; the extra states are absorbed by the tail window. |
| `insert_thermodynamic_midpoint_from_ibs_lse_failure` | Bridge an irreducible two-state LSE failure with one measured midpoint. |
| `split_window_from_warmup_failure` | Split a failed IBS window without inventing a new thermodynamic state. |
| `insert_lambda_from_overlap_failure` | Insert one state only after a real bidirectional fixed-H overlap failure. |
| `plan_vdw_overlap_repair_targets` | Classify production-time low-ESS windows, without touching any lambda. |
| `canonicalize_window_ranges` | Remove exact duplicates and strictly-contained windows after a batch |
| `finalize_descending_lambda_path` | Shared post-interpolation invariant enforcement for a descending |
| `redistribute_lambda_by_delta_f` | Redistribute λ points by cumulative ∣Δf∣ (arc length of the actual free-energy curve) instead of uniform λ spacing. |
| `estimate_f_k_from_pilot_ti` | [IBS_BIAS_PROTOCOL_VERSION warm-start] Estimate a mean-centered f_k seed |
| `pilot_ti_seed_trust_diagnostics` | Assess how trustworthy the pilot-TI f_k seed is for the specific window at hand. |
| `partition_windows_by_delta_f_budget` | Cut window boundaries by a cumulative ∣Δf∣ budget rather than equal state counts. |
| `refine_stage_lambda_path_by_overlap` | Data-driven λ refinement where overlap is insufficient, using the window energies this sampling round already produced. |
| `refine_stage_lambda_path_from_data` | Redesign the λ distribution and window boundaries from the window-energy data the stage has actually collected. |
| `pilot_block_running_diagnostics` | Given a pilot point's dU/dλ samples so far, compute the diagnostics of a hypothetical stop-right-now. |
| `classify_pilot_point_risk_zone` | Label each pilot point risk/easy post hoc; affects no real sampling. |
| `pilot_early_stop_pressure_test` | Pressure test: if this point had already earned enough samples at some earlier checkpoint, would the verdict have been the same? |
| `apply_safety_checks_on_disable_warmup` | Safety gate when warmup is disabled: verify context energies and force norms are sane before sampling. |
| `build_aces_probe_system_dual_lambda` | Build the dual-λ probe system used by pre-optimization. |
| `build_aces_probe_system` | Build the single-λ probe system (delegates internally to the dual-λ version). |
| `compute_2d_metric_grid` | Collect the 2-D metric tensor field (g_cc, g_vv, g_cv) for Riemannian path planning. |
| `optimize_2d_geodesic_path` | Run 2-D metric-tensor collection plus Dijkstra geodesic search. |
| `dijkstra_monotonic_geodesic` | Monotone directed-graph Dijkstra: shortest thermodynamic path on the (λ_coul, λ_vdw) plane. |

### `ibs_engine.py`

| Class | What it is |
|---|---|
| `Exp019SeedLedger` | Record every derived seed actually requested by a baseline run. |
| `IBSControlPlaneError` | A decision raised by the engine, not a crash; all such exceptions must subclass it. |
| `IBSIncompleteStageCoverageError` | A stage's expected windows did not all load; solving free energies over the gap is refused. |
| `IBSBiasForce` | IBS bias-force wrapper (Group 1), numerically stable difference form. |
| `IBSWarmupConvergenceError` | Structured signal that a window lacks adequate sampled-state coverage. |
| `IBSValidationBudgetIndeterminateError` | The frozen-validation budget ran out while samples stayed insufficient — Δf−ΔF was never determined. |
| `ExistingEnsembleRequiresRescueAudit` | On-disk data for this window was produced under a DIFFERENT sampling |
| `IBSFrozenCalibrationValidationError` | A frozen f_k previously proven physically correct via fixed-H overlap and bias-calibration probes later failed validation. |
| `IBSSampler` | IBS sampler: collects per-state perturbation energies strictly through CustomCVForce probes. |
| `IBSWindowManagerDualLambda` | Dual-λ IBS sampling manager (production grade). |
| `IBSWindowManagerShadowCoul` | Shadow-Coulomb IBS decharging window manager (experimental, not yet physically validated). |
| `GlobalMBARAnalyzer` | Strict IBS-TMBAR implementation (JCTC 2026 Sec 2.3). |
| `REMDManager` | Traditional λ-REMD engine: Metropolis swaps between adjacent windows plus trajectory output. |
| `BoreschAttachmentREMDManager` | Hamiltonian REMD over `lambda_boresch_scale` (same temperature; not temperature REMD). |
| `ShadowBridgeREMDManager` | Minimal REMDManager subclass: the swap loop (Metropolis criterion, DCD output, diagnostics) is fully inherited. |
| `TraditionalMBARAnalyzer` | Standard offline MBAR: read trajectories → recompute u_kn → solve ΔG. |

| Function | What it does |
|---|---|
| `derive_exp019_seed` | Derive one stable, domain-separated OpenMM/NumPy seed. |
| `estimator_policy_fingerprint` | Compress the estimator policy into a 16-hex-digit fingerprint. |
| `print_once` | Print a given key at most once per log file. |
| `load_ibs_window_outputs_from_dir` | Load per-window IBS outputs (energies, biases, base terms) from an output directory for analysis or resume. |
| `ibs_lj_tail_lrc_is_applicable` | Whether `build_ibs_dual_system` attaches the analytical LJ long-range tail correction to this potential. |
| `ibs_lj_tail_lrc_inapplicable_reason` | Machine-readable reason when the correction is not attached; empty string when applicable. |
| `pme_self_correction_prefactor_kj` | Return C for the PME self offset -C*lambda^2 in kJ/mol. |
| `pme_self_correction_energy_kj` | Energy added to offline u_kn to remove OpenMM's -C*lambda^2 PME self offset. |
| `pme_offset_charge_square_sum` | Return ``(Σscale², rows)`` for particle charge offsets controlled by one lambda. |
| `pme_offset_charge_square_polynomial` | The three coefficients of `Σq(λ)² = c0 + c1·λ + c2·λ²` (e²), computed from the offset rows. |
| `lambda_endpoint_diagnostics` | Check a lambda path against explicit physical endpoints. |
| `delta_u_distribution_diagnostics` | Summarize adjacent-state Δu distributions for overlap/convergence checks. |
| `ibs_lse_balance_diagnostics` | Evaluate the IBS Log-Sum-Exp fixed-point residual. |
| `synthetic_mbar_u_kn` | Small deterministic two-state synthetic dataset for MBAR smoke tests. |
| `select_co_alchemical_ion_once` | The single entry point allowed to perform co-ion selection; returns a persistable identity spec. |
| `add_scalable_boresch_restraint` | Add a λ-scannable Boresch restraint force (registers its global parameter). |
| `adjacent_bar_chain` | Adjacent-BAR chain: bidirectional BAR per edge, then sum; `u_kn` must be reduced potentials, result in kJ/mol. |
| `reweighted_fd_ti` | Reweighted ⟨∂U/∂λ⟩ finite differences trapezoid-integrated over λ; returns (kJ/mol, per-state ⟨∂U/∂λ⟩). |
| `attachment_bar_ti_gate` | BAR-versus-TI consistency gate; returns `(passed, tolerance, note)`. |
| `attachment_split_half_gate` | First-half-versus-second-half consistency gate; returns `(passed, tolerance, note)`. |
| `run_boresch_attachment_leg` | Measure ΔG(A′→A): the free-energy cost of switching the Boresch restraint on. |
| `charging_charge_conservation_report` | Per-λ charge accounting: is the total constant, and do ligand and co-ion each follow their assigned path? |
| `configure_charge_transfer_decharging` | Charge-transfer charging Hamiltonian: ligand q→0 while the co-ion goes 0→q. |
| `configure_coalchemical_neutral_decharging` | Co-alchemical counter-ion strategy: the counter-ion decharges in step with the ligand, keeping strict global neutrality. |
| `configure_pme_ligand_charge_offsets` | Configure a PME-preserving Coulomb leg on the native NonbondedForce. |
| `generate_overlapping_windows` | Generate the overlapping-window partition. |
| `diagnose_softcore_cv_values` | Print the raw values of all soft-core and Boresch CVs in the current window to locate anomalous backgrounds. |
| `ibs_dual_cvs_per_lambda_state` | How many CVs each λ state actually occupies in the Group-1 `CustomCVForce`. |
| `ibs_dual_max_lambda_states` | Maximum λ states a single IBS ensemble's CV budget allows, in the current (or given) configuration. |
| `build_ibs_dual_system` | Build the dual-λ IBS sampling system (fully stripped of Group-0 λ dependence). |
| `get_pme_alpha_for_system` | Derive the Ewald alpha (1/nm) from the static system parameters using OpenMM's own closed-form expression. |
| `build_shadow_coul_ibs_system` | Build the Shadow-Coulomb IBS decharging system: shadow full charge (λ=1) → shadow decharged. |
| `build_shadow_bridge_system` | Build the Shadow-PME bridge system hosting four probe CVs in one System. |
| `repro_fk_tilt` | The left/right reproduction-rhythm tilt, shared by `run_all_windows` and the tests. |
| `classify_local_mbar_gate_error` | ``'solved'`` / ``'insufficient_data'`` / ``'unsolvable'`` / ``'input_identity'``。 |
| `new_warmup_budget_ledger` | Create the warmup step-budget ledger that tracks learning, freeze burn-in, and validation steps. |
| `warmup_ledger_total_steps` | Sum all step buckets of a warmup budget ledger. |
| `warmup_ledger_remaining_steps` | Steps still allowed this time: max(0, cumulative cap − consumed). |
| `frozen_candidate_fingerprint` | Fingerprint of the current frozen f_k candidate; the validation-batch quota binds to it. |
| `warmup_ledger_bucket_for_mode` | Map a warmup mode name to its ledger bucket key. |
| `base_checkpoint_dir_for` | Recover the base checkpoint directory from a sub-namespace checkpoint directory. |
| `inherit_warmup_ledger_across_segments` | When starting inside a checkpoint sub-namespace, inherit the base directory's warmup consumption. |
| `migrate_warmup_budget_ledger` | For old checkpoints without a ledger, restore from saved run records first, else mark incomplete. |
| `validation_reachability_verdict` | Whether the frozen validation can arithmetically still accumulate enough decorrelated frames. |
| `sealed_candidate_matches` | Whether a new candidate is substantially the same as a refuted, sealed one (per-state comparison after mean-centering). |
| `refuted_candidate_identity` | The sealed identity of a refuted candidate: f_k vector + provenance fingerprint + window. |
| `assert_candidate_not_sealed` | If a new candidate substantially matches a sealed (statistically refuted) one, reject it as already refuted. |
| `repair_policy_cache_class` | Equivalence class of window-trajectory caches; members may reuse one another. |
| `should_run_path_evolution` | True only for 'path_evolution_v1'; raise for anything unrecognized. |
| `should_run_legacy_repair` | Return True only for the explicit deprecated 'legacy_mutating' policy; |
| `probe_bidirectional_overlap` | Measure overlap from independent unbiased fixed-H trajectories at i and j. |
| `probe_bidirectional_overlap_for_bias_calibration` | Measure the adjacent-state free energy difference under the *exact* |
| `detect_passed_but_asymmetric_overlap_bottleneck` | Identify bottleneck edges that pass fixed-H checks yet have severely non-uniform local thermodynamic density. |
| `probe_adjacent_path_overlap_bank` | Per-state, resumable replacement for calling ``probe_bidirectional_overlap`` |
| `probe_adjacent_bias_calibration_bank` | Per-state, resumable replacement for the old retry loop around |
| `retired_wet_dry_gate_record` | The fixed retirement record that replaces `endpoint_wet_dry_hysteresis_gate` on the production path. |
| `water_oxygen_indices` | Indices of all water oxygen atoms in the topology. |
| `ligand_heavy_atom_indices` | Indices of ligand heavy (non-hydrogen) atoms; the cavity criterion uses heavy atoms only. |
| `count_cavity_waters` | Count the water molecules intruding into the ligand volume in one frame: oxygen within a radius of any ligand heavy atom (minimum image). |
| `cavity_occupancy_diagnostics` | Compress a trajectory's per-frame cavity-water counts into acceptance-ready structural indicators. |
| `build_independent_endpoint_manifest` | Content fingerprint of the independent-endpoint sampling library. |
| `build_wet_cavity_seed_key` | Identity of the wet-cavity seed search — the seed is inside, so changing repeat_seed forces a new search. |
| `load_wet_cavity_seed_cache` | On a hit, return a result shaped like `prepare_wet_cavity_seed`'s; otherwise `None` (fail-closed). |
| `save_wet_cavity_seed_cache` | Persist the search conclusion (negative conclusions included); npz first, key second, so no half-written hits. |
| `prepare_wet_cavity_seed` | Equilibrate a wet-cavity starting configuration at the fully decoupled state. |
| `run_independent_endpoint_states` | Establish truly independent fixed-λ production trajectories, one per λ state in `state_indices`. |
| `solve_independent_endpoint_states` | Solve the independent endpoint trajectories into a free-energy curve over the λ states. |
| `endpoint_wet_dry_hysteresis_gate` | Wet/dry dual-start acceptance gate; the first real execution point of `abfe_core.STAGE2_HYSTERESIS_MAX_SIGMA`. |
| `combine_ibs_and_independent_endpoint` | Merge the IBS segments and the independent-endpoint segments into one stage-2 result. |
| `window_self_support_path` | Path of a window's self-support provenance JSON in the output directory. |
| `window_self_support_check` | Is a window's own support sufficient — judged the moment it finishes, not after all windows. |
| `join_lambda_two_sided_support` | The importance support each of two adjacent windows gives their shared λ. |
| `join_support_path` | Path of a window-pair join-support provenance JSON in the output directory. |
| `decorrelation_provenance` | Input identity + output of one decorrelation computation, stored by both call sites. |
| `compare_decorrelation_provenance` | Compare input constructions first, then output differences; pure function. |
| `replay_decorrelation` | Replay one decorrelation on given inputs, returning output isomorphic to the provenance. |
| `recalibrate_f_k_from_production` | Re-solve a window's f_k from persisted production frames, for reset-bias-then-resample use. |
| `heldout_candidate_verdict` | Counterfactual acceptance of a candidate f_k: on blocks that did not enter the fit, did it actually help? |
| `cumulative_fk_span_verdict` | The span criterion on cumulative f_k residuals — the repository's single implementation. |
| `cumulative_fk_residual` | End-to-end cumulative f_k deviation (spec v1); computed only, no gates, no execution changes. |
| `assert_sampling_gauge_for_fk_residual` | Gauge guard for the cumulative f_k residual: anything but sampling_states is rejected (fail-closed). |
| `split_half_drift_diagnostics` | First-half/second-half consistency diagnostics; read-only, `full_result` untouched. |
| `sigma_inflated_from_split_half` | A per-window σ lower bound from the measured split-half drift. |
| `solve_stage_integrated` | Stage-level IBS-TMBAR solve entry (stage 2 = vdW). |
| `current_max_force_from_context` | Maximum force norm over the whole system in the current context, for pre-production safety interception. |
| `diagnose_top_force_atoms` | Print the highest-force atoms and per-force-group contributions to locate force sources. |
| `diagnose_force_groups_detailed` | Force breakdown aggregated by unique ForceGroup, avoiding double-printing a group's total onto each member force. |
| `print_force_group_details` | Production-grade force-group diagnostics: each force's type, group, particle/bond counts, and key global parameters. |
| `diagnose_force_breakdown` | Non-invasive force decomposition: evaluate Bond/Angle/Torsion/NB forces separately on the current coordinates via a temporary system. |
| `compute_boresch_attachment_u_kn` | Offline recomputation of per-frame U_Boresch(x) (kJ/mol, unscaled λ=1 values). |
| `attachment_convergence_diagnostics` | Diagnostics per the acceptance checklist: swap acceptance, round trips, ⟨U_B⟩ monotonicity, split halves, three-estimator agreement. |
| `compute_shadow_bridge_u_kn` | Offline recomputation of the Shadow-Bridge u_kn (energy matrix in kJ/mol, not divided by kT). |
| `run_shadow_bridge_leg` | Full Shadow-PME bridge entry: build the system, then run the ShadowBridge REMD manager. |
| `stage1_estimator_crosschecks` | The four-estimator canonical table for legs where every state has samples (stage-1 decharging / attachment). |
| `stage1_ti_consistency_gate` | BAR versus reweighted FD-TI consistency gate. |

### `free_energy_engine.py`

| Class | What it is |
|---|---|
| `UnsupportedRemdBackendError` | An explicit `--remd-backend openmm` request failed the capability check. |
| `OpenMMVersionInfo` | OpenMM version identity resolved once. |
| `RemdCapabilityReport` | Item-by-item probe results for the official REMD API. |
| `BackendResolution` | A fully auditable record of one backend choice (the `BackendResolution` contract). |
| `SamplingContractError` | A sampling request violates the contract; raised before any Context is created. |
| `StepPlan` | Translates MD steps / swap interval / save interval into an explicit execution plan. |
| `ThermodynamicStateSpec` | One thermodynamic state: a set of global-parameter values. |
| `SamplingRequest` | One sampling request (the `SamplingRequest` contract). |
| `SamplingArtifacts` | The artifacts of one sampling run (the `SamplingArtifacts` contract). |
| `InMemoryWindowSamples` | Artifacts of independent-window sampling. |

| Function | What it does |
|---|---|
| `resolve_openmm_version` | Resolve the actually-imported OpenMM version. |
| `probe_official_remd_capability` | Check, item by item, the classes, methods, and constructor arguments the official REMD adapter needs. |
| `resolve_remd_backend` | Resolve the requested backend into the backend actually used. |
| `resolve_and_log_remd_backend` | `resolve_remd_backend` plus a one-line decision log; called once before each stage. |
| `resolve_step_plan` | Parse the step plan and verify it reconciles step by step. |
| `run_sampling` | Execute one sampling contract and normalize the results into `SamplingArtifacts`. |
| `run_independent_windows` | Advance N non-exchanging windows per the state table and return the saved frames per state. |

### `abfe_diagnostics.py`

| Class | What it is |
|---|---|
| `Finding` | One diagnostic conclusion. |
| `Report` | Diagnostic-result collector; renders to human-readable text or JSON. |

| Function | What it does |
|---|---|
| `collect_consumed_config_keys` | Return the mapping of consumed configuration keys to their sources. |
| `collect_cli_schema` | Read per-dest constraints off the real parser built by `runabfe.build_parser()`. |
| `validate_config_main` | Entry of `runabfe.py validate-config`: read-only config checks — unknown keys/typos, types and ranges, input paths, effective-parameter sources. |
| `doctor_main` | Entry of `runabfe.py doctor`: read-only environment report — interpreter, dependency versions, OpenMM platforms, GPU, GROMACS, disk space, plugin binaries. |
| `config_template_main` | Entry of `runabfe.py config-template`: print a fill-in configuration template with current defaults and the reference configuration's notes. |

### `stage2_rounds.py`

| Class | What it is |
|---|---|
| `WindowEvidence` | A single window's evidence after one merged solve; all values kJ/mol. |
| `SegmentSpec` | One segment to sample: center f_k plus tilt, started from the pre-equilibration last frame with velocities seeded from `seed_id`. |

| Function | What it does |
|---|---|
| `window_touches_zero` | Whether the window contains λ_vdw = 0; pilot anchors are least accurate there (same criterion as `ibs_engine.repro_fk_tilt`). |
| `tilt_f_k` | Left/right tilt: first state +sign·Δ/2, last state −sign·Δ/2, linear in between; sign = 0 returns the input unchanged. |
| `shift_last_state` | Raise the last state by shift_kT relative to the first (linearly), keeping the mean unchanged (f is mean-centered by convention). |
| `pilot_trust_radius_kJ` | Trust-region radius R = max(floor·kT, n_sigma·σ). |
| `project_to_trust_region` | Project per-state cumulative offsets (f_k − f_0) back into (a_k − a_0) ± R, keeping f's mean unchanged. |
| `jackknife_sigma` | Leave-one-segment-out jackknife: σ² = (n−1)/n · Σ(x_i − x̄)². |
| `starved_pattern` | The ESS pattern of starved states across the three first-round segments; `None` without starved states or three-segment data. |
| `first_round_specs` | Round 1: three segments per complex-leg window (center 0 / left +1 / right −1); one center segment per solvent-leg window. |
| `classify_window` | Per-window label; returns (label, list of unmet conditions). |
| `sigma_window_kJ` | σ_window = max(σ_MBAR, σ_jackknife, split-half inflation); missing terms do not participate. |
| `plan_next_round` | The controller's single decision: after round `completed_round`, at most one extra segment per window. |

### `stage2_rounds_evidence.py`

| Function | What it does |
|---|---|
| `solve_window` | One multi-segment merged solve; energy shapes are (K, N_s) in kJ/mol. |
| `per_segment_state_ess` | Effective samples contributed by each segment to each state: (Σ_{n∈s} w_nk)² / Σ_{n∈s} w_nk². |
| `adjacent_overlap` | Adjacent-state overlap Σ_n min(w_{k,n}, w_{k+1,n}) in 0..1; recorded only, never a decision input. |
| `window_evidence_numbers` | All evidence numbers of one window (the decorrelated σ_MBAR and anchors are added by the caller). |

### `stage2_online_ibs.py`

| Class | What it is |
|---|---|
| `OnlineTAWeights` | Online weights driven by the original TA estimator; numpy-only. |

| Function | What it does |
|---|---|
| `parse_online_ibs_config` | Normalize the config's `stage2_online_ibs` block: window keys and step counts to int. |
| `solve_per_frame_generators` | MBAR over per-frame generators (TMBAR); energy shape (K, N), fk (N, K), kJ/mol. |
| `end_state_conditional_probability` | Per-frame conditional probabilities p_θk(x) (diagnostics only: mode collapse); returns (N, K). |

### `step_guard.py`

| Function | What it does |
|---|---|
| `finite_state_check` | Read one State and answer whether the context is still finite. |
| `guarded_step` | Run `n_steps` and convert OpenMM exceptions into contextual `RuntimeError`s. |
| `step_with_chunk_rollback` | Run `total_steps` in chunks and roll back only the chunk that blew up. |
| `guarded_minimize` | Unified minimization exit: exceptions get context, and 'returned but already broken' is caught too. |
| `guarded_set_parameter` | Write a global parameter, adding the call site to OpenMM's name-not-found errors. |
| `guarded_get_parameter` | Read a global parameter, reporting which name and which caller failed. |
| `require_parameters` | Actively verify a batch of global parameters exists — this failure class cannot be caught, only checked. |
| `guarded_deserialize` | `XmlSerializer.deserialize` exit that names the cache file when it is truncated or corrupt. |
| `guarded_platform` | Fetch a Platform with human-readable errors for misspelled names or platforms missing from this OpenMM build. |
| `guarded_context` | Context/Simulation construction exit that reports out-of-video-memory as what it is. |

### `lambda_path_versions.py`

| Function | What it does |
|---|---|
| `state_id` | Stable identity string of one λ state. |
| `build_states` | Zip the Coulomb and vdW λ lists into the canonical state-list records. |
| `content_sha256` | Deterministic content hash of a state list plus window ranges (part of the cache identity). |
| `event_id` | Deterministic ID of an insertion event — the basis of idempotence. |
| `versions_dir` | Path of the λ-path version directory inside a checkpoint directory. |
| `version_path` | Path of one numbered λ-path version file. |
| `pointer_path` | Path of the current-version pointer file inside a checkpoint directory. |
| `load_version` | Load and validate one numbered λ-path version record; `None` if absent. |
| `existing_versions` | List the existing λ-path version numbers in a checkpoint directory. |
| `load_current` | Load the currently active version; a missing or corrupt pointer returns `None` (treated as no path record). |
| `init_version` | Create version v1 (idempotent); returns the existing current version unchanged if one exists. |
| `append_version` | Append a new version on top of the current one (idempotent per event_id). |
| `changed_windows` | Report which windows can be reused and which must be redone. |
| `history` | Walk from the current version back to the root via parent links and return the chain in chronological order. |
| `count_events` | Count how often an event class occurred on the current path chain (accumulated across resumes). |
| `resolve_path` | Swap a freshly pre-optimized path for the currently active one, ready for pipeline use. |

### `multi_segment_analysis.py`

| Class | What it is |
|---|---|
| `MultiSegmentInputError` | The inputs are not self-consistent (shapes/conventions/identity/ledger); downgrading is never allowed. |
| `MultiSegmentSolveError` | The numerical solve failed (no convergence, singular, pymbar raised); may degrade to per-segment independent analysis. |

| Function | What it does |
|---|---|
| `mixture_energy` | The IBS mixture-ensemble energy defined by a set of frozen f_k, evaluable on arbitrary frames. |
| `build_cross_bias` | Concatenate frames and fill in the cross energies; returns `(cross_bias (S,N), source_id (N,))`. |
| `collapse_segments` | Self-consistent collapse on exactly the given frames, yielding a true multi-sampled-state σ. |
| `assert_collapse_matches_multistate` | All target-state ΔF between the two paths must agree; excess difference raises instead of silently passing. |
| `merged_coverage_diagnostics` | Coverage/occupancy of the merged sampling distribution. |

### `apbs_correction.py`

| Function | What it does |
|---|---|
| `read_pqr_geometry` | Read charges and coordinates from an APBS `.pqr` file into a `PQRGeometry` record. |
| `prepare` | Subcommand: write APBS inputs and the run manifest from a prepared snapshot directory (neutralizing-plasma simulations only). |
| `run_apbs` | Subcommand: run APBS on the prepared inputs for every registered snapshot. |
| `collect` | Subcommand: collect APBS outputs and compute the Rocklin finite-size correction terms. |
| `build_parser` | Build the argparse parser of the `apbs_correction.py` command-line tool. |
| `main` | CLI entry point of `apbs_correction.py`. |

### `outer_lambda_neural_basis.py`

| Class | What it is |
|---|---|
| `NeuralPathConfigError` | Raised when the neural-path configuration violates the protocol. |
| `NeuralPathIntegrityError` | Raised when external files (model, atom selection) disagree with the declared hashes. |
| `NeuralPathFrameError` | Raised when one target/bias/base ledger frame cannot be committed atomically. |
| `TorchForceDeploymentError` | Raised when standalone TorchForce build, serialization, or context verification fails. |
| `NeuralBasisSupportDomain` | Geometric support-domain thresholds of a fixed local region (all rotation/translation invariant). |
| `NeuralBasisModelSpec` | The minimal, traceable specification of one frozen neural basis potential. |
| `NeuralBasisTaskManifest` | Training identity, element coverage, and scope declaration of a WP-4 single-task basis. |
| `OuterLambdaController` | Outer-λ controller, protocol v1. |
| `AnalyticBasisEvaluation` | Energy and conservative force of an analytic mock basis on one frame of coordinates. |
| `HarmonicDistanceBasis` | Translation/rotation-invariant harmonic mock basis between two fixed atoms. |
| `ExistingOpenMMMLBasisEvaluation` | One-frame energy of the existing MACE/ORB local decomposer and its force mapped back to full coordinates. |
| `ExistingOrbMaceBasisAdapter` | Thin adapter reusing the project's existing `Orbv3DEXPFittingPipeline` directly. |
| `MaceDecompositionPythonComputation` | PythonForce callback for the MACE local decomposition with three forward passes per model. |
| `MaceDecompositionBasisPythonComputation` | Returns the mean-centered MACE basis without outer-λ coefficients, shared by several IBS states. |
| `OuterLambdaIBSBiasForce` | Standalone shared-basis bias force compatible with the existing IBSBiasForce API. |
| `OuterLambdaResidualBiasForce` | DEC-052 / EXP-013 design (3): the exact residual `dV = V_* - V_0`. |
| `IBSEnergyFrame` | One complete IBS energy ledger frame that passed the synchronous finite gate. |
| `IBSEnergyLedger` | Atomic append ledger for target/bias/base. |
| `IBSSamplerNeuralPathAdapter` | Extends the existing IBSSampler energy collection without modifying `ibs_engine.py`. |
| `OpenMMPathEvaluation` | Energy/force evaluation of one outer-path Force in a standalone OpenMM context. |

| Function | What it does |
|---|---|
| `stable_payload_sha256` | Canonical-JSON SHA-256 independent of dict insertion order. |
| `sha256_file` | Streaming file SHA-256 — model identity never depends on file name or mtime. |
| `build_mace_decomposition_python_force` | Build a per-step MACE outer-λ PythonForce that can be added directly to an OpenMM System. |
| `build_mace_decomposition_basis_python_force` | Build a single-evaluation, mean-centered MACE basis Force shared by all IBS λ states. |
| `evaluate_outer_lambda_force_group_states` | Query the path Force-group energies for all λ in one context and restore the original parameters. |
| `run_mace_decomposition_nvt` | Run a real MACE-path NVT in a deep copy of the base System, leaving the caller's System untouched. |
| `run_mace_decomposition_nvt_smoke` | Fast connectivity wrapper kept for old call sites; formal acceptance uses the general NVT runner. |
| `run_mace_decomposition_mts_arm` | Run one EXP-009 BAOAB-rRESPA MTS ratio with MACE fixed as the slow force. |
| `assess_mace_mts_matrix` | Run the EXP-009 N=1/2/4 distribution and performance hard gates with N=1 as reference. |
| `assess_mace_nvt_qualification` | Apply the WP-4 qualification verdict to a MACE NVT run under frozen thresholds. |
| `compose_ibs_energy_frame` | Form one atomic IBS ledger frame under a synchronous hard gate. |
| `summarize_finite_series` | count/mean/std/P95/max_abs summary for experiment logs. |
| `build_torchforce_from_spec` | Build a frozen TorchForce from a verified spec without touching any production System. |
| `build_openmm_outer_lambda_force` | Compose M independent basis Forces into one outer-λ `CustomCVForce`. |
| `build_torchforce_outer_lambda_force` | Build a standalone outer-λ TorchForce composition from the controller's frozen model spec. |
| `serialize_openmm_force` | Independently verify that a Force XML-serializes; a clear exception on failure. |
| `deserialize_openmm_force` | Reliably rebuild a standalone Force from XML. |
| `evaluate_openmm_outer_lambda_force` | Evaluate path energies and forces in a throwaway standalone context. |
| `benchmark_existing_orb_mace_basis` | Batch-label and compose the outer λ with the project's existing MACE/ORB pipeline, no production System touched. |
| `benchmark_torchforce_outer_lambda` | Batch-evaluate each λ in a persistent context and produce the WP-3 performance/stability report. |
| `run_torchforce_nvt_smoke` | Short standalone NVT stability smoke test containing only the neural path Force. |
| `qualify_wp4_basis` | Merge WP-4 static identity, representative trajectory, and short NVT into a fail-closed admission report. |
| `importance_effective_sample_size` | Stably compute absolute ESS and ESS ratio from unnormalized log importance weights. |
| `count_discrete_transitions` | Count transitions of the debounced discrete slow state. |
| `integrated_autocorrelation_time` | Integrated autocorrelation time and statistical inefficiency via initial-positive-sequence truncation. |
| `analyze_wp5_arm` | Normalize one set of WP-5 raw metrics into a comparable report. |
| `compare_wp5_arms` | Compare the baseline / lambda_relayout / neural_path arms and run the promotion gates. |
| `compare_wp5_replicates` | Aggregate paired independent replicates and run the WP-5/production three-arm promotion gates. |
| `resolve_existing_model_artifact` | Resolve the local file of existing MACE/ORB weights; ORB auto goes through its official cache. |
| `periodic_dihedral_degrees` | Four-atom periodic dihedral in degrees within [-180, 180). |
| `classify_torsion_basin` | Classify trans/gauche-/gauche+ by the pre-registered three-basin definition. |
| `analyze_periodic_torsion_series` | Summarize a periodic torsion distribution and count inter-basin transitions with core hysteresis statistics. |
| `discover_ligand_rotatable_torsions` | Discover non-ring, non-terminal ligand heavy-atom central bonds and deterministic torsions from the bond graph. |
| `discover_pocket_sidechain_chi1_torsions` | Find pocket residues by ligand distance and define standard χ1 torsions with stable atom names. |
| `screen_periodic_torsion_candidates` | Compute periodic integrated autocorrelation times for candidate torsions; ranks only, never auto-promotes a production CV. |
| `screen_ligand_hydration_coordination` | Screen the ligand's first hydration shell; the outputs are candidate descriptors, not frozen production CVs. |
| `compare_slow_variable_screens` | Align independent seeds by stable_id; an automatic qualification verdict needs at least three trajectories. |
| `select_wp0_difficult_window` | Pick the difficult window from completed stage-2 diagnostics by lowest final ESS ratio. |
| `build_wp0_selection_report` | Produce the WP-0 report of the frozen difficult window and first torsion slow variable. |
| `prepare_existing_model_node_config` | Generate the fixed choices and standalone config files a node needs from an existing DEXP meta. |
| `load_neural_path_config` | Load the controller configuration from a JSON or YAML file. |
| `main` | Standalone CLI entry; returns a shell exit code and calls no ABFE main program. |

### `stage2_ab_report.py`

| Function | What it does |
|---|---|
| `manifest_for` | Fetch this run's comparison manifest; `refresh=True` regenerates and persists it. |
| `render_path_evolution` | λ-path evolution: per-version state counts, per-window K, failed-window spans, inserted λ. |
| `render_segment_matrix` | The main acceptance measure per window × per segment; segment number is not a recency proxy, and an empty row is an empty segment. |
| `render_actions` | Render the controller's autonomous-history actions for the stage-2 report. |
| `render_run` | Render one run's stage-2 report block (identity, path result, cost) from the run manifest. |
| `window_signature` | A window's content identity: the λ sequence it contains (quantized to 1e-9). |
| `render_ab_windows` | Per-window acceptance measures aligned by λ signature, showing `verdict_source` and `n_decorr`. |
| `render_ab` | A/B: judge identity comparability first, then compare acceptance measures and cost. |
| `main` | CLI entry: `python stage2_ab_report.py <run_dir> …` — per-run stage-2 report and two-run A/B comparison. |

### `runrbfe.py`

| Function | What it does |
|---|---|
| `load_edge_spec` | Load an EdgeSpec from JSON; missing or unknown fields fail closed. |
| `load_leg_result` | Load one leg's result from JSON; missing or unknown fields fail closed. |
| `cmd_validate` | `runrbfe.py validate`: load and check an edge specification without starting any simulation. |
| `cmd_combine` | Compute ΔΔG from two existing leg results (R0 stage: verifies sign conventions and error propagation). |
| `cmd_map` | R1a: compute the A→B atom mapping and write it out for manual audit. |
| `cmd_template` | `runrbfe.py template`: print a fill-in edge-specification template. |
| `build_parser` | Build the argparse parser of `runrbfe.py`. |
| `main` | CLI entry point of `runrbfe.py`. |

### `rbfe_core.py`

| Class | What it is |
|---|---|
| `RBFEValidationError` | Input failed R0 validation; raised before any production Context is created. |
| `RBFEUnsupportedTransformationError` | The transformation type falls outside the first-version scope. |
| `LigandEndpoint` | The complete chemical identity of one ligand endpoint (A or B). |
| `EnvironmentSpec` | Receptor/environment identity. |
| `ProtocolSpec` | Sampling and ensemble protocol (explicitly configured; no hidden ABFE defaults are inherited). |
| `EdgeSpec` | The complete input of one A→B edge. |
| `ValidationReport` | Result of `validate_edge`; non-empty `errors` means rejection. |
| `LegResult` | One leg's result (the `LegResult` contract). |
| `EdgeResult` | One edge's summary result (the `EdgeResult` contract). |
| `RBFEMappingError` | Raised when the atom mapping cannot be completed deterministically. |
| `AtomNode` | One atom in the graph. |
| `MolecularGraph` | The bond graph of one ligand molecule; ligand atoms only, no receptor or solvent. |
| `Fragment` | One fragment: a connected component after cutting bonds. |
| `FragmentDecomposition` | The product of M2: the fragment set plus the inter-fragment connectivity graph. |
| `AtomMapping` | The frozen molecule-level A→B mapping. |
| `RBFEHybridBuildError` | Raised when the hybrid system cannot be built under provable correctness. |
| `HybridTopologyLayout` | The hybrid system's atom layout (the fourth index set). |
| `HybridLambdaSchedule` | The λ path; λ protocols are explicitly configured with no hidden defaults, hence this dedicated object. |
| `HybridSystemBundle` | The product of `build_hybrid_system`: System + layout + λ table + auditable provenance. |

| Function | What it does |
|---|---|
| `validate_edge` | R0 validation: reject out-of-first-scope inputs before any Context is created. |
| `convert_energy` | kJ/mol <-> kcal/mol。 |
| `combine_rbfe` | Two legs → ΔΔG (sign conventions and error propagation per plan §3/§7). |
| `is_fragmentation_bond` | Can this bond serve as a fragmentation point: non-ring, heavy-atom to heavy-atom, neither end terminal. |
| `decompose_into_fragments` | M2: cut at non-ring rotatable bonds to get the fragment set and the fragment connectivity graph. |
| `map_atoms` | M3-M5: compute the frozen A→B atom mapping from the two ligands' bond graphs. |
| `validate_mapping` | M6: bijection, index ranges, chemical consistency, core connectivity, ring and element changes. |
| `build_hybrid_layout` | Determine the hybrid system's atom layout and check every precondition. |
| `build_hybrid_system` | R1b: build the hybrid System from the A and B systems plus the frozen mapping. |
| `verify_hybrid_endpoints` | Verify that the physical interactions are restored at the λ endpoints (plan §5.3). |
| `verify_hybrid_forces_finite_difference` | R1 acceptance per plan §8: finite-difference forces agree with the analytic forces. |
| `hybrid_charge_ledger` | Verify the effective total charge at every λ (plan §5.3) — equal net charges of A and B are not by themselves sufficient. |
| `compute_hybrid_u_kn` | Compute the reduced energy matrix u_kn on the real hybrid Hamiltonian. |
| `analyze_leg` | R2: compute this leg's ΔG(A→B) from samples; returns `(LegResult, diagnostics dict)`. |
| `prepare_edge` | Build the two endpoint systems from an `EdgeSpec`'s input paths and freeze the mapping; not yet implemented. |
| `build_hybrid_leg` | Build one leg's hybrid system from a `PreparedEdge`; this layer does not exist yet. |

### `rbfe_pipeline.py`

| Class | What it is |
|---|---|
| `RBFEPipelineError` | Fail-closed error of the orchestration layer. |
| `RBFEResumeError` | Resume/reuse identity mismatch — rerunning is preferred over mixing samples from two protocols. |
| `RunLayout` | The directory layout of one repeat. |
| `RepeatAggregate` | Aggregation over independent repeats (preserving between-repeat variance). |
| `NetworkEdge` | One directed A→B edge of the network with its ΔΔG. |
| `CycleClosure` | The closure residual of one closed loop. |
| `AbsoluteAnchor` | The anchor pinning RBFE relatives onto an absolute scale. |

| Function | What it does |
|---|---|
| `edge_identity` | An edge's identity — if two runs differ here, their artifacts are not interchangeable. |
| `edge_fingerprint` | Content hash of an edge identity (cache key for a whole RBFE edge). |
| `leg_identity` | A leg's sampling identity: edge identity + phase + random source + actual backend. |
| `leg_fingerprint` | Content hash of one leg's identity (cache key for leg-level artifacts). |
| `prepare_run_directory` | Create one repeat's run directory and write its manifest. |
| `assert_reusable` | Whether an existing run directory can be reused; a mismatch raises `RBFEResumeError`. |
| `run_leg` | Run one leg; R1/R2 unimplemented — raises NotImplementedError. |
| `combine_legs` | Two legs → ΔΔG, persisted too when a layout is given. |
| `aggregate_repeats` | Aggregate independent repeats. |
| `analyze_network` | Network connectivity plus closed-loop checks (plan §7). |
| `absolute_from_anchor` | Derive every ligand's absolute ΔG_bind from one absolute anchor. |

The offline test suite (`./tests/run_offline_tests.sh`) pins the behavior these
modules document: run it with no arguments for everything except the GPU-marked
tests, or pass a single file to run one module's tests. Passing tests establish
software contracts; they do not validate a new scientific result.
