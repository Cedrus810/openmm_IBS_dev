#!/usr/bin/env python3
"""Generate website/reference.md and website/api.md (AST extraction from modules).

reference.md is the curated software reference (command line, configuration
keys, output files, repository layout) kept as templates in this script.
api.md is the per-module function catalog; its table cells are the modules'
own first docstring sentence, so the page can be regenerated after code
changes instead of being hand-maintained. Functions whose source has no
docstring get a curated override below; anything else unexplained would
appear as "(no docstring)" and should be fixed here.
"""
import ast
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = Path(__file__).resolve().parents[1]
OUT_REFERENCE = SITE / "reference.md"
OUT_API = SITE / "api.md"

# (file, role) — roles follow the repository README layout table.
MODULES = [
    ("runabfe.py", "ABFE command-line entry (also `doctor` / `validate-config` / `config-template` / `prepare` / `refine-lambda-path`)."),
    ("abfe_core.py", "System construction and low-level physics components."),
    ("abfe_pipeline.py", "Stage orchestration, quality gates, resume, result output."),
    ("abfe_preoptimizer.py", "λ-path and window pre-optimization; stage-2 windowing and controller."),
    ("ibs_engine.py", "IBS, MBAR/TMBAR, Boresch, long-range correction."),
    ("free_energy_engine.py", "Sampling engine shared by ABFE and RBFE."),
    ("abfe_diagnostics.py", "Implementation of the read-only diagnostic subcommands."),
    ("stage2_rounds.py", "AIBS round controller (pure functions)."),
    ("stage2_rounds_evidence.py", "Per-window controller evidence: segment deletion, pooled ESS, top-1% weight."),
    ("stage2_online_ibs.py", "Reference-IBS comparison arm: offsets learned online, time-aggregated MBAR (off unless configured)."),
    ("step_guard.py", "Small support module required by the entry points."),
    ("lambda_path_versions.py", "Versioned λ-path records under checkpoints (insertion history and cache identity)."),
    ("multi_segment_analysis.py", "Small support module required by the entry points."),
    ("apbs_correction.py", "Rocklin finite-size electrostatic correction (APBS toolchain)."),
    ("outer_lambda_neural_basis.py", "Outer-λ basis potential (dependency of `local_residual.openmm_plugin`)."),
    ("stage2_ab_report.py", "Post-run stage-2 report / two-run A/B comparison."),
    ("runrbfe.py", "RBFE command-line entry (input validation and ΔΔG summary only)."),
    ("rbfe_core.py", "RBFE contracts, atom mapping, and the restricted hybrid builder."),
    ("rbfe_pipeline.py", "RBFE orchestration layer."),
]

# Curated one-liners for public functions without a docstring.
OVERRIDES = {
    "apbs_correction.py": {
        "read_pqr_geometry": "Read charges and coordinates from an APBS `.pqr` file into a `PQRGeometry` record.",
        "prepare": "Subcommand: write APBS inputs and the run manifest from a prepared snapshot directory (neutralizing-plasma simulations only).",
        "run_apbs": "Subcommand: run APBS on the prepared inputs for every registered snapshot.",
        "collect": "Subcommand: collect APBS outputs and compute the Rocklin finite-size correction terms.",
        "build_parser": "Build the argparse parser of the `apbs_correction.py` command-line tool.",
        "main": "CLI entry point of `apbs_correction.py`.",
    },
    "abfe_diagnostics.py": {
        "validate_config_main": "Entry of `runabfe.py validate-config`: read-only config checks — unknown keys/typos, types and ranges, input paths, effective-parameter sources.",
        "doctor_main": "Entry of `runabfe.py doctor`: read-only environment report — interpreter, dependency versions, OpenMM platforms, GPU, GROMACS, disk space, plugin binaries.",
        "config_template_main": "Entry of `runabfe.py config-template`: print a fill-in configuration template with current defaults and the reference configuration's notes.",
    },
    "lambda_path_versions.py": {
        "build_states": "Zip the Coulomb and vdW λ lists into the canonical state-list records.",
        "content_sha256": "Deterministic content hash of a state list plus window ranges (part of the cache identity).",
        "versions_dir": "Path of the λ-path version directory inside a checkpoint directory.",
        "version_path": "Path of one numbered λ-path version file.",
        "pointer_path": "Path of the current-version pointer file inside a checkpoint directory.",
        "load_version": "Load and validate one numbered λ-path version record; `None` if absent.",
        "existing_versions": "List the existing λ-path version numbers in a checkpoint directory.",
    },
    "runrbfe.py": {
        "cmd_validate": "`runrbfe.py validate`: load and check an edge specification without starting any simulation.",
        "cmd_template": "`runrbfe.py template`: print a fill-in edge-specification template.",
        "build_parser": "Build the argparse parser of `runrbfe.py`.",
        "main": "CLI entry point of `runrbfe.py`.",
    },
    "runabfe.py": {
        "parse_arguments": "Parse the main command line via the shared parser.",
        "run_post_analysis": "Post-processing mode: re-run the analysis stages on an existing output directory.",
        "main": "CLI entry point of `runabfe.py`; dispatches read-only diagnostic subcommands first, then the main run modes.",
    },
    "abfe_core.py": {
        "get_optimal_device_settings": "Choose the compute device for the optional ORB/ML path: CUDA when available (TF32 on Ampere+), otherwise CPU.",
        "get_global_device": "Return the resolved global torch device name (`cuda` or `cpu`) for the ML-based helpers.",
        "supports_tf32": "Report whether the resolved torch device supports TF32 (Ampere and newer).",
        "create_ghost_ion_force": "Build the ghost co-ion force used in charged-ligand decharging (scaled charges at a controlled distance).",
        "auto_select_boresch_anchors_rmsf": "Select Boresch anchor atoms from a trajectory by RMSF filtering and geometric criteria.",
    },
    "abfe_preoptimizer.py": {
        "apply_safety_checks_on_disable_warmup": "Safety gate when warmup is disabled: verify context energies and force norms are sane before sampling.",
    },
    "ibs_engine.py": {
        "load_ibs_window_outputs_from_dir": "Load per-window IBS outputs (energies, biases, base terms) from an output directory for analysis or resume.",
        "new_warmup_budget_ledger": "Create the warmup step-budget ledger that tracks learning, freeze burn-in, and validation steps.",
        "warmup_ledger_total_steps": "Sum all step buckets of a warmup budget ledger.",
        "warmup_ledger_bucket_for_mode": "Map a warmup mode name to its ledger bucket key.",
        "window_self_support_path": "Path of a window's self-support provenance JSON in the output directory.",
        "join_support_path": "Path of a window-pair join-support provenance JSON in the output directory.",
    },
    "stage2_ab_report.py": {
        "render_actions": "Render the controller's autonomous-history actions for the stage-2 report.",
        "render_run": "Render one run's stage-2 report block (identity, path result, cost) from the run manifest.",
        "main": "CLI entry: `python stage2_ab_report.py <run_dir> …` — per-run stage-2 report and two-run A/B comparison.",
    },
    "rbfe_pipeline.py": {
        "edge_fingerprint": "Content hash of an edge identity (cache key for a whole RBFE edge).",
        "leg_fingerprint": "Content hash of one leg's identity (cache key for leg-level artifacts).",
    },
}


def first_sentence(doc):
    if not doc:
        return None
    # PEP 257 summary line: take the first non-empty line, trim at a sentence
    # ender only when the line is too long to serve as a table cell.
    line = next((l.strip() for l in doc.strip().splitlines() if l.strip()), "")
    if len(line) > 120:
        for stop in ("。", ". ", "；"):
            idx = line.find(stop)
            if idx != -1:
                line = line[: idx + (1 if stop != ". " else 2)].strip()
                break
    return line.replace("|", "\\|") or None


def collect(module_file):
    tree = ast.parse((ROOT / module_file).read_text(encoding="utf-8"))
    funcs, classes = [], []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            doc = first_sentence(ast.get_docstring(node)) or OVERRIDES.get(module_file, {}).get(node.name)
            funcs.append((node.name, doc or "(no docstring)"))
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            doc = first_sentence(ast.get_docstring(node))
            if doc:
                classes.append((node.name, doc.replace("|", "\\|")))
    return funcs, classes


def main():
    today = datetime.date.today().isoformat()
    lines = [
        "---",
        'title: "Reference"',
        'description: "Commands, configuration keys, output files, and repository layout."',
        "---",
        "",
        "This page is the curated software reference: command-line entry points, every",
        "configuration key, every output file, and the repository layout. The per-module",
        "function catalog (one line per public function) lives on the [API page](api.html).",
        "Both pages are generated by `website/tools/gen_reference.py` — regenerate its",
        "output after code changes.",
        f"Generated {today}.",
        "",
        "## Command line",
        "",
        "### `runabfe.py` — ABFE entry",
        "",
        "Runs the complete binding cycle for one system; also hosts the read-only",
        "diagnostics. Key options (full list: `python runabfe.py --help`):",
        "",
        "| Option | Meaning |",
        "|---|---|",
        "| `--config` | JSON configuration file (generate with `config-template`) |",
        "| `--gro`, `--top`, `--ligand`, `--gmx-path` | GROMACS inputs: coordinates, topology, ligand residue name, force-field include tree |",
        "| `--output` | Output directory (new systems need a new directory) |",
        "| `--resume` / `--reset` | Reuse caches and checkpoints / ignore them and start over |",
        "| `--analyze-only` | Re-analyze existing energies without running dynamics |",
        "| `--platform` | OpenMM platform (`CUDA` for production, `CPU` for smoke tests) |",
        "| `--mode {ibs,traditional}` | Sampling engine (default `ibs`) |",
        "| `--decoupling`, `--potential` | Decoupling path (`dual_lambda` default) and potential model (`softcore` default) |",
        "| `--decharge-method {pme,shadow_ibs}` | Stage-1 decharging route; `pme` is the default, `shadow_ibs` is experimental (neutral ligands only) |",
        "| `--preset {test,production,high_accuracy}` | Sampling preset |",
        "| `--stage1-n-states`, `--stage2-n-states`, `--n-states-per-stage` | λ-state counts; per-stage flags take precedence |",
        "| `--n-steps-per-window` | Steps per sampling unit (segment under AIBS) |",
        "| `--boresch`, `--boresch-source` | Boresch restraint accounting and its estimator source |",
        "| `--apbs-correction-kj-mol`, `--apbs-correction-note` | Add an externally computed APBS correction to ΔG_bind, and record its source |",
        "| `--n-workers` | Offline energy recomputation / post-processing workers |",
        "| `--ligand-xml` | Optional explicit ligand FFXML for the solvent leg |",
        "| `--max-path-insertions` | Lifetime λ-insertion budget (CLI-only; see budget gates below) |",
        "",
        "Read-only subcommands (no Context is built, nothing is written):",
        "",
        "| Subcommand | Meaning |",
        "|---|---|",
        "| `doctor` | Environment report: interpreter, dependency versions, OpenMM platforms, GPU, GROMACS, disk space, plugin binaries (`--json` for machine-readable output) |",
        "| `validate-config` | Config check before a run: unknown keys and typos, types and ranges, input paths, where each effective parameter comes from |",
        "| `config-template` | Print a fill-in configuration template with current defaults (`--all` includes experimental switches) |",
        "",
        "Other subcommands: `prepare` (generate preprocessing files such as Boresch parameters),",
        "`refine-lambda-path` (redistribute λ states and window boundaries from existing window energies),",
        "`self-test` (lightweight checks and physics-convention assertions).",
        "",
        "### `runrbfe.py` — RBFE entry",
        "",
        "Relative binding free-energy entry. Currently implements input validation and",
        "two-leg ΔΔG bookkeeping only (`validate`, `template`); it does not start GPU work.",
        "",
        "### `apbs_correction.py` — finite-size correction tool",
        "",
        "Standalone CLI for the Rocklin residual-integrated-potential correction of",
        "charged-ligand ABFE (neutralizing-plasma simulations). Subcommands: `prepare` →",
        "`run-apbs` → `collect`.",
        "",
        "## Configuration keys",
        "",
        "Defaults below come from the reference configuration and `config-template`. Keys set",
        "on the command line override the config file.",
        "",
        "### Inputs and run",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `preset` | `production` | Sampling preset: `test` / `production` / `high_accuracy` |",
        "| `platform` | `CUDA` | OpenMM platform for dynamics |",
        "| `output` | `./output` | Output directory; a new system must get a new directory |",
        "| `temperature` | `300.0` | Run temperature (K) |",
        "| `solvent_ionic_strength_molar` | `0.15` | Solvent ionic strength (M) |",
        "| `gro` / `top` | — | GROMACS coordinates and topology (with its include tree) |",
        "| `ligand` | — | Ligand residue name in the `.gro`/`.top` |",
        "| `gmx_path` | empty | GROMACS install prefix or force-field directory; empty means autodetect via `GMXLIB` / `GMXDATA` / `PATH` |",
        "| `ligand_xml` | empty | Optional explicit ligand FFXML for the solvent leg; otherwise extracted from the `.top` |",
        "| `resume` / `reset` | `false` | Reuse caches and checkpoints / ignore them |",
        "",
        "### Decoupling path",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `decoupling` | `dual_lambda` | `dual_lambda` (electrostatics first), `single_lambda`, `2d_diagonal`, `2d_geodesic` |",
        "| `potential` | `softcore` | Alchemical potential model: Beutler soft-core or `dexp` |",
        "| `decharge_method` | `pme` | Stage-1 decharging route; `shadow_ibs` is experimental, neutral ligands only |",
        "",
        "### Sampling",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `n_steps_per_window` | `250000` | Steps per sampling unit; under AIBS this is one **segment** (250 000 steps = 0.5 ns at 2 fs) |",
        "| `steps_per_update` | `500` | Stride between online bookkeeping updates |",
        "| `stage1_n_states` / `stage2_n_states` | `12` / `17` | λ-state counts for decharging / vanishing; in automatic-path mode `stage2_n_states` is the Fisher-probe grid size, not the final window count |",
        "| `skip_rebalance` | `false` | Skip the bias rebalance phase |",
        "| `rebalance_steps` | `50000` | Steps for the rebalance phase |",
        "| `enable_early_stop` | `false` | Allow early stopping on convergence gates |",
        "| `enable_gradual_warmup` | `true` | Ramp the mixture bias gradually before production |",
        "| `warmup_steps` | `500000` | Warmup step budget |",
        "| `min_bias_updates` / `max_bias_updates` | `12` / `50` | Bounds on bias updates during warmup |",
        "| `required_consecutive_bias_updates` | `3` | Converged updates required in a row before freezing |",
        "| `max_bias_warmup_steps` | `500000` | Hard cap on warmup |",
        "| `pilot_finite_difference_delta` | `0.01` | Finite-difference step of the pilot scan |",
        "| `enable_lambda_refine` | `false` | λ-path tail refinement; left off to preserve existing stage-2 local repairs — read the `_comment_lambda_refine` note in the reference config before enabling |",
        "",
        "### AIBS stage-2 rounds (off by default)",
        "",
        "Enabling requires a fixed stage-2 layout: `stage2_uniform_lambda_states = 26` gives",
        "λ_i = 1 − i/25, plus explicit `stage2_window_ranges` (half-open state-index ranges;",
        "neighboring windows share their boundary state). `stage2_lcr_rounds: true` without",
        "the layout keys stops the run with an error.",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `stage2_lcr_rounds` | `false` | Turn on adaptive AIBS rounds for stage 2 |",
        "| `stage2_uniform_lambda_states` | — | Number of uniform λ states on the stage-2 grid |",
        "| `stage2_window_ranges` | — | Explicit window ranges, e.g. `[[0,6],[5,11],[10,16],[15,21],[20,26]]` |",
        "| `stage2_lcr_max_rounds` | `3` | Maximum number of rounds, including round 1 |",
        "| `stage2_lcr_sigma_tol_kJ` | `1.5` | Segment-deletion sensitivity threshold (kJ/mol) |",
        "| `stage2_lcr_tilt_kT` | `2.0` | End-to-end tilt of the round-1 L/R generators (kT) |",
        "| `stage2_lcr_trust_floor_kT` | `3.0` | Lower bound of the trust region for re-centered offsets (kT) |",
        "| `stage2_lcr_burn_in_steps` | `25000` | Steps discarded at the start of each segment (25 ps at 1 fs) |",
        "",
        "The pooled-ESS (20) and top-1% weight fraction (0.35) thresholds are fixed in code.",
        "",
        "### Stage-2 budget gates",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `stage2_production_budget_steps` | `null` | Total stage-2 production step cap. `null` means *unknown, not zero* — nothing is blocked. Setting a concrete number introduces a termination condition that has never applied to existing runs; only set it when a limit is intended |",
        "| `stage2_max_production_blocks_per_window` | `4` | Hard cap of production blocks per sampling unit (sub-window / physical window) |",
        "| `max_path_insertions` | `3` (read-side fallback) | **CLI-only.** Lifetime λ-insertion budget, counted across resumes from the version chain. Deliberately not in the config file or presets: any default there would change the stage protocol fingerprint and invalidate existing stage-result caches |",
        "",
        "### Boresch restraints",
        "",
        "| Key | Default | Meaning |",
        "|---|---|---|",
        "| `boresch` | varies | Turn on Boresch restraint accounting (complex leg) |",
        "| `boresch_source` | `simple` | Estimator: `simple` / `fluctuation` (geometric), `traditional` (external anchor file), `orb_simple` / `orb_ml` / `auto` (ML, extra dependencies and model licenses) |",
        "| `boresch_batch` / `boresch_select` | `0` / `1` | Candidate batch and selection index for the estimator |",
        "",
        "## Output files",
        "",
        "A run writes to the `--output` directory (complex leg at the top level, solvent leg",
        "under `solvent_leg/`):",
        "",
        "| Path | Content |",
        "|---|---|",
        "| `run_provenance.json` | Configuration snapshot, command line, input fingerprints, software versions — the record of what actually ran |",
        "| `final_binding_results.json` | Final ΔG_bind summary |",
        "| `final_results.json` | Complex-leg results |",
        "| `solvent_leg/final_results.json` | Solvent-leg results |",
        "| `pipeline.log` / `solvent_leg/pipeline.log` | Per-leg pipeline logs (progress lives here) |",
        "| `system_native.xml` / `system_solvent.xml` | Cached OpenMM Systems for the two legs |",
        "| `topology.cif` / `topology_solvent.cif` | Cached topologies |",
        "| `ligand_indices*.json` / `output/ligand_only.xml` | Ligand atom indices and the extracted ligand FFXML |",
        "| `boresch_*.json` | Boresch parameters and diagnostics (e.g. `boresch_simple.json`) |",
        "| `checkpoints/` / `solvent_leg/checkpoints/` | Leg checkpoints and stage state — what `--resume` relies on |",
        "| `checkpoints/probes/` | Resumable fixed-H path / bias-calibration trajectory pool |",
        "| `checkpoints/preopt_dual_*.json` | Pre-optimized λ paths and windows |",
        "| `pre_equilibration.dcd` / `checkpoints/pre_equil.chk` | Pre-equilibration trajectory and state |",
        "| `decharging/` | Stage-1 trajectories and energies (`decharging_pme_u_kn.npy` + `.meta.json`) |",
        "| `vanishing/` | Stage-2 window energies |",
        "| `vanishing/production_fixed_h_overlap.json` | Per-edge fixed-H diagnostics used by the production ESS repair |",
        "| `vanishing/sampling_repair_decisions.json` | Automatic repair decisions (bias recalibration, extended sampling) |",
        "",
        "Window-level files: `dual_window_*_energies.npy`, `dual_window_*_bias.npy`,",
        "`dual_window_*_base.npy`, `dual_window_*_convergence.json`. These plus the stage",
        "checkpoints are the inputs of `--analyze-only` and `refine-lambda-path`; do not",
        "delete them while post-processing may still be needed.",
        "",
        "## Repository layout",
        "",
        "| Directory | Contents |",
        "|---|---|",
        "| `local_residual/` | Outer-λ local residual: runtime loader, refit, and training stack |",
        "| `plugins/LocalManyBodyResidual/` | Native OpenMM plugin source, build script `g0_build.sh`, and the prebuilt `.so` (built against OpenMM 8.5.2; CUDA kernels compile at runtime, so no GPU architecture is baked in) |",
        "| `abfe_scripts/`, `exp012_xed/` | Offline training / export scripts used by the local-residual chain |",
        "| `tools/` | Diagnostics, validation, and refit tools — not production entry points |",
        "| `tests/` | Automated tests (`./tests/run_offline_tests.sh`) |",
        "| `docs/` | User documentation |",
        "",
        "### Optional features (off the default production path)",
        "",
        "| Feature | Status |",
        "|---|---|",
        "| Outer-λ local residual (`--outer-lambda-local-residual-ibs`) | Experimental, complex leg only. No frozen weights ship with the repository: run once without it, refit from that run's stage-2 frames, then rerun. See `docs/RETRAIN_LOCAL_RESIDUAL.md` |",
        "| Reference-IBS comparison arm (`stage2_online_ibs` together with `stage2_lcr_rounds`) | Complex-leg stage 2 only: offsets learned during production; the run stops after complex stage-2 sampling and writes no binding result. The offline TMBAR analysis script is not part of the repository |",
        "| RBFE (`runrbfe.py`) | Contracts, atom mapping, and a restricted hybrid builder exist; end-to-end edges do not |",
        "| Pocket-water sampler (`tools/pocket_water/`) | Experimental tool, not wired into the pipeline |",
        "| Membrane systems, charge-transfer, DEXP / MACE / ORB paths | Code present, not on the default production path |",
        "",
        "### Protocol version constants",
        "",
        "Read from source constants and pinned by a documentation-staleness test — changing a",
        "constant without updating the documented table turns the test red. Protocol-version",
        "changes intentionally invalidate affected caches rather than silently mixing",
        "incompatible artifacts.",
        "",
        "| Protocol | Constant | Value |",
        "|---|---|---|",
        "| IBS bias | `ibs_engine.IBS_BIAS_PROTOCOL_VERSION` | 33 |",
        "| Thermodynamic path | `abfe_preoptimizer.THERMODYNAMIC_PATH_PROTOCOL_VERSION` | 22 |",
        "| LJ long-range correction | `ibs_engine.TRADITIONAL_LJ_LRC_PROTOCOL_VERSION` | 3 |",
        "| WCA accounting | `ibs_engine.WCA_ACCOUNTING_VERSION` | 3 |",
        "| ESS gate | `ibs_engine.ESS_GATE_PROTOCOL_VERSION` | 5 |",
        "| Ligand COM restraint | `ibs_engine.LIGAND_COM_RESTRAINT_PROTOCOL_VERSION` | 2 |",
        "",
    ]
    OUT_REFERENCE.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_REFERENCE} ({len(lines)} lines)")

    api_lines = [
        "---",
        'title: "API"',
        'description: "Public functions and classes of every module, one line each."',
        "---",
        "",
        "Per-module catalog of the public functions and classes of the codebase. Each",
        "one-liner is the module's own docstring (first sentence, original wording — many",
        "are Chinese), extracted automatically by `website/tools/gen_reference.py`;",
        "regenerate that script's output after code changes.",
        f"Generated {today}.",
        "",
        "## Modules",
        "",
        "| File | Role |",
        "|---|---|",
    ]
    for file, role in MODULES:
        api_lines.append(f"| `{file}` | {role} |")
    api_lines += ["", "## Functions by module", ""]
    api_lines += [
        "Public functions of each module (`name` = what it does). Classes with their own",
        "docstrings are listed first; undocumented internal helpers are omitted.",
        "",
    ]
    for file, _role in MODULES:
        funcs, classes = collect(file)
        if not funcs and not classes:
            continue
        api_lines.append(f"### `{file}`")
        api_lines.append("")
        if classes:
            api_lines.append("| Class | What it is |")
            api_lines.append("|---|---|")
            for name, doc in classes:
                api_lines.append(f"| `{name}` | {doc} |")
            api_lines.append("")
        if funcs:
            api_lines.append("| Function | What it does |")
            api_lines.append("|---|---|")
            for name, doc in funcs:
                api_lines.append(f"| `{name}` | {doc} |")
            api_lines.append("")
    api_lines += [
        "The offline test suite (`./tests/run_offline_tests.sh`) pins the behavior these",
        "modules document: run it with no arguments for everything except the GPU-marked",
        "tests, or pass a single file to run one module's tests. Passing tests establish",
        "software contracts; they do not validate a new scientific result.",
        "",
    ]
    OUT_API.write_text("\n".join(api_lines), encoding="utf-8")
    n_missing = 0
    for file, _ in MODULES:
        _, docs = collect(file)
        n_missing += sum(1 for _, d in docs if d == "(no docstring)")
    print(f"wrote {OUT_API} ({len(api_lines)} lines); functions without any meaning: {n_missing}")


if __name__ == "__main__":
    main()
