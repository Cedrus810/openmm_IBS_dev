---
title: "API"
description: "Public functions and classes of every module, one line each."
---

Per-module catalog of the public functions and classes of the codebase. Each
one-liner is the module's own docstring (first sentence, original wording — many
are Chinese), extracted automatically by `website/tools/gen_reference.py`;
regenerate that script's output after code changes.
Generated 2026-11-08.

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
| `RunConfig` | 统一运行时配置，优先级：命令行 > 配置文件 > 预设 |

| Function | What it does |
|---|---|
| `find_gmx_include_dir` | 智能查找 GROMACS 力场 include 目录。 |
| `charge_transfer_admission_error` | charge-transfer 能不能开跑。返回 `None`（放行）或该抛的错误信息。 |
| `system_cache_exists` | Only accept a native cache bound to the complete current GROMACS input. |
| `solvent_cache_exists` | Only accept solvent caches built with the requested explicit salt. |
| `equilibrium_is_done` | Only completed, identity-matching DCD/checkpoint pairs may be reused. |
| `boresch_params_ready` | 检查 Boresch 参数文件是否已生成 |
| `validate_openmm_cache_only` | Fail closed on a migrated native OpenMM cache without GROMACS inputs. |
| `resolve_ligand_ffxml` | 定位配体力场 XML/FFXML，优先用户显式指定，其次尝试 output 下常见命名。 |
| `runtime_gromacs_top` | 与**运行时 System** 对得上的那份 `.top`。 |
| `generate_ligand_xml_from_top` | 从 GROMACS .top 中抽取配体参数，生成可被 OpenMM ForceField 加载的 ligand_only.xml。 |
| `diagnose_14_scaling` | 报告 NonbondedForce 里**真正的 1-4 对**的缩放因子。 |
| `save_native_system` | 持久化原生 System XML 与辅助数据至 output_dir（内置 convert 功能） |
| `build_and_cache_solvent_leg` | 🔑 终极纯净版：彻底抛弃 mmCIF，直接从原始 .top 提取配体并自动加水。 |
| `load_native_system` | 从 output_dir 的缓存文件加载系统（跳过 GROMACS 解析） |
| `build_system_from_gromacs` | 从 GROMACS 文件构建 OpenMM 系统（仅用于首次创建缓存） |
| `center_system_rigidly` | 🔑 绝对刚性居中协议 (No-Wrap Guarantee) |
| `run_self_tests` | Lightweight built-in tests for physics conventions and cache signatures. |
| `resolve_boresch_restraint` | 统一获取 Boresch 参数。来源： |
| `build_parser` | 构造主 parser 并返回，**不** 解析 argv。 |
| `parse_arguments` | Parse the main command line via the shared parser. |
| `run_post_analysis` | Post-processing mode: re-run the analysis stages on an existing output directory. |
| `run_prepare_command` | 简化版预处理命令：生成系统缓存 + 可选 Boresch / DEXP 估算 |
| `run_traditional_mode` | 传统双阶段 λ-REMD：分别计算复合物腿与溶剂腿并汇总结合自由能。 |
| `dispatch_diagnostic_command` | argv[0] 是诊断子命令就执行并返回退出码，否则返回 None。 |
| `main` | CLI entry point of `runabfe.py`; dispatches read-only diagnostic subcommands first, then the main run modes. |

### `abfe_core.py`

| Class | What it is |
|---|---|
| `NumpyEncoder` | 🔑 全局统一 JSON 序列化器（处理 numpy 类型/数组） |
| `BeutlerSoftcoreBuilder` | 传统 Beutler 式软核势构建器 (CustomNonbondedForce + interaction group) |
| `DEXPSurrogatePotential` | LJ-matched、pair-specific 的双指数(DEXP) softcore 替身。 |
| `FinalResultValidationError` | 腿级最终结果未通过统一 schema/sanity gate（P1-12）。 |
| `OrbVacuumContext` | ORB 真空力场计算上下文 (仅用于口袋内力场计算) |
| `OrbBoreschEstimator` | 基于 Orb 口袋力投影与三阶段锚点优化的 Boresch 估算器 |
| `OnlineConvergenceMonitor` | ABFE 在线收敛监控器 (核心物理组件) |
| `ChunkedMBARAnalyzer` | 支持超大 u_kn 矩阵的 MBAR 分析器 |
| `SolventLegRunner` | 自动构建并运行 Ligand-in-Water 解耦腿 |
| `UnitFormatter` | 单位格式化器：内部计算不碰，仅用于 I/O 转换 |
| `GeometricRestraintEstimator` | 基于轨迹几何波动和化学连通性的 Boresch 参数估算器。 |

| Function | What it does |
|---|---|
| `has_orb` | torch + openmmml 是否可用。`HAS_ORB` 的模块级覆盖（monkeypatch）优先。 |
| `has_pymbar` | pymbar 是否可用。`HAS_PYMBAR` 的模块级覆盖（monkeypatch）优先。 |
| `resolve_environment_type` | 把配置键 `system_type` 规范化为环境类型；未声明即 soluble（§7.7 默认关闭）。 |
| `count_lipid_residues` | 按残基名统计疑似脂质残基数量，仅用于交叉检查（§3.1）。 |
| `resolve_membrane_protocol` | 校验环境类型与 membrane.* 组合，返回可直接进 fingerprint/provenance 的协议。 |
| `detect_barostats` | 列出 System 里所有 barostat 的 (force index, 类名)。 |
| `ensure_barostat_for_protocol` | 按协议保证 System 上恰好有一个正确类型的 barostat（§3.2）。 |
| `barostat_fingerprint_payload` | 预平衡 fingerprint 里的 barostat 身份；legacy soluble 协议返回 None。 |
| `validate_charge_transfer_reservoir_correction` | Validate an externally measured co-ion restraint-release correction. |
| `charge_treatment_qualification_payload` | Return the single-source production-qualification payload. |
| `charge_transfer_result_markers` | 未闭合/未验收的 charge-transfer ⟹ 跟着**每份产物**走的禁报标记。 |
| `resolve_charge_treatment` | 校验净电荷处理协议，返回可直接进 fingerprint/provenance 的解析结果。 |
| `co_alchemical_ion_restraint_wall_margin_nm` | 平坦区之外还能走多远才付得起 `margin_kt` 个 kT（nm）。 |
| `minimum_image_displacement_nm` | 三斜盒的 minimum-image 位移（行向量盒矩阵，nm）。 |
| `box_vectors_to_nm_array` | 把 OpenMM Quantity / list-of-Vec3 / 裸数组的周期盒归一成 (3,3) nm 数组。 |
| `unwrap_boresch_anchors_nm` | 把 6 个 Boresch 锚点解缠到同一个周期像，返回 (6,3) 的 [H0,H1,H2,L0,L1,L2]。 |
| `co_alchemical_ion_anchor_atom_index` | 选 restraint 锚点原子：**离配体质心最近的配体重原子**（MEM-00d）。 |
| `co_alchemical_ion_restraint_spec` | MEM-00d 的 restraint 描述（进身份指纹 ⟹ 改形式即作废旧 spec/缓存）。 |
| `validate_co_alchemical_ion_placement` | §13.1：flat-bottom 井是否**构造性地**保证"co-ion ↔ 配体全程 ≥ 1.2 nm"。 |
| `co_alchemical_charge_offset_plan` | 把"哪个粒子在 λ 上怎么变"算成 `{index: (base, scale)}`，并证明总电荷守恒。 |
| `charge_at_lambda` | OpenMM particle-parameter-offset 的电荷模型：`q(λ) = base + λ·scale`。 |
| `build_co_alchemical_ion_identity` | 把"这一次选出来的 co-ion"固化成可落盘、可跨进程核对的身份 spec。 |
| `co_alchemical_ion_identity_fingerprint` | 身份指纹：只吃"变了就必须作废旧缓存"的那些字段。 |
| `verify_co_alchemical_ion_identity` | 按 spec 核对当前 System/拓扑，通过则返回被钉住的 atom_index 列表。 |
| `co_alchemical_ion_cache_identity_payload` | Return the minimal frozen co-ion identity consumed by cache protocols. |
| `co_alchemical_ion_builder_identity_payload` | Recompute the coordinate-free identity of reserved co-ion dummies. |
| `pre_equilibration_frame_interval_ps` | 预平衡 DCD 每帧对应多少 ps。默认值即生产设置（10000 × 2 fs = 20 ps）。 |
| `cross_repeat_precision` | 跨**独立重复**的样本标准差 vs 1 kcal/mol。数据不够就诚实返回 `UNMEASURED`。 |
| `acceptance_thresholds_payload` | §13 全部阈值的可序列化快照，供 provenance 落盘。 |
| `resolve_gromacs_include` | 解析一个 GROMACS `#include` 到真实路径。 |
| `parse_gromacs_topology` | 解析 GROMACS 拓扑，返回**权威**的体系组成。 |
| `normalize_protein_residue_name` | 把 `NTRP` / `CCYS` 这类 N-/C-端变体归一到标准三字母码；不是氨基酸则返回 None。 |
| `molecule_atom_ranges` | 由 `[ molecules ]` 顺序与各 moleculetype 的原子数算出每个分子的原子区间。 |
| `preflight_physical_inputs` | 开跑前把 `.gro`/`.top` 的物理输入过一遍（ATT-24 / GitHub issue #64）。 |
| `classify_system_composition` | 把每个 moleculetype 判定为 protein / lipid / water / ion / ligand。 |
| `gromacs_topology_files` | 按 include 展开顺序返回拓扑树里全部文件的真实路径（去重、深度优先）。 |
| `convert_gromacs_pairs_funct2` | 把 `[ pairs ]` 的 funct 2 改写成 funct 1，写到 `out_dir`，**不改原始输入**。 |
| `gromacs_file_has_funct2_pairs` | **单个文件**自身是否含 `[ pairs ]` funct 2（不跟随 include）。 |
| `gromacs_topology_has_funct2_pairs` | **整棵**拓扑树里是否存在 `[ pairs ]` funct 2（决定要不要走兼容性转换）。 |
| `openmm_compatible_gromacs_top` | 返回 `(可直接交给 OpenMM 的 .top 路径, 转换信息或 None)`。**幂等、按内容缓存。** |
| `load_gromacs_topology_for_openmm` | **唯一**的 GROMACS 拓扑加载入口：需要时先做 funct-2 等价转换，再交给 OpenMM。 |
| `load_amber_topology_for_openmm` | 加载 AMBER 拓扑（`.prmtop`/`.parm7` + 可选 `.inpcrd`/`.rst7`）为 OpenMM 对象。 |
| `detect_forcefield_family_from_top` | 从 GROMACS `.top` 判定力场族（§1.1）：`[ defaults ]` 为主，`#include` 为辅。 |
| `resolve_forcefield_family` | 确定力场族；识别不出即 fail closed，允许显式覆盖但必须留记录（§1.1）。 |
| `resolve_dispersion_protocol` | 校验 LJ/色散路线（§1.3 / B6）。 |
| `resolve_leg_dispersion_implementation` | 给**一条腿**定"炼金 ligand–environment 的长程色散怎么处理"。 |
| `resolve_membrane_quality_gate_mode` | 规范化 §9 质量门模式；未声明即 `enforce`（默认严格）。 |
| `linear_drift_per_ns` | 对时间序列做一次线性拟合，返回每 ns 漂移斜率。 |
| `evaluate_membrane_quality_gate` | 按 §9 + §13.3 判膜质量门。 |
| `run_membrane_quality_gate` | 轨迹 → §9 观测量 → 判定 → 落盘，**唯一实现**（§9 / §6.2）。 |
| `frames_per_chunk` | 一块放多少帧：`budget_bytes // bytes_per_frame`，夹在 [minimum, maximum]。 |
| `system_molecule_grouping` | 按 **System** 求连通分子：`(molecules, sorted_bonds)`。 |
| `prune_topology_bonds_unsupported_by_system` | 删掉 topology 里 **System 完全不认**的键，返回新的 `app.Topology`。 |
| `image_molecules_by_system` | 按 System 的连通性给 `traj` 做整分子回卷，回卷后逐对复查，坏了就 raise。 |
| `assert_starting_state_is_sane` | 量一次势能与最大受力，异常即 raise。**只读**，不改坐标/速度/参数。 |
| `cluster_periodic_coordinate` | 把一维周期坐标按**最大空弧**切开，落到同一个镜像上；保持坐标原点不变。 |
| `assign_lipid_leaflets` | 按头基参考原子相对膜中面的位置把脂质分到上/下叶（§3.3 / §9）。 |
| `verify_membrane_normal_axis` | 从坐标**实测**膜法向，并核对与声明的轴一致（§3.3「蛋白跨膜方向」）。 |
| `validate_membrane_input` | §3.3 膜输入核对：结构一致性 + 来源可追溯性，任一不符即 fail closed。 |
| `membrane_observables_from_trajectory` | 把一条膜轨迹算成 `evaluate_membrane_quality_gate()` 需要的观测量与诊断量。 |
| `print_once` | 同一份日志文件里，同一个 `key` 只打印一次。 |
| `subsample_series_by_autocorrelation` | 对单一状态自身的（约化）能量时间序列估计统计非效率 g，返回近似去相关的帧索引。 |
| `get_optimal_device_settings` | Choose the compute device for the optional ORB/ML path: CUDA when available (TF32 on Ampere+), otherwise CPU. |
| `get_global_device` | Return the resolved global torch device name (`cuda` or `cpu`) for the ML-based helpers. |
| `supports_tf32` | Report whether the resolved torch device supports TF32 (Ampere and newer). |
| `anchor_theta_in_window` | 逐元素：θ ∈ [30°, 150°]（与力常数无关的共线窗口）；单帧选锚点时用 [45°, 135°]。 |
| `circular_std_rad` | 圆标准差 sqrt(-2 ln R)，弧度；绕 ±π 边界安全。 |
| `local_rmsf_nm` | 这组原子**先叠到自己第 0 帧**再算的 RMSF（openfe get_local_rmsf 同义），nm。 |
| `openfe_angle_not_flat` | 逐元素：½K·θ² 和 ½K·(θ−π)² 都 ≥ 10 kT（openfe check_angle_not_flat）。 |
| `openfe_ligand_anchor_pool` | 配体侧锚点池：优先**芳香环**上的重原子（openfe 的做法）。 |
| `ligand_conformer_metrics` | 逐帧算配体构象度量。`xyz_nm` 形状 (n_frames, n_ligand_atoms, 3)。 |
| `ligand_conformer_summary` | 把逐帧度量汇总成可落盘、可跨腿比较的 summary。 |
| `ligand_conformer_fingerprint` | [P0-12b] 配体**起始构象**的指纹，进溶剂腿缓存身份。 |
| `evaluate_cross_leg_conformer_consistency` | [P0-12a] 两条腿的配体构象分布是否重叠；不重叠即不许汇总 ΔG_bind。 |
| `assert_cross_leg_conformer_consistency` | 门：不重叠就 raise。判不了门（`evaluated=False`）不阻断，但会如实记录。 |
| `validate_boresch_attachment_result` | Require a converged, finite A′→A contribution before cache/cycle use. |
| `validate_final_leg_result` | [P1-12] 腿级最终结果的统一 schema/sanity gate。 |
| `combine_binding_free_energy` | 🔑 [ATT-09] 热力学循环闭合的**唯一**实现。 |
| `boresch_dihedral_rad` | 四点二面角，rad，范围 [-π, π]，**标准（IUPAC）符号约定**。 |
| `calculate_boresch_analytical_correction` | 计算 Boresch 解析修正。 |
| `create_ghost_ion_force` | Build the ghost co-ion force used in charged-ligand decharging (scaled charges at a controlled distance). |
| `calculate_constraint_jacobian_correction` | Compatibility shim for the retired constraint-Jacobian correction. |
| `constraint_identity_fingerprint` | Describe the ligand constraint/mass identity used by an ABFE leg. |
| `calc_boresch_from_last_frame` | ✅ 修复 2.3：兼容 Quantity 包裹、Numpy 数组、OpenMM Vec3 列表 |
| `assess_boresch_harmonicity` | Model-free check of the harmonic/Gaussian assumption behind |
| `auto_select_boresch_anchors_rmsf` | Select Boresch anchor atoms from a trajectory by RMSF filtering and geometric criteria. |
| `water_model_parameters_from_topology` | 从已解析的 GROMACS 拓扑里取出水的 O/H 电荷与 O 的 σ/ε。 |
| `openmm_water_model_parameters` | 从 OpenMM 自带的水模型 XML 里取同一组参数，用于与拓扑比对。 |
| `identify_water_model_by_parameters` | 按**实际参数**（O/H 电荷 + O 的 σ/ε + 位点数）识别水模型。 |
| `resolve_water_model_xml` | 从复合物 ``.top`` 的 ``#include`` 里解出水模型，返回 ``(OpenMM XML, 命中的 itp)``。 |
| `solvent_box_edge_nm` | 按 ``gmx editconf -d`` 语义算立方溶剂盒边长：配体最长轴 + 2*padding。 |
| `ensure_owned_system` | 强制获取 System 的 Python 所有权，防止 SWIG GC |
| `sync_all_exclusions` | 生产级排除表同步。 |
| `bake_global_parameter_into_fixed_nonbonded_force` | 把某个 GlobalParameter 在给定端点上的取值烘焙成 `NonbondedForce` 的 |
| `collect_ligand_internal_exclusions` | 收集配体内部 1-2/1-3/1-4 排除对（键 / 角 / 刚性约束 / NB exception / 参考表）。 |
| `create_ligand_internal_force` | 构建配体-配体内部非键力 (Standard LJ + Coulomb) 和 1-4 恢复力。 |
| `create_ligand_internal_coulomb_force` | 配体内部 ≥1-5 普通对的库仑项，显式逐对、**无截断**。返回 CustomBondForce 或 None。 |

### `abfe_pipeline.py`

| Class | What it is |
|---|---|
| `TerminationRequested` | 收到 SIGTERM/SIGINT。用异常而不是 `sys.exit`，好让 `finally` 链跑完。 |
| `NumpyEncoder` | 🔑 支持 numpy 数组/类型的 JSON 编码器 |
| `Stage2OnlineIBSSamplingComplete` | [2026-10-21] 在线 IBS 对照臂：复合物 stage 2 全部窗口采完的**正常结束信号**（不是错误）。 |
| `ABFEPipeline` | ABFE 计算流程管理器 |
| `TraditionalABFEPipeline` | 传统 REMD + 离线 MBAR 双阶段 ABFE 流水线 |

| Function | What it does |
|---|---|
| `boresch_committed_deviation_sigma` | 逐自由度算"已提交平衡值"与"当前坐标实测几何"相差几个 σ。 |
| `graceful_termination` | 把 SIGTERM / SIGINT 变成一次**有记录、会清理**的退出（ATT-23 / issue #142）。 |
| `install_termination_handlers` | 装上 SIGTERM/SIGINT 处理器，返回被替换掉的旧处理器（供还原）。 |
| `guard_run_directory` | 接管 SIGTERM/SIGINT，让既有清理链跑完。 |
| `estimate_stage_trajectory_bytes` | 一个 stage 的 DCD 大概要占多少字节。 |
| `ensure_free_disk_for_stage` | stage 开跑前检查剩余空间；不够就**在烧 GPU 之前**失败（ATT-23 / issue #142）。 |
| `attach_simulation_reporters` | 为任意 Simulation 实例统一挂载轨迹、能量、Checkpoint Reporter |
| `load_checkpoint_with_platform_migration` | 把 checkpoint 载入 ``simulation``，必要时跨 platform 迁移。 |
| `cleanup_temp_files` | 清理损坏的临时文件 (.tmp) |
| `partitioner_default_state_bounds` | 两个分窗器**签名里**的 (min, max) 每窗态数默认值取并集（最宽的合法区间）。 |
| `tail_window_max_states` | 末窗（溢出槽）的**执行层**上限。判据只此一份，别再各写一遍。 |
| `uniform_vanishing_lambda_path` | 等分 λ_vdw 表：λ_i = 1 − i/(N−1)。 |

### `abfe_preoptimizer.py`

| Class | What it is |
|---|---|
| `Stage2RepairController` | Stage-2 的统一控制器：**看状态 → 选一个动作 → 交执行器 → 回来重新判断。** |
| `ABFEPreOptimizer` | ABFE 预采样优化器 - ACES 路径优化版 |
| `DualLambdaPreOptimizer` | 双λ预采样优化器 (全链路 Debug 版) |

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
| `rebuild_window_dependent_allocation` | 按新的 ``window_ranges`` 重建 ``subdomain_allocation`` 里**所有按窗口统计**的字段。 |
| `recompute_vanishing_path_from_cached_pilot` | 从**已落盘的 pilot 测量**离线重算 λ 路径与窗口布局。**不跑任何 MD。** |
| `redistribute_vanishing_lambda_subdomains` | Place the production vanishing lambdas from the measured Fisher metric. |
| `partition_windows_by_thermodynamic_length` | Partition a path by cumulative thermodynamic distance, not state count. |
| `split_window_from_ibs_lse_failure` | Split an LSE-unstable IBS ensemble without changing the lambda grid. |
| `metric_integral_cumulative` | 把 pilot 的 ∫g^power dλ 累积到给定 λ 表上（``power=0.5`` 即热力学长度 ∫√g）。 |
| `partition_windows_by_metric_integral` | 按 ``∫g dλ`` 均衡划分 IBS 窗口（2026-09-24 更正：已接入生产，见 abfe_pipeline 的分窗入口）。 |
| `partition_tail_by_arclength` | 把**尚未采样的那一段**按热力学长度重新划成 few-state IBS 窗口。 |
| `read_sealed_candidates` | 读被统计驳回、**永不续验**的 f_k 候选台账。读不到返回空表。 |
| `seal_refuted_candidate` | 封存一份被驳回的 f_k 候选：**永不续验**。 |
| `relearn_epoch_used` | 这个 (path_version, window) 是否已经用掉了那**唯一一次**替代候选。 |
| `mark_relearn_epoch_consumed` | 记下那唯一一次替代候选已被使用。找不到对应封存记录时补一条。 |
| `frames_growth_headroom` | 把**剩下的补帧配额全花掉**，帧数还能涨几倍。读不出来返回 `None`。 |
| `n_eff_over_g_reachable_by_frames` | **最乐观**假设下，把剩余补帧配额全花掉能不能把 `N_eff/g` 推过门。 |
| `eta_lever_can_reach` | **只改权重剖面**的动作（η 杠杆）有没有可能把 `N_eff/g` 推过门。 |
| `support_failure_is_skew` | 这次自检失败是**支撑/偏斜类**（加帧治不了）还是**样本量类**（加帧对症）。 |
| `support_failure_attribution` | 支撑失败的归因，**四态**。非失败返回 `None`。 |
| `structural_action_history` | 某个窗口在**当前布局**下被施加过几次这个动作，以及每次施加时的验收量。 |
| `structural_action_refused` | 这个**改盘面**的动作对这个窗口该不该再发。`None` = 可以发，否则给不可行理由。 |
| `marginal_gain_stalled` | 加帧还有没有用。返回 `(是否已被证伪, 诊断)`。见上面三个常量的长注释。 |
| `stage_quality_gate_failures` | stage 结果里**哪几道门没过**，逐条带实测值/阈值/科学分类/最差窗口。 |
| `classify_layout_evidence` | 按**当前布局**给逐段窗口证据分类。两个视图构造器共用的唯一实现。 |
| `action_noop_fingerprint` | 「这个窗口当前的盘面」指纹，用来记住某个动作在此盘面上是 **no-op**。 |
| `relearn_epoch_required_steps` | 开一个全新 f_k Epoch 至少要预留多少步：LEARN + burn-in + **首档**验证。 |
| `segment_dirs_for_evidence` | 把证据来源的段名翻成 (输出目录, checkpoint 目录)；基准段返回 (None, None)。 |
| `windows_by_segment` | 把要补采的窗口按**它们证据所在的段**分组：`{段名: {窗口: 新的目标步数}}`。 |
| `lambdas_from_version_record` | 🔑 **落盘的路径版本是 λ 的唯一权威。** |
| `segment_index_of_dir` | `<stage_dir>_<N>` → N；基准段 → 1；不是采样段 → None。 |
| `existing_segment_names` | 盘上已有的采样段目录名（含基准段），按**段号**排序。 |
| `repartition_tail_from_anchor` | **只重分尾段**：anchor 之前的窗口逐字冻结，只有 anchor 起的重新分配。 |
| `record_tail_repartition_version` | 把一次尾段重分登记成**路径版本链事件**。这是 execute 通路的**前置**。 |
| `render_tail_repartition_preview` | 人读的 preview。**先看这个，再决定要不要跑 GPU。** |
| `tail_overflow_exemption_active` | 末窗的「溢出槽豁免」还在不在。 |
| `vanishing_rescue_ranges` | 把一个失败的系综换成若干**更小的重叠子系综**（λ 表一个态都不动）。 |
| `feasible_repair_actions` | 哪些**结构性**修补动作在当前布局下可行。纯计算，零 GPU。 |
| `insert_lambda_in_failed_ibs_window` | 在失败窗口内插 λ，**缩小该窗口的 λ 跨度**；多出来的态由**末窗**吸收。 |
| `insert_thermodynamic_midpoint_from_ibs_lse_failure` | Bridge an irreducible two-state LSE failure with one measured midpoint. |
| `split_window_from_warmup_failure` | Split a failed IBS window without inventing a new thermodynamic state. |
| `insert_lambda_from_overlap_failure` | Insert one state only after a real bidirectional fixed-H overlap failure. |
| `plan_vdw_overlap_repair_targets` | Classify production-time low-ESS windows, without touching any lambda. |
| `canonicalize_window_ranges` | Remove exact duplicates and strictly-contained windows after a batch |
| `finalize_descending_lambda_path` | Shared post-interpolation invariant enforcement for a descending |
| `redistribute_lambda_by_delta_f` | 按累积 \|Δf\|（真实自由能曲线的弧长）重新分布 λ 点，而不是等 λ 间距，也不是 |
| `estimate_f_k_from_pilot_ti` | [IBS_BIAS_PROTOCOL_VERSION warm-start] Estimate a mean-centered f_k seed |
| `pilot_ti_seed_trust_diagnostics` | 评估 `estimate_f_k_from_pilot_ti()` 给出的 pilot TI 种子，对某个具体 |
| `partition_windows_by_delta_f_budget` | 按累积 \|Δf\| 预算切分窗口边界，而不是按 state 数等分（`generate_overlapping_windows` |
| `refine_stage_lambda_path_by_overlap` | 数据驱动地在重叠不足的地方加密 λ 点 —— 用的是这次采样*已经算出来*的 |
| `refine_stage_lambda_path_from_data` | 用该 stage 已经真实采集到的窗口能量数据，重新设计 λ 分布与窗口边界： |
| `pilot_block_running_diagnostics` | 给定某个 pilot 点截至目前采到的 dU/dlambda 样本，算一组"假想现在停 |
| `classify_pilot_point_risk_zone` | 对每个 pilot 点标 "risk" / "easy"，纯事后打标签，不影响任何真实采样。 |
| `pilot_early_stop_pressure_test` | 压力测试：如果 ``point_index`` 这个点在某个 checkpoint 就已经拿到了 |
| `apply_safety_checks_on_disable_warmup` | Safety gate when warmup is disabled: verify context energies and force norms are sane before sampling. |
| `build_aces_probe_system_dual_lambda` | 双λ探针系统构建 (用于预优化). |
| `build_aces_probe_system` | 单λ探针系统构建（内部委托给双λ版本） |
| `compute_2d_metric_grid` | 采集 2D 度量张量场 g_cc, g_vv, g_cv 用于黎曼几何路径规划 |
| `optimize_2d_geodesic_path` | 运行 2D 度量张量场采集 + Dijkstra 测地线寻径 |
| `dijkstra_monotonic_geodesic` | 单调有向图 Dijkstra 寻径 — 在 (λ_coul, λ_vdw) 2D 平面上找最短热力学路径 |

### `ibs_engine.py`

| Class | What it is |
|---|---|
| `Exp019SeedLedger` | Record every derived seed actually requested by a baseline run. |
| `IBSControlPlaneError` | 引擎抛出的**决定**，不是崩溃。所有这类异常必须继承它。 |
| `IBSIncompleteStageCoverageError` | 一个 stage 的预期窗口没有全部加载成功，拒绝在缺口上求解自由能。 |
| `IBSBiasForce` | IBS 偏置力封装 (Group 1) - 数值稳定差分形式 |
| `IBSWarmupConvergenceError` | Structured signal that a window lacks adequate sampled-state coverage. |
| `IBSValidationBudgetIndeterminateError` | 冻结验证预算耗尽，但一直**样本不足**——Δf−ΔF 从来没被求出来过。 |
| `ExistingEnsembleRequiresRescueAudit` | On-disk data for this window was produced under a DIFFERENT sampling |
| `IBSFrozenCalibrationValidationError` | 一份已经用 fixed-H overlap 探针 + bias 校准探针证明过物理正确的冻结 f_k， |
| `IBSSampler` | IBS 采样器：严格通过 CustomCVForce 探针收集各态微扰能。 |
| `IBSWindowManagerDualLambda` | 双λ IBS 采样管理器 (生产级) |
| `IBSWindowManagerShadowCoul` | Shadow-Coulomb IBS 去电荷窗口管理器 (实验性，尚未经物理验证)。 |
| `GlobalMBARAnalyzer` | 严格 IBS-TMBAR 实现 (JCTC 2026 Sec 2.3)。 |
| `REMDManager` | 传统 λ-REMD 引擎：相邻窗口 Metropolis 交换 + 轨迹落盘 |
| `BoreschAttachmentREMDManager` | Hamiltonian REMD over `lambda_boresch_scale`（同温，不是温度 REMD）。 |
| `ShadowBridgeREMDManager` | REMDManager 的最小子类：交换循环 (Metropolis 判据、DCD 落盘、诊断) 完全继承 |
| `TraditionalMBARAnalyzer` | 标准离线 MBAR：读取轨迹 → 重算 u_kn → 求解 ΔG |

| Function | What it does |
|---|---|
| `derive_exp019_seed` | Derive one stable, domain-separated OpenMM/NumPy seed. |
| `estimator_policy_fingerprint` | 把估计量策略压成 16 位十六进制指纹。 |
| `print_once` | 同一份日志文件里，同一个 `key` 只打印一次。 |
| `load_ibs_window_outputs_from_dir` | Load per-window IBS outputs (energies, biases, base terms) from an output directory for analysis or resume. |
| `ibs_lj_tail_lrc_is_applicable` | 🔑 [P2-14] `build_ibs_dual_system` 是否会给该势函数附加解析 LJ 长程尾项修正。 |
| `ibs_lj_tail_lrc_inapplicable_reason` | 不附加修正时的机器可读理由；适用时返回空串。 |
| `pme_self_correction_prefactor_kj` | Return C for the PME self offset -C*lambda^2 in kJ/mol. |
| `pme_self_correction_energy_kj` | Energy added to offline u_kn to remove OpenMM's -C*lambda^2 PME self offset. |
| `pme_offset_charge_square_sum` | Return ``(Σscale², rows)`` for particle charge offsets controlled by one lambda. |
| `pme_offset_charge_square_polynomial` | ``Σq(λ)² = c0 + c1·λ + c2·λ²`` 的三个系数（e²），由 `pme_offset_charge_square_sum` 的 rows 算。 |
| `lambda_endpoint_diagnostics` | Check a lambda path against explicit physical endpoints. |
| `delta_u_distribution_diagnostics` | Summarize adjacent-state Δu distributions for overlap/convergence checks. |
| `ibs_lse_balance_diagnostics` | Evaluate the IBS Log-Sum-Exp fixed-point residual. |
| `synthetic_mbar_u_kn` | Small deterministic two-state synthetic dataset for MBAR smoke tests. |
| `select_co_alchemical_ion_once` | [MEM-00c] **唯一**允许发生 co-ion 选择的入口；返回可落盘的身份 spec。 |
| `add_scalable_boresch_restraint` | 加一条**可扫 λ** 的 Boresch 力（注册全局参数）。 |
| `adjacent_bar_chain` | 相邻 BAR 链：逐边双向 BAR 再相加。`u_kn` 必须是**约化**势，返回 kJ/mol。 |
| `reweighted_fd_ti` | ⟨∂U/∂λ⟩ 重加权有限差分 → 对 λ 梯形积分，返回 (kJ/mol, 逐态 ⟨∂U/∂λ⟩)。 |
| `attachment_bar_ti_gate` | BAR 与 TI 一致性门。返回 ``(是否通过, 容差, 说明)``。 |
| `attachment_split_half_gate` | 前后半程一致性门。返回 ``(是否通过, 容差, 说明)``。 |
| `run_boresch_attachment_leg` | 测 ΔG(A′→A)：把 Boresch 限制从关到开的自由能代价。 |
| `charging_charge_conservation_report` | [§7.2] 逐 λ 电荷账目：总电荷是否恒定、配体/co-ion 是否走在该走的路上。 |
| `configure_charge_transfer_decharging` | [B3] charge-transfer 的 charging Hamiltonian：ligand q→0 与 co-ion 0→q。 |
| `configure_coalchemical_neutral_decharging` | 共炼金反离子策略：反离子与配体同步消电，保持全局严格电中性。 |
| `configure_pme_ligand_charge_offsets` | Configure a PME-preserving Coulomb leg on the native NonbondedForce. |
| `generate_overlapping_windows` | 生成重叠窗口划分 |
| `diagnose_softcore_cv_values` | 打印当前窗口所有软核 CV / Boresch CV 的原始数值，帮助定位异常背景。 |
| `ibs_dual_cvs_per_lambda_state` | 每个 λ 态在 Group-1 `CustomCVForce` 里真正占掉的 CV 个数。 |
| `ibs_dual_max_lambda_states` | 当前（或指定）形态下，单个 IBS ensemble 的 CV 预算允许的最大 λ 态数。 |
| `build_ibs_dual_system` | 构建双λ IBS 采样系统 (终极修复版：彻底剥离 Group 0 的 λ 依赖) |
| `get_pme_alpha_for_system` | 用 OpenMM 自己派生 Ewald alpha 的闭式公式 (1/nm)，直接从静态的 |
| `build_shadow_coul_ibs_system` | 构建 Shadow-Coulomb IBS 去电荷系统：Shadow full charge (λ=1) -> Shadow decharged |
| `build_shadow_bridge_system` | 构建 Shadow-PME Bridge 系统：单个 System 里同时放 4 个探针 CV |
| `repro_fk_tilt` | 复现节奏的「左/右」倾斜（run_all_windows 与测试共用这一份）。 |
| `classify_local_mbar_gate_error` | ``'solved'`` / ``'insufficient_data'`` / ``'unsolvable'`` / ``'input_identity'``。 |
| `new_warmup_budget_ledger` | Create the warmup step-budget ledger that tracks learning, freeze burn-in, and validation steps. |
| `warmup_ledger_total_steps` | Sum all step buckets of a warmup budget ledger. |
| `warmup_ledger_remaining_steps` | 本次还能跑多少步 = max(0, 累计上限 − 已消耗)。 |
| `frozen_candidate_fingerprint` | 当前冻结候选的指纹。验证批次额度绑定它：换了 f_k 可以重建批次记录， |
| `warmup_ledger_bucket_for_mode` | Map a warmup mode name to its ledger bucket key. |
| `base_checkpoint_dir_for` | 从一个**子命名空间**的 checkpoint 目录找回基准 checkpoint 目录。 |
| `inherit_warmup_ledger_across_segments` | 在 checkpoint 子命名空间里开工时，**继承基准目录那一份 warmup 消耗**。 |
| `migrate_warmup_budget_ledger` | 旧 checkpoint 没有账本时，**优先从已保存的运行记录恢复**，恢复不了就标记不完整。 |
| `validation_reachability_verdict` | 冻结验证在**算术上**还有没有可能凑够去相关帧数。 |
| `sealed_candidate_matches` | 新候选是不是**实质上还是被驳回的那一份**（mean-center 后逐态比较）。 |
| `refuted_candidate_identity` | 被驳回候选的**封存身份**：f_k 向量 + 溯源指纹 + 窗口。**三个键名的唯一出处。** |
| `assert_candidate_not_sealed` | 新候选若与**已封存**（被统计驳回）的候选实质相同，立刻按"这份已被驳回"处理。 |
| `repair_policy_cache_class` | 窗口轨迹缓存的等价类。同类之间可以互相复用。 |
| `should_run_path_evolution` | True only for 'path_evolution_v1'; raise for anything unrecognized. |
| `should_run_legacy_repair` | Return True only for the explicit deprecated 'legacy_mutating' policy; |
| `probe_bidirectional_overlap` | Measure overlap from independent unbiased fixed-H trajectories at i and j. |
| `probe_bidirectional_overlap_for_bias_calibration` | Measure the adjacent-state free energy difference under the *exact* |
| `detect_passed_but_asymmetric_overlap_bottleneck` | 识别 fixed-H 全通过、但局部热力学密度严重不均匀的瓶颈边。 |
| `probe_adjacent_path_overlap_bank` | Per-state, resumable replacement for calling ``probe_bidirectional_overlap`` |
| `probe_adjacent_bias_calibration_bank` | Per-state, resumable replacement for the old retry loop around |
| `retired_wet_dry_gate_record` | 生产路径上代替 `endpoint_wet_dry_hysteresis_gate` 的固定退役记录。 |
| `water_oxygen_indices` | 拓扑里所有水氧原子的索引。 |
| `ligand_heavy_atom_indices` | 配体重原子（非氢）索引。空腔判据只用重原子——氢的范德华半径太小， |
| `count_cavity_waters` | 一帧里"侵入配体体积"的水分子数：氧到任一配体重原子的最小像距离 < 半径。 |
| `cavity_occupancy_diagnostics` | 把一条轨迹的逐帧空腔水数压成验收用的结构性指标。 |
| `build_independent_endpoint_manifest` | 独立端点采样库的内容指纹。 |
| `build_wet_cavity_seed_key` | 湿空腔种子搜索的身份。**种子在里面**——换 repeat_seed 必须重新搜索。 |
| `load_wet_cavity_seed_cache` | 命中则返回与 `prepare_wet_cavity_seed` 同形状的结果，否则 None（fail-closed）。 |
| `save_wet_cavity_seed_cache` | 把搜索结论（含负结论）落盘。先写 npz、后写 key，避免命中半成品。 |
| `prepare_wet_cavity_seed` | 在**完全解耦**态上长平衡出一个"湿空腔"起始构型。 |
| `run_independent_endpoint_states` | 为 `state_indices` 里的每一个 λ 态建立**真正独立**的固定-λ 生产轨迹。 |
| `solve_independent_endpoint_states` | 把独立端点轨迹解成 λ 态之间的自由能曲线。 |
| `endpoint_wet_dry_hysteresis_gate` | 湿/干双起点验收门。abfe_core.STAGE2_HYSTERESIS_MAX_SIGMA 的第一个真实执行点。 |
| `combine_ibs_and_independent_endpoint` | 把 IBS 段与独立端点段拼成一个 stage2 结果。 |
| `window_self_support_path` | Path of a window's self-support provenance JSON in the output directory. |
| `window_self_support_check` | 窗口**自己**的支撑够不够 —— 在它刚跑完那一刻就判，不等全部窗口跑完。 |
| `join_lambda_two_sided_support` | 相邻两个窗口对它们**共享的那一个 λ** 各自给出的重要性支撑。 |
| `join_support_path` | Path of a window-pair join-support provenance JSON in the output directory. |
| `decorrelation_provenance` | **同一个去相关计算的输入身份 + 输出**，两个调用点各存一份。 |
| `compare_decorrelation_provenance` | **先比较输入构造**，再看输出差多少。纯函数。 |
| `replay_decorrelation` | 在给定输入上**重放一次**去相关，返回与 provenance 同构的输出。 |
| `recalibrate_f_k_from_production` | 拿**已落盘的生产帧**重解这个窗口的 f_k，供"重置偏置后再采一段"使用。 |
| `heldout_candidate_verdict` | 候选 f_k 的**反事实验收**：在**未参与拟合**的块上，它真的改善了吗？ |
| `cumulative_fk_span_verdict` | 累计 f_k 残差 `C_j` 的 span 判据 —— **全仓唯一实现**。 |
| `cumulative_fk_residual` | **端到端累计 f_k 偏差**（老板规格 v1）。只算，不设门、不改任何执行。 |
| `assert_sampling_gauge_for_fk_residual` | 累计 f_k 残差的口径守卫：**不是 sampling_states 就直接拒绝**（fail-closed）。 |
| `split_half_drift_diagnostics` | 前后半程一致性诊断。只读，不改 `full_result`。 |
| `sigma_inflated_from_split_half` | [P1-19] 用 split-half 实测漂移给 per-window σ 定一个下界。 |
| `solve_stage_integrated` | stage 级 IBS-TMBAR 求解入口（stage2 = vdW）。 |
| `current_max_force_from_context` | 返回当前上下文的全体系最大合力范数，用于生产前安全拦截。 |
| `diagnose_top_force_atoms` | 打印最大受力原子及各 force group 贡献，用于定位高力来源。 |
| `diagnose_force_groups_detailed` | 按唯一 ForceGroup 聚合的受力拆解，避免同组总力被重复打印到每个力对象上。 |
| `print_force_group_details` | 生产级力组详细诊断：打印每个力的类型、组号、粒子/键数、关键全局参数 |
| `diagnose_force_breakdown` | 非侵入式力分解：利用临时系统 + 当前坐标，单独计算 Bond/Angle/Torsion/NB 的受力。 |
| `compute_boresch_attachment_u_kn` | 离线重算每帧的 **U_Boresch(x)**（kJ/mol，λ=1 下的未缩放值）。 |
| `attachment_convergence_diagnostics` | 按验收清单出诊断：交换接受率 / round trip / ⟨U_B⟩ 单调性 / 前后半 / 三口径一致。 |
| `compute_shadow_bridge_u_kn` | 离线重算 Shadow-Bridge 的 u_kn (未除 kT 的势能矩阵，单位 kJ/mol；调用方自己 |
| `run_shadow_bridge_leg` | Shadow-PME Bridge 的完整入口：build_shadow_bridge_system -> ShadowBridgeREMDManager |
| `stage1_estimator_crosschecks` | [v2] 每态都有样本的腿（stage1 decharging / attachment）的四口径规范表。 |
| `stage1_ti_consistency_gate` | BAR vs 重加权 FD-TI 的一致性门。 |

### `free_energy_engine.py`

| Class | What it is |
|---|---|
| `UnsupportedRemdBackendError` | 显式请求 `--remd-backend openmm` 但检查未通过。 |
| `OpenMMVersionInfo` | 一次性解析出的 OpenMM 版本身份。 |
| `RemdCapabilityReport` | 官方 REMD API 的逐项探测结果。 |
| `BackendResolution` | 一次后端选择的完整可审计记录（计划 §4.1 的 `BackendResolution` 契约）。 |
| `SamplingContractError` | 采样请求不满足契约。在创建任何 Context 之前抛出。 |
| `StepPlan` | 把「MD 步数 / 交换间隔 / 保存间隔」翻译成明确的执行计划。 |
| `ThermodynamicStateSpec` | 一个热力学状态：一组全局参数值。 |
| `SamplingRequest` | 一次采样请求（RBFE 计划 §4.1 的 `SamplingRequest` 契约）。 |
| `SamplingArtifacts` | 一次采样的产物（RBFE 计划 §4.1 的 `SamplingArtifacts` 契约）。 |
| `InMemoryWindowSamples` | 独立窗口采样的产物。 |

| Function | What it does |
|---|---|
| `resolve_openmm_version` | 解析**实际导入的** OpenMM 版本。 |
| `probe_official_remd_capability` | 逐项检查官方 REMD 适配器需要的类、方法和构造参数。 |
| `resolve_remd_backend` | 把请求的后端解析成实际使用的后端。 |
| `resolve_and_log_remd_backend` | `resolve_remd_backend` + 一行决议日志。阶段开始前调用一次。 |
| `resolve_step_plan` | 解析步数计划，并校验它**逐步对账**。 |
| `run_sampling` | 按契约执行一次采样，并把结果规整成 `SamplingArtifacts`。 |
| `run_independent_windows` | 按状态表推进 N 个互不交换的窗口，返回逐状态的保存帧。 |

### `abfe_diagnostics.py`

| Class | What it is |
|---|---|
| `Finding` | 一条诊断结论。 |
| `Report` | 诊断结果收集器。渲染成人读文本或 JSON。 |

| Function | What it does |
|---|---|
| `collect_consumed_config_keys` | 返回 {配置键: 来源说明}。 |
| `collect_cli_schema` | 从 `runabfe.build_parser()` 这个**真** parser 上读出每个 dest 的约束。 |
| `validate_config_main` | Entry of `runabfe.py validate-config`: read-only config checks — unknown keys/typos, types and ranges, input paths, effective-parameter sources. |
| `doctor_main` | Entry of `runabfe.py doctor`: read-only environment report — interpreter, dependency versions, OpenMM platforms, GPU, GROMACS, disk space, plugin binaries. |
| `config_template_main` | Entry of `runabfe.py config-template`: print a fill-in configuration template with current defaults and the reference configuration's notes. |

### `stage2_rounds.py`

| Class | What it is |
|---|---|
| `WindowEvidence` | 一轮合并求解之后，单个窗口的证据。全部 kJ/mol。 |
| `SegmentSpec` | 要采的一段。执行层照它开段：中心 f_k 加倾斜，从预平衡末帧、用 `seed_id` 派生的速度种子起跑。 |

| Function | What it does |
|---|---|
| `window_touches_zero` | 窗口是否含 λ_vdw = 0。这类窗口 pilot 锚点最不准（`ibs_engine.repro_fk_tilt` 同一判据）。 |
| `tilt_f_k` | 左/右倾斜：首态 +sign·Δ/2、末态 −sign·Δ/2，中间线性；sign = 0 原样返回。 |
| `shift_last_state` | 末态相对首态上抬 shift_kT（线性），保持均值不变（f 的规范约定是均值居中）。 |
| `pilot_trust_radius_kJ` | 信赖域半径 R = max(floor·kT, n_sigma·σ)。 |
| `project_to_trust_region` | 把逐态累计偏移 (f_k − f_0) 投影回 (a_k − a_0) ± R，保持 f 的均值不变。 |
| `jackknife_sigma` | 留一段 jackknife：σ² = (n−1)/n · Σ(x_i − x̄)²。 |
| `starved_pattern` | 缺帧态在第一轮三段里的 ESS 模式；没缺帧或没有三段数据返回 None。 |
| `first_round_specs` | 第一轮：复合物腿每窗三段（中 0 / 左 +1 / 右 −1），溶剂腿每窗只中段（设计 §3.1.2）。 |
| `classify_window` | 逐窗标签（设计 §3.4 / §12.10）。返回 (标签, 不满足的条件列表)。 |
| `sigma_window_kJ` | σ_window = max(σ_MBAR, σ_jk, split-half 膨胀值)（设计 §3.6）；缺的项不参与。 |
| `plan_next_round` | 控制器唯一的决策：第 `completed_round` 轮之后，每窗最多补一段（设计 §3.3）。 |

### `stage2_rounds_evidence.py`

| Function | What it does |
|---|---|
| `solve_window` | 一次多段合并求解。能量形状一律 (K, N_s)，单位 kJ/mol。 |
| `per_segment_state_ess` | 每段对每个态贡献的有效样本：(Σ_{n∈s} w_nk)² / Σ_{n∈s} w_nk²。 |
| `adjacent_overlap` | 相邻态重叠 Σ_n min(w_{k,n}, w_{k+1,n})（0..1）。**只记录，不参与决策**（设计 §3.3）。 |
| `window_evidence_numbers` | 一个窗口的全部证据数（不含 σ_MBAR 的去相关版本、不含锚点 —— 那两样由调用方补）。 |

### `stage2_online_ibs.py`

| Class | What it is |
|---|---|
| `OnlineTAWeights` | 原文 TA 估计量驱动的在线权重。只依赖 numpy。 |

| Function | What it does |
|---|---|
| `parse_online_ibs_config` | 把 config 里的 `stage2_online_ibs` 规范化：窗口键转 int、步数转 int。 |
| `solve_per_frame_generators` | 逐帧生成器的 MBAR（TMBAR，SI Eq. 17–21）。能量形状 (K, N)，fk (N, K)，单位 kJ/mol。 |
| `end_state_conditional_probability` | SI Eq. 44 的逐帧条件概率 p_θk(x)（只作诊断：看 mode collapse）。返回 (N, K)。 |

### `step_guard.py`

| Function | What it does |
|---|---|
| `finite_state_check` | 读一次 State，回答"这个 Context 现在是不是还是有限的"。 |
| `guarded_step` | 跑 ``n_steps`` 步，把 OpenMM 抛的异常换成带上下文的 ``RuntimeError``。 |
| `step_with_chunk_rollback` | 分段跑 ``total_steps`` 步，只回退炸掉的那一小段。 |
| `guarded_minimize` | 能量最小化的统一出口：抛异常要有上下文，"没抛但已经烂了"也要抓出来。 |
| `guarded_set_parameter` | 写全局参数。名字不存在时 OpenMM 抛的异常不带调用现场，这里补上。 |
| `guarded_get_parameter` | 读全局参数，读不到时说清是哪个名字、谁在读。 |
| `require_parameters` | **主动核对**一批全局参数确实都在 —— 这一类失败接不住，只能查。 |
| `guarded_deserialize` | ``XmlSerializer.deserialize`` 的出口：缓存被截断/写坏时说清是哪个缓存。 |
| `guarded_platform` | 取 Platform。名字拼错、或这个 OpenMM build 根本没编该平台时给人话。 |
| `guarded_context` | 建 Context/Simulation 的出口，专治"显存不够"被报成别的东西。 |

### `lambda_path_versions.py`

| Function | What it does |
|---|---|
| `state_id` | 状态的稳定身份。 |
| `build_states` | Zip the Coulomb and vdW λ lists into the canonical state-list records. |
| `content_sha256` | Deterministic content hash of a state list plus window ranges (part of the cache identity). |
| `event_id` | 插点事件的确定性 ID —— 幂等的依据。 |
| `versions_dir` | Path of the λ-path version directory inside a checkpoint directory. |
| `version_path` | Path of one numbered λ-path version file. |
| `pointer_path` | Path of the current-version pointer file inside a checkpoint directory. |
| `load_version` | Load and validate one numbered λ-path version record; `None` if absent. |
| `existing_versions` | List the existing λ-path version numbers in a checkpoint directory. |
| `load_current` | 读当前有效版本。指针缺失/损坏一律返回 None（当作没有路径记录）。 |
| `init_version` | 建立 v1（幂等）。已有当前版本时原样返回，**不覆盖**。 |
| `append_version` | 在当前版本之上追加一个新版本（按 event_id 幂等）。 |
| `changed_windows` | 哪些窗口可以复用、哪些必须重来。 |
| `history` | 从当前版本沿 parent_version 回溯到根，按时间正序返回。 |
| `count_events` | 当前路径链上某类事件发生过几次（跨 resume 累计）。 |
| `resolve_path` | 把"刚预优化出来的路径"换成"当前有效路径"，供流水线直接使用。 |

### `multi_segment_analysis.py`

| Class | What it is |
|---|---|
| `MultiSegmentInputError` | 输入本身不自洽（形状/规范/身份/账本）。**绝不允许降级**。 |
| `MultiSegmentSolveError` | 数值求解失败（不收敛、奇异、pymbar 抛错）。允许降级成各段独立分析。 |

| Function | What it does |
|---|---|
| `mixture_energy` | 某组冻结 f_k 定义的 IBS 混合系综能量，可对**任意**帧求值。 |
| `build_cross_bias` | 拼帧 + 补交叉能量。返回 ``(cross_bias (S,N), source_id (N,))``。 |
| `collapse_segments` | 在**给定的这批帧**上自洽塌缩，并给出真正的多采样态 σ。 |
| `assert_collapse_matches_multistate` | 两条路径的**全部**目标态间 ΔF 必须一致。差异超限即报错，不静默采用。 |
| `merged_coverage_diagnostics` | 合并采样分布的覆盖度/占据。 |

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
| `NeuralPathConfigError` | 神经路径配置违反协议时抛出。 |
| `NeuralPathIntegrityError` | 模型、原子选择等外部文件与声明哈希不一致时抛出。 |
| `NeuralPathFrameError` | 一帧 target/bias/base 账本无法原子提交时抛出。 |
| `TorchForceDeploymentError` | 独立 TorchForce 构建、序列化或 Context 验证失败时抛出。 |
| `NeuralBasisSupportDomain` | 固定局部区域的几何支持域阈值（全部旋转/平移不变）。 |
| `NeuralBasisModelSpec` | 一个冻结神经基势的最小、可追溯规格。 |
| `NeuralBasisTaskManifest` | WP-4 单任务基势的训练身份、元素覆盖与范围声明。 |
| `OuterLambdaController` | 协议 v1 的外层 λ 控制器。 |
| `AnalyticBasisEvaluation` | 解析 mock 基势在一帧坐标上的能量和守恒力。 |
| `HarmonicDistanceBasis` | 两个固定原子间的平移/旋转不变谐波 mock 基势。 |
| `ExistingOpenMMMLBasisEvaluation` | 现有 MACE/ORB 局部分解器的一帧能量和映射回全坐标的力。 |
| `ExistingOrbMaceBasisAdapter` | 直接复用项目现有 ``Orbv3DEXPFittingPipeline`` 的薄适配器。 |
| `MaceDecompositionPythonComputation` | 单模型三次前向的 MACE 局部分解 PythonForce callback。 |
| `MaceDecompositionBasisPythonComputation` | 返回未乘外层系数的中心化 MACE basis，供多个 IBS 状态共享。 |
| `OuterLambdaIBSBiasForce` | 与现有 IBSBiasForce API 兼容的独立共享-basis 偏置力。 |
| `OuterLambdaResidualBiasForce` | DEC-052 / EXP-013 design (3): the exact residual `dV = V_* - V_0`. |
| `IBSEnergyFrame` | 一帧完整且已通过同步 finite gate 的 IBS 能量账本。 |
| `IBSEnergyLedger` | target/bias/base 的原子追加账本。 |
| `IBSSamplerNeuralPathAdapter` | 在不改 ``ibs_engine.py`` 的情况下扩展现有 IBSSampler 能量收集。 |
| `OpenMMPathEvaluation` | 独立 OpenMM Context 对一个外层路径 Force 的能量/力评价结果。 |

| Function | What it does |
|---|---|
| `stable_payload_sha256` | 返回与映射插入顺序无关的规范 JSON SHA-256。 |
| `sha256_file` | 流式计算文件 SHA-256，不依据文件名或 mtime 判断模型身份。 |
| `build_mace_decomposition_python_force` | 构建可直接加入 OpenMM System 的每步 MACE 外层 λ PythonForce。 |
| `build_mace_decomposition_basis_python_force` | 构建一次评价、由全部 IBS λ 状态共享的中心化 MACE basis Force。 |
| `evaluate_outer_lambda_force_group_states` | 在同一 Context 查询所有 λ 的路径 Force-group 能量并恢复原参数。 |
| `run_mace_decomposition_nvt` | 在 base System 深拷贝中运行真实 MACE 路径 NVT，不修改调用方 System。 |
| `run_mace_decomposition_nvt_smoke` | 兼容旧调用的快速连通性包装；正式验收使用通用 NVT 执行器。 |
| `run_mace_decomposition_mts_arm` | 运行 EXP-009 单个 BAOAB-rRESPA MTS ratio，固定 MACE 为慢力。 |
| `assess_mace_mts_matrix` | 以 N=1 为参考执行 EXP-009 的 N=1/2/4 分布和性能硬门。 |
| `assess_mace_nvt_qualification` | 对冻结阈值下的 MACE NVT run 执行 WP-4 qualification 判定。 |
| `compose_ibs_energy_frame` | 按一次同步 hard gate 形成不可分割的一帧 IBS 账本。 |
| `summarize_finite_series` | 生成实验日志需要的 count/mean/std/P95/max_abs 摘要。 |
| `build_torchforce_from_spec` | 从已验证规格构建冻结 TorchForce，不改变任何生产 System。 |
| `build_openmm_outer_lambda_force` | 把 M 个独立 basis Force 组合成一个外层 λ ``CustomCVForce``。 |
| `build_torchforce_outer_lambda_force` | 从控制器冻结模型规格构建一个独立的外层 λ TorchForce 组合。 |
| `serialize_openmm_force` | 独立验证 Force 是否可 XML 序列化；失败时给出明确异常。 |
| `deserialize_openmm_force` | 从 XML 可靠重建独立 Force。 |
| `evaluate_openmm_outer_lambda_force` | 在一次性独立 Context 中评价路径能量和力。 |
| `benchmark_existing_orb_mace_basis` | 用项目已有 MACE/ORB pipeline 批量标注并组合外层 λ，不改生产 System。 |
| `benchmark_torchforce_outer_lambda` | 在持久 Context 中批量评价每个 λ，生成 WP-3 性能/稳定性报告。 |
| `run_torchforce_nvt_smoke` | 运行只含神经路径 Force 的独立短 NVT 稳定性 smoke test。 |
| `qualify_wp4_basis` | 合并 WP-4 静态身份、代表性轨迹和短 NVT，输出 fail-closed 准入报告。 |
| `importance_effective_sample_size` | 从未归一化 log importance weights 稳定计算绝对 ESS 与 ESS ratio。 |
| `count_discrete_transitions` | 统计相邻去抖后离散慢状态的转换次数。 |
| `integrated_autocorrelation_time` | 使用初始正序列截断估计积分自相关时间与统计低效因子。 |
| `analyze_wp5_arm` | 把一组 WP-5 原始指标规范化为可比较报告。 |
| `compare_wp5_arms` | 比较 baseline / lambda_relayout / neural_path 三组并执行晋级门。 |
| `compare_wp5_replicates` | 汇总配对独立重复并执行 WP-5/production 三臂晋级门。 |
| `resolve_existing_model_artifact` | 解析现有 MACE/ORB 权重的实际本地文件；ORB auto 会走其官方缓存器。 |
| `periodic_dihedral_degrees` | 计算四原子周期二面角，返回 ``[-180, 180)`` 度。 |
| `classify_torsion_basin` | 按预注册三盆定义分类 trans/gauche-/gauche+。 |
| `analyze_periodic_torsion_series` | 汇总周期 torsion 分布，并用 core hysteresis 统计盆间转换。 |
| `discover_ligand_rotatable_torsions` | 从键图发现非环、非末端的 ligand 重原子中央键及确定性 torsion。 |
| `discover_pocket_sidechain_chi1_torsions` | 按 ligand 距离发现口袋残基，并用稳定原子名定义标准 chi1。 |
| `screen_periodic_torsion_candidates` | 对候选 torsion 计算周期 IAT；只排序，不自动宣称 production CV。 |
| `screen_ligand_hydration_coordination` | 筛选 ligand 第一水合壳层；结果是候选描述符，不是已冻结的生产 CV。 |
| `compare_slow_variable_screens` | 按 stable_id 对齐独立种子；至少三条轨迹才允许自动给出资格结论。 |
| `select_wp0_difficult_window` | 从已完成 Stage-2 诊断中按最低最终 ESS ratio 选择困难窗口。 |
| `build_wp0_selection_report` | 生成冻结困难窗口与首个 torsion 慢变量的 WP-0 报告。 |
| `prepare_existing_model_node_config` | 从现有 DEXP meta 生成节点所需的固定选择和独立配置文件。 |
| `load_neural_path_config` | 从 JSON 或 YAML 文件加载控制器。 |
| `main` | 独立 CLI 入口；返回 shell exit code，不调用任何 ABFE 主程序。 |

### `stage2_ab_report.py`

| Function | What it does |
|---|---|
| `manifest_for` | 拿这个 run 的对比清单。`refresh=True` 时重新生成一份并落盘。 |
| `render_path_evolution` | λ 路径演化：每个版本的态数 / 逐窗 K / 失败窗跨度 / 插了哪个 λ。 |
| `render_segment_matrix` | 逐窗 × 逐段的主验收量。**段号不是新旧的代理**，空行就是空段。 |
| `render_actions` | Render the controller's autonomous-history actions for the stage-2 report. |
| `render_run` | Render one run's stage-2 report block (identity, path result, cost) from the run manifest. |
| `window_signature` | 窗口的**内容身份** = 它装的那串 λ（量化到 1e-9）。 |
| `render_ab_windows` | 逐窗主验收量，按 **λ 签名**对齐，并显示 `verdict_source` 与 `n_decorr`。 |
| `render_ab` | A/B：先判身份可比性，再比验收量与代价。 |
| `main` | CLI entry: `python stage2_ab_report.py <run_dir> …` — per-run stage-2 report and two-run A/B comparison. |

### `runrbfe.py`

| Function | What it does |
|---|---|
| `load_edge_spec` | 从 JSON 加载 EdgeSpec。字段缺失／未知一律 fail-closed。 |
| `load_leg_result` | 从 JSON 加载一条腿的结果。**字段缺失／未知一律 fail-closed**，与 |
| `cmd_validate` | `runrbfe.py validate`: load and check an edge specification without starting any simulation. |
| `cmd_combine` | 用已有的两腿结果算 ΔΔG。R0 阶段主要用来验证符号与误差传播。 |
| `cmd_map` | R1a：算出 A→B 原子映射并落盘，供人工审计。 |
| `cmd_template` | `runrbfe.py template`: print a fill-in edge-specification template. |
| `build_parser` | Build the argparse parser of `runrbfe.py`. |
| `main` | CLI entry point of `runrbfe.py`. |

### `rbfe_core.py`

| Class | What it is |
|---|---|
| `RBFEValidationError` | 输入未通过 R0 验证。在创建任何生产 Context 之前抛出。 |
| `RBFEUnsupportedTransformationError` | 变换类型落在首版范围之外（计划 §2）。 |
| `LigandEndpoint` | 一个配体端点（A 或 B）的完整化学身份（计划 §5.1）。 |
| `EnvironmentSpec` | 受体／环境身份（计划 §5.1）。 |
| `ProtocolSpec` | 采样与系综协议（计划 §2：显式配置，不沿用 ABFE 的隐藏默认值）。 |
| `EdgeSpec` | 一条 A→B 边的完整输入（计划 §5.1）。 |
| `ValidationReport` | `validate_edge` 的结果。`errors` 非空即拒绝。 |
| `LegResult` | 一条腿的结果（计划 §4.1 的 `LegResult` 契约）。 |
| `EdgeResult` | 一条边的汇总结果（计划 §4.1 的 `EdgeResult` 契约）。 |
| `RBFEMappingError` | 原子映射无法在**确定性**下完成时抛出。 |
| `AtomNode` | 图里的一个原子。 |
| `MolecularGraph` | 一个配体分子的键图。**只含配体原子**，不含受体和溶剂。 |
| `Fragment` | 一个片段：切键之后的一个连通块。 |
| `FragmentDecomposition` | M2 的产物：片段集合 + 片段之间的连接图。 |
| `AtomMapping` | 冻结的分子级 A→B 映射（计划 §5.2）。 |
| `RBFEHybridBuildError` | hybrid 体系无法在**可证明正确**的前提下构建时抛出。 |
| `HybridTopologyLayout` | hybrid 体系的原子布局（计划 §5.2 的第四套索引）。 |
| `HybridLambdaSchedule` | λ 路径。计划 §2 要求 **λ 协议显式配置，不沿用隐藏默认值**——所以这个对象 |
| `HybridSystemBundle` | `build_hybrid_system` 的产物：System + 布局 + λ 表 + 可审计的溯源。 |

| Function | What it does |
|---|---|
| `validate_edge` | R0 验证：把首版范围外的输入在**创建任何 Context 之前**拒掉（计划 §2）。 |
| `convert_energy` | kJ/mol <-> kcal/mol。 |
| `combine_rbfe` | 两腿 -> ΔΔG（计划 §3 的符号约定 + §7 的误差传播）。 |
| `is_fragmentation_bond` | 这条键能不能作为片段切点：**非环、重原子—重原子、两端都不是末端**。 |
| `decompose_into_fragments` | M2：在非环可旋转键处切开，得到片段集合与片段连接图。 |
| `map_atoms` | M3-M5：从两个配体的键图算出冻结的 A→B 原子映射。 |
| `validate_mapping` | M6：一一对应、索引范围、化学一致性、核心连通性、环与元素变化。 |
| `build_hybrid_layout` | 确定 hybrid 体系的原子布局，并把所有前置条件查干净。 |
| `build_hybrid_system` | R1b：由 A、B 两个体系 + 冻结映射构建 hybrid System。 |
| `verify_hybrid_endpoints` | 计划 §5.3：「验证 λ 端点的物理相互作用恢复」。 |
| `verify_hybrid_forces_finite_difference` | 计划 §8 的 R1 验收：**有限差分力与解析力一致**。 |
| `hybrid_charge_ledger` | 计划 §5.3：「**核对每个 λ 的有效总电荷**。即使 A、B 净电荷相同，也不能因 |
| `compute_hybrid_u_kn` | 在**真实 hybrid Hamiltonian** 上求约化能量矩阵 u_kn。 |
| `analyze_leg` | R2：由样本算出这条腿的 ΔG(A→B)。返回 `(LegResult, 诊断字典)`。 |
| `prepare_edge` | 从 `EdgeSpec` 的输入路径建出两个端点体系并冻结映射。**尚未实现。** |
| `build_hybrid_leg` | 按 `PreparedEdge` 建一条腿的 hybrid 体系。**这一层还没有**。 |

### `rbfe_pipeline.py`

| Class | What it is |
|---|---|
| `RBFEPipelineError` | 编排层的 fail-closed 错误。 |
| `RBFEResumeError` | 续跑／复用身份不匹配。**宁可重跑，也不混用两次不同协议的样本。** |
| `RunLayout` | 一次重复的目录布局（计划 §7）。 |
| `RepeatAggregate` | 多次独立重复的聚合（计划 §7：汇总保留重复间方差）。 |
| `NetworkEdge` | 网络里的一条有向边 A→B 及其 ΔΔG。 |
| `CycleClosure` | 一个闭合环的闭合残差。 |
| `AbsoluteAnchor` | 把 RBFE 的相对值钉到绝对标度上的锚点（计划 §7）。 |

| Function | What it does |
|---|---|
| `edge_identity` | 一条边的**身份**——两次运行只要这里不同，产物就不可互换。 |
| `edge_fingerprint` | Content hash of an edge identity (cache key for a whole RBFE edge). |
| `leg_identity` | 一条腿的采样身份 = 边身份 + 相 + 随机源 + 实际后端。 |
| `leg_fingerprint` | Content hash of one leg's identity (cache key for leg-level artifacts). |
| `prepare_run_directory` | 建立一次重复的运行目录并写下 manifest。 |
| `assert_reusable` | 已有运行目录能否复用。不匹配就抛 `RBFEResumeError`。 |
| `run_leg` | 跑一条腿。**R1/R2 未实现，这里会抛 NotImplementedError。** |
| `combine_legs` | 两腿 -> ΔΔG，并（给了 layout 时）落盘。 |
| `aggregate_repeats` | 聚合独立重复。 |
| `analyze_network` | 网络连通性 + 闭合环检查（计划 §7）。 |
| `absolute_from_anchor` | 由一个绝对锚点推出网络中其它配体的绝对 ΔG_bind。 |

The offline test suite (`./tests/run_offline_tests.sh`) pins the behavior these
modules document: run it with no arguments for everything except the GPU-marked
tests, or pass a single file to run one module's tests. Passing tests establish
software contracts; they do not validate a new scientific result.
