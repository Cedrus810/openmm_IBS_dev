#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OpenMM ABFE 计算核心流程管理器 (v4.0 - 生产级重构)
职责：
1. 物理预平衡 (10 ns NPT → NVT) 与轨迹保存
2. ACES 路径预优化 (单λ / 双λ 路由)
3. IBS 生产采样与全局 MBAR 分析
4. Boresch 解析修正与最终结果聚合
设计原则：
- 严格控制职责边界，不混入底层力场构建逻辑
- 统一日志、错误处理与状态管理
- 与 ibs_engine.py / abfe_preoptimizer.py 保持接口兼容
"""

import openmm
from openmm import app, unit, XmlSerializer
import gc
import numpy as np
import re
import os
import glob
import json
import contextlib
import shutil
import multiprocessing as mp
import time
import logging
import builtins
import hashlib
import platform
import socket
import sys
import math
import atexit
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple, Optional

# 项目内部模块依赖
from abfe_preoptimizer import (
    ABFEPreOptimizer,
    DualLambdaPreOptimizer,
    recompute_vanishing_path_from_cached_pilot,
    segment_index_of_dir,
)
from abfe_preoptimizer import build_aces_probe_system, build_aces_probe_system_dual_lambda
from abfe_preoptimizer import refine_stage_lambda_path_from_data
from abfe_preoptimizer import (
    refine_stage_lambda_path_by_overlap,
    split_window_from_warmup_failure,
    insert_lambda_from_overlap_failure,
    plan_vdw_overlap_repair_targets,
    canonicalize_window_ranges,
    split_window_from_ibs_lse_failure,
    feasible_repair_actions,
    vanishing_rescue_ranges,
    tail_overflow_exemption_active,
    Stage2RepairController,
    insert_thermodynamic_midpoint_from_ibs_lse_failure,
    redistribute_vanishing_lambda_subdomains,
    vanishing_subdomain_ranges_from_lambdas,
    human_vanishing_initial_lambdas,
    quadratic_vanishing_base_lambdas,
    validate_vanishing_lambda_path_invariants,
    blended_metric_vanishing_lambdas,
    VANISHING_FINAL_STATE_COUNT,
    validate_single_shared_boundary_ranges,
    VANISHING_FIRST_ENSEMBLE_TARGET_INTERVALS,
    THERMODYNAMIC_PATH_PROTOCOL_VERSION,
)
from ibs_engine import (
    IBSWindowManagerDualLambda,
    IBSWindowManagerShadowCoul,
    GlobalMBARAnalyzer,
    solve_stage_integrated,
    REMDManager,
    TraditionalMBARAnalyzer,
    generate_overlapping_windows,
    lambda_endpoint_diagnostics,
    run_shadow_bridge_leg,
    run_boresch_attachment_leg,
    DEFAULT_BORESCH_ATTACHMENT_LAMBDAS,
    WCA_ACCOUNTING_VERSION,
    IBS_BIAS_PROTOCOL_VERSION,
    # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 无防护壳物理目标支撑度硬门的
    # 阈值与协议版本；求解器侧的定义见 ibs_engine.py 同名常量的长注释。
    TARGET_SUPPORT_GATE_PROTOCOL_VERSION,
    TARGET_SUPPORT_MIN_ABSOLUTE_ESS,
    TARGET_SUPPORT_MAX_TOP1PCT_WEIGHT,
    # [INDEPENDENT_ENDPOINT_PROTOCOL_VERSION=1] 端点态独立固定-λ 生产采样。
    INDEPENDENT_ENDPOINT_PROTOCOL_VERSION,
    # [LIGAND_COM_RESTRAINT_PROTOCOL_VERSION=2] Group 5 配体 COM 限制力已移除。
    LIGAND_COM_RESTRAINT_PROTOCOL_VERSION,
    TRADITIONAL_LJ_LRC_PROTOCOL_VERSION,
    VDW_NONBONDED_PROTOCOL_VERSION,
    FROZEN_VALIDATION_LADDER_SCHEDULE_STEPS,
    IBSWarmupConvergenceError,
    IBSFrozenCalibrationValidationError,
    probe_bidirectional_overlap,
    probe_bidirectional_overlap_for_bias_calibration,
    _resolve_periodic_box_vectors,
    _build_platform_properties,
    _system_has_global_parameter,
    _atomic_write_json,
    _invalidate_production_window_checkpoint,
    _load_validated_window_data_triplet,
    load_ibs_window_outputs_from_dir,
    _stage_window_sampling_identity,
    PRODUCTION_SEGMENT_PROTOCOL_VERSION,
    _load_validated_joint_score_ledgers,
    _assert_expected_windows_all_loaded,
    IBSControlPlaneError,
    IBSIncompleteStageCoverageError,
    _compute_ligand_net_charge,
    ibs_lj_tail_lrc_is_applicable,
    ibs_lj_tail_lrc_inapplicable_reason,
    # [MEM-00c] co-ion 身份：唯一的选择入口（此外任何地方都不许再选）。
    select_co_alchemical_ion_once,
    # [P0-REMD-CUDA] 显存读数唯一实现（走 nvidia-smi 子进程，绝不在本进程初始化 CUDA）。
    _gpu_memory_mib,
    # [Stage2 handoff] charge-transfer 配体的 vanishing 输入需要先走一遍
    # charging 配置（复用同一个生产入口，不重新发明）。
    configure_pme_ligand_charge_offsets,
    Exp019SeedLedger,
    EXP019_SEED_WIRING_PROTOCOL_VERSION,
    IBS_RESIDUAL_SAMPLING_PROTOCOL_VERSION,
)
from step_guard import guarded_step
from abfe_core import (
    frames_per_chunk,
    calculate_boresch_analytical_correction,
    constraint_identity_fingerprint,
    minimum_image_displacement_nm,
    ACESoftcorePotential,
    BeutlerSoftcoreBuilder,
    DEXPSurrogatePotential,
    UnitFormatter,
    TwoDimensionalLambdaPathPlanner,
    THERMODYNAMIC_CYCLE_DOC,
    combine_binding_free_energy,  # [ATT-09] 热力学循环闭合的唯一实现
    # [P1-12] final-result 统一 schema/sanity gate：cache 早退复用前必须过这道门。
    validate_final_leg_result,
    validate_boresch_attachment_result,
    FinalResultValidationError,
    # [2026-09-15] 精度只由**跨独立重复**的样本 SD 判定，唯一实现在 abfe_core。
    # 单次 run 结构上只有一个重复 ⟹ 恒为 UNMEASURED（不是达标也不是不达标）。
    cross_repeat_precision,
    PRECISION_UNMEASURED,
    PRECISION_MEETS,
    MIN_INDEPENDENT_REPEATS,
    # 膜体系协议（memtodolist §3.1/§3.2，B1）。默认 soluble，行为与改动前一致。
    # 注意：这里的 soluble/membrane 是**环境类型**，与本文件里既有的
    # `system_type="complex"|"solvent"`（腿身份）是两个互不相干的轴。
    ENVIRONMENT_TYPE_MEMBRANE,
    DISPERSION_PROTOCOL_LEGACY_UNIFORM_LRC,
    resolve_dispersion_protocol,
    # [P0-12a] 配体构象诊断（§3.0 末条）：度量与汇总的唯一实现在 abfe_core，
    # 本层只负责把 replica 轨迹切出来喂给它。
    ligand_conformer_metrics,
    ligand_conformer_summary,
    LIGAND_INTERNAL_POLAR_MIN_BOND_SEPARATION,
    CO_ALCHEMICAL_ION_ANCHOR_MIN_MASS_AMU,
    CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER,
    LIGAND_NET_CHARGE_INTEGER_TOLERANCE_E,
    # §9 质量门：提取 + 判定 + 落盘的接线只有 `run_membrane_quality_gate` 一份，
    # 本文件不再直接调 `membrane_observables_from_trajectory` /
    # `evaluate_membrane_quality_gate`（那会变成第二套判据，见 §0.5.7 的教训）。
    run_membrane_quality_gate,
    MEMBRANE_QUALITY_GATE_MODE_ADVISORY,
    resolve_membrane_quality_gate_mode,
    # 预平衡轨迹时间轴：写轨迹的 reporter/integrator 与判 §9 的一侧共用这两个数。
    PRE_EQUILIBRATION_TRAJ_INTERVAL_STEPS,
    PRE_EQUILIBRATION_TIMESTEP_PS,
    pre_equilibration_frame_interval_ps,
    # 预平衡 block 收敛早停（PLAN 2026-08-26）。
    PRE_EQUILIBRATION_CONVERGENCE_MIN_STEPS,
    PRE_EQUILIBRATION_CONVERGENCE_BLOCK_STEPS,
    PRE_EQUILIBRATION_CONVERGENCE_STABLE_BLOCKS_REQUIRED,
    PRE_EQUILIBRATION_CONVERGENCE_TEMP_DRIFT_TOL_K,
    PRE_EQUILIBRATION_CONVERGENCE_VOLUME_DRIFT_TOL_PERCENT,
    PRE_EQUILIBRATION_CONVERGENCE_DENSITY_DRIFT_TOL_PERCENT,
    PRE_EQUILIBRATION_CONVERGENCE_PE_DRIFT_TOL_KJ_PER_MOL_PER_ATOM,
    PRE_EQUILIBRATION_CONVERGENCE_RMSD_DRIFT_TOL_NM,
    PRE_EQUILIBRATION_CONVERGENCE_POSE_DRIFT_TOL_NM,
    PRE_EQUILIBRATION_LIGAND_POSE_ESCAPE_TOL_NM,
    # 起始态体检（PE / max|F|）唯一实现；attachment 腿共用它。
    assert_starting_state_is_sane,
    # 整分子周期回卷：连通性只信 System，不信 topology 的键（唯一实现）。
    image_molecules_by_system,
    load_gromacs_topology_for_openmm,
    barostat_fingerprint_payload,
    ensure_barostat_for_protocol,
    resolve_membrane_protocol,
    # [MEM-00c] 只读核对冻结的 co-ion 身份（唯一实现，不在 pipeline 里另写一份）。
    verify_co_alchemical_ion_identity,
    co_alchemical_ion_cache_identity_payload,
    # [Stage2 handoff，2026-08-11] 把某个 GlobalParameter 在给定端点上的取值
    # 固化成静态 NonbondedForce 参数并彻底删除该参数——charge-transfer 配体的
    # charging→vanishing 交接就是靠它，不是靠"调用方记得设 λ=0"。
    bake_global_parameter_into_fixed_nonbonded_force,
    ensure_owned_system,
    CHARGE_TRANSFER_VANISHING_HANDOFF_PROTOCOL_VERSION,
    charge_treatment_qualification_payload,
    charge_transfer_result_markers,
    validate_charge_transfer_reservoir_correction,
)
import warnings

# [P0-01, 2026-08-30] v2 → v4：v2 会把配体内部普通 L–L 对补成显式 exception 来
# "冻结"内部库仑；但 OpenMM 的 exception 不走普通非键的 cutoff/PME 处理，这会
# 改写 λ=1 物理端点（tests/test_pme_decharge_endpoint_equivalence.py 实测复现）。
# v4 撤销补对并冻结 Stage1/Stage2 seam：既有 L–L exception 冻结、普通 L–L 对随粒子 offset 线性湮灭
# （annihilation 口径）。去电荷腿的逐腿 ΔG 数值会变（内部库仑湮灭项进腿），
# 但 complex/solvent 两腿内部 Hamiltonian 相同、湮灭项在 ΔG_bind 中严格相消；
# 协议身份必须换新，旧 Stage 1 artifact 不再与新结果混用。
# （2026-09-24 更正：上面描述的是 v4；当前常量已是 v5（2026-09-14）——配体分子内库仑改为 decoupled、
# 不再随 offset 湮灭，见 docs/archive/PME_DECHARGE_V5_CHANGE_RECORD_2026-09-14.md。）
PME_DECHARGE_MODEL_VERSION = "pme_decharge_v5_ll_exception_frozen_intramolecular_coulomb_decoupled_20260914"

# 膜体系预平衡的速度初始化种子。固定值使同一输入可复现；只影响膜路径
# （可溶路径不初始化速度，以保持既有生产基线逐位一致）。
MEMBRANE_EQUILIBRATION_VELOCITY_SEED = 20260730

# 膜预平衡的监控落盘间隔（步）。5000 步 = 10 ps，10 ns 会得到 1000 行，
# 足够看清体积/温度/能量往哪走，写盘开销可忽略。
MEMBRANE_EQUILIBRATION_MONITOR_INTERVAL = 5000

# 最小化后允许的最大单原子受力（kJ/mol/nm）。超过即判定"起始态坏了"并 fail closed。
#
# 定这个数的依据是实测：memtest 体系（45354 原子）**正常**时最小化后
# max|F| ≈ 2.5e3 且落在水上；而一个坏掉的 System（缓存里的 system_native.xml）
# 给出 max|F| = 3.7e9、PE = 4.1e13 —— 相差 6 个数量级。
# 1e6 留了 400 倍余量，正常体系不可能触发，坏体系必定触发。
#
# 为什么必须拦：坏的起始态会在几千步后变成一个**没有上下文的** `Particle
# coordinate is NaN`，然后要花好几轮去猜。拦在这里，报的是"起点就坏"，
# 并且能指出是哪个原子。
#
# 判门与报数的实现在 `abfe_core.assert_starting_state_is_sane()`（唯一一份，
# Boresch attachment 腿的起点体检共用它）。这里只是这个调用点的阈值别名 ——
# 值等于 `abfe_core.STARTING_STATE_MAX_FORCE_KJ_PER_MOL_NM`，改要一起改。
MEMBRANE_POST_MINIMIZATION_MAX_FORCE_KJ_PER_MOL_NM = 1.0e6

logger = logging.getLogger(__name__)

# 预优化协议版本只在探针 Hamiltonian、有限差分测量或路径优化算法发生
# 物理变化时递增。它不是 Python 源文件的 hash：在 abfe_core.py 增加与
# 预优化无关的 cache/provenance helper 不应让数小时级 pilot 失效。
PREOPT_HAMILTONIAN_PROTOCOL_VERSION = 2  # ligand 1-4 terms counted exactly once
GEODESIC_PATH_PROTOCOL_VERSION = 1
# The co-ion-aware pilot changed the charged probe Hamiltonian (native B3
# offsets/restraint plus PME in the pilot energy group).  Keep this version
# separate so neutral Atenolol preopt/geodesic caches remain reusable.
COION_PREOPT_HAMILTONIAN_PROTOCOL_VERSION = 1


# ═══════════════════════════════════════════════════════════════════════════
# 引擎控制面异常 → 控制器语义。**唯一注册表**（`EXIT_SPECS` 的对侧）
# ═══════════════════════════════════════════════════════════════════════════
#
# 🔑🔑🔑 [2026-09-18] **先前这是两处手写的 `except (A, B)` 元组，而引擎有 5 个
# 控制面异常。**
#
# 漏掉的那个是 `ExistingEnsembleRequiresRescueAudit` —— 它的消息自己写着
# `route it to rescue/provenance audit`，七个抛出点全部 fail-closed
# （`ibs_engine` 的 `load_ibs_state` 四处 + `run_all_windows` 三处），而且四条
# `non_mutating_v1` 守卫恰好是**自治模式的常态策略**。它落进 `except Exception`
# ⟹ `_finish("FAILED") + raise` ⟹ 一个**已知、可分类**的控制器结局被伪装成
# 执行器崩溃、整跑 traceback 收场。
#
# ⚠️ 补一个 dict **不足以**保证"下一个不会漏"：没登记的新异常照旧落进
# `except Exception`。所以配套在 `ibs_engine` 立了 `IBSControlPlaneError` 基类，
# 下面那道 import 期对账拿 `__subclasses__()` 跟本表逐项比 —— 缺一项立刻抛。
#
# ⚠️ **「刻意不路由」也必须登记**（`NOT_ROUTED`）。靠缺席表达"决定不路由"与
# "忘了登记"在代码里长得一模一样。同 `EXIT_SPECS` 里 `NO_FEASIBLE_ACTION` 的
# `default_scope=None`：强迫发出点做一次显式决定。
class EngineSignalSpec(NamedTuple):
    handler: str          # REDECIDE / SEAL_REFUTED_CANDIDATE / HALT / NOT_ROUTED
    signal: Optional[str]  # 记进 history 的 routing_signal
    exit_: Optional[str]   # HALT 档才有：控制器出口码（必须在 EXIT_SPECS 里）
    why: str


ENGINE_SIGNAL_SPECS: Dict[str, EngineSignalSpec] = {
    "IBSValidationBudgetIndeterminateError": EngineSignalSpec(
        "REDECIDE", "LOCAL_VALIDATION_CAP", None,
        "单周期验证批次打满、对这份 f_k 无结论 ⟹ 「没测出来」≠「f_k 错了」"
        "≠「该停」。回顶层重判，控制器有对症动作（PROVISIONAL_PRODUCTION）。"),
    "IBSWarmupConvergenceError": EngineSignalSpec(
        "REDECIDE", "WARMUP_F_K_NOT_CONVERGED", None,
        "一个 bias 压不平这个跨度 ⟹ 回顶层重判，证据类型→动作的映射由 "
        "`decide()` 负责，不在 handler 里发明。"),
    "IBSFrozenCalibrationValidationError": EngineSignalSpec(
        "SEAL_REFUTED_CANDIDATE", "FK_CANDIDATE_REFUTED", None,
        "有统计功效的否决 ⟹ 只终止**这份候选**，不终止整个 Stage-2："
        "封存候选与指纹、永不续验，然后回顶层重判。"),
    "ExistingEnsembleRequiresRescueAudit": EngineSignalSpec(
        "HALT", "EXISTING_ENSEMBLE_REQUIRES_RESCUE_AUDIT", "HALT_INVALID_INPUT",
        "盘上的 ensemble 与当前采样身份/协议不相容：不能复用、也不能原地覆盖，"
        "必须整份留给 rescue/provenance audit。"
        "⚠️ **不走 `REDECIDE`**：它不是「这一轮没测出来」，是「这条路径依赖的"
        "ensemble 身份已经不成立」。继续下一轮产不出新证据 —— 控制器会再发同一个"
        "动作、再撞同一个异常，盘面一字节不变 ⟹ no-op 台账把它挡掉 ⟹ 最后以 "
        "`NO_FEASIBLE_ACTION` 收场。**不是死循环，是把「身份无效」歪曲成「动作"
        "推不动」**，而那是人工接手时最需要分清的一件事。"
        "出口 `HALT_INVALID_INPUT` 的默认 scope 就是 `PATH_INVALID`"
        "（见 `EXIT_SPECS`：绕过去采下游无意义），所以也不会被退役换窗绕开。"),
    "IBSIncompleteStageCoverageError": EngineSignalSpec(
        "NOT_ROUTED", None, None,
        "**刻意不路由。** 缺窗在控制器侧有专门分支（缺窗 ⟹ RUN_PRODUCTION），"
        "而这个异常来自加载器：合并求解已经按段显式传 `excluded_local_windows` "
        "把「部分段」这个常态摘掉了，剩下真能触发它的情形就是「全体覆盖度不成立」"
        "—— 那必须炸，不许在缺口上求解一条截断的 ΔG。"
        "登记在这里是为了让「决定不路由」和「忘了登记」在代码里长得不一样。"),
}


def _assert_engine_signal_registry_complete() -> None:
    """引擎声明的控制面异常必须**逐个**在本表里有处置。缺一项立刻抛。

    这是 `EXIT_SPECS` 那套「漏项立即暴露」在异常这一侧的对应物。放在 import 期：
    它只可能因为**改代码**而失败（加了新异常没登记），不会因为盘面/数据失败。
    """
    declared = {c.__name__ for c in IBSControlPlaneError.__subclasses__()}
    registered = set(ENGINE_SIGNAL_SPECS)
    missing = sorted(declared - registered)
    stale = sorted(registered - declared)
    if missing or stale:
        raise RuntimeError(
            "引擎控制面异常的路由注册表与 `ibs_engine.IBSControlPlaneError` 的子类"
            f"集合不一致：未登记 {missing}、表里多余 {stale}。"
            "未登记的异常会静默落进 `except Exception`，被当成执行器崩溃 —— "
            "而它们表达的是**控制器的一个结局**。请在 `ENGINE_SIGNAL_SPECS` 里"
            "补一条（确实不该路由就登记 `NOT_ROUTED`，别靠缺席表达）。"
        )
    for _name, _spec in ENGINE_SIGNAL_SPECS.items():
        if _spec.handler == "HALT" and not _spec.exit_:
            raise RuntimeError(f"{_name} 是 HALT 档但没给 `exit_`")


_assert_engine_signal_registry_complete()


def _stage_lambda_endpoint_diagnostics(
    stage_name: str,
    lambdas_coul,
    lambdas_vdw,
) -> Dict:
    """Apply the endpoint contract for one half of the dual-lambda path."""
    # ``vanishing_rescue`` is an internal sampling label for a partial
    # replacement of failed vanishing windows.  Thermodynamically it is still
    # the vanishing leg, so it must use the same endpoint contract.
    diagnostic_stage_name = (
        "vanishing" if stage_name == "vanishing_rescue" else stage_name
    )
    expected = {
        "decharging": ((1.0, 1.0), (0.0, 1.0)),
        "vanishing": ((0.0, 1.0), (0.0, 0.0)),
    }
    if diagnostic_stage_name not in expected:
        raise ValueError(f"未知 dual-lambda stage: {stage_name!r}")
    expected_start, expected_end = expected[diagnostic_stage_name]
    return lambda_endpoint_diagnostics(
        lambdas_coul,
        lambdas_vdw,
        expected_start=expected_start,
        expected_end=expected_end,
    )


def _json_safe(obj):
    """🔑 [P1-15] 递归转成 `json.dump` 直接可写的原生类型。

    `_atomic_write_json`（ibs_engine）用的是不带 `cls=NumpyEncoder` 的
    `json.dump`，所以任何混进 payload 的 numpy 标量/数组都会 `TypeError`
    并让整个 checkpoint 写失败。`solve_stage_integrated` 返回的
    `window_overlap_diagnostics` / `f_k` / `coverage_diagnostics` 恰恰都含 numpy，
    把它们纳入落盘范围之前必须先过这一道。

    非有限值（NaN/±Inf）转成 `None`：`json.dump` 默认会写出 `NaN`/`Infinity`
    这种非标准 JSON，别的工具读不了。
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


# 🔑 [BORESCH-COMMIT] `boresch_equilibrium_committed.json` 的 schema 版本。
# v1 = 只有 {"equilibrium_values": {...}} 的裸格式（无任何身份信息）。
BORESCH_COMMITTED_SCHEMA_VERSION = 2

# 复用已提交平衡值时，允许它与当前坐标实测几何相差多少个 σ。
# σ_i = sqrt(kT/k_i)：六个自由度的限制势分别是 0.5*kr*(d-r0)^2 与
# k*(1-cos(Δ))，小偏离下方差都是 kT/k，所以这是限制势自身的热涨落宽度。
# 与单帧比较本身就带 ~1σ 噪声，取 4σ 既能放过正常涨落，也能抓住
# "平衡值根本不描述当前构象"这类错误（实测那次是 4.0-23.6σ）。
BORESCH_COMMITTED_MAX_DEVIATION_SIGMA = 4.0

# 告警带。硬门为什么不能再压低：committed 值来自过去某一帧、current 来自当前帧，
# 两个独立单帧之差的宽度是 √2·σ，所以 4σ ≈ 2.8 个"差值 σ"，每个自由度误报率
# ~0.5%、六个约 2.8%。压到 3σ 会让单次运行误报率升到约 19%，resume 直接没法用。
# 代价是纯 thetaA/thetaB 对调（实测 3.70 σ）刚好落在硬门下面——但真实的标签错位
# 必然同时打乱二面角（它们共用同一批原子），实测那次 phiA0 就到了 23.65 σ。
# 这个区间的东西不阻断，但必须大声打出来。
BORESCH_COMMITTED_WARN_DEVIATION_SIGMA = 2.5

_BORESCH_EQ_TO_FORCE_CONSTANT = (
    ("r0", "kr", False),
    ("thetaA0", "kthetaA", False),
    ("thetaB0", "kthetaB", False),
    ("phiA0", "kphiA", True),
    ("phiB0", "kphiB", True),
    ("phiC0", "kphiC", True),
)


def _wrap_to_pi(value: float) -> float:
    """把角度差折回 **[-π, π)**，二面角比较必须先做这一步。

    注意区间是左闭右开：`_wrap_to_pi(math.pi)` 返回 `-π` 而不是 `+π`。
    在 ±π 这个对跖点上符号本来就是任意的（同一个角距离的两种写法），
    而下游 `boresch_committed_deviation_sigma` 只取 `abs(delta)` 来判门，
    所以取哪一侧不影响任何判定。
    """
    return float((float(value) + math.pi) % (2.0 * math.pi) - math.pi)


def boresch_committed_deviation_sigma(
    committed_eq: Dict,
    current_eq: Dict,
    force_constants: Dict,
    temperature_k: float,
) -> Dict[str, Dict[str, float]]:
    """逐自由度算"已提交平衡值"与"当前坐标实测几何"相差几个 σ。

    🔑 为什么需要这个检查：`run_full_pipeline` 有一条刻意的保护——平衡几何量只在
    一条腿第一次采样时推导一次并落盘，之后任何 resume 都原样复用，绝不重算
    （避免同一条腿的前后窗口用两套哈密顿量拼接自由能曲线）。动机是对的，但它
    **没有任何一致性校验**：只要文件存在就复用。

    实测后果（2026-07-27 定位）：`boresch_equilibrium_committed.json` 写于
    2026-07-10 18:51，而体系在 2026-07-26 被整体重新平衡过。那份 17 天前的
    平衡值里 thetaA0/thetaB0 是对调的、三个二面角完全错乱：

        thetaA0  committed 2.0361  vs  轨迹实测 1.5634   (4.2 σ)
        thetaB0  committed 1.5338  vs  轨迹实测 1.9770   (4.0 σ)
        phiA0    committed -2.1285 vs  轨迹实测 1.5130   (23.6 σ)

    限制力因此把配体从自己的 pose 上拽走 3.4 Å（无约束预平衡只漂 0.60 Å），
    方向性氢键丢失 → 复合物腿去电荷偏低约 25 kJ/mol、解析释放修正也是错的。
    唯一没受影响的是 vdW——它对取向不敏感，这也正是当时唯一对得上参考值的那一项。

    注意：`update_boresch_from_last_frame` 已有的两道门（角度 40-140°、r0 漂移
    <2.5 Å）对这组错值**全部放行**（2.0361 rad = 116.7° 在安全域内，r0 也没漂），
    所以必须用"与当前几何的偏离"这个正交判据。
    """
    kt = 8.31446261815324e-3 * float(temperature_k)
    report: Dict[str, Dict[str, float]] = {}
    for eq_key, k_key, is_dihedral in _BORESCH_EQ_TO_FORCE_CONSTANT:
        if eq_key not in committed_eq or eq_key not in current_eq:
            continue
        k = float(force_constants.get(k_key, 0.0) or 0.0)
        if k <= 0.0 or not math.isfinite(k):
            continue
        sigma = math.sqrt(kt / k)
        delta = float(current_eq[eq_key]) - float(committed_eq[eq_key])
        if is_dihedral:
            delta = _wrap_to_pi(delta)
        report[eq_key] = {
            "committed": float(committed_eq[eq_key]),
            "current": float(current_eq[eq_key]),
            "delta": delta,
            "sigma": sigma,
            "deviation_sigma": abs(delta) / sigma if sigma > 0 else float("inf"),
        }
    return report


def _infer_log_level_from_message(message: str) -> int:
    if any(token in message for token in ("[WARN]", "警告", "warning")):
        return logging.WARNING
    if any(token in message for token in ("[ERR]", "失败", "错误", "异常", "error")):
        return logging.ERROR
    return logging.INFO


def _log_print(*args, sep=" ", end="\n", file=None, flush=False):
    message = sep.join(str(arg) for arg in args)
    if end and end != "\n":
        message += end.rstrip("\n")
    if logger.handlers:
        logger.log(_infer_log_level_from_message(message), message)
    builtins.print(*args, sep=sep, end=end, file=file, flush=flush)


print = _log_print


def _resolve_alchemical_params(
    potential_type: str,
    dexp_params: Optional[Dict],
    ligand_indices: List[int],
):
    if potential_type == "dexp":
        return DEXPSurrogatePotential.from_dict(dexp_params or {})
    return ACESoftcorePotential.from_dict(
        ACESoftcorePotential.optimize_alpha(len(ligand_indices))
    )


def _pme_u_kn_meta_path(stage_output_dir: str, stage_name: str) -> str:
    return os.path.join(stage_output_dir, f"{stage_name}_pme_u_kn.meta.json")


def _lambda_signature(values: List[float]) -> List[float]:
    return [round(float(v), 8) for v in values]


class _StdoutTeeToFile:
    """把裸 `print()` 也复制一份进 `pipeline.log`，不用逐个改 print 调用点。

    ## 为什么需要这个（2026-08-24）

    `ibs_engine.py`/`abfe_core.py`/`abfe_preoptimizer.py` 里绝大多数运行时输出走的是
    裸 `print()`，只到 stdout；`ABFEPipeline._log()` 才会同时写进 `pipeline.log`
    （`print(msg)` + 手动 `open(self.log_file, "a").write(...)` 两步都做，见下方
    `_log` 定义）。这正是 `tests/test_remd_gpu_context_budget.py` 记录过的那次真实
    事故的同一类问题（"决定只 print 到终端，归档日志里查不到"）——那次事故只在
    `REMDManager.__init__` 一处补了 `logger.warning`，全仓库其余 300+ 处裸 print()
    从来没有统一修过，归档的 `pipeline.log` 因此长期缺一大块运行时输出。

    这里选择在一个地方包一层 `sys.stdout`，而不是把 300+ 处裸 print() 逐一改成
    `self._log()`——那样的机械大改动风险远高于在一个地方接一层 tee，而且很多
    print() 调用点在 `ibs_engine.py`/`abfe_core.py` 里，根本拿不到
    `ABFEPipeline` 实例、无法直接调 `self._log()`。装好之后，任何后续 print()
    都会同时出现在终端和 `pipeline.log` 里，用跟 `_log()` 完全一致的
    `"%Y-%m-%d %H:%M:%S | 内容"` 格式，按行落盘（多行 write 会先缓冲，遇到
    `\n` 才落一行，避免半行被误打上时间戳）。
    """

    def __init__(self, original_stdout, log_path: str):
        self._original = original_stdout
        self._log_path = log_path
        self._line_buffer = ""
        # 🔑 [性能修复] 之前每一行都单独 open(path, "a")...write()...close()——
        # 一次 open/close 系统调用对。这个 tee 是进程级单例、装一次用到进程
        # 结束（见 _install_process_wide_log_file），所以直接常驻打开一个句柄
        # 复用，用 flush() 保持跟原来"每行都落盘可见"等价的崩溃可见性（原来
        # 的 with-block close 本身也不做 fsync，flush() 在这一点上是等价的）。
        # 句柄打开失败时保持原来的静默降级行为：不让日志落盘问题反过来打断
        # 终端输出。
        try:
            self._fh = open(self._log_path, "a", encoding="utf-8")
        except OSError:
            self._fh = None

    def write(self, s: str) -> int:
        n = self._original.write(s)
        # 🔑 [2026-09-09] 转发给真 stdout 的这一份也必须逐行 flush。
        #
        # `_append_line()` 对**文件**那份每行都 flush，而这里原本什么都不做 ——
        # stdout 被重定向到文件时是块缓冲（8 KB），于是同一批输出：
        #   `pipeline.log` 逐行可见，`launch.log`（= `> launch.log 2>&1`）落后
        #   几 KB，进程被杀/崩掉就整块丢，丢的正好是崩因那一段。
        # 实测 cyclod_ligand1/rep1：18:44:17→18:50:32 那 6 分钟（banner、PBC 修复、
        # Stage 0 attachment 逐行）在 pipeline.log 里一行不少，launch.log 里一行没有；
        # 两个文件 mtime 18:50:37 vs 18:53:30 也对得上。
        # 而 logging 走 stderr（不缓冲），所以只剩带时间戳的行能看见 —— 表现成
        # "print 的输出全没了"。
        if "\n" in s:
            try:
                self._original.flush()
            except (OSError, ValueError):
                # 落盘/终端写失败不能反过来打断流程，与 `_append_line` 同样降级。
                pass
        self._line_buffer += s
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            self._append_line(line)
        return n

    def _append_line(self, line: str) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {line}\n")
            self._fh.flush()
        except OSError:
            # 落盘失败不能反过来把终端输出也搞挂——静默丢这一行到文件，
            # 终端那一行已经通过上面 self._original.write(s) 正常写出去了。
            pass

    def retarget(self, log_path: str) -> None:
        """把这个 tee 指向新的日志文件。

        🔑 [0831issue P2] 同进程跑第二条腿时，旧代码用
        `if not isinstance(sys.stdout, _StdoutTeeToFile)` 短路，于是第二条腿**根本
        没装 tee**：它的裸 print() 全部继续写进第一条腿的 `pipeline.log`，第二条腿
        自己的日志文件几乎是空的。这里改成"已经是我们的 tee 就换目标"，既不套娃
        （套娃会让每行在多个文件里重复），也不丢腿。
        """
        if log_path == self._log_path and self._fh is not None:
            return
        # 换文件前把半行缓冲落到**旧**文件里，避免一行被切到两个文件。
        if self._line_buffer:
            self._append_line(self._line_buffer)
            self._line_buffer = ""
        self.close()
        self._log_path = log_path
        try:
            self._fh = open(self._log_path, "a", encoding="utf-8")
        except OSError:
            self._fh = None

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def flush(self) -> None:
        self._original.flush()
        if self._fh is not None:
            try:
                self._fh.flush()
            except OSError:
                pass

    def isatty(self) -> bool:
        return bool(getattr(self._original, "isatty", lambda: False)())

    def __getattr__(self, name):
        return getattr(self._original, name)


_PROCESS_WIDE_LOG_FILE: Optional[str] = None
# [0831issue P2] 进程级单例句柄，供 _install_process_wide_log_file 换目标时摘旧挂新。
_PROCESS_WIDE_LOG_HANDLER: Optional[logging.Handler] = None
_PROCESS_WIDE_LOG_TEE: Optional["_StdoutTeeToFile"] = None


def _install_process_wide_log_file(log_file_path: str) -> None:
    """把这个进程往后的所有输出（`logging` 模块 + 裸 `print()`）都接进同一份
    `pipeline.log`，只装一次，同一个文件重复调用是空操作。

    两个来源分别接：
    1. `logging` 模块（`runabfe.py` 的 `log.info`/`log.warning` 等）默认只有
       `logging.basicConfig()` 装的 `StreamHandler`（写到 **stderr**，不是
       stdout，也不是任何文件）——额外挂一个 `FileHandler` 在根 logger 上，
       所有子 logger（`"runabfe"` 等）不设自己的 handler 时都会往根传播，
       挂在根上这一份就能接住全部。
    2. 裸 `print()`（`ibs_engine.py` 等）只到 stdout——用上面的
       `_StdoutTeeToFile` 包一层。
    """
    global _PROCESS_WIDE_LOG_FILE, _PROCESS_WIDE_LOG_HANDLER, _PROCESS_WIDE_LOG_TEE
    if _PROCESS_WIDE_LOG_FILE == log_file_path:
        return

    # 🔑 [0831issue P2] 同进程第二条腿（abfe_core 会在同一进程里新建第二个
    # pipeline）以前会踩两个坑：
    #   (a) `logging.getLogger().addHandler(...)` 每次调用都**追加**一个 FileHandler，
    #       旧的从不摘掉 —— 第 N 条腿的每行 logging 输出会被写 N 遍，而且第一条腿的
    #       日志文件会一直继续收第二条腿的行；
    #   (b) stdout tee 用 `isinstance` 短路，第二条腿根本不装 tee，它的裸 print()
    #       全进了第一条腿的文件，自己的 `pipeline.log` 几乎是空的。
    # 现在两者都按"进程级单例 + 换目标"处理：先摘旧 handler 再挂新的，tee 直接
    # retarget（不套娃）。
    root_logger = logging.getLogger()
    if _PROCESS_WIDE_LOG_HANDLER is not None:
        try:
            root_logger.removeHandler(_PROCESS_WIDE_LOG_HANDLER)
            _PROCESS_WIDE_LOG_HANDLER.close()
        except Exception:
            pass
        _PROCESS_WIDE_LOG_HANDLER = None

    file_handler = logging.FileHandler(log_file_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root_logger.addHandler(file_handler)
    _PROCESS_WIDE_LOG_HANDLER = file_handler

    if isinstance(sys.stdout, _StdoutTeeToFile):
        sys.stdout.retarget(log_file_path)
        _PROCESS_WIDE_LOG_TEE = sys.stdout
    else:
        tee = _StdoutTeeToFile(sys.stdout, log_file_path)
        sys.stdout = tee
        _PROCESS_WIDE_LOG_TEE = tee
        # 常驻句柄需要在进程退出时显式收尾（原来的每行 open/close 不需要，
        # 因为从不跨语句持有句柄）；atexit 保证正常退出路径都会 flush+close。
        # 只注册一次：retarget 路径复用同一个对象，重复注册会让 close() 被调多次。
        atexit.register(tee.close)

    _PROCESS_WIDE_LOG_FILE = log_file_path


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _system_xml_hash(system: Optional[openmm.System]) -> Optional[str]:
    # ===================== [2026-09-09] 已删除 =====================
    # 恒返回 None。此前它哈希的是**我们自己生成的中间产物 / 本仓库代码**，不是
    # 用户输入。每次它进入缓存身份，结果都一样：我们改一行代码、或做一个按设计
    # 修坐标的修复（PBC-01），用户已经烧掉的 GPU 时间就全部作废。
    #
    # 复发记录：code_sha256（2026-08-24）、system_xml_hash + positions_sha256
    # （2026-09-09，cyclod_ligand1/rep1 实测：pipeline 前一秒说"预平衡已完成、
    # 跳过重跑"，后一秒说"拒绝判定为已完成"）。
    #
    # 返回 None ⟹ 所有 payload 该字段为 None、所有比较 None == None 恒真，
    # 不再作废任何缓存，也不会 KeyError。这些 payload 本来就有显式协议版本号
    # 承担"算法变了"的信号，sha256 是多余的第二套机制。
    # 用户输入（gro/top/ligand）的绑定在 runabfe._sha256_file，与此无关。
    return None
    # ===============================================================
    if system is None:
        return None
    return _sha256_text(XmlSerializer.serialize(system))


def _topology_hash(topology: Optional[app.Topology]) -> Optional[str]:
    # ===================== [2026-09-09] 已删除 =====================
    # 恒返回 None。此前它哈希的是**我们自己生成的中间产物 / 本仓库代码**，不是
    # 用户输入。每次它进入缓存身份，结果都一样：我们改一行代码、或做一个按设计
    # 修坐标的修复（PBC-01），用户已经烧掉的 GPU 时间就全部作废。
    #
    # 复发记录：code_sha256（2026-08-24）、system_xml_hash + positions_sha256
    # （2026-09-09，cyclod_ligand1/rep1 实测：pipeline 前一秒说"预平衡已完成、
    # 跳过重跑"，后一秒说"拒绝判定为已完成"）。
    #
    # 返回 None ⟹ 所有 payload 该字段为 None、所有比较 None == None 恒真，
    # 不再作废任何缓存，也不会 KeyError。这些 payload 本来就有显式协议版本号
    # 承担"算法变了"的信号，sha256 是多余的第二套机制。
    # 用户输入（gro/top/ligand）的绑定在 runabfe._sha256_file，与此无关。
    return None
    # ===============================================================
    if topology is None:
        return None
    atoms = [
        (
            int(atom.index),
            str(atom.name),
            str(atom.element.symbol if atom.element is not None else ""),
            str(atom.residue.name),
            int(atom.residue.index),
            str(atom.residue.chain.id),
        )
        for atom in topology.atoms()
    ]
    bonds = sorted((int(a1.index), int(a2.index)) for a1, a2 in topology.bonds())
    box = topology.getPeriodicBoxVectors()
    if box is not None:
        box_nm = []
        for vec in box:
            if hasattr(vec, "value_in_unit"):
                values = vec.value_in_unit(unit.nanometer)
            else:
                values = vec
            box_nm.append([round(float(v), 10) for v in values])
    else:
        box_nm = None
    return _sha256_text(json.dumps({"atoms": atoms, "bonds": bonds, "box_nm": box_nm}, sort_keys=True))


# 🔑 [2026-09-01] 坐标进指纹时必须先量化。`_positions_hash` 哈希的是原始 float64
# 字节，**1e-15 的差也换哈希**：同一套坐标经 GRO 读入与经 mmCIF 缓存读回相差
# ~1.8e-15（实测），于是首跑与 resume 的指纹永远不同。0.001 Å 远细于任何真实的
# "换了个 pose/盒子"，但足以吸收往返浮点噪声。
# ⚠️ 诚实的局限：量化有**边界**——若某个坐标恰好落在舍入边界上，1e-15 的噪声也能把它
# 推过去、从而改变哈希。这不是保证，是概率：以实测噪声 ~1.8e-15、量子 1e-4 nm、
# 5 万原子计，单次比较误失配概率约 1e-15/1e-4 × 1.5e5 ≈ 1.5e-6。
# 相对"当前 100% 必然失配"是决定性改善，但**不要当成"永不误判"**。
# 1e-4 nm = 0.001 Å，仍比任何真实的"换了个 pose"细两个量级（实测 0.002 Å 就能抓到）。
# 真要确定性，得存坐标而非存哈希、按容差比较，那是另一个量级的改动。
_PRE_EQUIL_IDENTITY_COORD_DECIMALS_NM = 4


def _quantize_positions_for_identity(positions):
    if positions is None:
        return None
    try:
        arr = (
            np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
            if hasattr(positions, "value_in_unit")
            else np.asarray(positions, dtype=np.float64)
        )
    except Exception:
        return positions
    return np.round(arr, _PRE_EQUIL_IDENTITY_COORD_DECIMALS_NM) * unit.nanometer


def _pre_equilibration_fingerprint(
    system: Optional[openmm.System],
    ligand_indices: Optional[List[int]],
    temperature,
    pressure=None,
    positions=None,
    box_vectors=None,
    requested_steps: Optional[int] = None,
    barostat_protocol: Optional[Dict] = None,
) -> str:
    """Content fingerprint for one pre-equilibration run: system Hamiltonian +
    which atoms are the ligand + temperature + barostat pressure.

    ``equilibrium_is_done()`` (runabfe.py) previously only checked that
    ``pre_equilibration.dcd``/``pre_equil.chk`` exist and are non-trivially
    sized -- it had no way to tell whether those files actually correspond to
    the *current* system/config or are stale leftovers from a differently
    configured run reusing the same --output directory without --reset. This
    fingerprint is written alongside the trajectory by ``pre_equilibrate()``
    and can be compared against a freshly recomputed one before trusting the
    cache.

    The initial coordinates, periodic box and requested step budget are part
    of the identity. A different docking pose, box, or a short smoke-test
    equilibration must never satisfy a later production request.

    ``pressure`` is optional only for call-site convenience (old callers that
    haven't been updated pass ``None``, which is distinguishable from any real
    pressure value in the hash) -- omitting it silently would mean a changed
    barostat pressure (different target density/ensemble) could reuse a
    stale equilibration undetected.
    """
    temp_k = (
        temperature.value_in_unit(unit.kelvin)
        if hasattr(temperature, "value_in_unit")
        else float(temperature)
    )
    pressure_bar = (
        pressure.value_in_unit(unit.bar)
        if hasattr(pressure, "value_in_unit")
        else (float(pressure) if pressure is not None else None)
    )
    payload = {
        # [2026-09-09] `system_xml_hash` 已从身份里移除。
        #
        # 它哈希的是**当次在内存里重建出来的 System 的序列化字节**，而
        # `save_native_system()`（runabfe.py:4810）是**无条件**调用的：每次非
        # cache-only 运行都会重建并覆盖 system_native.xml。于是任何只改字节、
        # 不改物理的改动都会让它翻脸 —— 例如把排除表灌入顺序从 set 序换成
        # `sorted(missing)`（能量逐比特不变）。后果是 resume 被判定失配。
        #
        # 这与 `code_sha256` 那次是同一个形状：已经有语义正确的完成信号
        # （`pipeline_state.json` 的 `equilibration.status == "completed"`，
        # 见 runabfe.py `equilibrium_is_done()` 里自己的注释），再叠一套按字节
        # 比对的机制是多余的第二套判据，而且是会误伤的那套。
        #
        # 真正的身份仍然在下面：配体索引、温度、压力、初始坐标、盒、目标步数、
        # barostat 协议 —— 换 pose / 换盒 / 换温度 / 换步数都仍然会失配。
        "ligand_indices": sorted(int(i) for i in (ligand_indices or [])),
        "temperature_K": round(float(temp_k), 6),
        "pressure_bar": round(float(pressure_bar), 6) if pressure_bar is not None else None,
        # [2026-09-09] `positions_sha256` / `box_vectors_sha256` 已从身份里移除。
        #
        # 坐标是**可变状态**，而且本项目自己会合法地改它：PBC-01（同日）按设计把被
        # 假键撕开的分子拼回去，连带 ~0.005 nm 的整体质心平移。量化只挡得住 1e-15
        # 的往返浮点噪声，挡不住这种真实位移 ⟹ **PBC-01 一上线，所有已有 run 目录的
        # 预平衡指纹全部失配、resume 全部失效。** 这不是假设，是 2026-09-09
        # cyclod_ligand1/rep1 的实测（日志里 18:00:28 刚说"基线预平衡已完成，跳过重跑"，
        # 18:00:29 就说"拒绝把它判定为已完成"）。
        #
        # 更根本的问题：把坐标/序列化字节塞进缓存身份，等于让**任何修 bug 的改动**
        # 都作废用户已经烧掉的 GPU 时间。同一个形状已经反复出现（`code_sha256`、
        # `system_xml_hash`）。不要再往身份里加 sha256。
        #
        # 换体系/换 pose 由 `ligand_indices` + `requested_steps` + barostat 协议，
        # 以及 runabfe 侧的 `system_cache_exists()`（绑定当前 gro/top/ligand 输入）
        # 负责；真正的"跑完没有"只看 pipeline_state.json 的 equilibration.status。
        "requested_steps": int(requested_steps) if requested_steps is not None else None,
    }
    # memtodolist §3.2：barostat 类型/压力/表面张力/XY-Z 模式/频率进入预平衡
    # fingerprint，改任一项都必须让旧 checkpoint 失效。
    #
    # 但 §7.7 同时要求"不传 system_type 时行为与改动前逐位一致"。这两条靠
    # barostat_fingerprint_payload() 调和：它对 legacy soluble 协议
    # （MonteCarloBarostat + 频率 25，即改动前唯一存在的协议）返回 None，
    # 于是**一个键都不加**，json.dumps 的结果与改动前逐字节相同，已有的生产预平衡
    # checkpoint 继续有效。只要 system_type 变成 membrane 或频率偏离 25，
    # payload 非 None，指纹立刻改变，旧 checkpoint 自动失效。
    barostat_payload = barostat_fingerprint_payload(barostat_protocol)
    if barostat_payload is not None:
        payload["barostat_protocol"] = barostat_payload
    return _sha256_text(json.dumps(payload, sort_keys=True))


def _rebalance_fingerprint(system: Optional[openmm.System], boresch_params: Optional[Dict]) -> str:
    """Content fingerprint for one Boresch-restrained rebalance run: system
    Hamiltonian + the actual Boresch anchors/equilibrium values/force
    constants used to build the restraint.

    ``rebalance_state.json`` previously only recorded ``status``/``n_steps``
    -- a completed rebalance from a run with different Boresch anchors or
    force constants (different receptor/ligand restraint atoms, a
    re-estimated r0, a different force constant clip) would still read as
    "completed" and get its stale ``rebalance.chk``/``rebalance_traj.dcd``
    loaded, silently mismatched against the *current* restraint. The
    checkpoint itself is tied to a specific System (including the injected
    ``LambdaDependentBoreschForce`` parameters), so loading it under a
    different Boresch configuration doesn't error -- it just resumes from a
    state that was never equilibrated under the restraint now in effect.
    """
    if not _has_valid_boresch_restraint(boresch_params):
        boresch_payload = None
    else:
        boresch_payload = {
            "receptor_indices": [int(i) for i in boresch_params["receptor_indices"]],
            "ligand_indices": [int(i) for i in boresch_params["ligand_indices"]],
            "equilibrium_values": {
                k: round(float(v), 8) for k, v in sorted(boresch_params["equilibrium_values"].items())
            },
            "force_constants": {
                k: round(float(v), 8) for k, v in sorted(boresch_params["force_constants"].items())
            },
        }
    payload = {
        "system_xml_hash": _system_xml_hash(system),
        "boresch": boresch_payload,
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, default=str))


def _positions_hash(positions) -> Optional[str]:
    # ===================== [2026-09-09] 已删除 =====================
    # 恒返回 None。此前它哈希的是**我们自己生成的中间产物 / 本仓库代码**，不是
    # 用户输入。每次它进入缓存身份，结果都一样：我们改一行代码、或做一个按设计
    # 修坐标的修复（PBC-01），用户已经烧掉的 GPU 时间就全部作废。
    #
    # 复发记录：code_sha256（2026-08-24）、system_xml_hash + positions_sha256
    # （2026-09-09，cyclod_ligand1/rep1 实测：pipeline 前一秒说"预平衡已完成、
    # 跳过重跑"，后一秒说"拒绝判定为已完成"）。
    #
    # 返回 None ⟹ 所有 payload 该字段为 None、所有比较 None == None 恒真，
    # 不再作废任何缓存，也不会 KeyError。这些 payload 本来就有显式协议版本号
    # 承担"算法变了"的信号，sha256 是多余的第二套机制。
    # 用户输入（gro/top/ligand）的绑定在 runabfe._sha256_file，与此无关。
    return None
    # ===============================================================
    if positions is None:
        return None
    try:
        if hasattr(positions, "value_in_unit"):
            arr = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
        else:
            arr = np.asarray(positions, dtype=np.float64)
    except Exception:
        try:
            arr = np.asarray([[p.x, p.y, p.z] for p in positions], dtype=np.float64)
        except Exception:
            return None
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _box_vectors_nm_array(box_vectors) -> Optional[np.ndarray]:
    if box_vectors is None:
        return None
    try:
        rows = []
        for vec in box_vectors:
            values = (
                vec.value_in_unit(unit.nanometer)
                if hasattr(vec, "value_in_unit")
                else vec
            )
            rows.append([float(x) for x in values])
        box = np.asarray(rows, dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"无法解析周期盒向量: {exc}") from exc
    if box.shape != (3, 3) or not np.all(np.isfinite(box)):
        raise ValueError(f"周期盒向量必须是有限 (3, 3) 数组，实际为 {box.shape}")
    if abs(float(np.linalg.det(box))) <= 1.0e-12:
        raise ValueError("周期盒向量奇异，无法计算 minimum-image 位移")
    return box


def _box_vectors_hash(box_vectors) -> Optional[str]:
    # ===================== [2026-09-09] 已删除 =====================
    # 恒返回 None。此前它哈希的是**我们自己生成的中间产物 / 本仓库代码**，不是
    # 用户输入。每次它进入缓存身份，结果都一样：我们改一行代码、或做一个按设计
    # 修坐标的修复（PBC-01），用户已经烧掉的 GPU 时间就全部作废。
    #
    # 复发记录：code_sha256（2026-08-24）、system_xml_hash + positions_sha256
    # （2026-09-09，cyclod_ligand1/rep1 实测：pipeline 前一秒说"预平衡已完成、
    # 跳过重跑"，后一秒说"拒绝判定为已完成"）。
    #
    # 返回 None ⟹ 所有 payload 该字段为 None、所有比较 None == None 恒真，
    # 不再作废任何缓存，也不会 KeyError。这些 payload 本来就有显式协议版本号
    # 承担"算法变了"的信号，sha256 是多余的第二套机制。
    # 用户输入（gro/top/ligand）的绑定在 runabfe._sha256_file，与此无关。
    return None
    # ===============================================================
    box = _box_vectors_nm_array(box_vectors)
    if box is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(box).tobytes()).hexdigest()


def _minimum_image_displacement(displacement, box_vectors) -> np.ndarray:
    """Compatibility wrapper around the single closest-lattice implementation."""
    delta = np.asarray(displacement, dtype=np.float64)
    box = _box_vectors_nm_array(box_vectors)
    if box is None:
        raise ValueError("周期体系缺少 box vectors，无法计算 Boresch minimum-image 距离")
    return minimum_image_displacement_nm(delta, box)


_CODE_HASH_CACHE: Optional[str] = None
_DEBUG_CODE_HASH_WARNED = False


def _debug_code_hash_frozen() -> Optional[str]:
    """开发/调试专用逃生舱：设置环境变量 ABFE_DEBUG_FREEZE_CODE_HASH=1 时，
    （2026-09-24 更正：2026-09-09 起 `_code_hash()` 在调用本函数之前就 `return None`，本逃生舱已不可达；
    下文所说 system_xml/topology/坐标 也已移出缓存身份。以下为原说明。）
    `_code_hash()` 返回固定常量，而不是真的
    读盘算哈希——这样反复修改 abfe_pipeline.py/ibs_engine.py 等文件本身
    （调试修复循环/收敛逻辑时几乎每轮都要改代码）不会连带让 stage 完成
    缓存/fixed-H 探针缓存/IBS 状态/λ 路径预优化缓存全部失效重算。

    🔑 这不是"删掉哈希校验"——system_xml/topology/坐标/potential_type/
    Boresch 参数以及各个手动维护的 protocol version 常量（IBS_BIAS_
    PROTOCOL_VERSION 等）仍然正常参与比较，真正改变了物理/协议含义的
    改动照样会让缓存失效。只有"我又手改了一遍 Python 代码本身"这一件事
    被冻结掉，代价是：这段时间里，如果某次代码改动恰好改了会影响已采样
    结果正确性的逻辑（不只是修 bug/重构控制流），旧缓存不会自动感知到。
    这是有意识的、显式 opt-in 的临时状态，只应该在同一次调试会话内密集
    改代码、跑收敛时打开；确认收敛后做最终会计入结果的正式运行前，必须
    取消设置这个环境变量，让哈希校验真正生效一次，排除"这段时间内某次
    改动其实动了物理逻辑却被跳过检查"的可能。
    """
    global _DEBUG_CODE_HASH_WARNED
    if os.environ.get("ABFE_DEBUG_FREEZE_CODE_HASH") != "1":
        return None
    if not _DEBUG_CODE_HASH_WARNED:
        print(
            "  [ERR] [DEBUG] ABFE_DEBUG_FREEZE_CODE_HASH=1：code_sha256 已冻结为固定常量，"
            "不反映当前磁盘上的代码改动——仅供调试收敛逻辑时使用，正式出结果前必须"
            "取消设置这个环境变量并至少完整跑一次真正的哈希校验。"
        )
        _DEBUG_CODE_HASH_WARNED = True
    return "DEBUG_CODE_HASH_FROZEN_ABFE_DEBUG_FREEZE_CODE_HASH"


def _code_hash() -> str:
    # ===================== [2026-09-09] 已删除 =====================
    # 恒返回 None。此前它哈希的是**我们自己生成的中间产物 / 本仓库代码**，不是
    # 用户输入。每次它进入缓存身份，结果都一样：我们改一行代码、或做一个按设计
    # 修坐标的修复（PBC-01），用户已经烧掉的 GPU 时间就全部作废。
    #
    # 复发记录：code_sha256（2026-08-24）、system_xml_hash + positions_sha256
    # （2026-09-09，cyclod_ligand1/rep1 实测：pipeline 前一秒说"预平衡已完成、
    # 跳过重跑"，后一秒说"拒绝判定为已完成"）。
    #
    # 返回 None ⟹ 所有 payload 该字段为 None、所有比较 None == None 恒真，
    # 不再作废任何缓存，也不会 KeyError。这些 payload 本来就有显式协议版本号
    # 承担"算法变了"的信号，sha256 是多余的第二套机制。
    # 用户输入（gro/top/ligand）的绑定在 runabfe._sha256_file，与此无关。
    return None
    # ===============================================================
    """进程级代码指纹，只在本进程第一次调用时读盘计算一次并缓存。

    🔑 [live-edit 指纹漂移 bug] 之前每次调用都重新读盘哈希这几个源文件——
    但一个长时间运行的进程，其真正在执行的字节码在 import 时就已经固定，
    源文件之后被编辑（这个项目里开发时经常发生，同一个会话里就多次边跑
    边改）不会让运行中的进程重新加载。之前的写法会让同一个进程在不同时刻
    算出不同的 code_sha256——纯粹因为磁盘上的文件变了，跟这个进程实际在跑
    的代码毫无关系，会污染 stage/probe 缓存的失效判断（可能把同一进程内
    本该复用的旧结果误判为"协议不匹配"而白白重算，或者反过来掩盖两次不同
    进程之间代码其实不同）。改成只在本进程第一次用到时读盘一次、后续调用
    直接返回缓存值，让这个指纹真正反映"这个进程从 import 起就固定的代码"，
    而不是"调用这一刻磁盘上恰好是什么"。
    """
    debug_frozen = _debug_code_hash_frozen()
    if debug_frozen is not None:
        return debug_frozen
    global _CODE_HASH_CACHE
    if _CODE_HASH_CACHE is not None:
        return _CODE_HASH_CACHE
    base_dir = os.path.dirname(os.path.abspath(__file__))
    payload = {}
    for name in ("abfe_pipeline.py", "abfe_core.py", "ibs_engine.py", "abfe_preoptimizer.py"):
        path = os.path.join(base_dir, name)
        try:
            with open(path, "rb") as handle:
                payload[name] = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            payload[name] = None
    _CODE_HASH_CACHE = _sha256_text(json.dumps(payload, sort_keys=True))
    return _CODE_HASH_CACHE


PROTOCOL_FINGERPRINT_SCHEMA_VERSION = 1


def _file_sha256(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def _canonical_protocol_value(value):
    """Convert protocol inputs to deterministic, JSON-safe values."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"协议指纹不接受 NaN/Inf: {value!r}")
        return float(value)
    if isinstance(value, np.ndarray):
        return _canonical_protocol_value(value.tolist())
    if isinstance(value, dict):
        return {
            str(key): _canonical_protocol_value(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_protocol_value(item) for item in value]
    if isinstance(value, set):
        canonical = [_canonical_protocol_value(item) for item in value]
        return sorted(
            canonical,
            key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
        )
    if hasattr(value, "unit") and hasattr(value, "value_in_unit"):
        raw = value.value_in_unit(value.unit)
        return {
            "value": _canonical_protocol_value(raw),
            "unit": str(value.unit),
        }
    raise TypeError(
        f"协议指纹遇到不支持的值类型 {type(value).__name__}: {value!r}"
    )


def _protocol_fingerprint(payload: Dict) -> Dict:
    canonical = _canonical_protocol_value(payload)
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return {
        "schema_version": PROTOCOL_FINGERPRINT_SCHEMA_VERSION,
        "sha256": _sha256_text(encoded),
        # Payload is deliberately retained: a mismatch is auditable instead of
        # being an opaque hash-only cache miss.
        "payload": canonical,
    }


def _protocol_fingerprint_ignoring_code_hash(key):
    """比较两个 `_protocol_fingerprint(...)` 结果时忽略其中的 `code_sha256`。

    ## 为什么需要这个共享 helper（2026-08-24 事故）

    "不相关的 Python 文件改动不该让 resume 强制重算"这条理由，在这个文件里
    已经独立出现、独立修过至少两次——stage0 attachment（本文件另一处，`payload`
    里 pop 掉 `code_sha256` 后重算 `sha256`）和 `_is_pme_u_kn_cache_compatible`（同样
    pop 掉再比较，注释原话："the old global code hash caused every resume
    after any pipeline fix to recompute u_kn from all DCD frames"）。

    但 `_build_top_level_protocol_key`/stage1·stage2 的 `_stage_protocol_key`/
    traditional REMD 的 sampling fingerprint 这三处都各自漏掉了同一个修法，
    直接拿含 `code_sha256` 的 payload 做 `==`/`!=` 比较。2026-08-24 这次就是
    因为一次跟这几处协议指纹完全无关的代码修复（`ibs_engine.py` 里一处吞异常的
    bug）改了 `abfe_core.py`/`abfe_pipeline.py`/`ibs_engine.py` 的文件内容，
    `code_sha256` 随之改变，导致用户正在跑的 production resume 在这三处
    全部判定"协议指纹不匹配"，整段重新校验/运行——这正是前两次修复的注释里
    明确警告过的同一个失效模式，只是换了三个新的触发点。

    这里做成一个共享 helper，而不是继续在新的比较点各自重新发明一次同样的
    "pop payload 里的 code_sha256、重算 sha256" 逻辑——那正是这次会漏掉的原因：
    同一件事有多处独立实现，补一个漏一片。

    只对**存在** `payload["code_sha256"]` 的一侧生效；不存在时原样返回，
    不引入任何变化（对没有这个字段的新写法是无操作）。
    """
    if not isinstance(key, dict):
        return key
    payload = key.get("payload")
    if not isinstance(payload, dict) or "code_sha256" not in payload:
        return key
    stripped_payload = dict(payload)
    stripped_payload.pop("code_sha256", None)
    stripped_key = dict(key)
    stripped_key["payload"] = stripped_payload
    stripped_key["sha256"] = _sha256_text(
        json.dumps(
            _canonical_protocol_value(stripped_payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return stripped_key


class _Missing:
    """`_walk` 里表示"这一侧根本没有这个键"的哨兵。

    不用字符串 `"<missing>"`：那样一份真的存了字符串 `"<missing>"` 的 payload 会跟
    "键不存在"无法区分，而且 `repr` 出来带引号、读日志的人会以为值就是那串字。
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<缺失>"


_MISSING = _Missing()

_MISMATCH_VALUE_REPR_LIMIT = 120


def _brief_mismatch_value(value: Any, limit: int = _MISMATCH_VALUE_REPR_LIMIT) -> str:
    """把一个 diff 叶子压成**有界长度**的字符串。

    没有这一层，一条"缓存作废、重新跑"的日志能吐出几页文本。成因是 `_walk` 只在
    **两边都是 dict** 时才递归：只要有一边整个缺了某个键（典型是旧缓存里有
    `boresch_params.diagnostics`、新指纹里没有），另一边那棵完整的字典就会落到
    `a != b` 分支、被当成叶子原样 `repr` 出来。实测那条日志 1151 字符，而两边都有
    该键时只有 72 字符。

    截断后给的是**结构摘要**（有几个键 / 几项、键名前几个）而不是掐断的 `repr`：
    掐断的字典字面量既读不出全貌又不能复制粘贴，结构摘要至少能回答"是整块没了，
    还是里面某个字段变了"。完整 payload 仍逐字留在磁盘缓存文件里。
    """
    text = repr(value)
    if len(text) <= limit:
        return text
    if isinstance(value, dict):
        keys = sorted(map(str, value))
        head = ", ".join(keys[:6])
        more = f", …共 {len(keys)} 个键" if len(keys) > 6 else ""
        return f"<dict {len(keys)} 键: {head}{more}>"
    if isinstance(value, (list, tuple)):
        return f"<{type(value).__name__} {len(value)} 项>"
    return text[: max(1, limit - 1)] + "…"


def _summarize_protocol_mismatch(
    cached: Optional[Dict], current: Dict, max_diffs: int = 8
) -> str:
    """把两份 `_protocol_fingerprint(...)` 结果的差异压缩成一行摘要，而不是把
    整棵 payload（可能带着 Boresch harmonicity 诊断那种上千字符的嵌套 list）
    原样甩进日志。

    2026-08-27 之前，三处"协议指纹不匹配"的日志都是直接
    `f"缓存={cached_key}, 当前={current_key}"`——`cached_key`/`current_key`
    整个是 `{'schema_version', 'sha256', 'payload': {...}}`，`payload` 里嵌着
    完整的 Boresch 诊断分布（每个自由度的 fluctuation_distribution 明细）。
    结果就是一条"缓存作废，重新跑"的日志能吐出几页文本，读的人还是看不出
    到底是哪个字段变了。

    这里只递归 diff 两边 `payload` 里实际不同的叶子路径，值相同的子树完全
    跳过；超过 `max_diffs` 条差异时截断并注明还剩多少条没列出来。完整的
    payload 仍然逐字保留在磁盘上的缓存文件（`final_results.json` 等）里，
    "可审计"这一点没有丢——只是不再无差别地塞进控制台日志。
    """
    if not isinstance(cached, dict):
        return f"缓存协议指纹缺失或格式异常（{cached!r}）"

    def _walk(path: Tuple[str, ...], a: Any, b: Any, out: List[Tuple[str, Any, Any]]) -> None:
        if len(out) >= max_diffs:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if len(out) >= max_diffs:
                    return
                _walk(path + (str(key),), a.get(key, _MISSING), b.get(key, _MISSING), out)
        elif (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b)
        ):
            # 也要进 list：`boresch_harmonicity_check.fluctuation_distribution` 就是
            # 一个 list of dict，不进去的话一有差异就把整段甩进日志（而且指不出是哪个
            # 自由度的哪个统计量变了）。长度不同就没法逐项对齐，退化成只报长度。
            for index, (item_a, item_b) in enumerate(zip(a, b)):
                if len(out) >= max_diffs:
                    return
                _walk(path + (f"[{index}]",), item_a, item_b, out)
        elif a != b:
            out.append((".".join(path) or "<root>", a, b))

    diffs: List[Tuple[str, Any, Any]] = []
    _walk((), cached.get("payload", cached), current.get("payload", current), diffs)

    if not diffs:
        # payload 逐叶子比对完全一样，说明差异只可能在 schema_version 或哈希
        # 序列化逻辑本身，不是物理内容变了——这种情况本身就值得单独说清楚。
        return (
            "payload 内容逐项比对一致，但顶层 sha256 不同"
            f"（缓存={cached.get('sha256')!r}, 当前={current.get('sha256')!r}）"
            "——多半是 schema_version 或哈希序列化逻辑变了，不是物理内容变了"
        )

    truncated = len(diffs) >= max_diffs
    lines = [
        f"{p}: 缓存={_brief_mismatch_value(a)} -> 当前={_brief_mismatch_value(b)}"
        for p, a, b in diffs
    ]
    if truncated:
        lines.append(f"...（已截断，只列出前 {max_diffs} 条差异）")
    return "; ".join(lines)


_PREOPT_EQ_KEYS = (
    "r0", "thetaA0", "thetaB0", "phiA0", "phiB0", "phiC0",
)
_PREOPT_FC_KEYS = (
    "kr", "kthetaA", "kthetaB", "kphiA", "kphiB", "kphiC",
)
_PREOPT_EQ_ALIASES = {
    **{key: key for key in _PREOPT_EQ_KEYS},
    "r0_nm": "r0",
    "thetaA0_rad": "thetaA0",
    "thetaB0_rad": "thetaB0",
    "phiA0_rad": "phiA0",
    "phiB0_rad": "phiB0",
    "phiC0_rad": "phiC0",
}
_PREOPT_FC_ALIASES = {
    **{key: key for key in _PREOPT_FC_KEYS},
    "kr_kJ_mol_nm2": "kr",
    "kthetaA_kJ_mol_rad2": "kthetaA",
    "kthetaB_kJ_mol_rad2": "kthetaB",
    "kphiA_kJ_mol_rad2": "kphiA",
    "kphiB_kJ_mol_rad2": "kphiB",
    "kphiC_kJ_mol_rad2": "kphiC",
}


def _preopt_boresch_protocol_payload(boresch_params: Optional[Dict]) -> Optional[Dict]:
    """Return only Boresch fields that can identify the restraint Hamiltonian.

    Diagnostics, scores, provenance and timestamps are deliberately excluded:
    changing an explanation of the same restraint must not rerun λ pilot scans.
    """
    if not isinstance(boresch_params, dict):
        return None
    anchors = boresch_params.get("boresch_anchors", boresch_params)
    if not isinstance(anchors, dict):
        return None

    rec_idx = anchors.get("receptor_indices") or boresch_params.get(
        "receptor_indices", []
    )
    lig_idx = anchors.get("ligand_indices") or boresch_params.get(
        "ligand_indices", []
    )
    eq = anchors.get("equilibrium_values") or boresch_params.get(
        "equilibrium_values", {}
    )
    fc = anchors.get("force_constants") or boresch_params.get(
        "force_constants", {}
    )
    if not isinstance(eq, dict) or not isinstance(fc, dict):
        return None

    def _normalize(source, aliases):
        result = {}
        for raw_key, value in source.items():
            key = aliases.get(str(raw_key))
            if key is not None and key not in result:
                result[key] = value
        return result

    payload = {
        "receptor_indices": [int(i) for i in rec_idx],
        "ligand_indices": [int(i) for i in lig_idx],
        "equilibrium_values": _normalize(eq, _PREOPT_EQ_ALIASES),
        "force_constants": _normalize(fc, _PREOPT_FC_ALIASES),
    }
    if not any(payload[key] for key in (
        "receptor_indices", "ligand_indices", "equilibrium_values", "force_constants"
    )):
        return None
    return payload


def _protocol_key_differences(cached_protocol: Optional[Dict], current_protocol: Dict) -> List[str]:
    """Return concise, recursive field differences for cache diagnostics."""
    missing = object()
    old = cached_protocol.get("payload") if isinstance(cached_protocol, dict) else None
    new = current_protocol.get("payload") if isinstance(current_protocol, dict) else None
    if not isinstance(old, dict) or not isinstance(new, dict):
        return ["protocol payload: <missing or invalid> -> current fingerprint"]

    differences: List[str] = []

    def _walk(path: str, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right), key=str):
                _walk(
                    f"{path}.{key}" if path else str(key),
                    left.get(key, missing),
                    right.get(key, missing),
                )
            return
        if left is missing or right is missing or left != right:
            left_text = "<missing>" if left is missing else repr(left)
            right_text = "<missing>" if right is missing else repr(right)
            differences.append(f"{path}: {left_text} -> {right_text}")

    _walk("", old, new)
    return differences


def _package_version(package_name: str) -> Optional[str]:
    try:
        from importlib import metadata
        return metadata.version(package_name)
    except Exception:
        return None


def _collect_pipeline_provenance(
    *,
    config: Optional[Dict],
    system: Optional[openmm.System],
    topology: Optional[app.Topology],
    positions,
    command_line: Optional[List[str]] = None,
) -> Dict:
    env_seed_keys = (
        "OPENMM_RANDOM_SEED",
        "ABFE_RANDOM_SEED",
        "IBS_RANDOM_SEED",
        "PYTHONHASHSEED",
    )
    return {
        "config": config or {},
        "command_line": command_line if command_line is not None else sys.argv,
        "hashes": {
            "system_xml_sha256": _system_xml_hash(system),
            "topology_sha256": _topology_hash(topology),
            "coordinates_nm_sha256": _positions_hash(positions),
            "code_sha256": _code_hash(),
        },
        "random_seeds": {
            key: os.environ.get(key)
            for key in env_seed_keys
            if os.environ.get(key) is not None
        },
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "openmm": getattr(openmm, "__version__", None),
            "numpy": getattr(np, "__version__", None),
            "pymbar": _package_version("pymbar"),
            "mdtraj": _package_version("mdtraj"),
        },
        "thermodynamic_cycle": THERMODYNAMIC_CYCLE_DOC,
    }


# 🔑 [2026-12-06 #149 / ACCURACY-1003 A5] 已提交生产盒的体积核对（stage / final 缓存早退用）。
# 不进任何协议指纹（进了就会让全部既有缓存失配）；作为单独字段写进 stage 缓存、
# final_results.json 与 analysis_context.json，复用前和当前盒比。
# 返回 "match" / "mismatch" / "unverified"（任一侧没有记录 ⟹ 未验证，照常复用并标出来）。
PRODUCTION_BOX_VOLUME_REL_TOL = 1e-9  # 与窗口层盒体积门同一容差（ibs_engine `box_volume_match`）


def _production_box_volume_status(recorded, current) -> str:
    if recorded is None or current is None:
        return "unverified"
    return "match" if math.isclose(float(recorded), float(current),
                                   rel_tol=PRODUCTION_BOX_VOLUME_REL_TOL) else "mismatch"


def _box_volume_nm3(box) -> Optional[float]:
    if box is None:
        return None
    try:
        arr = np.asarray([v.value_in_unit(unit.nanometer) for v in box], dtype=np.float64)
    except AttributeError:
        arr = np.asarray(box, dtype=np.float64)
    return float(abs(np.linalg.det(arr)))


def _stage_sampling_identity_sha256(stage_protocol_key) -> Optional[str]:
    """vanishing 窗口采样身份（`_stage_window_sampling_identity`：剔掉预算/门槛/路径形状）的 sha256。
    来源是用户输入派生的协议指纹，不是自产产物。"""
    if stage_protocol_key is None:
        return None
    ident = _stage_window_sampling_identity(stage_protocol_key)
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _stage2_rounds_identity(pipeline) -> Dict[str, Any]:
    """[2026-12-06 #146 / ACCURACY-1003 A1] 账本绑定的身份：vanishing 采样协议 + 已提交生产盒。"""
    key = (getattr(pipeline, "_analysis_stage_protocols", None) or {}).get("vanishing")
    return {
        "stage_sampling_identity_sha256": _stage_sampling_identity_sha256(key),
        "production_box_volume_nm3": _box_volume_nm3(getattr(pipeline, "box_vectors", None)),
    }


def _stage2_rounds_identity_status(recorded: Dict[str, Any], current: Dict[str, Any]) -> str:
    """"match" / "mismatch" / "unverified"：任一项两侧都有且不同 ⟹ mismatch；有缺 ⟹ unverified。"""
    a, b = recorded.get("stage_sampling_identity_sha256"), current.get("stage_sampling_identity_sha256")
    sha = "unverified" if a is None or b is None else ("match" if a == b else "mismatch")
    box = _production_box_volume_status(recorded.get("production_box_volume_nm3"),
                                        current.get("production_box_volume_nm3"))
    if "mismatch" in (sha, box):
        return "mismatch"
    return "match" if (sha, box) == ("match", "match") else "unverified"


def _pme_u_kn_meta_payload(
    n_states: int,
    lambdas_coul: List[float],
    lambdas_vdw: List[float],
    temperature_k: float,
    system: Optional[openmm.System],
    topology: Optional[app.Topology],
    ligand_indices: Optional[List[int]],
    boresch_params: Optional[Dict],
    coion_identity: Optional[Dict] = None,
) -> Dict:
    boresch_sig = None
    if boresch_params:
        boresch_sig = {
            "receptor_indices": [int(i) for i in boresch_params.get("receptor_indices", [])],
            "ligand_indices": [int(i) for i in boresch_params.get("ligand_indices", [])],
            "equilibrium_values": {
                str(k): round(float(v), 8)
                for k, v in (boresch_params.get("equilibrium_values") or {}).items()
            },
            "force_constants": {
                str(k): round(float(v), 8)
                for k, v in (boresch_params.get("force_constants") or {}).items()
            },
        }
    payload = {
        "model_version": PME_DECHARGE_MODEL_VERSION,
        "n_states": int(n_states),
        "temperature_k": round(float(temperature_k), 6),
        "lambdas_coul": _lambda_signature(lambdas_coul),
        "lambdas_vdw": _lambda_signature(lambdas_vdw),
        "n_particles": int(system.getNumParticles()) if system is not None else None,
        "n_forces": int(system.getNumForces()) if system is not None else None,
        "system_xml_sha256": _system_xml_hash(system),
        "topology_sha256": _topology_hash(topology),
        "code_sha256": _code_hash(),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "openmm": getattr(openmm, "__version__", None),
            "pymbar": _package_version("pymbar"),
        },
        "ligand_indices": [int(i) for i in (ligand_indices or [])],
        "boresch": boresch_sig,
    }
    if coion_identity is not None:
        payload["coion_identity"] = coion_identity
    return payload


# 🔑 [ESTIMATOR_ANALYSIS_PROTOCOL_VERSION=2, 2026-07-28] charging（decharging 腿）
# 的估计量口径。**只用于 stage1 = charging**，vdW/stage2 与此无关（那条腿只能用
# TMBAR，见 ibs_engine.ESTIMATOR_ANALYSIS_PROTOCOL_VERSION 的注释）。
#
# 主值改成相邻 BAR 的依据（2026-07-28 实测同一批 u_kn）：
#   相邻 BAR 65.0762±0.6148 / 重加权 FD-TI 65.1262 / 全帧 MBAR 65.0032 三者一致，
#   而**去相关 MBAR 64.4113** 偏低 0.6649；溶剂腿同样偏低 0.5252。
#   根因是自相关子采样在有限样本下选帧不稳定（丢帧后那个子集不稳），**不是 MBAR
#   有偏**。BAR 逐边只用相邻两态自己的样本，不受全局选帧影响。
# ⚠️ 两条腿的偏移基本抵消：净移动只有 (0.5252−0.6649)/4.184 = **−0.033 kcal/mol**。
#   这是个真问题，但**不是** result.txt 那 1.3 kcal charging 缺口的解释。
CHARGING_TI_GATE_TOL_KJ_MOL = 0.5


def _CHARGING_ESTIMATOR_KWARGS(lambdas_coul: Sequence[float]) -> Dict:
    """decharging 腿两处 `analyzer.solve()` 共用的估计量参数。

    抽成一个函数而不是在两处各写一遍：缓存命中路径与正常路径必须用**完全相同**的
    口径，否则 resume 与首次运行会报出两个不同定义的 ΔG。

    `ti_gate_tolerance_kJ_mol` 必须显式给：实测 |BAR−FD-TI| = 0.050（复合物）/
    0.226（溶剂）kJ/mol。0.5 是绝对下限；实际判据是
    `max(0.5, 3*sigma_BAR)`，当前两腿约为 1.84 / 1.98 kJ/mol。
    **刻意不沿用 attachment 的 `ATTACHMENT_BAR_TI_ABS_TOL_KJ = 1.0`**——两条腿的
    量级与 TI 变体都不同。
    """
    return dict(
        primary_estimator="adjacent_bar",
        # 真实（非均匀）λ 表。FD-TI 的中心差分必须用它，不能用态序号。
        lambdas=[float(x) for x in lambdas_coul],
        ti_gate_tolerance_kJ_mol=CHARGING_TI_GATE_TOL_KJ_MOL,
        # 四个口径全部落盘：主值换了，旧口径必须留下可比的痕迹。
        crosschecks=True,
    )


def _is_pme_u_kn_cache_compatible(
    stage_output_dir: str,
    stage_name: str,
    n_states: int,
    lambdas_coul: List[float],
    lambdas_vdw: List[float],
    temperature_k: float,
    system: Optional[openmm.System],
    topology: Optional[app.Topology],
    ligand_indices: Optional[List[int]],
    boresch_params: Optional[Dict],
    coion_identity: Optional[Dict] = None,
) -> bool:
    meta_path = _pme_u_kn_meta_path(stage_output_dir, stage_name)
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = _pme_u_kn_meta_payload(
            n_states=n_states,
            lambdas_coul=lambdas_coul,
            lambdas_vdw=lambdas_vdw,
            temperature_k=temperature_k,
            system=system,
            topology=topology,
            ligand_indices=ligand_indices,
            boresch_params=boresch_params,
            coion_identity=coion_identity,
        )
        # The explicit PME model version is the cache invalidation contract.
        # Do not invalidate expensive offline energy caches merely because an
        # unrelated Python file changed (the old global code hash caused every
        # resume after any pipeline fix to recompute u_kn from all DCD frames).
        # Keep accepting legacy metadata that still contains the old hash.
        meta.pop("code_sha256", None)
        expected.pop("code_sha256", None)
        # [2026-12-06 #152] `runtime`（python / 内核 / openmm / pymbar 版本串）不是用户
        # 输入：换节点内核串就变，原先会让缓存必失配、u_kn 白白重算并误报「不兼容」。
        # 留在 meta 里作诊断，不参与比较。
        meta.pop("runtime", None)
        expected.pop("runtime", None)
        if coion_identity is not None and not isinstance(
            meta.get("coion_identity"), dict
        ):
            return False
        return meta == expected
    except Exception:
        return False


def _write_pme_u_kn_meta(
    stage_output_dir: str,
    stage_name: str,
    n_states: int,
    lambdas_coul: List[float],
    lambdas_vdw: List[float],
    temperature_k: float,
    system: Optional[openmm.System],
    topology: Optional[app.Topology],
    ligand_indices: Optional[List[int]],
    boresch_params: Optional[Dict],
    coion_identity: Optional[Dict] = None,
) -> None:
    meta_path = _pme_u_kn_meta_path(stage_output_dir, stage_name)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            _pme_u_kn_meta_payload(
                n_states=n_states,
                lambdas_coul=lambdas_coul,
                lambdas_vdw=lambdas_vdw,
                temperature_k=temperature_k,
                system=system,
                topology=topology,
                ligand_indices=ligand_indices,
                boresch_params=boresch_params,
                coion_identity=coion_identity,
            ),
            f,
            indent=2,
        )


def _has_valid_boresch_restraint(params: Optional[Dict]) -> bool:
    """仅当 Boresch 参数包含完整 3+3 锚点时才认为可启用。"""
    if not isinstance(params, dict):
        return False
    rec_idx = params.get("receptor_indices") or []
    lig_idx = params.get("ligand_indices") or []
    return len(rec_idx) == 3 and len(lig_idx) == 3


class _PipelineStateLock:
    """`pipeline_state.json` 的短时互斥锁。

    🔑 [RELEASE_READINESS R2 + 0831issue P2] 三处修正，全部朝"只在**能证明**锁已经
    没有主人时才敢删"的方向收紧：

    1. **`PermissionError` 分支原来不可达。** 它是 `OSError` 的子类，写在 `except
       OSError` 之后永远轮不到，于是"权限不足、无法判断"被当成"进程已退出"，
       stale-lock 清理可能删掉仍在使用的锁。现在按 `ProcessLookupError`（确认不
       存在）/ `PermissionError`（存在但不属于本用户）/ 其它 `OSError`（判不了）
       三类分开处理，只有第一类算 stale。
    2. **建锁与写 PID 之间有竞态。** `O_CREAT|O_EXCL` 成功之后才写 PID，另一个进程
       在这个窗口里读到空文件会得出 `pid=-1` 并把 A 的锁删掉 → 双持锁。现在读到
       空/不可解析的 payload 时不立即判 stale，而是要求该文件的 mtime 已经老于
       `_EMPTY_PAYLOAD_GRACE_S`；正常竞态窗口是微秒级，宽限期足以覆盖。
    3. **共享文件系统上 PID 不可跨节点比较。** payload 改为 JSON
       `{"pid": ..., "hostname": ...}`（仍然兼容旧的裸整数写法）。hostname 与本机
       不一致时一律视为"还活着"，绝不删别的节点的锁。

    这些都不改变正常路径的行为（无竞争时照常获取/释放），只改变"判不了"时的默认。
    """

    # 建锁与写 payload 之间的竞态窗口是微秒级；给足宽限期，避免把正在建的锁
    # 当成残留锁删掉。同时仍然能清理"进程建了锁就被 kill -9"留下的空文件。
    _EMPTY_PAYLOAD_GRACE_S = 30.0

    def __init__(self, path: str, timeout_s: float = 10.0, poll_s: float = 0.05):
        self.path = path
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.fd = None

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        """只有**确认该 PID 不存在**时才返回 False；判不了一律 True（保守）。"""
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            # 唯一能确认"这个 PID 已经没了"的信号。
            return False
        except PermissionError:
            # 进程存在，只是不属于本用户 —— 必须算活着。
            return True
        except OSError:
            # 其它 errno（EINVAL 等）说明我们判不了，不能据此删锁。
            return True
        return True

    @staticmethod
    def _own_hostname() -> str:
        try:
            return socket.gethostname()
        except Exception:
            return ""

    def _lock_payload(self) -> str:
        return json.dumps(
            {"pid": int(os.getpid()), "hostname": self._own_hostname()},
            ensure_ascii=False,
        )

    def _read_lock_owner(self) -> Tuple[Optional[int], Optional[str], bool]:
        """返回 `(pid, hostname, payload_present)`。

        `payload_present=False` 表示文件存在但内容为空或无法解析 —— 可能是竞态中的
        锁，也可能是被 kill -9 留下的空壳，由调用方结合 mtime 决定。
        兼容旧格式：裸十进制整数即 PID，hostname 未知（None）。
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                payload = f.read().strip()
        except OSError:
            return None, None, False
        if not payload:
            return None, None, False
        try:
            parsed = json.loads(payload)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            try:
                pid = int(parsed.get("pid", -1))
            except (TypeError, ValueError):
                return None, None, False
            hostname = parsed.get("hostname")
            return pid, (str(hostname) if hostname else None), True
        # 旧格式：裸 PID，没有 hostname 信息。
        try:
            return int(payload), None, True
        except ValueError:
            return None, None, False

    def _break_stale_lock_if_needed(self) -> None:
        pid, hostname, payload_present = self._read_lock_owner()

        if not payload_present:
            # 竞态窗口：锁刚被 O_EXCL 建立、payload 还没写完。只有明显老于宽限期
            # 的空文件才当残留处理。
            try:
                age = time.time() - os.path.getmtime(self.path)
            except OSError:
                return
            if age < self._EMPTY_PAYLOAD_GRACE_S:
                return
        else:
            own_host = self._own_hostname()
            if hostname and own_host and hostname != own_host:
                # 共享文件系统：别的节点的 PID 在本机毫无意义，绝不据此删锁。
                return
            if pid is not None and pid > 0 and self._pid_is_alive(pid):
                return

        try:
            if os.path.exists(self.path):
                os.remove(self.path)
        except Exception:
            pass

    def __enter__(self):
        deadline = time.time() + self.timeout_s
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self.fd, self._lock_payload().encode("utf-8"))
                # payload 必须真的落到文件里，别人才判断得了归属；这条锁只活几十
                # 毫秒，一次 fsync 的代价可以忽略。
                try:
                    os.fsync(self.fd)
                except OSError:
                    pass
                return self
            except FileExistsError:
                self._break_stale_lock_if_needed()
                if time.time() >= deadline:
                    raise TimeoutError(f"获取状态文件锁超时: {self.path}")
                time.sleep(self.poll_s)

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            if os.path.exists(self.path):
                os.remove(self.path)
        except Exception:
            pass


class TerminationRequested(BaseException):
    """收到 SIGTERM/SIGINT。用异常而不是 `sys.exit`，好让 `finally` 链跑完。

    🔑 [2026-09-10] 基类必须是 `BaseException`，不能是 `Exception`/`RuntimeError`。

    本仓有 ~220 处 `except Exception` 的 fail-open 兜底（ibs_engine 100、
    abfe_pipeline 76、runabfe 21、abfe_core 19、abfe_preoptimizer 7），全仓
    `except KeyboardInterrupt` 则是 **0** 处 —— 也就是说这些兜底从来没打算接住
    "用户要停"。改动前 Ctrl-C 抛的 `KeyboardInterrupt` 是 `BaseException` 子类，
    能干净地穿透它们；一旦让 `TerminationRequested` 变成 `Exception` 子类，
    这 220 处会**逐个把停机信号当成一次普通失败吞掉**。实测过两个具体后果：

      * `_is_traj_valid` 的 `except Exception: return False` —— Ctrl-C 恰好打在
        读 DCD 时，一条**完好**的轨迹被判成损坏，下游重跑该窗口；
      * `get_device_strategy` 的 `except Exception` —— Ctrl-C 打在 CUDA 探测的
        那几毫秒里，整条生产**静默降级到 CPU** 跑完，还会警告"CUDA 平台不可用"。

    净效果是既停不下来、又新增了一批"按了 Ctrl-C 反而算错"的路径。
    `BaseException` 保留了原本的穿透语义，`finally` / `with` 链照样跑。
    """


@contextlib.contextmanager
def graceful_termination(log=print):
    """把 SIGTERM / SIGINT 变成一次**有记录、会清理**的退出（ATT-23 / issue #142）。

    ## 它做什么

    默认的 SIGTERM 处理是直接终止进程：所有 `finally` 一个都不跑 —— 输出目录锁
    不释放、Context 不销毁、DCDReporter 的收尾不执行、日志里连"我被信号杀了"
    这句都没有。2026-09-09 那次作业就是这样消失的：两个 log 停在同一行，
    没有 traceback，事后完全分不清是崩了、挂了、还是被杀了。

    改成抛 `TerminationRequested`：Python 会在下一个字节码边界抛出，既有的
    `finally` / `with` 链照常执行，退出前留下"第几号信号、什么时候"。

    ## 它**不**做什么

    **不新增任何 stage 中途的 checkpoint。** issue 里"graceful checkpoint-on-stop"
    的字面目标需要在采样循环内部插入落盘点，那是另一件事。这里只保证：
    已经写好的那些 `finally`（释放锁、销毁 Context、reporter 收尾）真的会跑，
    以及这次死亡在日志里留痕。别把它当成"随时可以 kill 而不丢进度"。

    ## 为什么捕不到 OOM killer

    OOM killer 发的是 **SIGKILL**，内核直接回收，任何语言都装不上处理器。
    要防的是"内存被吃光"本身（见 `_host_memory_mib()` 打点与
    `compute_u_kn` 的 worker 内存预算），不是在这里。
    """
    previous = install_termination_handlers(log)
    try:
        yield
    finally:
        import signal as _signal

        for sig, handler in previous.items():
            try:
                _signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def install_termination_handlers(log=print) -> Dict:
    """装上 SIGTERM/SIGINT 处理器，返回被替换掉的旧处理器（供还原）。

    语义与 `graceful_termination` 完全一致，只是不自动还原 —— 给 `main()` 这种
    "装上就用到进程结束"的场景用，免得为了一个 `with` 把整个主函数重缩进。
    """
    import signal as _signal

    previous = {}

    def _handler(signum, _frame):
        name = _signal.Signals(signum).name
        log(f"  [信号] 收到 {name}（{signum}）——开始有序退出，执行既有清理链。")
        # 措辞要准：这条信息是在**抛出的那一刻**打的，清理链还没跑；而且输出目录
        # 独占锁已经不存在了（见 guard_run_directory）。原来那句"已执行既有清理
        # （释放输出目录锁、…）"两处都是假的，读日志的人会据此以为锁被正常释放过。
        raise TerminationRequested(
            f"收到 {name}；开始有序退出，既有的 finally / with 清理链"
            "（销毁 Context、reporter 收尾）将照常执行。"
            "注意：本次退出**没有**新增 stage 中途 checkpoint，未落盘的采样进度会丢。"
        )

    for sig in (_signal.SIGTERM, _signal.SIGINT):
        try:
            previous[sig] = _signal.signal(sig, _handler)
        except (ValueError, OSError):
            # 非主线程 / 平台不支持：不装就是了，不该因此拦住整次运行。
            pass
    return previous


def guard_run_directory(output_dir: str, log=print) -> None:
    """接管 SIGTERM/SIGINT，让既有清理链跑完。

    这里曾经还取一把 `--output` 目录独占锁。删了：进程崩掉或被 SIGKILL 时锁文件
    残留，而 stale 判定在共享盘上判不出来（PID 跨节点无意义、hostname 不同一律
    当活着），于是 `--resume` 永远进不来 —— 锁挡住的是续跑本身。
    """
    install_termination_handlers(log)
    log(f"  [作业防护] 已接管 SIGTERM/SIGINT: {output_dir}")
    return None


def estimate_stage_trajectory_bytes(
    n_states: int, n_steps: int, save_interval: int, n_atoms: int
) -> int:
    """一个 stage 的 DCD 大概要占多少字节。

    DCD 每帧每原子 3 个 float32 = 12 B，外加每帧几十字节的头，这里按 12 B/原子
    算再加 5% 余量 —— 预检只需要量级对，不需要精确。
    """
    frames_per_state = max(1, int(n_steps) // max(1, int(save_interval)))
    per_frame = max(1, int(n_atoms)) * 3 * 4
    return int(max(1, int(n_states)) * frames_per_state * per_frame * 1.05)


def ensure_free_disk_for_stage(
    output_dir: str, required_bytes: int, label: str, log=print
) -> None:
    """stage 开跑前检查剩余空间；不够就**在烧 GPU 之前**失败（ATT-23 / issue #142）。

    原来全仓只有 `abfe_diagnostics.py` 的 `doctor` 只读体检里出现过
    `shutil.disk_usage`，运行前没有任何预检 —— 盘满是在跑了几小时之后、
    DCDReporter 写到一半时才发现的，那时轨迹已经截断、checkpoint 可能半截。

    要求 `free >= required * 2`：留一倍余量给 checkpoint、能量日志、
    以及同一个盘上别的作业。
    """
    try:
        usage = shutil.disk_usage(output_dir)
    except OSError as exc:
        log(f"  [WARN] {label}：读不到 {output_dir} 的磁盘用量（{exc}），跳过预检。")
        return
    needed = int(required_bytes) * 2
    if usage.free >= needed:
        log(
            f"  [磁盘预检] {label}: 预计产出 {required_bytes / 2**30:.2f} GiB，"
            f"可用 {usage.free / 2**30:.1f} GiB —— 通过。"
        )
        return
    raise RuntimeError(
        f"{label}：磁盘空间不足，拒绝开跑（fail closed）。\n"
        f"    目录 {output_dir}\n"
        f"    预计本 stage 产出 {required_bytes / 2**30:.2f} GiB，"
        f"按 2× 余量需要 {needed / 2**30:.2f} GiB，实际可用 "
        f"{usage.free / 2**30:.2f} GiB。\n"
        "  在这里失败，比跑几小时之后 DCD 写到一半被截断要好 —— 那种截断"
        "还会让下次 resume 把半截轨迹当成'已存在'。"
    )


#============================================================================
# 辅助函数：统一 Simulation Reporter 挂载工具 (Step 1)
#============================================================================
def attach_simulation_reporters(
    simulation: app.Simulation,
    prefix: str,
    output_dir: str,
    traj_interval: int = 5000,      # 轨迹保存间隔 (步)
    energy_interval: int = 1000,    # 能量日志间隔
    chk_interval: int = 10000,      # Checkpoint 间隔
    append_traj: bool = False
):
    """为任意 Simulation 实例统一挂载轨迹、能量、Checkpoint Reporter"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 轨迹
    dcd_path = os.path.join(output_dir, f"{prefix}_traj.dcd")
    simulation.reporters.append(app.DCDReporter(dcd_path, traj_interval, append=append_traj, enforcePeriodicBox=False))
    
    # 2. 能量日志 (包含势能、温度、密度等)
    log_path = os.path.join(output_dir, f"{prefix}_energy.log")
    simulation.reporters.append(app.StateDataReporter(
        log_path, energy_interval,
        step=True, time=True, potentialEnergy=True, temperature=True,
        volume=True, density=True, speed=True, separator="	",
        totalSteps=simulation.currentStep + 10000000  # 防截断
    ))
    
    # 3. Checkpoint
    chk_path = os.path.join(output_dir, f"{prefix}.chk")
    simulation.reporters.append(app.CheckpointReporter(chk_path, chk_interval))
    
    return dcd_path, log_path, chk_path

#============================================================================
# 辅助函数：Checkpoint 与轨迹完整性校验 (Step 3)
#============================================================================
# ---------------------------------------------------------------------------
# 跨 platform 的 checkpoint 迁移
# ---------------------------------------------------------------------------
# 🔑 [2026-09-01] "这个 checkpoint 是别的 platform 写的" 和 "这个 checkpoint 坏了"
# 是两件事，此前被同一个 `except Exception: return False` 吞成一件。
#
# 4W53 实测：`checkpoints/pre_equil.chk` 文件头是 `CPUB`，OpenMM 报
#   loadCheckpoint: Checkpoint was created with a different Platform: CPU
# 成因是那次运行开始时 CUDA 没被检测到、强制降级到 CPU 跑完了预平衡（该误降级
# 已于同日修复）。现在 CUDA 认得出来了，于是这份**完好**的 checkpoint 载不进
# CUDA context，`equilibrium_is_done` 判成"没做完"，要重跑 5,000,000 步预平衡。
#
# 迁移做法：用同一个 System + 同一个（反序列化出来的）Integrator，在 checkpoint
# 自己的 platform 上建一个一次性 Simulation 载入，取出 State 再 setState 到目标
# Context，并搬运 step count 与 time。
#
# **迁移得到什么、丢什么，说清楚：**
#   搬过去了：坐标、速度、周期盒、全部全局参数（含 λ、Boresch scale 等）、
#             已完成步数、模拟时间 —— 也就是全部**物理**状态。
#   搬不过去：Integrator 内部的随机数流（State 不含它）。
#   代价评估：Langevin 的 RNG 流不是体系的物理状态；从同一个 (x, v) 用新的随机
#             流继续积分，仍然是同一个系综的合法续算，丢的是**逐位可复现性**，
#             不是正确性。而不迁移的代价是整段轨迹作废、从初始坐标重跑 —— 那才
#             是真正丢状态。所以迁移严格优于现状。
#   迁移发生时会打醒目警告并写进 `checkpoint_platform_migration` 供 provenance
#   追溯，绝不静默。
_CHECKPOINT_PLATFORM_MISMATCH_RE = re.compile(
    r"created with a different Platform:\s*([A-Za-z0-9_]+)"
)


def _checkpoint_source_platform(exc) -> Optional[str]:
    """从 OpenMM 的报错里认出 checkpoint 自己的 platform；不是这个原因则 None。"""
    m = _CHECKPOINT_PLATFORM_MISMATCH_RE.search(str(exc))
    return m.group(1) if m else None


def load_checkpoint_with_platform_migration(simulation, chk_path: str) -> str:
    """把 checkpoint 载入 ``simulation``，必要时跨 platform 迁移。

    返回 ``"native"`` 或 ``"migrated:<源 platform>"``。
    只有 platform 不匹配这一种失败会走迁移；其它异常原样抛出（损坏、System 不符
    等仍然 fail-closed）。
    """
    try:
        simulation.loadCheckpoint(chk_path)
        return "native"
    except Exception as exc:  # noqa: BLE001 - 需要看异常内容才能分类
        source_platform = _checkpoint_source_platform(exc)
        if source_platform is None:
            raise

    import openmm.app as _app

    probe_system = openmm.XmlSerializer.clone(simulation.system)
    probe_integrator = openmm.XmlSerializer.clone(simulation.integrator)
    probe = _app.Simulation(
        simulation.topology,
        probe_system,
        probe_integrator,
        openmm.Platform.getPlatformByName(source_platform),
    )
    probe.loadCheckpoint(chk_path)
    state = probe.context.getState(
        getPositions=True,
        getVelocities=True,
        getParameters=True,
        enforcePeriodicBox=False,
    )
    # ⚠️ 这里**不能**用 `context.setState(state)` 一把梭：它会把 checkpoint 里的
    # 全局参数整表往目标 context 上灌，目标少任何一个就抛
    # "Called setParameter() with invalid parameter name: ..." —— 而更危险的是
    # 反过来：如果哪天它改成宽容模式，一个被静默丢掉的全局参数（λ_vdw、
    # λ_shield、Boresch scale 都是全局参数）就是一个静默的正确性 bug。
    # 所以逐项搬，并且**缺任何一个参数就 fail-closed**，把名字列出来。
    source_parameters = dict(state.getParameters())
    target_parameters = set(simulation.context.getParameters().keys())
    missing = sorted(set(source_parameters) - target_parameters)
    if missing:
        raise RuntimeError(
            f"checkpoint（{source_platform} 平台写入）带有目标 Context 不认识的全局参数 "
            f"{missing}；这说明两边的 System 不是同一个（例如缺 barostat 或缺某个 "
            "λ 控制的力），拒绝迁移 —— 静默丢掉全局参数会直接算错。"
        )
    simulation.context.setPositions(state.getPositions())
    simulation.context.setVelocities(state.getVelocities())
    simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    for name, value in source_parameters.items():
        simulation.context.setParameter(name, value)
    # 上面这些都不搬步数/时间，但它们决定"还剩多少步"，必须一起搬。
    simulation.context.setStepCount(probe.context.getStepCount())
    simulation.context.setTime(probe.context.getTime())
    simulation.currentStep = probe.context.getStepCount()
    del probe
    return f"migrated:{source_platform}"


def _is_checkpoint_valid(
    chk_path: str,
    simulation=None,
    load_checkpoint=None,
) -> bool:
    """Return whether a checkpoint can be loaded by its target ``Simulation``.

    OpenMM checkpoints are opaque, platform/version dependent binary state.
    File size, a seek, or a magic prefix cannot establish that they belong to
    the current System/Context.  Consequently this helper is deliberately
    fail-closed when no target loader is supplied.  Callers that need to make
    a resume/append decision must call ``simulation.loadCheckpoint`` on the
    target Simulation and use that successful call as the authority.
    """
    if not os.path.isfile(chk_path):
        return False
    try:
        if os.path.getsize(chk_path) <= 0:
            return False
    except OSError:
        return False

    if load_checkpoint is None:
        load_checkpoint = getattr(simulation, "loadCheckpoint", None)
    if not callable(load_checkpoint):
        return False
    try:
        load_checkpoint(chk_path)
    except Exception as exc:  # noqa: BLE001 - 需要区分"别的 platform 写的"与"坏了"
        # platform 不匹配不等于无效：只要能在源 platform 上载入并把 State 迁过来，
        # 这份 checkpoint 就是完好且可用的。simulation 为 None（调用方只给了裸
        # load_checkpoint 函数）时无法迁移，维持原来的 fail-closed。
        if simulation is None or _checkpoint_source_platform(exc) is None:
            return False
        try:
            load_checkpoint_with_platform_migration(simulation, chk_path)
        except Exception:
            return False
    return True


def _is_traj_valid(
    dcd_path: str,
    min_frames: int = 1,
    topology=None,
) -> bool:
    """Validate a DCD with MDTraj's real low-level reader, fail-closed.

    ``DCDTrajectoryFile`` is used lazily so a topology is not required merely
    to authenticate a DCD stream.  Its read operation must consume all frames
    through EOF; reader failures (including truncated records), missing MDTraj,
    and files with fewer than ``min_frames`` are invalid.  A supplied topology
    is used only for an optional atom-count check.  There is deliberately no
    magic-byte, file-size, or dependency-free parser fallback here: those
    checks cannot establish that an opaque DCD is complete.
    """
    if not os.path.isfile(dcd_path):
        return False
    try:
        required_frames = max(0, int(min_frames))
        file_size = os.path.getsize(dcd_path)
    except (OSError, TypeError, ValueError):
        return False
    if file_size <= 0:
        return False

    # Keep MDTraj lazy so importing this module does not make it a hard
    # dependency.  The low-level reader does not require a topology and, unlike
    # a header/size heuristic, validates every record while reading to EOF.
    try:
        import mdtraj as md

        formats = getattr(md, "formats", None)
        reader_factory = getattr(formats, "DCDTrajectoryFile", None)
        if not callable(reader_factory):
            return False

        expected_atoms = None
        if topology is not None:
            get_num_atoms = getattr(topology, "getNumAtoms", None)
            if callable(get_num_atoms):
                expected_atoms = int(get_num_atoms())
            elif hasattr(topology, "n_atoms"):
                expected_atoms = int(topology.n_atoms)

        # 🔑 [2026-09-09] 原来是一次裸 `active_reader.read()` —— 为了"证明这条 DCD
        # 能读到 EOF"，把**整条轨迹**拉进宿主内存。这个函数在一次运行里被调很多次
        # （`_all_remd_trajs_valid` 每个 replica 一次，decharging 的 resume 路径整套
        # 走两遍；`runabfe.equilibrium_is_done` 还会对 pre_equilibration.dcd 调），
        # 而它紧挨着 Stage 1 建 replica —— 正是 std::bad_alloc 出现的窗口。
        # 分块读语义完全一样：仍然逐记录读到 EOF，截断记录照样在 read() 里抛，
        # 只是峰值从 O(整条轨迹) 降到 O(一块)。
        # 一次读多少帧按内存预算自适应，用 `abfe_core.frames_per_chunk`（与回卷复查、
        # LJ 尾项共用同一套预算算术，不在这里另搓一份）。每帧 float32 =
        # n_atoms × 3 × 4 B，1 GiB 预算下 30710 原子约 2850 帧/块、75000 原子约 1160 帧/块。
        # 下限 500 帧：小体系别退化成一堆小 read。读不到 n_atoms 就用它。
        def _frames_per_read(active_reader) -> int:
            n_atoms_hint = getattr(active_reader, "n_atoms", None)
            if not n_atoms_hint:
                return 500
            return frames_per_chunk(int(n_atoms_hint) * 3 * 4, minimum=500)

        def _consume_to_eof(active_reader):
            frames_per_read = _frames_per_read(active_reader)
            frames_seen = 0
            atoms_seen = None
            # 不是所有 reader 都接 `n_frames`（测试里的低层 reader 替身就只有
            # 无参 `read()`）。第一次遇到 TypeError 就退回"一次读完"，
            # 行为与分块之前完全一致。
            chunked = True
            while True:
                if chunked:
                    try:
                        payload = active_reader.read(n_frames=frames_per_read)
                    except TypeError:
                        chunked = False
                        payload = active_reader.read()
                else:
                    payload = active_reader.read()
                coordinates = (
                    payload[0] if isinstance(payload, (tuple, list)) and payload else payload
                )
                if coordinates is None:
                    break
                shape = getattr(coordinates, "shape", None)
                if shape is not None:
                    if len(shape) < 1:
                        break
                    n_here = int(shape[0])
                    if atoms_seen is None and len(shape) >= 2:
                        atoms_seen = int(shape[1])
                else:
                    n_here = len(coordinates)
                    if atoms_seen is None and n_here:
                        atoms_seen = len(coordinates[0])
                if n_here <= 0:
                    break
                frames_seen += n_here
                if not chunked or n_here < frames_per_read:
                    break
            return frames_seen, atoms_seen

        reader = reader_factory(dcd_path)
        has_context_manager = callable(getattr(reader, "__enter__", None))
        if has_context_manager:
            with reader as active_reader:
                frame_count, atom_count = _consume_to_eof(active_reader)
                reader_atom_count = getattr(active_reader, "n_atoms", None)
        else:
            try:
                frame_count, atom_count = _consume_to_eof(reader)
                reader_atom_count = getattr(reader, "n_atoms", None)
            finally:
                close = getattr(reader, "close", None)
                if callable(close):
                    close()

        if atom_count is None:
            atom_count = reader_atom_count

        if expected_atoms is not None and atom_count is not None:
            if int(atom_count) != expected_atoms:
                return False
        if frame_count < required_frames:
            return False
        # [P1-07 补强, 2026-08-30] 头部声明帧数 vs 实际读到帧数。
        #
        # 低层 reader 对"头部声称 N 帧、文件只有 N-1 完整帧 + 半帧"（崩溃瞬间的
        # 典型文件形态）只向 stderr 发一条 warning，然后**静默返回短读** ——
        # 上面的 read() 不抛异常，frame_count 只是"能读出来的帧数"。DCD 头部
        # 偏移 8..12 是 NSET（声明帧数；OpenMM 的 DCDFile 每写一帧都回写更新
        # 该字段），所以 NSET > 0 且 frame_count != NSET ⟹ 文件被截断或头部
        # 与数据不一致，一律拒绝。
        # 头部不可解析（非 OpenMM/CHARMM 布局、大端字节序、伪造内容）时置
        # None：无从约束，保持上面的真实 reader 判据，不发明新的假判据。
        # （内联解析而不是抽 helper：契约测试会把本函数单独编译、globals 只有
        # `os` 与 `frames_per_chunk`，任何别的跨函数调用都会变成 NameError。）
        declared_frames = None
        try:
            import struct as _struct

            with open(dcd_path, "rb") as _header_handle:
                _prefix = _header_handle.read(16)
            if len(_prefix) >= 12:
                _magic = _struct.unpack("<i", _prefix[0:4])[0]
                if _magic == 84 and bytes(_prefix[4:8]) == b"CORD":
                    declared_frames = int(_struct.unpack("<i", _prefix[8:12])[0])
        except Exception:
            declared_frames = None
        if declared_frames is not None and declared_frames > 0:
            if frame_count != declared_frames:
                return False
        return True
    except Exception:
        return False


PRE_EQUILIBRATION_SEGMENT_PROTOCOL_VERSION = 1
PRE_EQUILIBRATION_SEGMENT_MANIFEST = "pre_equilibration_segments.json"


def _pre_equilibration_segment_manifest_path(output_dir: str) -> str:
    return os.path.join(output_dir, PRE_EQUILIBRATION_SEGMENT_MANIFEST)


def _begin_pre_equilibration_resume_segment(
    output_dir: str,
    trajectory_path: str,
    monitor_path: Optional[str],
    checkpoint_step: int,
    expected_end_step: int,
    fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Rotate old pre-equilibration outputs before a checkpoint continuation.

    DCD records are opaque to this layer.  We therefore never seek/truncate a
    guessed byte offset and never ask OpenMM to append to a file whose last
    frame may be newer than the checkpoint.  The old files are moved to an
    indexed segment and the canonical paths are deliberately reopened with
    ``append=False`` by ``pre_equilibrate``.  The manifest is only a provenance
    index; consumers continue to read the canonical active segment, which is a
    single valid chronological stream starting at the successfully loaded
    checkpoint state.

    The small transaction below restores moved files if manifest persistence
    fails before the new reporter is constructed, so an interrupted rotation
    cannot silently discard the previous segment.
    """
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = _pre_equilibration_segment_manifest_path(output_dir)
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError("segment manifest is not an object")
    except Exception:
        manifest = {
            "protocol_version": PRE_EQUILIBRATION_SEGMENT_PROTOCOL_VERSION,
            "kind": "pre_equilibration_segments",
            "segments": [],
        }
    manifest["protocol_version"] = PRE_EQUILIBRATION_SEGMENT_PROTOCOL_VERSION
    manifest["kind"] = "pre_equilibration_segments"
    segments = manifest.get("segments")
    if not isinstance(segments, list):
        segments = []
    manifest["segments"] = segments

    used_indices = set()
    for entry in segments:
        if isinstance(entry, dict):
            try:
                used_indices.add(int(entry.get("segment_index")))
            except (TypeError, ValueError):
                continue
    segment_index = 1
    while segment_index in used_indices:
        segment_index += 1

    trajectory_name = os.path.basename(trajectory_path)
    trajectory_stem, trajectory_ext = os.path.splitext(trajectory_name)
    archived_trajectory = os.path.join(
        output_dir, f"{trajectory_stem}.segment-{segment_index:04d}{trajectory_ext}"
    )
    archived_monitor = None
    if monitor_path:
        monitor_name = os.path.basename(monitor_path)
        monitor_stem, monitor_ext = os.path.splitext(monitor_name)
        archived_monitor = os.path.join(
            output_dir, f"{monitor_stem}.segment-{segment_index:04d}{monitor_ext}"
        )

    moved = []
    try:
        if os.path.exists(trajectory_path):
            os.replace(trajectory_path, archived_trajectory)
            moved.append((archived_trajectory, trajectory_path))
        if monitor_path and os.path.exists(monitor_path):
            os.replace(monitor_path, archived_monitor)
            moved.append((archived_monitor, monitor_path))

        archived_record = {
            "segment_index": int(segment_index),
            "status": "archived",
            "trajectory": os.path.relpath(archived_trajectory, output_dir),
            "monitor": (
                os.path.relpath(archived_monitor, output_dir)
                if archived_monitor and os.path.exists(archived_monitor)
                else None
            ),
            "checkpoint_step_before_rotation": int(checkpoint_step),
            "end_checkpoint_step": int(checkpoint_step),
        }
        # Retire the previous active record in place when the manifest already
        # knows about it.  Keeping one record per physical segment avoids a
        # misleading duplicate where the same canonical path appears once as
        # active and again as archived after the next resume.
        previous_active = manifest.get("active_segment")
        previous_index = None
        if isinstance(previous_active, dict):
            try:
                previous_index = int(previous_active.get("segment_index"))
            except (TypeError, ValueError):
                previous_index = None
        retired_previous = False
        if previous_index is not None:
            for entry in segments:
                if not isinstance(entry, dict):
                    continue
                try:
                    entry_index = int(entry.get("segment_index"))
                except (TypeError, ValueError):
                    continue
                if entry_index != previous_index:
                    continue
                entry.update(archived_record)
                retired_previous = True
                break
        # A segment record is useful even when one of the optional files did
        # not exist: it documents that this continuation intentionally started
        # a new generation rather than appending to an unknown prefix.
        if not retired_previous:
            segments.append(archived_record)
        # 🔑 [2026-09-20] active 段号取**当前仍未占用**的最小号，不是 `segment_index+1`。
        # 原来直接 +1：而 `segment_index` 是"最小未占用号"，它 +1 完全可能已经被占。
        # 实测簿记（第 3 轮就发生）：segments 里出现两条同号记录，第 4 轮退休上一个
        # active 时按号查找命中的是**更早那条归档记录**，于是那条归档的轨迹路径被
        # 改写成新归档的路径 —— 旧 `.segment-0003.dcd` 还在盘上，但再没有任何记录
        # 指向它。只污染溯源元数据，不丢文件。
        _used_now = set()
        for _e in segments:
            if isinstance(_e, dict):
                try:
                    _used_now.add(int(_e.get("segment_index")))
                except (TypeError, ValueError):
                    continue
        _active_index = int(segment_index) + 1
        while _active_index in _used_now:
            _active_index += 1
        active_record = {
            "segment_index": _active_index,
            "status": "active",
            "trajectory": os.path.relpath(trajectory_path, output_dir),
            "monitor": (
                os.path.relpath(monitor_path, output_dir) if monitor_path else None
            ),
            "start_checkpoint_step": int(checkpoint_step),
            "expected_end_step": int(expected_end_step),
            "fingerprint": fingerprint,
        }
        manifest["active_segment"] = active_record
        manifest["segments"].append(active_record)
        manifest["updated_at"] = datetime.now().isoformat()
        _atomic_write_json(manifest_path, manifest)
    except Exception:
        for moved_path, original_path in reversed(moved):
            try:
                if os.path.exists(moved_path) and not os.path.exists(original_path):
                    os.replace(moved_path, original_path)
            except Exception:
                pass
        raise
    return active_record


def _expected_remd_traj_files(stage_output_dir: str, stage_name: str, n_replicas: int) -> List[str]:
    return [os.path.join(stage_output_dir, f"{stage_name}_rep{i}.dcd") for i in range(int(n_replicas))]


# ============================================================================
# [P1-11] single/2D 采样结果的收敛 sanity gate（写缓存与缓存命中共用同一份）
# ============================================================================
ENDPOINT_ANALYSIS_FILENAME = "independent_endpoint_analysis.json"


def _endpoint_analysis_artifact(checkpoint_dir, endpoint=None, *, stage_protocol_key, lambda_path_fingerprint):
    """Persist/recover an endpoint solve bound to its complete fixed-state bank."""
    path = os.path.join(checkpoint_dir, ENDPOINT_ANALYSIS_FILENAME)
    if endpoint is not None:
        bank_dir = endpoint["diagnostics"]["bank_dir"]
        names = sorted(name for name in os.listdir(bank_dir) if name.endswith(".npz") or name == "manifest.json")
        if "manifest.json" not in names or not any(name.endswith(".npz") for name in names):
            raise ValueError("独立端点 bank 缺少 manifest 或轨迹记录")
        payload = dict(stage_protocol_key=stage_protocol_key,
                       lambda_path_fingerprint=lambda_path_fingerprint,
                       endpoint=endpoint,
                       bank_subdir=os.path.relpath(bank_dir, checkpoint_dir),
                       bank_files={name: _file_sha256(os.path.join(bank_dir, name)) for name in names})
        _atomic_write_json(path, _protocol_fingerprint(payload))
    else:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        if doc != _protocol_fingerprint(doc.get("payload")):
            raise ValueError("独立端点分析 fingerprint 不匹配")
        payload = doc["payload"]
        if (_stage_window_sampling_identity(payload.get("stage_protocol_key")) != _stage_window_sampling_identity(stage_protocol_key)
                or payload.get("lambda_path_fingerprint") != lambda_path_fingerprint):
            raise ValueError("独立端点分析协议或 lambda 路径不匹配")
        endpoint = payload["endpoint"]
        subdir = payload.get("bank_subdir")
        if not isinstance(subdir, str) or os.path.isabs(subdir) or ".." in subdir.split(os.sep):
            raise ValueError("独立端点 bank 位置缺失或越界")
        bank_dir = os.path.join(checkpoint_dir, subdir)
        files = payload.get("bank_files") or {}
        if "manifest.json" not in files or not any(name.endswith(".npz") for name in files):
            raise ValueError("独立端点分析缺少完整 bank manifest")
        for name, expected_hash in files.items():
            if os.path.basename(name) != name or not expected_hash or _file_sha256(os.path.join(bank_dir, name)) != expected_hash:
                raise ValueError(f"独立端点 bank 文件缺失或内容改变: {name}")
    return endpoint


def _stage_analysis_protocol_versions(stage_name):
    versions = {
        "wca_accounting_version": WCA_ACCOUNTING_VERSION,
        "ibs_bias_protocol_version": IBS_BIAS_PROTOCOL_VERSION,
        "production_segment_protocol_version": PRODUCTION_SEGMENT_PROTOCOL_VERSION,
        "ligand_com_restraint_protocol_version": LIGAND_COM_RESTRAINT_PROTOCOL_VERSION,
        "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
        "thermodynamic_path_protocol_version": THERMODYNAMIC_PATH_PROTOCOL_VERSION if stage_name == "vanishing" else "n/a",
    }
    if stage_name == "vanishing":
        versions.update(
            vdw_nonbonded_protocol_version=VDW_NONBONDED_PROTOCOL_VERSION,
            independent_endpoint_protocol_version=INDEPENDENT_ENDPOINT_PROTOCOL_VERSION,
        )
    return versions


# ---------------------------------------------------------------------------
# [2026-09-15 用户拍板] stage 结果的 `converged` 键**已删除**，换成两个正交状态。
#
#   analysis_status  —— "求解器有没有在一条完整路径上解出有限的数"。
#                       **只含硬不变量**：路径完整（无缺窗无跳窗）+ 数值有限 +
#                       结构/身份自洽。**不含任何拟合阈值。**
#   precision_status —— "这个数准不准"。只由 `abfe_core.cross_repeat_precision()`
#                       跨**独立重复**的样本 SD 判定。单次 run 恒为 UNMEASURED。
#
# 故意删键而不是同名改义：同名改义是静默失效（别的文件照旧读到一个布尔），
# 删掉之后 `result.get("converged")` 当场拿到 None，是 fail-loud。
# **不要给 `converged` 做兼容别名。**
#
# `min_overlap` / `target_support_gate` / `min_decorrelated_samples` /
# `max_endpoint_uncertainty_kJ_mol` 及各自阈值**原样留在结果里**，但只是报告：
# 不进 `analysis_status`，也**不得**触发任何自动补帧 / rescue / top-up。
# ---------------------------------------------------------------------------
ANALYSIS_COMPLETE = "ANALYSIS_COMPLETE"
ANALYSIS_INCOMPLETE = "ANALYSIS_INCOMPLETE"

# 🔑🔑 [2026-09-15 用户拍板，第一位的要求] **假门驱动的补帧一律停用。**
#
# `min_overlap` / `target_support_gate` / `min_decorrelated_samples` /
# `max_endpoint_uncertainty_kJ_mol` 没够到阈值，**不是**自动批 GPU 的理由：
#   · 四个阈值全无标定（1.0 那个是抄自一个默认关闭的 early-stop 默认形参）；
#   · 它们是逐段量，科学目标是两腿合成的 σ_bind；
#   · MBAR 的 σ 是渐近估计，对「该采的构型一次都没采到」结构性失明
#     （4W53 +32 kJ/mol、decharging −88 kJ/mol，两次 σ 都很小都没报警）；
#   · 实测：同一个偏斜分布里加帧，N 涨 g 也涨，ESS **比值**不动甚至倒退。
# 诊断照报、照落盘（`stage_quality_failures` / `window_overlap_diagnostics`），
# 但**不得**据此触发 rescue / top-up / 重采样。
# **不要**把这个常量翻成 True 来"恢复功能"—— 要补帧请走自治控制器的
# `decide()`，它的理由是路径不完整，不是一个没标定过的阈值。
AUTO_RESAMPLE_ON_FITTED_GATES = False


def _finite_thermo_rejection_reason(result) -> Optional[str]:
    """ΔG/σ 的硬不变量：dict、两个字段都在、都有限、σ 非负。返回 None 表示通过。"""
    if not isinstance(result, dict):
        return f"结果不是 dict 而是 {type(result).__name__}"
    for field in ("total_delta_G", "total_error"):
        if field not in result:
            return f"缺少 {field}"
        try:
            value = float(result[field])
        except (TypeError, ValueError):
            return f"{field} 不是数值: {result[field]!r}"
        if not math.isfinite(value):
            return f"{field} 非有限: {value!r}"
    if float(result["total_error"]) < 0.0:
        return f"total_error 为负: {float(result['total_error'])!r}"
    return None


def _stage_analysis_rejection_reason(result) -> Optional[str]:
    """stage 结果的**硬不变量**门。返回 None = 结构上完整，可以进下一步 / 当缓存完成标记。

    ⚠️ 这道门**不判精度**。"能不能作为已验收结果发布"另看 `precision_status`
    （见 `_stage_precision_rejection_reason`）。

    缺 `analysis_status` 键 ⟹ **fail-closed**：那是 2026-09-15 之前的老产物
    （当时写的是已删除的 `converged`），它的硬不变量从来没有被这套口径判过。
    """
    reason = _finite_thermo_rejection_reason(result)
    if reason is not None:
        return reason
    status = result.get("analysis_status")
    if status is None:
        return (
            "缺少 analysis_status —— 这是 2026-09-15 `converged` 删除之前的老产物，"
            "它的硬不变量（路径完整/数值有限/结构自洽）从未按当前口径判过。"
            "fail-closed：不当成通过。请用当前代码重新求解该阶段"
            "（能量矩阵已落盘时不需要重新采样）。"
        )
    if status != ANALYSIS_COMPLETE:
        return (
            f"analysis_status={status!r}（硬不变量未满足）："
            f"{result.get('analysis_incomplete_reasons')}"
        )
    return None


def _stage_precision_rejection_reason(result) -> Optional[str]:
    """**发布**门：要作为已验收结果对外，跨重复精度必须实测达标。

    单次 run 结构上只有一个重复 ⟹ `precision_status` 恒为 `UNMEASURED` ⟹
    这道门恒拒。`UNMEASURED` **不是达标也不是不达标**，它是"没测"。
    """
    status = (result or {}).get("precision_status")
    if status == PRECISION_MEETS:
        return None
    if status is None or status == PRECISION_UNMEASURED:
        return (
            f"precision_status={status!r} —— 跨重复精度**未测**（单次 run 只有一个"
            f"重复，至少需要 {MIN_INDEPENDENT_REPEATS} 个独立重复）。"
            "「未测」不是达标也不是不达标，**不得**当作已验收结果发布。"
        )
    return (
        f"precision_status={status!r} —— 跨重复样本 SD 超过目标"
        f"（{(result.get('precision_evidence') or {}).get('sample_stddev_kcal_per_mol')!r} > "
        f"{(result.get('precision_evidence') or {}).get('threshold_kcal_per_mol')!r} kcal/mol）。"
    )


def _single_run_precision_payload() -> Dict[str, Any]:
    """单次 run 的诚实精度证据：一个重复 ⟹ UNMEASURED。不发明任何新阈值。"""
    return cross_repeat_precision([])


def _pme_stage_status_fields(res: Dict[str, Any]) -> Dict[str, Any]:
    """PME/REMD stage（`TraditionalMBARAnalyzer.solve`）结果的新契约状态字段。

    这条路径的 λ 覆盖由 REMD 构造保证（每个 λ 一个 replica，全部求解），所以剩下
    的硬不变量只有"数值有限"。求解器自己那个 `converged`（min_overlap 阈值合取）
    **是拟合阈值** ⟹ 降级为报告，原样留在 `min_overlap`/`min_overlap_threshold`。
    """
    reason = _finite_thermo_rejection_reason({
        "total_delta_G": res.get("delta_G"),
        "total_error": res.get("error"),
    })
    return {
        "analysis_status": ANALYSIS_COMPLETE if reason is None else ANALYSIS_INCOMPLETE,
        "analysis_incomplete_reasons": [] if reason is None else [reason],
        "precision_status": PRECISION_UNMEASURED,
        "precision_evidence": _single_run_precision_payload(),
    }


def _sampling_result_convergence_rejection_reason(result) -> Optional[str]:
    """**traditional 腿专用**（TraditionalMBARAnalyzer.solve 的结果）：返回 None 表示通过。

    ⚠️ 这条路径的 `converged` **没有**被 2026-09-15 的删键波及 —— 删的是
    `ibs_engine.solve_stage_integrated` 的返回契约。IBS/stage 结果请改用
    `_stage_analysis_rejection_reason`，不要复用本函数。

    判据：dict、total_delta_G/total_error 存在且为有限数值、误差非负、
    converged 显式为 True。converged 缺席不算通过——本修复之后所有新写
    的采样缓存都带该字段，旧缓存缺席即视为旧协议产物、拒绝复用。
    """
    reason = _finite_thermo_rejection_reason(result)
    if reason is not None:
        return reason
    if result.get("converged") is not True:
        return (
            f"converged={result.get('converged')!r}"
            f"（min_overlap={result.get('min_overlap')!r}, threshold="
            f"{result.get('min_overlap_threshold')!r}）—— solver 返回了有限 ΔG "
            "但重叠率不足，不允许标成完成"
        )
    return None


def _assert_sampling_result_converged(result, *, context: str) -> None:
    """[P1-11] 硬检查：不通过就 raise，绝不写完成缓存/产出最终 ΔG。"""
    reason = _sampling_result_convergence_rejection_reason(result)
    if reason is not None:
        raise RuntimeError(
            f"[{context}] 采样结果未通过收敛 sanity gate：{reason}（P1-11）"
        )


def _assert_or_warn_sampling_converged(
    result, *, context: str, allow_untrusted: bool, log=print
) -> Optional[str]:
    """`_assert_sampling_result_converged` 的显式放行版，给 traditional 腿用。

    默认（`allow_untrusted=False`）行为与 `_assert_sampling_result_converged`
    **逐字相同**：不通过就抛。只有调用方显式传 True 才降级成一条刺眼的 WARN，
    并把拒绝理由**返回**给调用方落盘 —— 放行过的结果必须在产物里留痕，
    否则下一个人看到的就是一个没有任何标记的"正常" ΔG。
    """
    reason = _sampling_result_convergence_rejection_reason(result)
    if reason is None:
        return None
    if not allow_untrusted:
        raise RuntimeError(
            f"[{context}] 采样结果未通过收敛 sanity gate：{reason}（P1-11）"
        )
    log(
        f"  [WARN] [{context}] 采样结果未通过收敛 sanity gate：{reason}；"
        "因 allow_untrusted_stage_results=True 显式放行。"
        "[WARN] 本腿 ΔG 只能作为中间量，不得作为可发布结果。"
    )
    return reason


def _expected_remd_frame_count(n_steps: int, save_interval: int = 5000) -> int:
    if n_steps <= 0 or save_interval <= 0:
        return 0
    return int(n_steps // save_interval)


def _all_remd_trajs_valid(stage_output_dir: str, stage_name: str, n_replicas: int, min_frames: int = 1) -> bool:
    traj_files = _expected_remd_traj_files(stage_output_dir, stage_name, n_replicas)
    # 🔑 `all([])` 是 True ⟹ `n_replicas == 0`（或期望文件列表为空）时会报
    # 「REMD 轨迹全部完整」，`sampling_cache_ok` 因此成立、整段采样被跳过。
    # 四个 resume 调用点都吃这个返回值。现实里 n_replicas=0 不可达，属潜伏项，
    # 但「空集合上的全称命题为真」正是本仓反复栽的那类静默通过，封死成本一行。
    return bool(traj_files) and all(
        _is_traj_valid(path, min_frames=min_frames) for path in traj_files)


def _remd_sampling_meta_path(stage_output_dir: str, stage_name: str) -> str:
    """Metadata binding a REMD DCD set to the sampling Hamiltonian/protocol."""
    return os.path.join(stage_output_dir, f"{stage_name}_sampling.meta.json")


def _remd_sampling_fingerprint(
    *,
    stage_name: str,
    system: openmm.System,
    topology: app.Topology,
    ligand_indices: List[int],
    lambdas_coul: List[float],
    lambdas_vdw: List[float],
    temperature_K: float,
    n_steps: int,
    exchange_interval: int,
    boresch_params: Optional[Dict],
    potential_type: str,
    platform_name: str,
    coion_identity: Optional[Dict] = None,
    max_resident_contexts: Optional[int] = None,
    # [P1-18] 有效随机源身份：动力学用了哪个 repeat-seed 派生 seed，采样
    # 缓存身份就必须包含它，否则换 repeat_seed 的"独立重复"会命中并复用
    # 旧 DCD/u_kn。repeat_seed 未启用时为 None（payload 里仍是显式 None，
    # 与"没记"有区别）。
    seed_contract: Optional[Dict] = None,
    # 🔑 [2026-09-30] 生产前的 REMD 平衡段步数（不进 MBAR）。只在 >0 时进
    # payload ⟹ 不设时指纹逐位不变、现有缓存不作废。
    equilibration_steps: int = 0,
) -> Dict:
    """Fingerprint the distribution that produced a REMD trajectory set.

    A complete DCD is not sufficient for resume: if the co-ion identity or any
    sampling Hamiltonian input changed, reusing those frames for a new u_kn is
    an invalid change of ensemble.  Keep this separate from the u_kn analysis
    fingerprint so an analysis-only change can still reuse valid trajectories.
    """
    payload = {
        "kind": "remd_sampling",
        "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
        "stage_name": str(stage_name),
        "system_xml_sha256": _system_xml_hash(system),
        "topology_sha256": _topology_hash(topology),
        "ligand_indices": [int(i) for i in ligand_indices],
        "lambdas_coul": _lambda_signature(lambdas_coul),
        "lambdas_vdw": _lambda_signature(lambdas_vdw),
        "temperature_K": round(float(temperature_K), 8),
        "n_steps": int(n_steps),
        "exchange_interval": int(exchange_interval),
        # 🔑 [2026-09-01] 同 `_stage_protocol_key`：只有收窄后的四项决定限制力
        # Hamiltonian；诊断/评分/provenance 进键会让"同一个限制力的不同说明"触发重算。
        "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
        "potential_type": str(potential_type),
        "platform_name": str(platform_name),
        "max_resident_contexts": (
            int(max_resident_contexts)
            if max_resident_contexts is not None
            else None
        ),
        "coion_identity": coion_identity,
        "seed_contract": seed_contract,
    }
    if int(equilibration_steps or 0) > 0:
        payload["equilibration_steps"] = int(equilibration_steps)
    return _protocol_fingerprint(payload)


def _remd_sampling_metadata_matches(
    stage_output_dir: str,
    stage_name: str,
    expected_fingerprint: Dict,
) -> bool:
    path = _remd_sampling_meta_path(stage_output_dir, stage_name)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return False
    return metadata.get("sampling_fingerprint") == expected_fingerprint


def _write_remd_sampling_metadata(
    stage_output_dir: str,
    stage_name: str,
    sampling_fingerprint: Dict,
) -> None:
    _atomic_write_json(
        _remd_sampling_meta_path(stage_output_dir, stage_name),
        {"sampling_fingerprint": sampling_fingerprint},
    )

def cleanup_temp_files(checkpoint_dir: str):
    """清理损坏的临时文件 (.tmp)"""
    if not os.path.exists(checkpoint_dir):
        return
    for f in os.listdir(checkpoint_dir):
        if f.endswith(".chk.tmp") or f.endswith(".dcd.tmp"):
            try:
                os.remove(os.path.join(checkpoint_dir, f))
                print(f"  已清理临时文件: {f}")
            except Exception as e:
                print(f"  [WARN] 清理失败 {f}: {e}")

# [2026-09-09] `aggregate_all_energies()` 已删除（GitHub #66 的三个「零调用遗留点」之一）。
# 它用 `arr.T if arr.shape[0] > arr.shape[1] else arr` **按长短猜** (K, N) 方向——
# 窗口的 λ 态数多于帧数时会静默转置错，而且把不同窗口的矩阵直接 hstack 成一个
# "全局 u_kn"，那在分窗口 IBS 下本来就不是一个合法的 MBAR 输入。
# 删除前复核：全仓零调用方，它写的 `full_u_kn_matrix.npy` 也零消费者（只有写没有读）。
# 真正在用的聚合走 `solve_stage_integrated` 的逐窗口链式拼接。

def _split_platform_spec(platform_name: str) -> Tuple[str, Optional[str]]:
    """解析平台字符串，支持 'CUDA:1' 这种显式设备写法。"""
    spec = str(platform_name or "CPU").strip()
    if ":" not in spec:
        return spec, None
    base, device = spec.split(":", 1)
    base = base.strip() or "CPU"
    device = device.strip() or None
    if device is None:
        raise ValueError(
            f"平台设备索引不能为空：{platform_name!r}；请使用 CUDA、CUDA:N、"
            "OpenCL 或 OpenCL:N"
        )
    return base, device


def _resolve_nvcc() -> Optional[str]:
    """找 `nvcc` 的**绝对路径**。🔑🔑 **不能只问 PATH。**

    真机（计算节点，2026-09-15）：`nvcc` 只存在于 mamba env 里，而作业的启动方式
    是**用绝对路径调 env 的 python**：

        /…/miniforge3/envs/openmm_dev/bin/python  /…/runabfe.py …

    那样启动**不会**把 env 的 `bin/` 放进 PATH ⟹ `shutil.which("nvcc")` 返回
    None ⟹ 不设 `CudaCompiler` ⟹ OpenMM 退回 NVRTC ⟹ 那段生成源码编译失败
    ⟹ 被 `_create_context_with_local_cpu_fallback` 静默接住、**整个阶段跑 CPU**
    （实测 pilot 87.6 s/λ）。同一份 `launch.log` 里 vanishing pilot 连起三次，
    前两次（从激活过 env 的 shell 起）`CudaCompiler: 'nvcc'` 跑 CUDA，第三次没有
    ⟹ `default_program(325)` 编译错误 ⟹ CPU。差别只在 PATH，不在代码、不在体系。

    所以查找顺序按"**可靠性**"排，PATH 排在后面：
      1. `OPENMM_CUDA_COMPILER` —— 使用者显式指定，最高优先级；
      2. **运行中解释器的同级目录**（`sys.executable` 的 bin/）—— conda/mamba env
         里 nvcc 与 python 是邻居，这条与"有没有 activate"完全无关，正是上面
         那个失败形状的对症解；
      3. `CONDA_PREFIX/bin`；
      4. PATH（原来唯一的那条，留作兜底）；
      5. `CUDA_HOME` / `CUDA_PATH` 的 `bin/`。

    找不到返回 None —— 调用方负责**明说**，不要静默。
    """
    import sys as _sys

    explicit = os.environ.get("OPENMM_CUDA_COMPILER")
    if explicit and os.path.isfile(explicit) and os.access(explicit, os.X_OK):
        return explicit
    cands = [
        os.path.join(os.path.dirname(os.path.abspath(_sys.executable)), "nvcc"),
    ]
    if os.environ.get("CONDA_PREFIX"):
        cands.append(os.path.join(os.environ["CONDA_PREFIX"], "bin", "nvcc"))
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            cands.append(os.path.join(os.environ[var], "bin", "nvcc"))
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which("nvcc")


def _build_platform_props(platform_name: str) -> Tuple[str, Dict[str, str]]:
    base, device = _split_platform_spec(platform_name)
    upper = base.upper()
    props: Dict[str, str] = {}
    if device is not None:
        if upper not in {"CUDA", "OPENCL"}:
            raise ValueError(
                f"平台 {base!r} 不支持设备索引写法 {platform_name!r}；"
                "只有 CUDA:N/OpenCL:N 合法"
            )
        if not device.isascii() or not device.isdigit():
            raise ValueError(
                f"平台设备索引必须是非负整数：{platform_name!r}"
            )
    if upper == "CUDA":
        props["Precision"] = "mixed"
        if device is not None:
            props["DeviceIndex"] = device
        # 🔑 [2026-09-15] 原来是 `shutil.which("nvcc")` —— 只问 PATH。
        # 绝对路径调 env 的 python 时 env 的 bin 不在 PATH ⟹ 找不到 ⟹ 退 NVRTC
        # ⟹ 编译失败 ⟹ 静默跑 CPU。见 `_resolve_nvcc` 的 docstring（真机实证）。
        # 这里写**绝对路径**而不是 "nvcc"：OpenMM 接受全路径，而且这样它不依赖
        # 子进程的 PATH（`CudaCompiler` 最终是被 system() 调起来的）。
        _nvcc = _resolve_nvcc()
        if _nvcc:
            props["CudaCompiler"] = _nvcc
    elif upper == "OPENCL":
        props["Precision"] = "mixed"
        if device is not None:
            props["DeviceIndex"] = device
    return base, props


def _create_context_with_local_cpu_fallback(
    system,
    integrator_factory,
    platform_name: str,
    log=print,
):
    """Create an OpenMM Context for an explicit platform/device specification.

    Platform lookup alone is not a usable-device probe: CUDA may be registered
    while Context construction fails because the selected device is busy,
    absent, or out of memory.  The requested Context is therefore constructed
    inside the guarded block.  A fresh Integrator is used for the CPU retry so
    a partially initialized Context can never leave the original Integrator
    bound.  The fallback is local and does not mutate a pipeline's configured
    platform.
    """
    requested_base, requested_props = _build_platform_props(platform_name)
    try:
        integrator = integrator_factory()
        platform = openmm.Platform.getPlatformByName(requested_base)
        context = openmm.Context(system, integrator, platform, requested_props)
        return context, integrator, requested_base, requested_props
    except Exception as exc:
        if requested_base.upper() == "CPU":
            raise
        # 🔑🔑 [2026-09-15 真机] **编译错误和"卡忙/显存不够"不是一类失败。**
        #
        # 原来一个 `except Exception` 全接住、一律回退 CPU。但：
        #   · 资源类（设备被占 / OOM / 卡不在）—— 换台机、等一会儿就好，回退合理；
        #   · **编译错误** —— 确定性的。回退只是把一个每次都会复现的 bug 变成一次
        #     **静默的百倍减速**：真机 vanishing pilot 掉到 CPU 后 87.6 s/λ，
        #     20 个 λ 点光 pilot 就半小时，生产阶段更不用说，而且跑完还得重来。
        #
        # ⚠️ 顺带一个更要紧的事实：**OpenMM 的 `CudaCompiler` 默认值是空串，
        # 也就是默认走 NVRTC**，nvcc 是可选旧路。先前 `shutil.which("nvcc")` 能不能
        # 命中纯看启动 shell 的 PATH —— 命中了就绕开 NVRTC，没命中就撞上这个编译
        # 错误。所以「以前一直好好的」是**碰巧**，不是代码正确。
        # 真正的 bug 在生成的 kernel 源码里（`0 }`：一个裸常数后面直接跟 `}`，
        # 缺分号）。要定位它必须拿到那段源码 —— 所以这里把完整编译错误原样抛出，
        # 而不是吞掉换 CPU。
        _msg = str(exc)
        _is_compile = ("Error compiling program" in _msg
                       or "error: expected" in _msg
                       or "nvrtc" in _msg.lower())
        if _is_compile:
            raise RuntimeError(
                f"平台 {platform_name!r} 的 kernel **编译失败**（不是资源问题）："
                f"{_msg}\n"
                "这类失败是确定性的：回退 CPU 只会把它变成一次静默的百倍减速"
                "（真机实测 pilot 87.6 s/λ），跑完还得重来，所以这里不回退。\n"
                "处置（三选一）：\n"
                "  · 指定 nvcc 绕开 NVRTC：export OPENMM_CUDA_COMPILER=<nvcc 绝对路径>\n"
                "    （conda/mamba 环境里它就在解释器隔壁；本代码也会自动去那儿找）\n"
                "  · 真要用 CPU 就显式传 --platform CPU，让它成为一个决定而不是意外\n"
                "  · 把上面那段编译错误连同 kernel 源码留档 —— 那才是根因所在"
            ) from exc
        # [2026-10-10 真机 fragment-opt `MCL-1_ligand-1`] System 定义错误同样是确定性的、
        # 与平台无关（"Two Forces define different default values ..." 被误判成资源类，
        # 白白在 CPU 上再撞一次）。已知的这类消息直接抛；未列出的，CPU 也失败时
        # 在报错里说清"两个平台都失败 ⟹ 不是资源问题"。
        _is_system_def = ("define different default values" in _msg
                          or "Unknown variable" in _msg)
        if _is_system_def:
            raise RuntimeError(
                f"Context 初始化失败：System 定义错误（与平台无关，不回退 CPU）：{_msg}"
            ) from exc
        log(
            f"  [WARN] 平台 {platform_name!r} 的 Context 初始化失败（按**资源类**处理，"
            f"非编译错误）: {exc}，本阶段局部回退到 CPU"
        )
        integrator = integrator_factory()
        platform = openmm.Platform.getPlatformByName("CPU")
        try:
            context = openmm.Context(system, integrator, platform, {})
        except Exception as cpu_exc:
            raise RuntimeError(
                f"Context 在 {platform_name!r} 和 CPU 上都初始化失败 ⟹ 不是资源问题，"
                f"多半是 System 定义错误。{platform_name}: {_msg} | CPU: {cpu_exc}"
            ) from cpu_exc
        return context, integrator, "CPU", {}
#============================================================================
# 辅助类：NumpyEncoder (JSON 序列化支持)
#============================================================================
class NumpyEncoder(json.JSONEncoder):
    """🔑 支持 numpy 数组/类型的 JSON 编码器"""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


# =============================================================================
# 多进程工作函数：双阶段并行采样
# =============================================================================


# 🔑 [2026-09-11] 残差采样**实际生效**的 stage，唯一定义。
# `_run_dual_lambda_stage` 的 `residual_for_stage` 与 `_stage_protocol_key` 的缓存
# 身份必须读同一个集合：这两处一旦漂开，就是"开开关会作废压根没被残差碰过的
# stage 缓存"那个 bug（decharging 整段约 28 分钟白重跑）。
RESIDUAL_SAMPLING_STAGES = frozenset({"vanishing", "vanishing_rescue"})

# 🔑 [2026-09-15] Stage-2 控制器的**执行策略**键：它们决定控制器什么时候停手，
# 不改 Hamiltonian、不改任何被算出来的数（同一份轨迹在任意取值下 ΔG 逐位相同），
# 所以和 `resume` / `allow_untrusted_stage_results` 一样必须被排除在缓存身份之外。
# 不排除的后果是已经踩过的那条：`_last_run_config["kwargs"]` 逐字段进指纹，
# 新加一个 kwargs 键就让全部 stage 缓存失配（Stage 1 约 28 分钟 + 6 个 vanishing
# 窗口全部重采样）—— 于是"把预算接上去"和"不重跑 GPU"变成二选一。
# ⚠️ 这两个键**今天的指纹里本来就没有**（上游从没传过），所以剔除它们对既有
# 缓存是逐位 no-op；这是它能无痛落地的前提，别往这个集合里塞已经在传的键。
_NON_IDENTITY_KWARGS = (
    "stage2_production_budget_steps",
    "stage2_max_production_blocks_per_window",
    # 🔑🔑🔑 [2026-09-20 回归] **split-half 漂移门的阈值不走这条通道进身份。**
    #
    # 它是判据阈值：该进的是 `final_gate_thresholds`（在那里它只作废 stage **结果**，
    # 窗口轨迹照常复用，因为 `_stage_window_sampling_identity` 会把整个
    # final_gate_thresholds pop 掉），而且只在**显式设了**才进。
    #
    # 但 runabfe 是逐键枚举往 `run_full_pipeline` 传参，于是 `split_half_max_z=None`
    # 也照样落进 `kwargs` ⟹ 落进 `_last_run_config["kwargs"]` ⟹ 逐字段进
    # `_stage_protocol_key`。真机实测（abfe-ibs-b1，cyclod_ligand1/rep1）：就这一个
    # `None` 把 stage1 的 protocol_key sha256 从 9866442d… 换成 5eb7f976…，
    # 于是**任何 run 的任何 resume 都重跑 stage 1 + stage 2**。
    # 正是 `incident_config_change_invalidated_all_window_caches_2026-09-11` 那个形状。
    #
    # 这个键是 2026-09-20 新加的、既有指纹里**一个都没有**，所以剔除它对存量缓存
    # 是逐位 no-op —— 上面那句"别往这个集合里塞已经在传的键"的前提成立。
    "split_half_max_z",
    # 🔑 [2026-09-23 / debug 路线] 复现节奏的轮数与逐轮倾斜。两个键此前都不在任何
    # 既有指纹里（cycles 由代码默认 4、runabfe 从未透传）⟹ 剔除对存量缓存逐位 no-op。
    # 各轮写在各自的段目录里，不靠 stage 指纹区分。
    # ⚠️ 代价（已知上限）：同一个段目录里改倾斜再 resume，已完成的窗口会被当成同一
    # 份复用 —— 改倾斜前先清掉要重采的窗口。
    "stage2_repro_fk_cycles",
    "stage2_repro_fk_tilt_signs",
    # 🔑 [2026-09-25] stage2 轮次控制器的**计划参数**：全部不进身份（设计 §12.10-C）。
    # 多段 MBAR 对任何 f_k 采的段都成立，段能不能用只取决于哈密顿量与布局；每段实际
    # 用的值记在它自己的 segment_spec.json（执行历史）。都是新键 ⟹ 对存量缓存逐位 no-op。
    # ⚠️ 开关本身 `stage2_lcr_rounds` **不在**这里：它换的是采样协议，只进 vanishing 的指纹。
    "stage2_lcr_tilt_kT",
    "stage2_lcr_trust_floor_kT",
    "stage2_lcr_trust_min_ess",
    "stage2_lcr_sigma_tol_kJ",
    "stage2_lcr_max_rounds",
    "stage2_lcr_burn_in_steps",
    "stage2_lcr_zero_window_end_shift_kT",
    # 🔑 [2026-10-21] 在线 IBS 对照臂的配置（初始 f、每窗步数、更新间隔）。新键、不进身份 ⟹
    # 对存量缓存逐位 no-op；代价同 B+：在线 run 必须写到新目录（设计
    # docs/design/DESIGN_online_ibs_vs_lcr_2026-10-21.md §5）。实际用的值记在
    # checkpoints/stage2_online_ibs_ledger.json。
    "stage2_online_ibs",
)


# 复现节奏默认轮数。2026-09-23 从 4 改 3：左/中/右三份倾斜各一轮（见
# ibs_engine.IBS_REPRO_TILT_MARGIN_KT）；第 4 轮在 cyclod rep1 上只会把 win3 的
# 累计预热预算（终身上限 955k）用光。不进指纹（见上面 _NON_IDENTITY_KWARGS）。
REPRO_FK_CYCLES_DEFAULT = 3
# 复现模式默认的逐轮倾斜：+1 左 / 0 中 / -1 右（与默认轮数一一对应）。
# 显式给 `stage2_repro_fk_tilt_signs` 覆盖；给 `[0, 0, 0]` 等于关掉倾斜。
REPRO_FK_TILT_SIGNS_DEFAULT = (1, 0, -1)


class Stage2OnlineIBSSamplingComplete(Exception):
    """[2026-10-21] 在线 IBS 对照臂：复合物 stage 2 全部窗口采完的**正常结束信号**（不是错误）。

    在线数据的估计在离线工具里做（docs/design/DESIGN_online_ibs_vs_lcr_2026-10-21.md §7）；
    runabfe 接住它后记日志并返回，不再写 final_* 或跑溶剂腿。
    """

    def __init__(self, ledger_path, per_window):
        super().__init__(f"online IBS stage 2 sampling complete: {ledger_path}")
        self.ledger_path = ledger_path
        self.per_window = per_window


def _finalize_stage_with_indeterminate(result, indeterminate):
    """把 indeterminate 窗口**显式**挂进结果；有它就不产出 ΔG（唯一实现）。

    语义（用户 2026-09-16 定死）：无结论 ≠ 失败 ≠ 零。所以既不伪造数值，
    也不静默删除；下游配对分析看到 `indeterminate_windows` 非空就把该 run
    的对应指标记成"不可判定"，不许硬算 A/B 差值。
    [2026-09-25] 从 `_run_stage2_with_path_evolution` 的内嵌函数提到模块级，
    stage2 轮次控制器与老路径共用这一份。
    """
    if not indeterminate:
        return result
    out = dict(result or {})
    out["indeterminate_windows"] = list(indeterminate)
    out["analysis_status"] = ANALYSIS_INCOMPLETE
    out["analysis_incomplete_reasons"] = list(
        out.get("analysis_incomplete_reasons") or []) + [
        f"window_{int(x['window_idx'])}_{x.get('incomplete_reason', 'frozen_validation_indeterminate')}"
        for x in indeterminate]
    out["precision_status"] = PRECISION_UNMEASURED
    # ⚠️ **不产出 ΔG**：路径上有窗口没测出来，任何"总和"都是把一个洞
    # 当成 0。下游按 analysis_status 判，不读这两个键。
    out.pop("total_delta_G", None)
    out.pop("total_error", None)
    return out


# 只影响 stage 1（去电荷 REMD）的采样协议键：进 decharging 的指纹，不进其它 stage
# 的指纹（否则开了它会连带作废 stage 2 缓存）。
_STAGE1_ONLY_KWARGS = ("stage1_remd_equilibration_steps", "stage1_n_steps_per_window")


def _stage1_n_steps_per_window(kwargs: Dict, default: int) -> int:
    """去电荷 REMD 生产段每态步数：设了 `stage1_n_steps_per_window` 用它，否则沿用
    `n_steps_per_window`（它同时是 stage 2 每段长度，2026-10-03 起可分开设）。"""
    v = kwargs.get("stage1_n_steps_per_window")
    return int(v) if v is not None and int(v) > 0 else int(default)


def _scope_stage1_only_kwargs(run_config: Dict, stage_name: str) -> Dict:
    kw = run_config.get("kwargs")
    if stage_name != "decharging" and isinstance(kw, dict) and any(k in kw for k in _STAGE1_ONLY_KWARGS):
        run_config = dict(run_config)
        run_config["kwargs"] = {k: v for k, v in kw.items() if k not in _STAGE1_ONLY_KWARGS}
    return run_config


# 🔑 [2026-10-26] 只影响复合物腿 stage 2（vanishing）每段长度的键。runabfe 只往复合物腿传，
# 溶剂腿照旧用 `n_steps_per_window`。只进 vanishing 的指纹（不作废 decharging 缓存），
# 不设时 kwargs 里没有这个键 ⟹ 既有指纹逐位不变。用途：只加长复合物 stage 2、复用已有
# stage 1 与溶剂腿（fragment-opt 0.5 → 2 ns）。
_COMPLEX_STAGE2_ONLY_KWARGS = ("complex_stage2_n_steps_per_window",)


def _complex_stage2_n_steps_per_window(kwargs: Dict, default: int) -> int:
    """stage 2 每段步数：设了 `complex_stage2_n_steps_per_window` 用它，否则沿用 `n_steps_per_window`。"""
    v = kwargs.get("complex_stage2_n_steps_per_window")
    return int(v) if v is not None and int(v) > 0 else int(default)


def _scope_stage2_only_kwargs(run_config: Dict, stage_name: str) -> Dict:
    kw = run_config.get("kwargs")
    if stage_name != "vanishing" and isinstance(kw, dict) and any(k in kw for k in _COMPLEX_STAGE2_ONLY_KWARGS):
        run_config = dict(run_config)
        run_config["kwargs"] = {k: v for k, v in kw.items() if k not in _COMPLEX_STAGE2_ONLY_KWARGS}
    return run_config


def _scope_stage2_lcr_switch(run_config: Dict, stage_name: str) -> Dict:
    """`stage2_lcr_rounds` 只进 vanishing 的指纹、且只在为真时进（不改入参）。

    🔑 [2026-09-25] 它换的是 stage 2 的**采样协议**（固定 f_k、不学习），是真身份；
    但 stage 1 不受影响，不能因为开了它就作废 stage 1 缓存。只在显式开启时出现
    ⟹ 老路径的指纹逐位不变。
    """
    kw = run_config.get("kwargs")
    if isinstance(kw, dict) and "stage2_lcr_rounds" in kw and (
        stage_name != "vanishing" or not kw.get("stage2_lcr_rounds")
    ):
        run_config = dict(run_config)
        run_config["kwargs"] = {k: v for k, v in kw.items() if k != "stage2_lcr_rounds"}
    # 🔑 [2026-10-02] 接力开关同样只进 vanishing 的指纹、只在为真时进。
    kw = run_config.get("kwargs")
    if isinstance(kw, dict) and "stage2_lcr_relay" in kw and (
        stage_name != "vanishing" or not kw.get("stage2_lcr_relay")
    ):
        run_config = dict(run_config)
        run_config["kwargs"] = {k: v for k, v in kw.items() if k != "stage2_lcr_relay"}
    # 🔑 [2026-09-30] 同理，只作用于 stage 1 的采样协议键只进 decharging 的指纹。
    # [2026-10-26] 复合物 stage 2 每段步数只进 vanishing 的指纹。
    return _scope_stage2_only_kwargs(
        _scope_stage1_only_kwargs(run_config, stage_name), stage_name)


def _strip_non_identity_kwargs(run_config: Dict) -> Dict:
    """把执行策略键从 run_config["kwargs"] 里摘掉（不改入参）。"""
    kw = run_config.get("kwargs")
    if isinstance(kw, dict) and any(k in kw for k in _NON_IDENTITY_KWARGS):
        kw = {k: v for k, v in kw.items() if k not in _NON_IDENTITY_KWARGS}
        run_config = dict(run_config)
        run_config["kwargs"] = kw
    return run_config

# 全局拼接失败里，**成因是「有窗口数据不够被跳过」**的那几个 reason。
# 它们是路由信号（SKIPPED_WINDOW / INSUFFICIENT_DATA），不是终态：动作是补采，
# 不是炸出流水线。字符串必须与 `ibs_engine` 里 `self._fallback("...")` 的字面量
# 逐字一致（`no_local_tmbAR_results` 的大小写就是那么怪），
# 由 tests/test_routing_signal_not_terminal.py 对着 ibs_engine 源码钉住。
STAGE_SOLVE_ROUTING_ERRORS = frozenset({
    "no_local_tmbAR_results",
    "window_overlap_broken",
    "window_overlap_broken_for_covariance_chain",
})


def _normalize_residual_sampling_runtime(
    enabled: bool,
    residual_basis_force_factory: Optional[Any],
    residual_state_coefficients_factory: Optional[Any],
    residual_energy_offset_kj_mol: float,
    sampling_score_sha256: Optional[str],
) -> Dict[str, Any]:
    """Validate the optional production residual-sampling injection point.

    This is deliberately resolved in ``ABFEPipeline.__init__``.  A residual
    model is a sampling-Hamiltonian input, so accepting a partial/anonymous
    configuration after an OpenMM Context has already been created would make
    resume identity and physical accounting ambiguous.  The default-disabled
    branch returns the legacy values unchanged.
    """
    if not isinstance(enabled, bool):
        raise TypeError("residual_sampling_enabled 必须是 bool")
    if isinstance(residual_energy_offset_kj_mol, bool):
        raise TypeError("residual_energy_offset_kj_mol 必须是有限数值")
    try:
        offset = float(residual_energy_offset_kj_mol)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "residual_energy_offset_kj_mol 必须是有限数值"
        ) from exc
    if not math.isfinite(offset):
        raise ValueError("residual_energy_offset_kj_mol 必须是有限数值")

    factories_present = (
        residual_basis_force_factory is not None
        or residual_state_coefficients_factory is not None
    )
    if not enabled:
        if factories_present or offset != 0.0 or sampling_score_sha256 is not None:
            raise ValueError(
                "residual sampling 未启用时不得提供 residual factory、energy offset 或 "
                "sampling_score_sha256；请显式设置 residual_sampling_enabled=True "
                "（正式用户入口为 outer_lambda_local_residual_ibs=true）"
            )
        return {
            "enabled": False,
            "basis_force_factory": None,
            "state_coefficients_factory": None,
            "energy_offset_kj_mol": 0.0,
            "sampling_score_sha256": None,
        }

    if not callable(residual_basis_force_factory):
        raise TypeError(
            "启用 residual sampling 时必须提供可调用的 residual_basis_force_factory"
        )
    if not callable(residual_state_coefficients_factory):
        raise TypeError(
            "启用 residual sampling 时必须提供可调用的 "
            "residual_state_coefficients_factory"
        )
    if not isinstance(sampling_score_sha256, str):
        raise ValueError(
            "启用 residual sampling 时必须提供 sampling_score_sha256（64 位 SHA-256）"
        )
    score_hash = sampling_score_sha256.strip().lower()
    if len(score_hash) != 64 or any(
        character not in "0123456789abcdef" for character in score_hash
    ):
        raise ValueError("sampling_score_sha256 必须是 64 位十六进制 SHA-256")
    return {
        "enabled": True,
        "basis_force_factory": residual_basis_force_factory,
        "state_coefficients_factory": residual_state_coefficients_factory,
        "energy_offset_kj_mol": offset,
        "sampling_score_sha256": score_hash,
    }


# ---------------------------------------------------------------------------
# preopt 缓存的两层划分（2026-09-10）
# ---------------------------------------------------------------------------
# 第 1 层「原始 pilot 测量」：Hamiltonian、采样步数、差分步长、遍历顺序、
#   加密探针协议。变了 ⟹ 必须重跑 pilot（GPU）。
# 第 2 层「派生路径」：final states、densify、window min/max。只影响从同一份
#   pilot 测量出发怎么布点分窗 ⟹ 变了可以**离线重算**，不必重烧 GPU。
#
# 下面这个集合就是第 2 层的全部键；`_preopt_protocol_key()` 里除它以外的一切
# 都属于第 1 层。**不要**往这里加任何会影响采样本身的东西。
def partitioner_default_state_bounds() -> Tuple[int, int]:
    """两个分窗器**签名里**的 (min, max) 每窗态数默认值取并集（最宽的合法区间）。

    🔑 [2026-09-20] 这个数此前在三处各写了一遍：布局校验门写 6、`metric_integral`
    调用点写 8、控制器入口写 5。6 和 8 各自**没写错** —— 它们分别等于
    `vanishing_subdomain_ranges_from_lambdas`（等弧长/等边数贪心）和
    `partition_windows_by_metric_integral` 的签名默认。错的是**校验门只知道其中一个**：
    配置没显式给 `stage2_window_max_states` 而判据是 `state_count` 时，分窗器合法产出
    7~8 态的窗，校验门却按 6 拒 —— 自产自拒。所以校验侧取两者的**并集上界**：
    绝不拒绝任何一个分窗器能合法产出的布局（结构性问题由
    `validate_single_shared_boundary_ranges` 单独把关，不靠这个区间）。

    从签名读而不是抄成常量：抄一份就会有第四个数。
    """
    import inspect
    import abfe_preoptimizer as _pre
    los, his = [], []
    for fn in (_pre.vanishing_subdomain_ranges_from_lambdas,
               _pre.partition_windows_by_metric_integral):
        params = inspect.signature(fn).parameters
        los.append(int(params["min_states_per_window"].default))
        his.append(int(params["max_states_per_window"].default))
    return min(los), max(his)


def tail_window_max_states(
    min_states: int, max_states: int, last_window_max_states: Optional[int]
) -> int:
    """末窗（溢出槽）的**执行层**上限。判据只此一份，别再各写一遍。

    不给 `last_window_max_states` 时逐位等于 `max_states`（旧行为）。给了就夹进
    `[min_states, 2*max_states-2]`：末窗长到 K+1 就要拆成共享一个边界态的两个子窗
    （p+q-1=K+1），两个都必须 ≤ max ⟹ 可拆的最大 K 是 `2*max-1`，所以「长到它就拆」
    要求上限 ≤ `2*max-2`。完整推导在 `partition_windows_by_metric_integral` 里。

    ⚠️ 这**不是** `2*max-1`：那是插点侧的 fail-closed 边界（"还拆得开"），不是
    "可以照跑"的上限。两者差 1，而那 1 正是「必须先拆」。

    🔑 [2026-09-20] 收编的三份实现里，自治 INSERT_LAMBDA 的"搁浅"预检那一份写的是
    **非末窗**的 `max_states`（生产配置下 5 而不是 8）⟹ 末窗 K=5 插 1 个态得 6、
    本是合法布局，却在取不到 anchor 时被误拒成 no-op，修复路径被静默掐死。
    """
    hi = int(max_states)
    if last_window_max_states is None or hi < 2:
        return hi
    return max(int(min_states), min(int(last_window_max_states), 2 * hi - 2))


_PREOPT_DERIVED_PATH_KEYS = (
    "stage2_final_n_states",
    "stage2_refine_extra_points_per_segment",
    "stage2_window_min_states",
    "stage2_window_max_states",
    # 🔑🔑 [2026-09-15] 见 `derived_path_params` 处的注释：这两个键同样决定布局。
    "stage2_window_partition",
    "stage2_first_window_max_states",
    # 🔑 [2026-09-18] 末窗上界同样**决定布局**（它决定末窗长到多大才拆）⟹ 必须
    # 进派生路径身份。漏了它的后果是改了这个数**不作废旧窗口缓存**，resume 直接
    # 拿到一份按另一个上界分出来的布局 —— 这正是 09-11 `max_bias_warmup_steps`
    # 那次的形状。
    "stage2_last_window_max_states",
    "stage2_n_windows",
    "stage2_free_energy_densify_points",
)

# 🔑 [2026-09-22] 复现模式的键**不能**并进上面那张表：`_preopt_protocol_key` 是
# 按表逐个 `payload[name] = derived.get(name)` 铺键的 ⟹ 往表里加一个名字，会给
# **每一份**既有 preopt 指纹凭空多一个 `None` 字段，全仓预优化缓存当场失配、
# pilot 全部重烧（正是 `incident_config_change_invalidated_all_window_caches`
# 那个形状）。所以单列一张「只在显式设了才进 payload」的表：不开复现模式时
# 指纹逐位不变，开了才多出这一个字段。
# 分层归属仍是**派生层**（它只决定布点，不改 pilot 怎么测）⟹ 打开它可以从旧
# pilot 离线重算，不必重烧 GPU。
_PREOPT_DERIVED_PATH_KEYS_OPTIONAL = (
    "stage2_uniform_lambda_states",
)

_PREOPT_DERIVED_PATH_KEYS_ALL = (
    _PREOPT_DERIVED_PATH_KEYS + _PREOPT_DERIVED_PATH_KEYS_OPTIONAL
)

# 🔑 [2026-12-06 #153] 上表里**实际改变 pilot 测量**的键。
# `stage2_refine_extra_points_per_segment` 是 `_refine_pilot_grid_in_steep_segments`
# 在陡段里**真跑**的额外探针点数 ⟹ 它改的是 pilot 测到的 metric_g / dU/dλ，不是布点。
# 原先归派生层：resume 改它时走「离线重算」，用旧 pilot（旧点数）重排布点、新值不生效，
# 却把新指纹写回。仍留在上表（payload 照旧铺这个键 ⟹ 既有指纹逐位不变），
# 只在两层拆分时归到采样层 ⟹ 改它 = 采样层失配 = 重跑 pilot。
_PREOPT_PILOT_SAMPLING_KEYS = (
    "stage2_refine_extra_points_per_segment",
)

STAGE2_UNIFORM_LAMBDA_PLACEMENT = "uniform_debug_repro_v1"


def uniform_vanishing_lambda_path(n_states: int) -> List[float]:
    """等分 λ_vdw 表：λ_i = 1 − i/(N−1)。

    复现实验专用。端点精确 1.0 / 0.0，中间值只由 N 决定（IEEE 双精度下逐位
    确定）⟹ 同一个 N 在任何机器、任何 rep 上给出**同一张表**，与 pilot 测到的
    热力学长度无关。这正是「同个等分 λ」要的性质：布局不再是一个随体系、随
    随机种子漂的变量。
    """
    n = int(n_states)
    if n < 2:
        raise ValueError(f"stage2_uniform_lambda_states={n}：至少要 2 个 λ 态")
    return [1.0 - i / (n - 1) for i in range(n)]


def _freeze_stage2_path_for_repro(kwargs: Dict, log) -> Optional[int]:
    """复现模式：钉死 λ 表与分窗、关掉一切会改布局的东西。返回态数，未开返回 None。

    入口只有一个键：`stage2_uniform_lambda_states=N`。打开后：

      · λ 表 = 等分 N 态。pilot **照跑**——它测到的热力学长度不再决定布点，但
        f_k 的 TI 热启动和 metric_g 诊断仍然来自它（等分到底让中段差了多少，
        要靠这份 g 才对得出来）。
      · 必须同时显式给 `stage2_window_ranges`。「同个 λ 同个窗」里的窗只能由人
        钉死，自动分窗器给的形状会随 pilot 漂。
      · `stage2_final_n_states` 必须等于 N（没给就补成 N）。全仓的缓存校验都拿
        这个键当"最终生产态数"，两个数不一致会让**每次 resume 重烧一轮 pilot**。
      · 强制 `sampling_repair_policy=non_mutating_v1`、`max_path_insertions=0`、
        `stage2_frozen_layout=True`。
        ⚠️ `path_evolution_v1` 必须一起关：benchmark 的 14 个 config 全部预置了
        它，而「关掉控制器」**不冻结布局**（见 run_full_pipeline 里那条 WARN）
        —— 只关控制器的话 λ 表照样会在跑中演化，A/B 的差分就分不出是处理还是布局。
      · 控制器**关掉**（`stage2_autonomous_controller=False`）。换 f_k 不再由它判，
        改成固定节奏：跑满一段 → 拿这段的生产帧重解全部窗口的 f_k → 再跑一段，
        共 `stage2_repro_fk_cycles` 轮（默认 3，段长 = `n_steps_per_window`），
        最后多段合并求解。实现在 run_full_pipeline 里那段 `[复现模式] f_k 固定节奏`。
      · `stage2_frozen_layout=True` 仍然置位：它是给控制器看的兜底 —— 万一有人
        把控制器打开，`Stage2RepairController` 里三个改布局的动作照样判不可行、
        同一份 f_k 下也不再补帧。
    """
    n_states = kwargs.get("stage2_uniform_lambda_states")
    if n_states is None:
        return None
    n_states = int(n_states)
    uniform_vanishing_lambda_path(n_states)  # 只为 fail-fast 校验 N
    ranges = kwargs.get("stage2_window_ranges")
    if not ranges:
        hint = ""
        if (n_states - 1) % 4 == 0:
            hint = ("；每窗 5 态的等分形状是 "
                    f"{[[i, i + 5] for i in range(0, n_states - 1, 4)]}")
        raise RuntimeError(
            f"stage2_uniform_lambda_states={n_states} 打开了复现模式，但没给 "
            "stage2_window_ranges。复现模式不做自动分窗——窗口必须由人钉死，"
            "否则「同一组 λ」跑出来的还是两套布局" + hint
        )
    ranges = [(int(a), int(b)) for a, b in ranges]
    validate_single_shared_boundary_ranges(ranges, n_states)
    # 🔑 [2026-09-22] 每窗态数的 [lo,hi] 在 stage 2 入口**也**会判一次显式分窗
    # （见 `stage2_window_ranges 含越界窗口` 那道门）。在这里先判一遍，是为了让
    # 「6 态/窗 + stage2_window_max_states=5」这种配置在开跑的头几秒就炸，
    # 而不是等 pilot 烧完几十分钟 GPU 之后才炸在 stage 2 门口。
    _lo_default, _hi_default = partitioner_default_state_bounds()
    _lo = int(kwargs.get("stage2_window_min_states") or _lo_default)
    _hi = int(kwargs.get("stage2_window_max_states") or _hi_default)
    _bad = [(a, b) for a, b in ranges if not (_lo <= b - a <= _hi)]
    if _bad:
        raise RuntimeError(
            f"复现模式的 stage2_window_ranges 含越界窗口 {_bad}：每窗态数必须在 "
            f"[{_lo}, {_hi}]。要用 {max(b - a for a, b in ranges)} 态/窗，请同时把 "
            "stage2_window_max_states 调到那个数（它进 _PREOPT_DERIVED_PATH_KEYS，"
            "会作废 preopt 缓存）。"
        )
    final_states = kwargs.get("stage2_final_n_states")
    if final_states is None:
        kwargs["stage2_final_n_states"] = n_states
    elif int(final_states) != n_states:
        raise RuntimeError(
            f"复现模式要求 stage2_final_n_states({int(final_states)}) == "
            f"stage2_uniform_lambda_states({n_states})。两个数不一致时缓存校验拿"
            "前者比态数，每次 resume 都会判「状态数不匹配」并重烧一轮 pilot。"
        )
    forced = {
        "sampling_repair_policy": "non_mutating_v1",
        "max_path_insertions": 0,
        "stage2_frozen_layout": True,
        "stage2_autonomous_controller": False,
        # 🔑 [2026-09-22] bridge rescue 也关掉。它是"批量建系综、一次重解"的自适应
        # 修复（与固定节奏换 f_k 是两套东西），而且它自己那道 min_overlap 判据
        # **会抛**（"低于阈值，拒绝并入 Stage1"）—— 复现模式下任何拟合阈值都不该
        # 把 run 打死。注意它的开关是 `and not _autonomous_on`，所以控制器一关它
        # 反而会被打开，必须在这里显式关掉。
        "stage2_enable_bridge_rescue": False,
        # 🔑 [2026-09-22] 复现模式是**找 bug 用的**：拟合阈值一律降成 WARN，不许
        # 把 run 打死。这个键是仓里现成的那条「显式放行」通道 —— 不通过的判据照跑
        # 照记，只是改成一条刺眼的 WARN 并把产物标成不可发布
        # （`_assert_or_warn_sampling_converged`）。
        # 它**不进任何指纹**（run_config 里被显式剔除，见 `_strip_...` 那一段），
        # 所以置位它不作废任何缓存。
        # ⚠️ 它放行的只有阈值类判据。ΔG/σ 非有限、路径不完整这两条硬不变量仍然
        # 拦 —— 它们不是"门太严"，是"根本没有这个数"，放行等于编一个出来。
        "allow_untrusted_stage_results": True,
    }
    overridden = {
        key: kwargs[key] for key in forced
        if key in kwargs and kwargs[key] != forced[key]
    }
    kwargs.update(forced)
    log(
        f"  [复现模式] stage2_uniform_lambda_states={n_states}：λ 表等分"
        f"（Δλ={1.0 / (n_states - 1):.10g}）、分窗取 config 显式给的 "
        f"{len(ranges)} 个窗口；路径演化/插 λ 预算/自治控制器全部关闭，"
        "换 f_k 改走固定节奏（跑满一段就换，共 stage2_repro_fk_cycles 轮）。"
        + (f"\n         [WARN] 被复现模式改写的配置项：{overridden}"
           if overridden else "")
        + "\n         ⚠️ 代价：布点不再跟随实测热力学长度，中段 λ 会被粗化；"
        "这是为了让同一体系的不同 rep 共用逐位相同的布局。"
    )
    return n_states

# pilot 的采样语义标签（第 1 层）。改变遍历顺序 / 加密点如何起步时**必须**换掉
# 这个字符串——它是旧缓存失配的唯一依据，而不是协议版本号。
PILOT_TRAVERSAL_SEMANTICS = "high_lambda_endpoint_restart_v1"

# 旧缓存（2026-09-10 之前）没有 `pilot_traversal` 键。它们的加密点是从主 pilot
# 结束时的 λ=0 构型直接跳回高 λ 的，语义确实不同，所以读成这个值、并因此失配。
_LEGACY_PILOT_TRAVERSAL = "legacy_jump_from_decoupled_endpoint"


def _cached_pilot_traversal(cached_preopt) -> str:
    """这份缓存的 pilot 是按哪种采样语义测出来的。

    旧缓存（2026-09-10 之前）没有 `pilot_traversal` 键。但遍历语义**只在加密点
    上起作用** —— `_refine_pilot_grid_in_steep_segments` 改的是"加密点从哪个构型
    起步"，主网格那 N 个点的测法一个字没变。

    所以：如果这份 pilot 的 `path_diagnostics.pilot_points` 里**一个
    `is_refinement_point=True` 都没有**（加密从未触发，因为最陡段占比没超过阈值），
    那么新旧语义测到的就是同一批点，这份测量与当前语义等价，没有理由重烧 GPU。

    反之——有加密点、或者干脆读不到 `pilot_points`（无法证明）——一律按 legacy 处理，
    fail closed。
    """
    protocol_key = (cached_preopt or {}).get("protocol_key")
    payload = protocol_key.get("payload") if isinstance(protocol_key, dict) else None
    recorded = (payload or {}).get("pilot_traversal")
    if recorded:
        return str(recorded)

    points = ((cached_preopt or {}).get("path_diagnostics") or {}).get("pilot_points")
    if not isinstance(points, list) or not points:
        return _LEGACY_PILOT_TRAVERSAL
    if any(bool(point.get("is_refinement_point")) for point in points):
        return _LEGACY_PILOT_TRAVERSAL
    # 没有任何加密点 ⟹ 遍历语义从未起作用 ⟹ 与当前语义等价。
    return PILOT_TRAVERSAL_SEMANTICS


def _split_preopt_protocol_key(protocol_key):
    """把一份 preopt 指纹拆成 (第 1 层 采样, 第 2 层 派生路径)。

    对**旧缓存**做两件补全，好让比较有意义而不是"缺字段所以全不等"：

    * 缺 `pilot_traversal` ⟹ 补成 `_LEGACY_PILOT_TRAVERSAL`。它会与当前值不等，
      **这是对的**：那些缓存的采样语义真的不同。
    * 缺第 2 层的键 ⟹ 补成 `None`。旧缓存本来就没记过这些配置，
      所以"派生层未知"，只能按不匹配处理（但第 1 层若匹配，仍可离线重算）。

    `protocol_key` 为 None / 非 dict 时返回两个空 dict —— 调用方按不匹配处理。

    🔑 [2026-09-10] 入参可以是 `_protocol_fingerprint()` 的**外壳**
    `{schema_version, sha256, payload}`，也可以是裸的 payload dict，两种都认。

    这里原来只按裸 payload 处理，而两个生产调用点（`_preopt_protocol_key()` 的
    返回值）传进来的全是外壳 ⟹ 五个派生键在顶层一个都取不到、`derived` 恒为
    5 个 `None` ⟹ `_derived_match` **恒 True**；同时 `sampling` 里混进了整个
    `sha256`（派生键一变它就变）、而 `pilot_traversal` 在顶层取不到又被
    `setdefault` 补成 legacy ⟹ `_sampling_match` 对任何新格式缓存**恒 False**。
    两头相反方向地失效，"第 1 层匹配、只有第 2 层变了"这个条件永远不成立，
    整套两层拆分是死代码。单元测试没抓到是因为它们喂的是裸 payload。
    """
    if not isinstance(protocol_key, dict):
        return {}, {}
    if isinstance(protocol_key.get("payload"), dict):
        protocol_key = protocol_key["payload"]
    derived = {
        name: protocol_key.get(name) for name in _PREOPT_DERIVED_PATH_KEYS
        if name not in _PREOPT_PILOT_SAMPLING_KEYS
    }
    # 可选派生键**只在指纹里真有**时才出现在 derived 里：没开复现模式的指纹
    # 拆出来的 derived 与本改动前逐字相同（不会凭空多一个 None 项）。
    derived.update({
        name: protocol_key[name]
        for name in _PREOPT_DERIVED_PATH_KEYS_OPTIONAL
        if name in protocol_key
    })
    sampling = {
        key: value
        for key, value in protocol_key.items()
        if key not in _PREOPT_DERIVED_PATH_KEYS_ALL
    }
    # 旧指纹可能没这个键：与派生层原先的 `.get()` 口径一致，缺失读成 None。
    sampling.update({name: protocol_key.get(name) for name in _PREOPT_PILOT_SAMPLING_KEYS})
    sampling.setdefault("pilot_traversal", _LEGACY_PILOT_TRAVERSAL)
    if sampling.get("pilot_traversal") is None:
        sampling["pilot_traversal"] = _LEGACY_PILOT_TRAVERSAL
    return sampling, derived



def _q8(values):
    """把一组 λ 量化到路径记录的比较口径（8 位小数），用于集合差集比较。"""
    return [round(float(v), 8) + 0.0 for v in values]

def _ie_gate_budget_for_protocol_key() -> int:
    """`IBS_LOCAL_MBAR_GATE_MAX_BATCHES` 的当前值，供协议指纹使用。

    惰性读取：`ibs_engine` 在本模块别处也是按需 import 的，不在顶层硬绑。
    读不到就 fail closed —— 指纹里放一个猜出来的数比不放更糟。
    """
    import ibs_engine as _ie
    return int(_ie.IBS_LOCAL_MBAR_GATE_MAX_BATCHES)


class ABFEPipeline:
    """ABFE 计算流程管理器"""

    def __init__(
        self,
        system: openmm.System,
        topology: app.Topology,
        positions: List[unit.Quantity],
        box_vectors: Optional[List[unit.Quantity]] = None,
        ligand_indices: List[int] = None,
        temperature: float = 300.0,
        pressure: float = 1.0,
        output_dir: str = "./output",
        checkpoint_dir: Optional[str] = None,
        platform_name: str = "CUDA",
        environment_type: Optional[str] = None,
        membrane: Optional[Dict] = None,
        confirm_soluble_with_lipids: bool = False,
        dispersion_protocol: Optional[str] = None,
        forcefield_family: Optional[str] = None,
        membrane_quality_inputs: Optional[Dict] = None,
        membrane_quality_gate_mode: Optional[str] = None,
        charge_treatment: Optional[str] = None,
        charge_transfer_reservoir_correction: Optional[Dict[str, Any]] = None,
        # [2026-09-18] `resolve_charge_treatment()` 解析好的整份 payload，**只读**：
        # 唯一用途是让这条腿的 `final_results.json` 带上禁报标记
        # （见 `abfe_core.charge_transfer_result_markers`）。本层不解析、不改判。
        charge_protocol: Optional[Dict[str, Any]] = None,
        # [2026-09-18] `--run-unclosed-charge-transfer-diagnostics`。**执行策略，
        # 不是身份**：不进 run_config、不进任何指纹（同 allow_untrusted_stage_results
        # 的理由）。做成 ctor 参数而不是 run_full_pipeline 的 kwarg，正是为了不碰
        # 那条 kwargs→指纹的路。默认 False ⟹ 直接 API 调用方照旧 fail-closed。
        unclosed_charge_transfer_diagnostics: bool = False,
        repeat_seed: Optional[int] = None,
        leg_name: Optional[str] = None,
        # EXP-030: optional residual sampling Hamiltonian.  All arguments are
        # appended so existing callers keep their positional behavior and the
        # default remains the original residual-disabled IBS path.
        residual_sampling_enabled: bool = False,
        residual_basis_force_factory: Optional[Any] = None,
        residual_state_coefficients_factory: Optional[Any] = None,
        residual_energy_offset_kj_mol: float = 0.0,
        sampling_score_sha256: Optional[str] = None,
        residual_plugin_identity: Optional[Dict[str, Any]] = None,
        residual_em_policy: str = "no_residual_twin",
        residual_feature_name: str = "Outer-Lambda Local Residual for IBS",
    ):

        # 统一温度/压力单位
        self.temperature = (
            temperature * unit.kelvin
            if isinstance(temperature, (int, float))
            else temperature
        )
        self.pressure = (
            pressure * unit.bar if isinstance(pressure, (int, float)) else pressure
        )

        # 系统与拓扑状态
        self.system = system
        self.topology = topology
        self.positions = positions
        self.box_vectors = box_vectors
        # 🔑 [2026-09-01] 预平衡身份用的坐标必须在**构造期**冻结，且与 self.positions
        # 解耦。self.positions 会被 PBC 修复、居中、再平衡、预平衡本身反复改写；
        # 而 `_pre_equilibration_fingerprint` 两侧的调用时机落在这些变换的不同位置上，
        # 导致指纹**构造上必然不匹配**（实测 4W53：mmCIF 坐标与预平衡 DCD 第 0 帧
        # 全部 48962 个原子都不同、最大差 13 nm）。冻结一份就没有这个时序问题。
        self._identity_positions = positions
        self._identity_box_vectors = box_vectors
        self.ligand_indices = ligand_indices or []
        self.attach_residual_sampling_runtime(
            enabled=residual_sampling_enabled,
            basis_force_factory=residual_basis_force_factory,
            state_coefficients_factory=residual_state_coefficients_factory,
            energy_offset_kj_mol=residual_energy_offset_kj_mol,
            sampling_score_sha256=sampling_score_sha256,
            plugin_identity=residual_plugin_identity,
            em_policy=residual_em_policy,
            feature_name=residual_feature_name,
        )
        self.repeat_seed = int(repeat_seed) if repeat_seed is not None else None
        self.leg_name = str(leg_name) if leg_name is not None else None
        if self.repeat_seed is not None:
            if self.repeat_seed <= 0:
                raise ValueError("EXP-019 repeat_seed must be positive")
            if self.leg_name not in {"complex", "solvent"}:
                raise ValueError(
                    "EXP-019 seeded pipelines require leg_name='complex' or 'solvent'"
                )
            self.seed_ledger = Exp019SeedLedger(self.repeat_seed, self.leg_name)
        else:
            self.seed_ledger = None

        # 膜体系协议（memtodolist §3.1/§3.2，B1）。**纯增量**：不声明 system_type 时
        # 解析结果是 legacy soluble 协议（MonteCarloBarostat，频率 25），
        # barostat_fingerprint_payload() 对它返回 None，预平衡 fingerprint 与本次
        # 改动前逐位一致，已有生产 checkpoint 不失效（§7.7）。
        # 在这里而不是在 pre_equilibrate() 里解析，是为了满足 §6.1
        # "在创建任何 Context 前完成协议组合的 fail-closed 检查"。
        # ⚠️ 形参叫 environment_type 而不是 system_type：本文件里 `system_type`
        # 已经被 run_full_pipeline 用作腿身份（"complex"/"solvent"），占用它会
        # 静默改掉 Boresch 与盒子逻辑。两个轴必须分开。
        self.barostat_protocol = resolve_membrane_protocol(
            environment_type,
            membrane_config=membrane,
            topology=topology,
            confirm_soluble_with_lipids=confirm_soluble_with_lipids,
        )
        self.environment_type = self.barostat_protocol["system_type"]

        # [B6] LJ/色散路线。用同一个校验实现，所以"membrane 必须显式声明""membrane
        # 不得用 legacy 均匀密度 LRC"这些 fail-closed 在这里也生效，不需要第二套判据。
        # 结果被 `_run_dual_lambda_stage` 传给 IBSWindowManagerDualLambda，最终决定
        # `ibs_wrapper.lj_tail_lrc_coeff_kj_mol` 算不算——报告侧读同一个谓词。
        self.dispersion_protocol_info = resolve_dispersion_protocol(
            dispersion_protocol,
            environment_type=environment_type,
            forcefield_family=forcefield_family,
        )
        self.dispersion_protocol = self.dispersion_protocol_info["dispersion_protocol"]

        # [B2/B3] 净电荷路线。这里**只存**已经由 `abfe_core.resolve_charge_treatment()`
        # 在 runabfe 侧判死的那个值（§6.1 要求在建任何 Context 之前判完），
        # 本层不再解析一遍、也不猜：它唯一的用途是告诉
        # 唯一那个选择入口该按哪条路线冻结 co-ion 身份。
        # ⚠️ 这段注释故意不写出那个函数名加左括号的形式：
        # `tests/test_coalchemical_ion_identity.py` 用"出现次数"来钉住"只有一处调用"，
        # 注释里多一个带括号的提及就会让那条契约测试失效。
        # 不传时按 None 处理；中性配体仍可由兼容性调用方使用 legacy 行为，
        # 但 run_full_pipeline 会对带电配体 fail closed，要求上游先解析并记录
        # charge-transfer / Rocklin / 实验对照路线，不能静默退回旧默认值。
        self.charge_treatment = charge_treatment
        self.charge_protocol = dict(charge_protocol) if charge_protocol else None
        self.unclosed_charge_transfer_diagnostics = bool(
            unclosed_charge_transfer_diagnostics
        )
        if charge_transfer_reservoir_correction is not None:
            if str(charge_treatment or "").strip().lower() != CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER:
                raise ValueError(
                    "charge_transfer_reservoir_correction 只能用于"
                    " co_alchemical_charge_transfer pipeline"
                )
            self.charge_transfer_reservoir_correction = (
                validate_charge_transfer_reservoir_correction(
                    charge_transfer_reservoir_correction,
                    temperature_k=self.temperature.value_in_unit(unit.kelvin),
                )
            )
        else:
            self.charge_transfer_reservoir_correction = None

        # [§9] 膜质量门需要的、无法从轨迹自动可靠推断的输入：口袋原子、co-ion 索引、
        # 该脂质力场的文献 APL、声明的预平衡时长。膜体系必填，可溶体系不用。
        self.membrane_quality_inputs = dict(membrane_quality_inputs or {})
        # §9 质量门模式：未声明即 enforce（严格）。advisory 只放行、不隐藏——
        # 报告仍完整落盘，模式进 provenance。
        self.membrane_quality_gate_mode = resolve_membrane_quality_gate_mode(
            membrane_quality_gate_mode
        )

        # 路径配置
        self.output_dir = os.path.abspath(output_dir)
        self.checkpoint_dir = checkpoint_dir or os.path.join(
            self.output_dir, "checkpoints"
        )
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 运行状态
        self.log_file = os.path.join(self.output_dir, "pipeline.log")
        # 这个进程往后所有 print()/logging 输出都接进同一份 pipeline.log，
        # 见 _install_process_wide_log_file 的文档字符串。
        _install_process_wide_log_file(self.log_file)
        self.results = {}
        self.platform_name = platform_name

        # 🔑 双重预平衡防护：这两个标记只反映"本进程这个 pipeline 实例这次调用
        # 里是否已经跑过"，不是磁盘缓存状态（那由 equilibrium_is_done() 单独判断）。
        # pre_equilibrate() 在跑完（无论是否带 Boresch 限制力）后置位第一个；
        # _rebalance_with_boresch() 在其每一个 return 分支（含"已完成、跳过"分支）
        # 都会置位第二个，因为两种情况下 self.positions 都已经是可信的、带 Boresch
        # 限制力平衡过的坐标。run_full_pipeline() 的内部预平衡块用它们短路，
        # 避免用一次无约束的预平衡覆盖掉刚做完的 Boresch 再平衡坐标——这个覆盖
        # 之前在 --reset 或外部 Boresch 参数的全新运行里都会真实发生。
        self._pre_equilibration_done_this_process = False
        self._boresch_rebalance_done_this_process = False
        # positions/box_vectors 是否来自预平衡末态（见 adopt_pre_equilibrated_state）。
        self._positions_from_pre_equilibration = False

        self._log(f"{'=' * 60}")
        self._log(f"ABFE Pipeline v4.0 初始化完成 | {datetime.now().isoformat()}")
        self._log(f"输出目录: {self.output_dir}")
        if self.residual_sampling_enabled:
            self._log(
                "Outer-Lambda Local Residual for IBS 已显式启用 | "
                f"protocol=v{IBS_RESIDUAL_SAMPLING_PROTOCOL_VERSION} | "
                f"sampling_score_sha256={self.sampling_score_sha256}"
            )
        if self.seed_ledger is not None:
            self._log(
                f"EXP-019 seed wiring 已启用 | leg={self.leg_name} | "
                f"repeat_seed={self.repeat_seed} | "
                f"protocol=v{EXP019_SEED_WIRING_PROTOCOL_VERSION}"
            )
        self._log(
            f"配体原子数: {len(self.ligand_indices)} | 温度: {self.temperature} | 压力: {self.pressure}"
        )
        self._log(f"{'=' * 60}")

    def _seed_for(
        self,
        phase: str,
        stage: str,
        window: Any,
        stream: str,
        attempt: int = 0,
    ) -> Optional[int]:
        """Return and record a derived seed for this pipeline's leg."""
        if self.seed_ledger is None:
            return None
        return self.seed_ledger.derive(phase, stage, window, stream, attempt)

    def pre_equilibration_identity_fingerprint(
        self, requested_steps: Optional[int]
    ) -> str:
        """预平衡缓存身份。**两侧必须都调它**，否则时序不同 ⇒ 永远不匹配。

        坐标取构造期冻结的那份并量化，因此不受 PBC 修复/居中/再平衡影响，
        也不受 GRO↔mmCIF 往返浮点噪声影响。
        """
        return _pre_equilibration_fingerprint(
            self.system,
            self.ligand_indices,
            self.temperature,
            self.pressure,
            positions=getattr(self, "_identity_positions", self.positions),
            box_vectors=getattr(self, "_identity_box_vectors", self.box_vectors),
            requested_steps=requested_steps,
            # getattr：`__init__` 总会设它；只有绕过 `__init__` 的替身（测试里的
            # `object.__new__` stub）没有。None = legacy soluble，指纹与不传逐字节相同。
            barostat_protocol=getattr(self, "barostat_protocol", None),
        )

    def seed_contract_identity(self) -> Optional[Dict[str, Any]]:
        """种子契约的**稳定身份**，供缓存/协议指纹使用。

        🔑 [2026-09-01] 与 `seed_contract_snapshot()` 的区别是**不含 derived_seed_map**。
        那张表记的是"本进程到此刻为止派生过哪些种子"，随执行路径增长：首跑时预平衡
        真跑过、派生了 equilibration/* 的种子；resume 时预平衡走 checkpoint 没派生，
        同一份配置下快照就不同。实测事故（4W53 resume_v3.log）：Stage 1 结果缓存因
        `seed_contract.derived_seed_map.equilibration/pre_equilibration/...
        缓存=285721177 -> 当前='<missing>'` 判失配，整段 Stage 1 重算。
        缓存键必须只依赖**配置身份**，不能依赖**执行历史**。
        """
        _ledger = getattr(self, "seed_ledger", None)
        if _ledger is None:
            return None
        # 优先用 ledger 自己的稳定身份；但 ledger 是 duck-typed 的（测试里有只实现
        # snapshot() 的替身），所以没有 identity() 时从 snapshot 里剥掉那张
        # 随执行路径增长的 derived_seed_map —— 语义保证与实现无关。
        _identity = getattr(_ledger, "identity", None)
        if callable(_identity):
            return _identity()
        _snap = _ledger.snapshot()
        if isinstance(_snap, dict):
            return {k: v for k, v in _snap.items() if k != "derived_seed_map"}
        return _snap

    def seed_contract_snapshot(self) -> Optional[Dict[str, Any]]:
        # `seed_ledger` 在 __init__ 里无条件赋值（有 repeat_seed 时是 ledger、
        # 否则 None），所以生产路径上一定存在。用 getattr 兜底是为了让
        # `object.__new__(ABFEPipeline)` 造的测试 stub 也能安全调用——与同类的
        # `residual_sampling_protocol_payload()` 用 getattr 读 flag 同一惯用法。
        # 2026-08-31 起本方法进了 stage/顶层/single·2D 三个协议键，调用面变宽了。
        _ledger = getattr(self, "seed_ledger", None)
        return _ledger.snapshot() if _ledger is not None else None

    def attach_residual_sampling_runtime(
        self,
        *,
        enabled: bool,
        basis_force_factory: Optional[Any],
        state_coefficients_factory: Optional[Any],
        energy_offset_kj_mol: float,
        sampling_score_sha256: Optional[str],
        plugin_identity: Optional[Dict[str, Any]],
        em_policy: str,
        feature_name: str,
    ) -> None:
        """绑定残差采样运行时。**唯一实现**，构造期与延迟绑定共用。

        为什么需要延迟绑定：换配体时 `B_φ` 要按本体系重训，而训练帧就是
        `pre_equilibration.dcd` —— 它在 pipeline **构造之后**才产出。于是
        `runabfe` 先构造 pipeline、跑完基线预平衡，再回过头把训练好的运行时
        绑上来。两条路径必须走同一段校验，否则延迟绑定会绕过
        `no_residual_twin` / plugin identity 这两道 fail-closed。

        绑定时机安全，是因为残差只进 vanishing 的缓存身份
        （`RESIDUAL_SAMPLING_STAGES`），而那份指纹在 `run_full_pipeline` 内部、
        即绑定之后才构造。预平衡自己的指纹从来不含 run_config，不受影响。
        """
        residual_runtime = _normalize_residual_sampling_runtime(
            enabled,
            basis_force_factory,
            state_coefficients_factory,
            energy_offset_kj_mol,
            sampling_score_sha256,
        )
        self.residual_sampling_enabled = residual_runtime["enabled"]
        self.residual_basis_force_factory = residual_runtime["basis_force_factory"]
        self.residual_state_coefficients_factory = residual_runtime[
            "state_coefficients_factory"
        ]
        self.residual_energy_offset_kj_mol = residual_runtime[
            "energy_offset_kj_mol"
        ]
        self.sampling_score_sha256 = residual_runtime["sampling_score_sha256"]
        self.residual_plugin_identity = (
            dict(plugin_identity) if plugin_identity is not None else None
        )
        self.residual_em_policy = str(em_policy)
        self.residual_feature_name = str(feature_name)
        if self.residual_sampling_enabled:
            if self.residual_em_policy != "no_residual_twin":
                raise ValueError(
                    "启用 Outer-Lambda Local Residual for IBS 时必须绑定 "
                    "no_residual_twin EM 策略"
                )
            if not isinstance(self.residual_plugin_identity, dict) or not self.residual_plugin_identity:
                raise ValueError(
                    "启用 residual sampling 时必须绑定 plugin/model identity；"
                    "拒绝匿名 residual Hamiltonian"
                )

    def residual_sampling_protocol_payload(self) -> Optional[Dict[str, Any]]:
        """Return the cache/provenance identity for the optional residual path.

        ``None`` is intentional for the baseline: existing residual-disabled
        stage/top-level fingerprints remain byte-for-byte compatible.  Once the
        feature is enabled, the score identity and offset are mandatory cache
        inputs, while the callable objects themselves remain runtime-only.
        """
        if not getattr(self, "residual_sampling_enabled", False):
            return None
        return {
            "enabled": True,
            "protocol_version": IBS_RESIDUAL_SAMPLING_PROTOCOL_VERSION,
            "feature": self.residual_feature_name,
            "em_policy": self.residual_em_policy,
            "plugin_identity": self.residual_plugin_identity,
            "sampling_score_sha256": self.sampling_score_sha256,
            "residual_energy_offset_kj_mol": float(
                self.residual_energy_offset_kj_mol
            ),
        }

    # =========================================================================
    # 0. Native System 缓存 (XML 持久化，支持续跑跳过 GROMACS 重建)
    # =========================================================================
    # abfe_pipeline.py -> _ensure_temperature_quantity
    @staticmethod
    def _ensure_temperature_quantity(temp_input) -> unit.Quantity:
        """确保温度参数是标准的 kelvin 单位 Quantity"""
        if hasattr(temp_input, 'unit'):
            if temp_input.unit == unit.kelvin:
                return temp_input
            # ✅ 修复：移除 kelvin**2 脏分支，改为严格校验+自动转换
            try:
                val = temp_input.value_in_unit(unit.kelvin)
                print(f"  [WARN] 温度单位非 Kelvin ({temp_input.unit})，已自动转换: {val} K")
                return val * unit.kelvin
            except Exception:
                raise ValueError(f"无法将温度转换为 Kelvin: {temp_input}")
        else:
            return float(temp_input) * unit.kelvin

    # abfe_pipeline.py -> get_device_strategy
    @staticmethod
    def get_device_strategy(n_windows: int = 1, min_free_mb: int = 2000, platform_name: str = "CUDA"):
        platform_base, _ = _split_platform_spec(platform_name)
        if platform_base.upper() != "CUDA":
            return {"strategy": "cpu", "devices": [], "n_gpus": 0}
        
        # 🔑 [2026-09-01 修] 判据必须是 **OpenMM 自己的 CUDA 平台**，不是 torch。
        #
        # 这里原来是 `torch.cuda.is_available()`。但本管线的动力学全部跑在 OpenMM 上，
        # torch 只是 MLP 侧的可选依赖 —— 拿它当 CUDA 可用性判据是把两个无关的运行时
        # 绑在了一起。实测事故：计算节点上 OpenMM 的 CUDA 平台完全可用，而 torch
        # （自带 CUDA 12.9 运行时）因驱动/可见性差异 `is_available()` 返回 False，
        # 于是整条生产被静默降级到 CPU 跑 —— 一次 GPU 作业就此报废。
        # torch 缺席（纯 OpenMM 环境）时更是必然误判。
        #
        # 「平台注册」不等于「驱动能用」，所以这里真的建一个最小 Context 探一下：
        # 误判为可用的代价是几小时后才崩，比多花几毫秒探测贵得多。
        n_gpus = 0
        devices: List[int] = []
        try:
            cuda_platform = openmm.Platform.getPlatformByName("CUDA")
            _probe_sys = openmm.System()
            _probe_sys.addParticle(1.0)
            _probe_int = openmm.VerletIntegrator(0.001)
            try:
                _probe_ctx = openmm.Context(_probe_sys, _probe_int, cuda_platform)
                del _probe_ctx
            finally:
                del _probe_int
        except Exception as exc:
            msg = (
                "[设备策略] OpenMM CUDA 平台不可用，已强制降级至 CPU。"
                f"请检查 GPU 队列/驱动。底层错误: {type(exc).__name__}: {exc}"
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            print(f"\033[93m[WARN] {msg}\033[0m")
            return {"strategy": "cpu", "devices": [], "n_gpus": 0}

        # 设备数只用于决定要不要多卡；调度器给的 CUDA_VISIBLE_DEVICES 是权威来源。
        _visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if _visible is not None and _visible.strip() != "":
            devices = list(range(len([x for x in _visible.split(",") if x.strip() != ""])))
        else:
            try:
                import torch  # 仅用于数卡；**不**用它判断可用性
                if torch.cuda.is_available():
                    devices = list(range(torch.cuda.device_count()))
            except Exception:
                devices = []
            if not devices:
                devices = [0]
        n_gpus = len(devices)
            
        if n_gpus >= 2 and n_windows >= 2:
            return {"strategy": "multi_gpu", "devices": devices, "n_gpus": n_gpus}
        return {"strategy": "single_gpu", "devices": [0], "n_gpus": n_gpus}

    # =========================================================================
    # 0. 基础工具
    # =========================================================================
    def _log(self, msg: str):
        """写入日志与控制台。

        2026-08-24 起不再自己手动写 `pipeline.log`——`__init__` 里已经把
        `sys.stdout` 接进 `_StdoutTeeToFile`，这里的 `print(msg)` 本身就会
        带时间戳落进同一份文件；再手动写一遍会导致每一行在文件里出现两次。
        """
        print(msg)

    # =========================================================================
    # 0.3 并行阶段状态序列化
    # =========================================================================

    # =========================================================================
    # 0.5 全局状态管理 (断点续传)
    # =========================================================================
    def _get_state_file(self) -> str:
        """获取全局状态文件路径"""
        return os.path.join(self.checkpoint_dir, "pipeline_state.json")

    def _get_state_lock_file(self) -> str:
        return self._get_state_file() + ".lock"

    # =========================================================================
    # 0.6 [MEM-00c] co-ion 身份：选一次、落盘、之后只读核对
    # =========================================================================
    def _log_vram(self, label: str) -> None:
        """[P0-REMD-CUDA] 在阶段边界打一次显存点。

        为什么按阶段打：实测 Stage 1 建 replica 前卡上已被占 **12197/16303 MiB**，
        而按每 Context ≈ 317 MiB 折算，本条腿之前那些 CUDA 阶段（预平衡 1 个 +
        Stage 0 attachment 4 个 + 两次 λ 预优化各 1 个）只该占 ≈ 2 GB ——
        **约 10 GB 对不上账**。用户独占节点，所以不是别的作业占的，是本进程漏的。
        只有在每个阶段前后各记一次，才能指出漏在哪一段；否则只能猜。
        """
        vram = _gpu_memory_mib()
        if vram:
            self._log(
                f"  [显存] {label}: used={vram[0]} free={vram[1]} total={vram[2]} MiB"
            )

    def _co_alchemical_ion_spec_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "coalchemical_ion_spec.json")

    def co_alchemical_ion_runtime_identity(
        self,
        leg: str,
        *,
        spec_relative_path: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve and cache this leg's minimal B5 runtime identity once."""
        if hasattr(self, "_coion_runtime_identity_cache"):
            cached_leg = getattr(self, "_coion_expected_leg", None)
            if cached_leg is not None and str(cached_leg) != str(leg):
                raise ValueError(
                    "co-ion runtime identity 已绑定另一条腿，不能跨腿复用："
                    f"cached_leg={cached_leg!r}, requested_leg={leg!r}"
                )
            return self._coion_runtime_identity_cache
        # The leg marker is diagnostic metadata (excluded from the canonical
        # fingerprint) but is required to prevent a complex spec being copied
        # into the solvent checkpoint directory and silently accepted.
        self._coion_expected_leg = str(leg)
        spec = self.resolve_co_alchemical_ion_spec()
        if spec is None:
            self._coion_runtime_identity_cache = None
            return None
        if spec_relative_path is None:
            spec_relative_path = getattr(self, "_coion_spec_relative_path", None)
            if spec_relative_path is None:
                spec_relative_path = os.path.relpath(
                    self._co_alchemical_ion_spec_path(), self.output_dir
                )
        identity = co_alchemical_ion_cache_identity_payload(
            spec,
            system=self.system,
            topology=self.topology,
            leg=leg,
            spec_relative_path=spec_relative_path,
            charge_treatment=getattr(self, "charge_treatment", None),
        )
        self._coion_runtime_identity_cache = identity
        return identity

    def resolve_co_alchemical_ion_spec(self) -> Optional[Dict[str, Any]]:
        """返回本条腿冻结的 co-ion 身份；中性配体返回 None。

        [MEM-00c] 这是**唯一**会触发选择的地方，而且只在磁盘上还没有 spec 时触发：

        * 首次调用且无落盘 spec ⟹ 用当前 `self.positions` 选一次，立刻落盘；
        * 已有落盘 spec（含跨进程 resume）⟹ 读盘 + `verify_...` 只读核对，
          **绝不**因为坐标变了就重新选。

        为什么必须落盘而不是只放在内存里：同一条腿的动力学与 `compute_u_kn`
        经常发生在**不同进程**（resume）。首跑的 `self.positions` 是预平衡输出再叠
        2000 步最小化，resume 的是 DCD 末帧 —— 两者差 0.01–0.1 nm，足以让选择器
        换一个粒子（实测 0.05 nm 即翻转）。落盘是把身份跨进程钉住的唯一办法。
        """
        if getattr(self, "_co_alchemical_ion_spec_cached", None) is not None:
            cached = self._co_alchemical_ion_spec_cached
            expected_leg = getattr(self, "_coion_expected_leg", None)
            if expected_leg is not None and cached.get("leg") != expected_leg:
                raise ValueError(
                    "co-ion spec 腿身份不符："
                    f"expected={expected_leg!r}, recorded={cached.get('leg')!r}, "
                    f"path={self._co_alchemical_ion_spec_path()}"
                )
            requested_treatment = getattr(self, "charge_treatment", None)
            if requested_treatment is not None and str(
                cached.get("charge_treatment")
            ) != str(requested_treatment):
                raise ValueError(
                    "co-ion spec charge_treatment 不符："
                    f"当前运行={requested_treatment!r}，"
                    f"记录={cached.get('charge_treatment')!r}，"
                    f"path={self._co_alchemical_ion_spec_path()}"
                )
            verify_co_alchemical_ion_identity(
                cached,
                system=self.system,
                topology=self.topology,
                charge_treatment=requested_treatment,
                context=f"内存缓存 {self._co_alchemical_ion_spec_path()}",
            )
            return cached

        path = self._co_alchemical_ion_spec_path()
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                spec = json.load(handle)
            expected_leg = getattr(self, "_coion_expected_leg", None)
            if expected_leg is not None and spec.get("leg") != expected_leg:
                raise ValueError(
                    "co-ion spec 腿身份不符："
                    f"expected={expected_leg!r}, recorded={spec.get('leg')!r}, "
                    f"path={path}"
                )
            pinned = verify_co_alchemical_ion_identity(
                spec,
                system=self.system,
                topology=self.topology,
                charge_treatment=getattr(self, "charge_treatment", None),
                context=f"resume 读取 {os.path.basename(path)}",
            )
            self._log(
                f"  [MEM-00c] 复用已冻结的 co-ion 身份 {pinned} "
                f"(fingerprint {str(spec.get('fingerprint'))[:12]}…)"
            )
            self._co_alchemical_ion_spec_cached = spec
            return spec

        kwargs: Dict[str, Any] = {}
        if self.charge_treatment:
            # 路线决定身份来源：charge-transfer 认建系预留的中性 dummy（坐标无关），
            # co-annihilation 按 bulk-water 判据挑物理反离子（坐标相关，必须冻结）。
            kwargs["charge_treatment"] = str(self.charge_treatment)
        spec = select_co_alchemical_ion_once(
            self.system,
            self.ligand_indices,
            self.topology,
            self.positions,
            self.box_vectors,
            **kwargs,
        )
        if spec is None:
            # 中性配体：这条路径整个不需要 co-ion。不落盘空文件——落了反而会让
            # 将来换成带电配体时误判"已经选过了"。
            if str(getattr(self, "charge_treatment", None)) == (
                CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER
            ):
                raise ValueError(
                    "charge-transfer 运行缺少 co-ion spec："
                    f"leg={getattr(self, '_coion_expected_leg', None)!r}, "
                    f"path={path}"
                )
            self._co_alchemical_ion_spec_cached = None
            return None

        expected_leg = getattr(self, "_coion_expected_leg", None)
        if expected_leg is not None:
            # ``leg`` is intentionally outside the canonical fingerprint: it
            # identifies the file's owner, while the spec fingerprint remains
            # the single physics identity algorithm shared with B3.
            spec = dict(spec)
            spec["leg"] = expected_leg

        _atomic_write_json(
            path,
            _json_safe(spec),
        )
        self._log(
            "  [MEM-00c] co-ion 身份已选定并冻结: "
            f"{[ion['atom_index'] for ion in spec['ions']]} "
            f"(fingerprint {spec['fingerprint'][:12]}…) → {path}"
        )
        self._co_alchemical_ion_spec_cached = spec
        return spec

    def _charge_transfer_vanishing_handoff_active(self) -> bool:
        """charge-transfer 配体的 Stage2 handoff 是否真的会被触发。

        单一实现——`_stage_protocol_key`（缓存指纹）与 `_run_dual_lambda_stage`
        （vanishing 分支实际执行）共用这个判据，不允许两处各写一份、悄悄不
        同步（那样缓存指纹判定的条件和真实行为的条件就可能对不上，正是
        resume 静默用错缓存的经典成因）。

        中性配体（当前唯一生产路径，`charge_treatment` 解析为 `"neutral"`）
        必然返回 `False`：`self.charge_treatment` 不等于 charge-transfer。
        """
        if self.charge_treatment != CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER:
            return False
        spec = self.resolve_co_alchemical_ion_spec()
        return spec is not None and int(spec.get("ligand_net_charge_e", 0)) != 0

    def _load_pipeline_state(self) -> Dict:
        """加载 Pipeline 状态。

        ⚠️ [2026-09-09] 文件存在但读不出来时**抛**，不再静默返回 `{}`。

        `_update_stage_status()` 的写法是"读出来 → 塞进本阶段 → 整份写回"。
        读失败返回 `{}` 就意味着：一次 NFS 抖动 / 并发读到半截文件，会让紧接着
        那次写回把**之前所有阶段的完成记录一次性抹掉** —— 其中包括
        `equilibration.status == "completed"`，而 2026-09-09 之后那是判断
        "预平衡到底跑完没有"的**唯一**权威标记。代价是静默重跑 5M 步。

        "文件不存在" 仍然返回 `{}`：那是首跑，不是损坏。
        """
        state_file = self._get_state_file()
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                raise RuntimeError(
                    f"pipeline_state.json 存在但读不出来（{type(exc).__name__}: {exc}）：\n"
                    f"    {state_file}\n"
                    "  拒绝当成空状态继续 —— 下一次 _update_stage_status() 会把它整份"
                    "写回，等于抹掉此前所有阶段的完成记录（含 equilibration.status），\n"
                    "  代价是静默重跑整段预平衡。请先修好或删掉这个文件。"
                ) from exc
        return {}

    def _save_pipeline_state(self, state: Dict):
        state_file = self._get_state_file()
        tmp_file = state_file + ".tmp"
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            os.replace(tmp_file, state_file)
        except Exception as e:
            self._log(f"  [WARN] 状态保存失败: {e}")

    def _update_stage_status(self, stage: str, status: str, extra: Dict = None):
        """更新阶段状态"""
        try:
            with _PipelineStateLock(self._get_state_lock_file()):
                state = self._load_pipeline_state()
                if "stages" not in state:
                    state["stages"] = {}

                state["stages"][stage] = {
                    "status": status,
                    "timestamp": datetime.now().isoformat(),
                    **(extra or {}),
                }
                self._save_pipeline_state(state)
        except Exception as e:
            self._log(f"  [WARN] 状态更新失败 ({stage}={status}): {e}")
            return
        self._log(f"  状态更新: {stage} = {status}")

    # =========================================================================
    # 1. 物理预平衡 (10 ns) → 保存轨迹 → 提取稳态坐标
    # =========================================================================
    def repair_pbc_molecule_integrity(self, *, context: str = "") -> bool:
        """🔑 [P1-14] 按 System 的连通性把每个分子做整分子周期平移，再整体居中。

        **必须在第一次创建 Context / 最小化 / 预平衡之前调用。** 此前这段逻辑只在
        `run_full_pipeline` 第 2 节出现，也就是 `pre_equilibrate()`（内含
        `LocalEnergyMinimizer.minimize` 与 NPT 步进）**之后**；而
        `runabfe.center_system_rigidly()` 只做整体质心平移，却有调用点紧接着打印
        "分子完整性修复完毕"。结果是：GRO/缓存里本来就跨边界断裂的分子，会带着
        断裂先进最小化和 NPT——最小化会真实改变原子间相对坐标，把断裂"焊"进构型。

        只做两件事，都不改变任何分子内相对坐标：
          1. `image_molecules_by_system()` —— 按连通分子整体做周期平移，
             连通性取自 **System**（键 + 约束），并在回卷后逐对复查；
          2. `center_coordinates()` —— 全体系整体平移。
        不旋转、不缩放。

        失败时 **fail closed**。此前的回退是 `_wrap_ligand_to_box()`（自己的
        docstring 就写着"仅做整体刚性平移"），它根本修不了跨盒断裂，却让流程
        带着未修复的构型继续——等于把"修复失败"降级成"看起来修好了"。
        """
        if self.positions is None or self.box_vectors is None:
            self._log(f"  无坐标/盒矢量，跳过 PBC 分子完整性修复{('（' + context + '）') if context else ''}")
            return False

        self._log(f"  正在执行 PBC 分子完整性修复与配体居中{('（' + context + '）') if context else ''}...")
        try:
            import mdtraj as md
            md_top = md.Topology.from_openmm(self.topology)
            # 🔑 [MEM-15 / 2026-09-09] 分子归组**只信 System**（键 + 约束），
            # 既不读 topology 的键、也不再往 topology 上补键：
            #   * 刚性水的 O–H / H–H 只以**约束**存在（`topology.bonds()` 里 0 条水键），
            #     少了它们，跨边界的水会被逐原子回卷撕开（2026-08-03 那次 NaN）；
            #   * 反过来 topology 还可能**多**出假键 —— `topology.cif` 往返在链数
            #     > 26 时会把某个水的 O/H 认成蛋白第一个残基的原子，假边把那个水
            #     拽到一个盒长以外（2026-09-09 brd4 benchmark）。
            # 两个方向的错都只有 System 能同时挡掉。细节与实测数据见
            # `abfe_core.image_molecules_by_system` 的 docstring。
            # ⚠️ Quantity.value_in_unit() 在底层是 list-of-Vec3（而非 numpy 数组）时
            # 返回的仍是 Python list，没有 .reshape；必须显式再包一层 np.asarray。
            # 🚨 mdtraj 的 Cython 扩展（含 image_molecules 内部用到的 geometry 例程）
            # 要求 float32（"float"）缓冲区；用 float64 构造时 Trajectory() 会自动
            # 转换 xyz，但直接赋值 unitcell_vectors 不会，于是 image_molecules() 必然抛
            # "Buffer dtype mismatch, expected 'float' but got 'double'"。历史上这个
            # dtype bug 让每次都静默回退到只居中配体的 numpy 兜底，撕裂的水分子
            # 从预平衡开始就一路带进所有窗口。
            pos_nm = np.asarray(
                self.positions.value_in_unit(unit.nanometer)
                if hasattr(self.positions, "value_in_unit") else self.positions,
                dtype=np.float32,
            )
            box_nm = np.asarray(
                [
                    v.value_in_unit(unit.nanometer) if hasattr(v, "value_in_unit") else v
                    for v in self.box_vectors
                ],
                dtype=np.float32,
            )
            traj = md.Trajectory(pos_nm.reshape(1, -1, 3), md_top)
            # 不传 unitcell_vectors 时 mdtraj 完全不知道盒子形状，
            # image_molecules() 会直接报 "does not define a periodic unit cell"。
            traj.unitcell_vectors = box_nm.reshape(1, 3, 3)
            image_molecules_by_system(traj, self.system, log=self._log)
            traj.center_coordinates()
            self.positions = [
                openmm.Vec3(float(x), float(y), float(z)) for x, y, z in traj.xyz[0]
            ] * unit.nanometer
            self._log("  [OK] PBC 分子完整性已修复，体系已居中至主周期")
            self._pbc_integrity_repaired = True
            return True
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"PBC 分子完整性修复失败：{exc}\n"
                "  拒绝以未修复的构型继续（fail closed）。此前这里会回退到 "
                "_wrap_ligand_to_box()，但那只是整体质心平移，**修不了跨盒断裂的分子**，\n"
                "  只会让断裂构型静默进入最小化/NPT，并被最小化固化进相对坐标。\n"
                "  常见原因：拓扑与坐标原子数不一致、盒矢量非法、mdtraj 未安装。"
            ) from exc

    def ensure_membrane_quality_gate_passed(self) -> Optional[Dict]:
        """消费预平衡之前，确保 §9 膜质量门已经判过（MEM-14）。幂等。

        ## 为什么需要它：门原先能被"再跑一次"绕过

        门此前只在 `pre_equilibrate()` **内部**调用，而
        `_update_stage_status("equilibration", "completed")` 与预平衡指纹是在门
        **之前**写的。于是：

            门失败 → 原样重跑 → `equilibrium_is_done()` 为真
            → `pre_equilibrate()` 整段跳过 → **门也一起被跳过** → 直接进 Stage 0

        也就是说 `enforce` 的语义被控制流击穿了 —— 而 `enforce` 存在的全部意义就是
        "门没过不许继续烧 λ 窗口"。实测触发过：memtest 100 ns 那轮门失败后，
        任何一次重跑都会静默通过。

        所以现在**每个消费预平衡的入口**都要先过这里：`run_full_pipeline()` 与
        `runabfe` 的两个增量重跑入口。`pre_equilibrate()` 里那次调用**保留**——
        刚产出就 fail fast，省得白跑 Stage 0。

        幂等：本进程内判过一次就复用结果（重算一次 5000 帧要一两分钟，
        没必要在同一进程里做两遍）。可溶体系直接短路返回 None。
        """
        if self.environment_type != ENVIRONMENT_TYPE_MEMBRANE:
            return None
        cached = getattr(self, "_membrane_quality_gate_report", None)
        if cached is not None:
            return cached
        traj_path = os.path.join(self.output_dir, "pre_equilibration.dcd")
        if not os.path.exists(traj_path):
            raise RuntimeError(
                f"膜体系要判 §9 质量门，但找不到预平衡轨迹：{traj_path}。"
                "门不能因为轨迹缺失就跳过——那正是 MEM-14 修掉的绕过路径。"
            )
        report = self._evaluate_membrane_quality_gate_after_equilibration(traj_path)
        self._membrane_quality_gate_report = report
        return report

    def _evaluate_membrane_quality_gate_after_equilibration(self, traj_path: str) -> Dict:
        """预平衡结束后判膜质量门并落盘摘要（§9 / §6.2）。

        ⚠️ **接线只有一份**，在 `abfe_core.run_membrane_quality_gate()`。
        这里只负责把 pipeline 的状态喂进去。离线复算工具
        （`tools/diagnostics/evaluate_membrane_quality_gate.py`）调的是同一个函数，
        所以"离线判的门"与"生产判的门"构造性同源 —— §0.5.7 已经因为
        "离线重建与生产路径不一致"白花过好几轮，不能再有第二份判据。

        模式语义（`enforce` / `advisory`）与 fail-closed 行为见该函数的 docstring。

        ⚠️ 入口不止这一个：`ensure_membrane_quality_gate_passed()` 会在每个**消费**
        预平衡的地方再判一次（MEM-14），因为门失败后重跑会跳过 `pre_equilibrate()`。
        """
        self._membrane_quality_gate_report = report = run_membrane_quality_gate(
            traj_path,
            self.topology,
            self.membrane_quality_inputs,
            mode=self.membrane_quality_gate_mode,
            normal_axis=(self.barostat_protocol["membrane"] or {}).get(
                "normal_axis", "z"
            ),
            ligand_indices=self.ligand_indices,
            output_dir=self.output_dir,
            # 与上面那条 DCDReporter / Integrator 同源（见常量定义处的说明）。
            frame_interval_ps=pre_equilibration_frame_interval_ps(),
            log=self._log,
        )
        return report

    def _pre_equilibration_convergence_block_stop(
        self,
        simulation,
        equil_sys,
        steps_remaining: int,
        monitor_csv_path: str,
    ) -> Dict:
        """物理预平衡 block 收敛早停（PLAN 2026-08-26）。

        只在非膜体系、且调用方已确认存在配体重原子时被调用。地板
        （`PRE_EQUILIBRATION_CONVERGENCE_MIN_STEPS`）内只记录不判据；跨过地板后
        每个 block 与**上一个** block 比较温度/体积/密度/势能(每原子)/RMSD 的
        变化量，全部同时低于容差才算这个 block "稳定"；连续
        `PRE_EQUILIBRATION_CONVERGENCE_STABLE_BLOCKS_REQUIRED` 个稳定 block 立即
        停止。fail-closed：只会比 `steps_remaining` 更早结束，从不延长；任何一步
        判据不满足就继续跑，最坏情况退化为跑满 `steps_remaining`（与改动前等价）。

        RMSD 口径沿用 `abfe_core.py` 里含蛋白膜体系 RMSD 三项已经纠偏过的惯例
        （MEM-13）：骨架用 self-refit（测内部柔性），配体相对受体的位姿漂移用
        "先用骨架刚体对齐、再测位移、不重新拟合配体自身"；没有蛋白的溶剂腿没有
        外部参考系，只测配体自身的 self-refit RMSD（内部构象漂移）。

        Returns
        -------
        Dict: ``{"steps_run": int, "stopped_early": bool,
        "stopped_at_step": Optional[int]}``
        """
        import mdtraj as md
        import csv

        block_steps = PRE_EQUILIBRATION_CONVERGENCE_BLOCK_STEPS
        sub_chunk = PRE_EQUILIBRATION_TRAJ_INTERVAL_STEPS
        min_steps = PRE_EQUILIBRATION_CONVERGENCE_MIN_STEPS
        stable_required = PRE_EQUILIBRATION_CONVERGENCE_STABLE_BLOCKS_REQUIRED

        n_particles = equil_sys.getNumParticles()
        total_mass_amu = sum(
            equil_sys.getParticleMass(i).value_in_unit(unit.dalton)
            for i in range(n_particles)
        )
        has_cmm_remover = any(
            isinstance(equil_sys.getForce(i), openmm.CMMotionRemover)
            for i in range(equil_sys.getNumForces())
        )
        n_dof = 3 * n_particles - equil_sys.getNumConstraints() - (3 if has_cmm_remover else 0)
        r_gas_kj_per_mol_k = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(
            unit.kilojoule_per_mole / unit.kelvin
        )

        md_top = md.Topology.from_openmm(self.topology)
        ligand_set = set(int(i) for i in (self.ligand_indices or []))
        ligand_heavy_idx = np.asarray(
            sorted(
                int(a.index) for a in md_top.atoms
                if int(a.index) in ligand_set
                and (getattr(a.element, "symbol", "") or "").upper() != "H"
            ),
            dtype=int,
        )
        backbone_idx = np.asarray(
            sorted(int(i) for i in md_top.select("protein and backbone")), dtype=int
        )
        has_protein = backbone_idx.size > 0 and ligand_heavy_idx.size > 0

        rows = []
        reference_xyz_nm = None  # 首次跨过地板时的构型，作为 RMSD 固定参考帧
        prev_summary = None
        stable_streak = 0
        start_step = int(simulation.currentStep)
        current_step = start_step
        remaining = int(steps_remaining)
        stopped_at_step = None

        block_temps, block_pes, block_vols, block_dens = [], [], [], []
        # 🔑 [2026-09-22] 位姿漂移/backbone RMSD 改成**块内逐帧再平均**。
        # 先前这两个量取的是 block 边界那一帧的瞬时坐标，而同一份 summary 里
        # 温度/势能/体积/密度全是块均值 —— 口径本来就不齐。单帧在采热涨落，
        # 于是 0.4 nm 的绝对上限被一次瞬时外摆就打穿（真机 cyclod：
        # 0.497/0.528/0.568/0.465/0.731/0.614/0.484/0.470，来回摆 ±0.25 nm）。
        # 坐标本来就每个 sub-chunk 都取了（`getPositions=True`），所以逐帧算
        # **不增加任何 GPU→host 传输**，只多一次子集 superpose（25 帧/块）。
        block_pose_drifts, block_backbone_rmsds, block_self_rmsds = [], [], []

        if has_protein:
            _subset = np.unique(np.concatenate([backbone_idx, ligand_heavy_idx]))
            _pos_map = {int(g): i for i, g in enumerate(_subset)}
            _bb_sub = np.asarray([_pos_map[int(i)] for i in backbone_idx], dtype=int)
            _lig_sub = np.asarray([_pos_map[int(i)] for i in ligand_heavy_idx], dtype=int)

        def _pose_metrics(pos_nm, box_nm):
            """这一帧相对参考帧的 backbone RMSD 与配体位姿漂移（nm）。"""
            if not has_protein:
                xyz2 = np.stack(
                    [reference_xyz_nm[ligand_heavy_idx], pos_nm[ligand_heavy_idx]],
                    axis=0,
                ).astype(np.float32)
                sub_traj = md.Trajectory(xyz2, md_top.subset(ligand_heavy_idx))
                return {"ligand_self_rmsd_nm":
                        float(md.rmsd(sub_traj, sub_traj, 0)[1])}
            # 🔑 [2026-09-03] 周期镜像修复。`pos_nm` 来自
            # `getPositions(enforcePeriodicBox=True)`，OpenMM 按**分子整体**折回
            # 主盒；参考帧只在跨过地板时抓一次，之后配体分子完全可能被折到与参考帧
            # 不同的镜像里。实测（4W53 复合物腿，盒边长 7.894 nm）
            # `ligand_pose_drift_nm` 因此在 0.07 和 7.80–7.99 之间反复横跳——
            # 7.8x 就是一个盒长，不是配体真的位移了 7.9 nm。判据比的是相邻 block
            # 的变化量，所以每次折过去/折回来都产生一个 ~7.8 nm 的假 Δ，把
            # stable_streak 清零，预平衡早停因此**一次都没触发过**。
            #
            # 修法：在刚体对齐**之前**，把配体整体平移到离受体骨架质心最近的那个
            # 镜像（正交盒的最小镜像；三斜盒同样成立，因为这里用的是盒矢量的整数
            # 线性组合而不是逐轴取模）。参考帧与当前帧各自独立做，两边都落到
            # "贴着受体"的那个镜像，Δ 才有物理意义。
            xyz_pair = np.stack(
                [reference_xyz_nm[_subset], pos_nm[_subset]], axis=0
            ).astype(np.float64)
            for frame_i in range(xyz_pair.shape[0]):
                recep_com = xyz_pair[frame_i, _bb_sub].mean(axis=0)
                lig_com = xyz_pair[frame_i, _lig_sub].mean(axis=0)
                # 解 delta = box^T · n，取最近整数 n，再把这份平移减掉。
                frac = np.linalg.solve(np.asarray(box_nm).T, lig_com - recep_com)
                shift = np.asarray(box_nm).T @ np.round(frac)
                xyz_pair[frame_i, _lig_sub] -= shift
            sub_traj = md.Trajectory(xyz_pair.astype(np.float32),
                                     md_top.subset(_subset))
            # 盒矢量也交给 mdtraj——不传等于让它在"没有周期信息"的状态下工作，
            # 任何需要最小镜像的操作都无从判断。
            sub_traj.unitcell_vectors = np.repeat(
                np.asarray(box_nm, dtype=np.float32)[None, :, :], 2, axis=0
            )
            out = {"backbone_rmsd_nm": float(
                md.rmsd(sub_traj, sub_traj, 0, atom_indices=_bb_sub)[1])}
            # 只用骨架做刚体对齐、不重新拟合配体自身（MEM-13：位姿漂移而不是
            # 内部构象变化）。
            sub_traj.superpose(sub_traj, 0, atom_indices=_bb_sub)
            out["ligand_pose_drift_nm"] = float(np.sqrt(np.mean(np.sum(
                (sub_traj.xyz[1, _lig_sub] - sub_traj.xyz[0, _lig_sub]) ** 2,
                axis=1,
            ))))
            return out

        while remaining > 0:
            this_chunk = min(sub_chunk, remaining)
            guarded_step(simulation, this_chunk, "预平衡收敛块")
            remaining -= this_chunk
            current_step += this_chunk

            state = simulation.context.getState(
                getPositions=True, getEnergy=True, enforcePeriodicBox=True
            )
            ke = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            pe = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            box = np.asarray(
                state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            )
            volume_nm3 = float(np.linalg.det(box))
            temperature_k = (
                2.0 * ke / (n_dof * r_gas_kj_per_mol_k) if n_dof > 0 else float("nan")
            )
            density_amu_per_nm3 = (
                total_mass_amu / volume_nm3 if volume_nm3 > 0 else float("nan")
            )

            block_temps.append(temperature_k)
            block_pes.append(pe)
            block_vols.append(volume_nm3)
            block_dens.append(density_amu_per_nm3)

            pos_nm = np.asarray(
                state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                dtype=np.float32,
            )

            # 逐帧（每 sub-chunk 一帧）累加位姿量；参考帧是**跨过地板后的第一帧**。
            if current_step >= min_steps:
                if reference_xyz_nm is None:
                    reference_xyz_nm = pos_nm
                _m = _pose_metrics(pos_nm, box)
                if "ligand_pose_drift_nm" in _m:
                    block_pose_drifts.append(_m["ligand_pose_drift_nm"])
                    block_backbone_rmsds.append(_m["backbone_rmsd_nm"])
                else:
                    block_self_rmsds.append(_m["ligand_self_rmsd_nm"])

            at_block_boundary = (current_step % block_steps == 0)
            if not at_block_boundary and remaining > 0:
                continue

            summary = {
                "step": current_step,
                "temperature_k": float(np.mean(block_temps)),
                "potential_energy_kj_per_mol": float(np.mean(block_pes)),
                "volume_nm3": float(np.mean(block_vols)),
                "density_amu_per_nm3": float(np.mean(block_dens)),
            }
            block_temps.clear(); block_pes.clear(); block_vols.clear(); block_dens.clear()

            # 块内逐帧的位姿量在这里收成一个数。判据用**均值**：
            #   · sd  —— 区分「在摆」和「移位之后待着」（均值 0.5/sd 0.12 是摆，
            #            均值 0.5/sd 0.02 是真移位）；
            #   · max —— 只报告、不判据，它就是旧口径那个瞬时值的同类量，
            #            留着便于跟历史日志对照。
            if block_pose_drifts:
                _pd = np.asarray(block_pose_drifts, dtype=float)
                _bb = np.asarray(block_backbone_rmsds, dtype=float)
                summary["backbone_rmsd_nm"] = float(_bb.mean())
                summary["ligand_pose_drift_nm"] = float(_pd.mean())
                summary["ligand_pose_drift_sd_nm"] = float(_pd.std())
                summary["ligand_pose_drift_max_nm"] = float(_pd.max())
                summary["ligand_pose_drift_n_frames"] = int(_pd.size)
            if block_self_rmsds:
                summary["ligand_self_rmsd_nm"] = float(np.mean(block_self_rmsds))
            block_pose_drifts.clear()
            block_backbone_rmsds.clear()
            block_self_rmsds.clear()

            if current_step < min_steps:
                # 地板内：只记录不判据（fail-closed 地板）。
                summary["stable"] = None
                summary["stable_streak"] = 0
                rows.append(summary)
                prev_summary = None
                continue

            if prev_summary is None:
                stable = False  # 判据窗口第一个 block，没有上一个可比
            else:
                checks = [
                    abs(summary["temperature_k"] - prev_summary["temperature_k"])
                    <= PRE_EQUILIBRATION_CONVERGENCE_TEMP_DRIFT_TOL_K,
                    abs(summary["volume_nm3"] - prev_summary["volume_nm3"])
                    <= PRE_EQUILIBRATION_CONVERGENCE_VOLUME_DRIFT_TOL_PERCENT
                    / 100.0 * abs(prev_summary["volume_nm3"]),
                    abs(summary["density_amu_per_nm3"] - prev_summary["density_amu_per_nm3"])
                    <= PRE_EQUILIBRATION_CONVERGENCE_DENSITY_DRIFT_TOL_PERCENT
                    / 100.0 * abs(prev_summary["density_amu_per_nm3"]),
                    abs(
                        summary["potential_energy_kj_per_mol"]
                        - prev_summary["potential_energy_kj_per_mol"]
                    ) / max(n_particles, 1)
                    <= PRE_EQUILIBRATION_CONVERGENCE_PE_DRIFT_TOL_KJ_PER_MOL_PER_ATOM,
                ]
                if has_protein:
                    checks.append(
                        abs(summary["backbone_rmsd_nm"] - prev_summary["backbone_rmsd_nm"])
                        <= PRE_EQUILIBRATION_CONVERGENCE_RMSD_DRIFT_TOL_NM
                    )
                    # 🔑 [2026-09-03] 配体位姿漂移用它自己的容差
                    # PRE_EQUILIBRATION_CONVERGENCE_POSE_DRIFT_TOL_NM(0.10)，不再复用
                    # backbone 那个 0.02——见该常量处的实测依据（0.02 小于位姿本身的
                    # 热涨落幅度，是无法满足的判据）。
                    checks.append(
                        abs(
                            summary["ligand_pose_drift_nm"]
                            - prev_summary["ligand_pose_drift_nm"]
                        )
                        <= PRE_EQUILIBRATION_CONVERGENCE_POSE_DRIFT_TOL_NM
                    )
                    # 🔑 [2026-09-03] 新增的 fail-closed 绝对上限（不是放松）：配体
                    # 已经离开结合位姿时，"位姿稳定"没有意义。不中止运行，只拒绝宣布
                    # 稳定 → 退化为跑满 n_equil_steps，并打一条显著警告。
                    pose_escaped = (
                        float(summary["ligand_pose_drift_nm"])
                        > PRE_EQUILIBRATION_LIGAND_POSE_ESCAPE_TOL_NM
                    )
                    if pose_escaped:
                        self._log(
                            f"  [WARN] 预平衡第 {current_step} 步：配体位姿漂移 "
                            f"{summary['ligand_pose_drift_nm']:.3f} nm 超过绝对上限 "
                            f"{PRE_EQUILIBRATION_LIGAND_POSE_ESCAPE_TOL_NM} nm"
                            "（配体可能已离开结合位姿）；拒绝宣布预平衡收敛，"
                            "将跑满剩余步数。请检查 Boresch 锚点与起始位姿。"
                        )
                    checks.append(not pose_escaped)
                else:
                    checks.append(
                        abs(
                            summary["ligand_self_rmsd_nm"]
                            - prev_summary["ligand_self_rmsd_nm"]
                        )
                        <= PRE_EQUILIBRATION_CONVERGENCE_RMSD_DRIFT_TOL_NM
                    )
                stable = all(checks)

            stable_streak = stable_streak + 1 if stable else 0
            summary["stable"] = stable
            summary["stable_streak"] = stable_streak
            rows.append(summary)
            prev_summary = summary

            if stable_streak >= stable_required and remaining > 0:
                stopped_at_step = current_step
                self._log(
                    f"  [OK] 预平衡提前收敛停止于第 {current_step} 步"
                    f"（连续 {stable_streak} 个 block 稳定，"
                    f"节省 {remaining} 步）"
                )
                break

        fieldnames = [
            "step", "temperature_k", "potential_energy_kj_per_mol",
            "volume_nm3", "density_amu_per_nm3", "backbone_rmsd_nm",
            "ligand_pose_drift_nm", "ligand_pose_drift_sd_nm",
            "ligand_pose_drift_max_nm", "ligand_pose_drift_n_frames",
            "ligand_self_rmsd_nm", "stable",
            "stable_streak",
        ]
        try:
            with open(monitor_csv_path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
                writer.writeheader()
                writer.writerows(rows)
        except Exception as e:
            self._log(f"  [WARN] 预平衡收敛监控 CSV 写入失败（不影响结果）: {e}")

        return {
            "steps_run": current_step - start_step,
            "stopped_early": stopped_at_step is not None,
            "stopped_at_step": stopped_at_step,
        }

    # =========================================================================
    # 🔑 [2026-09-23] 预平衡末态：NPT 均值盒 + 落盘 + resume 读回
    # =========================================================================
    # 生产全程 NVT（窗口 System 不带 barostat），所以"盒子取哪个值"就是"在哪个
    # 密度上采样"。09-23 cyclod_ligand1 实测两个缺陷：
    #   * 溶剂腿用 NPT **末帧**盒：rep2/rep3 的 NPT 均值都是 50.00 nm³，末帧却是
    #     50.385 / 49.932 —— 一次瞬时涨落被冻结成整条腿的密度，rep 间 Δs2 差 1.79 kJ；
    #   * 复合物腿 resume 时（runabfe "基线预平衡已完成，跳过重跑"）坐标与盒退回
    #     **输入值**，再平衡从那里起跑并写进 rebalance.chk，此后永远被信任：
    #     生产盒 323.17 nm³，而 NPT 平衡体积 308.0（大 4.9%，≈ −1000 bar）。
    # 旧注释说"读回末帧会让预平衡指纹自相矛盾"——09-09 坐标已从身份里摘掉、
    # 身份改用构造期冻结坐标（`_identity_positions`），那条理由不再成立。
    PRE_EQUILIBRATION_FINAL_STATE_FILENAME = "pre_equil_final_state.npz"

    def _rescale_to_npt_mean_volume(self, positions_nm, box_nm, molecules):
        """把末帧盒各向同性缩放到 NPT 后半段均值体积，分子质心随盒缩放（同 MC barostat）。

        体积来源是 block 收敛监控 CSV（每行是一个 block 的均值体积）。膜体系、
        没有 CSV、或不足 4 个 block 时原样返回（末帧盒，即旧行为）。
        """
        # ponytail: 均值只有 ~10 个 block 样本，残余 σ ≈ σ_V/√n（溶剂腿 ~0.1 nm³）；
        # 要更准就在预平衡里每帧记体积。
        monitor = os.path.join(self.output_dir, "pre_equilibration_convergence_monitor.csv")
        if self.environment_type == ENVIRONMENT_TYPE_MEMBRANE or not os.path.isfile(monitor):
            return positions_nm, box_nm
        import csv
        with open(monitor, encoding="utf-8") as fh:
            vols = [float(r["volume_nm3"]) for r in csv.DictReader(fh) if r.get("volume_nm3")]
        if len(vols) < 4:
            return positions_nm, box_nm
        v_mean = float(np.mean(vols[len(vols) // 2:]))
        v_last = float(abs(np.linalg.det(box_nm)))
        s = (v_mean / v_last) ** (1.0 / 3.0)
        scaled = np.array(positions_nm, dtype=np.float64, copy=True)
        for mol in molecules:
            idx = np.asarray(mol, dtype=int)
            scaled[idx] += (s - 1.0) * positions_nm[idx].mean(axis=0)
        self._log(
            f"  预平衡盒取 NPT 后半段均值体积 {v_mean:.4f} nm³"
            f"（末帧 {v_last:.4f}，{len(vols) - len(vols) // 2} 个 block；分子质心等比缩放 s={s:.6f}）"
        )
        return scaled, np.asarray(box_nm, dtype=np.float64) * s

    def _production_box_volume_nm3(self) -> Optional[float]:
        """当前（已提交）生产盒的体积，nm³。窗口 NVT 采样与 stage 1 都在这个盒上；没有盒 ⟹ None。"""
        return _box_volume_nm3(getattr(self, "box_vectors", None))

    def _set_pre_equilibrated_state(self, positions_nm, box_nm, source: str) -> None:
        self.positions = [openmm.Vec3(*map(float, p)) for p in positions_nm] * unit.nanometer
        self.box_vectors = [openmm.Vec3(*map(float, v)) for v in box_nm] * unit.nanometer
        # 再平衡据此判断自己的起点、以及 rebalance.chk 是不是从同一种起点写出来的。
        self._positions_from_pre_equilibration = True
        self._log(
            f"  已采用预平衡末态（{os.path.basename(source)}）：盒体积 "
            f"{abs(np.linalg.det(np.asarray(box_nm))):.4f} nm³"
        )

    def _commit_pre_equilibrated_final_state(self, simulation, state, identity: str, rescale: bool) -> None:
        """预平衡跑完：（可选）缩到 NPT 均值盒，落盘末态，并设为 positions/box_vectors。"""
        pos_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        box_nm = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        if rescale:
            pos_nm, box_nm = self._rescale_to_npt_mean_volume(
                pos_nm, box_nm, simulation.context.getMolecules()
            )
        path = os.path.join(self.checkpoint_dir, self.PRE_EQUILIBRATION_FINAL_STATE_FILENAME)
        # 🔑 [2026-09-24] tmp+replace：写到一半被杀留下的半截 zip 会让之后每次
        # resume 都在 np.load 上抛 BadZipFile，而不是回退到 pre_equil.chk。
        # 传文件句柄而不是路径：np.savez 收到不以 .npz 结尾的路径会自己补后缀。
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as fh:
            np.savez(fh, positions_nm=pos_nm, box_nm=box_nm, identity_fingerprint=np.asarray(identity))
        os.replace(tmp_path, path)
        self._set_pre_equilibrated_state(pos_nm, box_nm, path)

    def adopt_pre_equilibrated_state(self) -> bool:
        """预平衡已判定完成、本进程跳过重跑时，把平衡末态读回 positions/box_vectors。

        优先读 `pre_equilibrate()` 落盘的末态（已是 NPT 均值盒）；旧 run 目录没有
        这个文件，就把 `pre_equil.chk` 载进一个带 barostat 的一次性 Simulation 取态
        （checkpoint 每 100k 步一写，可能比末帧早，但同样是 NPT 平衡态），再做同样的
        均值盒缩放。两者都没有、或身份不符时返回 False，由调用方决定是否 fail closed。
        """
        identity = self.pre_equilibration_identity_fingerprint(None)
        final_path = os.path.join(self.checkpoint_dir, self.PRE_EQUILIBRATION_FINAL_STATE_FILENAME)
        if os.path.isfile(final_path):
            # 存量 run 目录里可能有改成原子写之前留下的半截文件：读不动就当没有，
            # 往下退回 pre_equil.chk，不让它把每次 resume 都卡死。
            try:
                with np.load(final_path) as data:
                    loaded = (
                        str(data["identity_fingerprint"]),
                        np.asarray(data["positions_nm"]),
                        np.asarray(data["box_nm"]),
                    )
            except Exception as exc:  # noqa: BLE001
                loaded = None
                self._log(f"  [WARN] {final_path} 读不动（{type(exc).__name__}: {exc}），改读 pre_equil.chk")
            if loaded is not None:
                if loaded[0] == identity:
                    self._set_pre_equilibrated_state(loaded[1], loaded[2], final_path)
                    return True
                self._log(f"  [WARN] {final_path} 的预平衡身份与当前不同，忽略")

        chk_path = os.path.join(self.checkpoint_dir, "pre_equil.chk")
        if not os.path.isfile(chk_path):
            return False
        try:
            with open(os.path.join(self.output_dir, "pre_equilibration_fingerprint.json"), encoding="utf-8") as fh:
                recorded_identity = json.load(fh).get("identity_fingerprint")
        except Exception:
            recorded_identity = None
        if recorded_identity is not None and recorded_identity != identity:
            self._log("  [WARN] pre_equil.chk 的预平衡身份与当前不同，不读回")
            return False
        probe_sys = XmlSerializer.clone(self.system)
        ensure_barostat_for_protocol(
            probe_sys, self.barostat_protocol,
            temperature=self.temperature, pressure=self.pressure,
        )
        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature, 1.0 / unit.picosecond, PRE_EQUILIBRATION_TIMESTEP_PS * unit.picosecond,
        )
        resolved_platform, props = _build_platform_props(self.platform_name)
        sim = app.Simulation(
            self.topology, probe_sys, integrator,
            openmm.Platform.getPlatformByName(resolved_platform), props,
        )
        try:
            load_checkpoint_with_platform_migration(sim, chk_path)
            state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
            pos_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            box_nm = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
            pos_nm, box_nm = self._rescale_to_npt_mean_volume(pos_nm, box_nm, sim.context.getMolecules())
        finally:
            del sim, integrator, probe_sys
            gc.collect()
        self._set_pre_equilibrated_state(pos_nm, box_nm, chk_path)
        return True

    def pre_equilibrate(
        self,
        n_steps: int = 5_000_000,  # 10ns @ 2fs
        save_traj: bool = True,
        platform_name: str = None,  # ✅ 默认使用实例配置的 platform
        resume: bool = False,
        enable_convergence_stop: bool = True,
    ) -> Dict:
        """物理预平衡 - 【修复】默认使用 GPU，仅在生产采样前清理上下文

        ``enable_convergence_stop``：block 收敛早停开关（PLAN 2026-08-26）。
        只在非膜体系、且存在配体重原子时真正生效——膜体系的平衡质量由 §9 事后
        质量门判定，那套逻辑假设固定时长的轨迹，早停会改变它的时间轴假设，
        本次改动不动膜体系分支。fail-closed：关掉/不适用时行为与改动前逐位相同
        （跑满 `n_steps`）。
        """
        # 🔑 [P1-14] 在建 Context / 最小化 / NPT **之前**做整分子 PBC 修复。
        # 这段此前只在 run_full_pipeline 第 2 节出现，也就是本函数**之后**——
        # 于是输入里本来就跨盒断裂的分子会先进最小化，被固化进相对坐标。
        # 幂等：已经修过就跳过（run_full_pipeline 里那次仍会执行，用于修预平衡
        # 步进过程中新产生的跨盒，两者不冲突）。
        if not getattr(self, "_pbc_integrity_repaired", False):
            self.repair_pbc_molecule_integrity(context="pre_equilibrate 之前")

        traj_file = os.path.join(self.output_dir, "pre_equilibration.dcd")
        monitor_file = os.path.join(self.output_dir, "pre_equilibration_monitor.csv")
        chk_file = os.path.join(self.checkpoint_dir, "pre_equil.chk")
        fp_file = os.path.join(self.output_dir, "pre_equilibration_fingerprint.json")
        # ⚠️ 用**构造期快照**，不是 self.positions —— 后者此刻已被上面的 PBC 修复改过，
        # 而调用方（runabfe 的 equilibrium_is_done）是在那之前算的期望值。
        requested_fingerprint = self.pre_equilibration_identity_fingerprint(n_steps)
        # 🔑 [2026-09-10] 身份与**步数预算**分开比。
        #
        # 同一个 checkpoint 面对两种不同的"指纹不符"，处置也必须不同：
        #   * Hamiltonian 身份变了（配体索引 / 温度 / 压力 / barostat 协议）
        #     ⟹ checkpoint 物理上不可用，必须丢弃重跑；
        #   * 只是 n_steps 变了 ⟹ checkpoint 完全可用，按剩余步数续跑即可，
        #     丢掉它等于白烧几百万步。
        # 合成一个哈希再整体比，就只能二选一：要么两种都丢（PBC-01 那次的误伤），
        # 要么两种都放（现状 —— 换温度/换力场也照收）。
        requested_identity = self.pre_equilibration_identity_fingerprint(None)

        # A binary OpenMM checkpoint is only meaningful for the exact initial
        # pose/box/Hamiltonian and requested budget that created it.
        if resume and os.path.exists(chk_file):
            recorded_identity = None
            try:
                with open(fp_file, encoding="utf-8") as handle:
                    _recorded = json.load(handle)
                recorded_fingerprint = _recorded.get("fingerprint")
                recorded_identity = _recorded.get("identity_fingerprint")
            except Exception:
                recorded_fingerprint = None
            if recorded_identity is not None and recorded_identity != requested_identity:
                # 硬判据：这份 checkpoint 是在**另一套 Hamiltonian/系综**下写的。
                # 载得进去不代表能用 —— 实测 loadCheckpoint 只校验粒子数（和平台），
                # 换 sigma、换温度、换 barostat 全部静默接受。真拿它当起点，
                # 后面所有产物都是在一个没人声明过的态上采的。
                resume = False
                self._log(
                    "  [WARN] 预平衡 checkpoint 的**身份**与当前配置不同"
                    "（配体索引 / 温度 / 压力 / barostat 协议之一变了）。"
                    "丢弃该 checkpoint 重跑预平衡 —— loadCheckpoint 只校验粒子数，"
                    "不丢弃就等于在另一套 Hamiltonian 下续跑。"
                    "确实想复用请换一个 --output。"
                )
            elif recorded_fingerprint != requested_fingerprint:
                # [2026-09-09] 这里**不再** `resume = False`。
                #
                # 这一层是唯一真正会烧 GPU 的：丢掉 checkpoint ⟹ 5M 步从零重跑。
                # 而它比的是一个**必然会变**的值：
                #   * 身份里曾含 system_xml_hash / positions_sha256 / box_vectors_sha256，
                #     任何按设计修坐标的改动（PBC-01 把假键撕开的分子拼回去，带
                #     ~0.005 nm 质心平移）都会让它翻脸；
                #   * fp_file 只存一个裸 hash 字符串、没有 schema 版本，身份定义一改，
                #     旧文件就再也算不出同一个值，且没有迁移路径。
                # 实测（2026-09-09 cyclod_ligand1/rep1）：pipeline 前一秒说"预平衡已完成、
                # 跳过重跑"，后一秒同一份产物被判"不可信"。
                #
                # 真正该拦的是"短平衡冒充长平衡"，那由 runabfe.equilibrium_is_done()
                # 的 `pipeline_state.json -> equilibration.status == "completed"` 负责，
                # 与哈希无关。checkpoint 本身能不能用，由 loadCheckpoint 自己说了算
                # （载不进会抛，那才是硬判据）；步数不足时下游按剩余步数续跑。
                self._log(
                    "  [WARN] 预平衡 checkpoint 的指纹与当前身份不同（换了 gro/top/ligand/"
                    "温度/步数，或身份定义本身变过）。**仍然按 resume 续跑** —— 是否已完成"
                    "只看 pipeline_state.json 的 equilibration.status；若确实换了体系请用 "
                    "--reset 或换一个 --output。"
                )
        if save_traj:
            # Persist the identity before the first step so an interrupted run
            # has a checkpoint identity available on its very next resume.
            with open(fp_file, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "fingerprint": requested_fingerprint,
                        # 不含 n_steps 的那一半 —— 上面的硬判据比的是它。
                        # 旧 fp 文件没有这个键，读到 None 时只告警不丢弃
                        # （没有迁移路径的硬门会把所有已有 run 一次性打死）。
                        "identity_fingerprint": requested_identity,
                        "n_steps": int(n_steps),
                    },
                    handle,
                    indent=2,
                )
        
        # ✅ 修复：默认使用实例配置的 platform（通常是 CUDA）
        equil_platform = platform_name or self.platform_name
        
        self._log(f"\n[阶段 0] 启动物理预平衡 (目标: {n_steps} 步 | Platform: {equil_platform})...")
        
        # 系统深拷贝 + 强制声明 Python 所有权
        equil_sys = XmlSerializer.clone(self.system)
        equil_sys.thisown = 1
        _ = equil_sys.getNumParticles()  # 触发底层指针验证，固化状态
        
        # 添加 Barostat（如果缺失）。
        #
        # 旧代码只用 `isinstance(f, openmm.MonteCarloBarostat)` 判断，而
        # MonteCarloMembraneBarostat / MonteCarloAnisotropicBarostat **不是**它的子类——
        # 输入 System 若已带膜或各向异性 barostat，旧逻辑检测不到，会在其上再叠一个
        # 各向同性的，两个 barostat 同时做体积移动且不报错。
        # ensure_barostat_for_protocol() 按类名检测全部三种，并按 memtodolist §3.2
        # 分三种结局：复用 / 添加 / fail closed。
        #
        # 对 environment_type=soluble（默认）来说，这里添加的仍是
        # MonteCarloBarostat(self.pressure, self.temperature, 25)，与改动前完全一致。
        barostat_result = ensure_barostat_for_protocol(
            equil_sys,
            self.barostat_protocol,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        if barostat_result["action"] == "added":
            self._log(
                f"  已添加 {barostat_result['barostat_class']}"
                f"（environment_type={self.environment_type}，"
                f"频率={self.barostat_protocol['barostat_frequency']}）"
            )
        else:
            self._log(
                f"  复用输入 System 已有的 {barostat_result['barostat_class']}，不重复添加"
            )
        if self.environment_type == ENVIRONMENT_TYPE_MEMBRANE:
            membrane_cfg = self.barostat_protocol["membrane"]
            self._log(
                f"  膜恒压协议: 法向={membrane_cfg['normal_axis']}, "
                f"表面张力={membrane_cfg['surface_tension_bar_nm']} bar·nm, "
                f"XY={membrane_cfg['xy_mode']}, Z={membrane_cfg['z_mode']}"
            )

        # 创建 Integrator
        # 步长走 `abfe_core.PRE_EQUILIBRATION_TIMESTEP_PS`（值仍是 0.002，逐位不变）：
        # §9 质量门的时间轴只能由"reporter 间隔 × 这个步长"重建（mdtraj 读 DCD 给的是
        # 整数帧号），所以写轨迹的一侧与判门的一侧必须引用同一个常量。
        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature,
            1.0 / unit.picosecond,
            PRE_EQUILIBRATION_TIMESTEP_PS * unit.picosecond,
        )
        equil_integrator_seed = self._seed_for(
            "equilibration", "pre_equilibration", "global", "integrator"
        )
        if equil_integrator_seed is not None:
            integrator.setRandomNumberSeed(equil_integrator_seed)
        
        # ✅ 修复：正确初始化 Platform，支持 CUDA
        try:
            resolved_platform, props = _build_platform_props(equil_platform)
            platform = openmm.Platform.getPlatformByName(resolved_platform)
        except Exception as e:
            self._log(
                f"  [WARN] Platform '{equil_platform}' 初始化失败: {e}，本阶段回退到 CPU"
            )
            platform = openmm.Platform.getPlatformByName("CPU")
            props = {}
            # 之前这里写的注释是"仅在初始化失败时才降级平台，避免永久污染
            # self.platform_name"，但下面紧跟着的 `self.platform_name = "CPU"`
            # 恰恰就是那个永久污染——一次瞬时的驱动/CUDA 故障会把 self.platform_name
            # 焊死成 CPU，后面每一个阶段都读它，于是一次可能只是短暂的故障就让
            # 多天的 GPU 任务变成几周的 CPU 任务（且只有这一行日志能看出来）。
            # 只降级本阶段局部用的 equil_platform，不碰 self.platform_name——
            # 下一个阶段仍然会用原本配置的 platform 重新尝试一次，失败会在那里
            # 独立打印同样的警告，不会被这里的一次性故障悄悄吞掉。
            equil_platform = "CPU"
        
        # 创建 Simulation
        simulation = app.Simulation(self.topology, equil_sys, integrator, platform, props)
        
        # Resume 逻辑
        resume_from_chk = False
        if resume and os.path.exists(chk_file):
            try:
                _how = load_checkpoint_with_platform_migration(simulation, chk_file)
                if _how != "native":
                    self._log(
                        f"  预平衡 checkpoint 由 {_how.split(':', 1)[1]} platform 写入，"
                        "已迁移坐标/速度/盒子/全局参数/步数到当前 platform。"
                        "[WARN] Integrator 随机数流不随 State 迁移：物理状态完整，"
                        "但本段续算不再逐位可复现。"
                    )
                current_step = simulation.currentStep
                steps_remaining = max(0, n_steps - current_step)
                self._log(f"  从 Checkpoint 恢复 | 已完成: {current_step} | 剩余: {steps_remaining}")
                resume_from_chk = True
            except Exception as e:
                self._log(f"  [WARN] Checkpoint 加载失败 ({e})，将重新开始")
                steps_remaining = n_steps
        if not resume_from_chk:
            simulation.context.setPositions(self.positions)
            if self.box_vectors is not None:
                simulation.context.setPeriodicBoxVectors(*self.box_vectors)
            self._log("  → 能量最小化...")
            openmm.LocalEnergyMinimizer.minimize(simulation.context, maxIterations=1000)

            # 🔑 最小化后必须把速度初始化到目标温度，**再**开始 NPT。
            #
            # 这个函数原来从不调 `setVelocitiesToTemperature`（`ibs_engine` 里有 10 处
            # 都调，唯独这里没有），于是体系从 **0 K** 起跑，而 barostat 从第 0 步就
            # 以频率 25 做体积移动。冷体系下 |ΔE| 很小、`P·ΔV` 项主导，barostat 会
            # 倾向接受大幅压缩；纯水盒通常扛得住（可溶路径一直如此），但膜在法向上
            # 没有横向支撑，Z 自由的那一维可能被压塌。
            # ⚠️ 证据口径：这条改动的**依据是通行做法**（0 K 起跑直接开 NPT 是错的），
            # **不是**"已证明它修掉了 NaN"。实测（`tests/fixtures/memtest/diagnose_nan.py` 的 [F]/[G]，
            # CUDA 200k 步 = 0.4 ns）：不初始化速度与初始化速度**都没炸**，且盒子都在
            # 近似定容下 XY 收 / Z 涨（零表面张力膜 barostat 的正常弛豫），
            # 所以"冷启动压塌盒子"这个假设并未被证实。NaN 在 0.4 ns 之后。
            #
            # EXP-019 seeded runs initialize both legs explicitly.  Legacy runs
            # retain the historical soluble-path behavior below.
            # 膜体系：最小化后立刻报**势能与最大受力**。
            #
            # 这一步是为了能一眼看出"起始态本身是否异常"。首跑 NaN 时这里什么都不报，
            # 只能靠离线脚本重建同一状态去对比——而离线重建与生产路径未必一致
            # （生产可能命中缓存、坐标来自 CIF 而非 .gro），于是白花了几轮。
            # 有了这两个数，下一次崩的时候立刻能判断是"起点就坏"还是"跑着坏"。
            # 参考量级（memtest，45354 原子）：最小化后 PE ≈ −6.5e5 kJ/mol，
            # max|F| ≈ 2.5e3 kJ/mol/nm 且落在水上。
            if self.seed_ledger is not None:
                equil_velocity_seed = self._seed_for(
                    "equilibration", "pre_equilibration", "global", "velocity"
                )
                simulation.context.setVelocitiesToTemperature(
                    self.temperature, equil_velocity_seed
                )
            # 🔑 [2026-09-09] 这里原来是 `elif`，于是**任何带 seed ledger 的运行
            # 整段跳过起点体检** —— 而 EXP-019/EXP-029 那类 independent repeat 恰好
            # 全都带 ledger。速度播种和起点体检是两件不相干的事，不能互斥：体检要
            # 抓的正是"缓存 System 与当前输入不一致"（实测 PE=4.1e13、max|F|=3.7e9），
            # 跳过它，同一个损坏体系就会在几千步后变成一条没有上下文的
            # `Particle coordinate is NaN`，也就是这道门被写出来要消灭的失败模式。
            if self.environment_type == ENVIRONMENT_TYPE_MEMBRANE:
                # 门只有一份实现（`abfe_core.assert_starting_state_is_sane`），
                # Boresch attachment 腿的起点体检调的是同一个函数。
                assert_starting_state_is_sane(
                    simulation.context,
                    self.topology,
                    label="最小化后",
                    max_force_kj_per_mol_nm=(
                        MEMBRANE_POST_MINIMIZATION_MAX_FORCE_KJ_PER_MOL_NM
                    ),
                    remediation=(
                        "    最常见的原因是**缓存里的 System 与当前输入不一致**"
                        "（`system_native.xml` 往返坏掉 / 串了别的体系）。\n"
                        "    验证方法：`python memtest/compare_systems.py` 会把缓存 System 与"
                        "从 .top 现场重建的 System 逐力对比；\n"
                        "    临时绕过：删掉 output 目录里的 system_native.xml（或加 --reset）"
                        "强制从 .top 重建。"
                    ),
                    log=self._log,
                )

            # 🔑 [2026-09-09] 加上 `self.seed_ledger is None`。这一句原来是无条件的，
            # 于是它会把 25 行前刚按 repeat 派生的速度种子**覆盖掉**：膜体系 +
            # repeat_seed（EXP-019/EXP-029 的 independent repeat）下每个 repeat 都从
            # 逐位相同的速度出发，repeat 之间不独立，而 seed ledger 里记的是一个
            # 从未被真正消费的 seed —— provenance 说谎。
            # 无 ledger 的旧路径行为不变（仍用固定 seed 避免 0 K 冷启动压塌盒子）。
            if (
                self.environment_type == ENVIRONMENT_TYPE_MEMBRANE
                and self.seed_ledger is None
            ):
                simulation.context.setVelocitiesToTemperature(
                    self.temperature, MEMBRANE_EQUILIBRATION_VELOCITY_SEED
                )
                self._log(
                    f"  膜体系：速度已初始化到 {self.temperature}"
                    f"（seed={MEMBRANE_EQUILIBRATION_VELOCITY_SEED}）——"
                    "避免 0 K 冷启动下 barostat 压塌盒子"
                )
            steps_remaining = n_steps
        
        # A checkpoint and a DCD reporter are independent clocks.  The
        # checkpoint can therefore be older than the last DCD frame after an
        # interruption.  Only after the target Simulation accepted the
        # checkpoint do we rotate the old stream and begin a fresh canonical
        # segment; no DCD byte offset is guessed or truncated here.
        if resume_from_chk and steps_remaining > 0 and save_traj:
            try:
                active_segment = _begin_pre_equilibration_resume_segment(
                    self.output_dir,
                    traj_file,
                    monitor_file if self.environment_type == ENVIRONMENT_TYPE_MEMBRANE else None,
                    simulation.currentStep,
                    n_steps,
                    requested_fingerprint,
                )
                self._log(
                    "  预平衡续跑已开启新轨迹 segment "
                    f"{active_segment['segment_index']}（旧 DCD/monitor 已归档，"
                    "canonical reporter 使用 append=False）"
                )
            except Exception as exc:
                raise RuntimeError(
                    "无法为预平衡 checkpoint 续跑建立安全轨迹 segment；"
                    "拒绝向可能领先 checkpoint 的 DCD 追加"
                ) from exc

        # 添加 Reporter
        if save_traj and steps_remaining > 0:
            simulation.reporters.append(
                app.DCDReporter(
                    traj_file,
                    PRE_EQUILIBRATION_TRAJ_INTERVAL_STEPS,  # 值仍是 10000，逐位不变
                    append=False,
                    enforcePeriodicBox=False,
                )
            )
            simulation.reporters.append(app.CheckpointReporter(chk_file, 100000))

        # 🔑 膜体系：DCD 的 unitcell 依赖 **topology** 的盒矢量，必须在开跑前查。
        #
        # `app.DCDFile` 写每帧 unitcell 时读的是 `self._topology.getPeriodicBoxVectors()`
        # （`dcdfile.py:155`），为 None 就整段不写。而 §9 膜质量门要从这条轨迹算
        # APL / 盒序列——拿到一条没有 unitcell 的 DCD 时它只能报错，
        # 那时 10 ns 已经烧完了。所以拦在这里，而不是拦在质量门。
        if (
            self.environment_type == ENVIRONMENT_TYPE_MEMBRANE
            and save_traj
            and steps_remaining > 0
            and self.topology.getPeriodicBoxVectors() is None
        ):
            _box_message = (
                "膜体系的 topology 没有周期盒矢量 —— DCD 将不带 unitcell，"
                "§9 膜质量门无法计算 APL 与盒序列，而那时预平衡已经跑完。\n"
                "    `app.DCDFile` 的 unitcell 取自 topology（dcdfile.py:155），"
                "不是取自 Context。\n"
                "    最常见原因：从 `.top` 重建拓扑时没传 `periodicBoxVectors`"
                "（`GromacsTopFile` 只在显式传参时才设盒）。\n"
                "    修法：加载/重建拓扑后调用 `topology.setPeriodicBoxVectors(box)`。"
            )
            if self.membrane_quality_gate_mode == MEMBRANE_QUALITY_GATE_MODE_ADVISORY:
                self._log(f"  [WARN] [膜质量门 advisory] {_box_message}")
            else:
                raise RuntimeError(_box_message)

        # 🔑 膜体系：把盒体积/势能/温度按步落盘。
        #
        # 首跑在预平衡动力学里出 `Particle coordinate is NaN`，而离线诊断
        # （`tests/fixtures/memtest/diagnose_nan.py`）证明：输入无坏点、刚性平移保能量、分力项正常、
        # 无原子重叠、**CUDA 上带膜 barostat 跑 0.4 ns 也不炸**（盒子在近似定容下
        # XY 收 0.85% / Z 涨 1.61%，是零表面张力膜 barostat 的正常弛豫，不是压塌）。
        # 也就是说 NaN 在 0.4 ns 之后，离线再猜性价比很低——必须**在跑中**留下轨迹，
        # 崩的时候才能知道是体积失控、温度失控还是能量先发散。
        #
        # 只给膜体系加：可溶路径的 reporter 组合不变（多一个 reporter 会改日志与
        # I/O 时序，虽不改数值，但 §7.7 要求默认路径行为一致，不必要就不动）。
        if (
            self.environment_type == ENVIRONMENT_TYPE_MEMBRANE
            and save_traj
            and steps_remaining > 0
        ):
            simulation.reporters.append(
                app.StateDataReporter(
                    monitor_file,
                    MEMBRANE_EQUILIBRATION_MONITOR_INTERVAL,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    kineticEnergy=True,
                    temperature=True,
                    volume=True,
                    density=True,
                    speed=True,
                    append=False,
                )
            )
            self._log(
                f"  膜体系监控已启用（每 {MEMBRANE_EQUILIBRATION_MONITOR_INTERVAL} 步）: "
                f"{monitor_file}"
            )
        
        # 运行模拟
        #
        # block 收敛早停（PLAN 2026-08-26）只在非膜体系、且存在配体重原子时接入；
        # 否则保留原来的单次 `simulation.step(steps_remaining)`，行为逐位不变
        # （fail-closed：任何不满足前提的情况都退回旧路径，跑满 n_steps）。
        convergence_gate_result = {
            "steps_run": steps_remaining,
            "stopped_early": False,
            "stopped_at_step": None,
        }
        use_convergence_gate = (
            enable_convergence_stop
            and steps_remaining > 0
            and self.environment_type != ENVIRONMENT_TYPE_MEMBRANE
            and bool(self.ligand_indices)
        )
        if use_convergence_gate:
            monitor_csv_path = os.path.join(
                self.output_dir, "pre_equilibration_convergence_monitor.csv"
            )
            self._log(
                f"  → 运行 {steps_remaining} 步 ({equil_platform})，"
                f"按 block 收敛早停（最小 {PRE_EQUILIBRATION_CONVERGENCE_MIN_STEPS} 步地板）..."
            )
            convergence_gate_result = self._pre_equilibration_convergence_block_stop(
                simulation, equil_sys, steps_remaining, monitor_csv_path
            )
        elif steps_remaining > 0:
            self._log(f"  → 运行 {steps_remaining} 步 ({equil_platform})...")
            guarded_step(simulation, steps_remaining, "预平衡")

        # 提取稳态坐标
        state = simulation.context.getState(
            getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=True
        )
        final_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        # 监控 CSV 只在 use_convergence_gate 路径上由本次运行刚写出
        self._commit_pre_equilibrated_final_state(
            simulation, state, requested_identity, rescale=use_convergence_gate
        )

        # ✅ 关键修复：预平衡完成后，显式清理 CUDA 上下文（避免污染后续采样）
        # 🔑 [0831issue P2] 用 base 平台名比较：`equil_platform` 可能是 "CUDA:1"
        # 这种显式设备写法，裸 `.upper() == "CUDA"` 匹配不上，于是显式的
        # Context/System 释放被整段跳过、显存要等 GC 才回收。
        if _split_platform_spec(equil_platform)[0].upper() == "CUDA":
            try:
                del simulation.context
                del integrator
                del equil_sys
                import gc; gc.collect()
                # 可选：重置 CUDA 上下文（需要 PyCUDA）
                # import pycuda.driver as cuda; cuda.Context.pop()
                self._log("  [OK] CUDA 上下文已清理，后续采样可安全复用 GPU")
            except Exception as e:
                self._log(f"  [WARN] 上下文清理警告: {e}（通常不影响后续运行）")
        
        self._log(f"  [OK] 预平衡完成 | 最终势能: {final_energy:.2f} kJ/mol")
        self._log_vram("预平衡结束（Context 已清理）")

        # `total_steps` 记录**实际跑的步数**（本次调用之前已完成的 + 本次调用跑的），
        # 不是请求预算：早停时两者不同，事后要能区分"跑满"和"早停"
        # （`_pre_equilibration_fingerprint` 的 `requested_steps` 仍然传 n_steps
        # 这个预算上限，不受影响，见函数顶部）。
        actual_total_steps = int(n_steps - steps_remaining) + int(
            convergence_gate_result["steps_run"]
        )
        self._update_stage_status(
            "equilibration",
            "completed",
            {
                "trajectory": traj_file if save_traj else None,
                "final_energy": final_energy,
                "total_steps": actual_total_steps,
                "requested_steps": n_steps,
                "convergence_stopped_early": convergence_gate_result["stopped_early"],
                "convergence_stopped_at_step": convergence_gate_result["stopped_at_step"],
                "platform_used": equil_platform,
            },
        )
        # 🔑🔑 [2026-09-20] **这里不再重写 `fp_file`。**
        # 跑前那次写（本函数开头 `if save_traj:` 那段）已经落了完整的三个键，
        # 而 `requested_fingerprint` / `requested_identity` / `n_steps` 在本函数
        # 里全程不再重新绑定 —— 也就是说跑后这次写的内容本该逐位相同。它原来抄
        # 漏了 `identity_fingerprint`，于是每跑完一次预平衡就把身份从文件里抹掉：
        # 此后 resume 换温度/换 barostat 协议时，上面那道**硬身份门**读到 None
        # 直接短路成 WARN 放行（`loadCheckpoint` 只校验粒子数），静默在一个没人
        # 声明过的 Hamiltonian 上续跑。同一份 schema 写两遍就会抄漏一次，所以只写一遍。
        # 🔑 标记本进程已经做过一次预平衡——run_full_pipeline() 内部的预平衡块
        # 会用这个标记短路，不再重新跑一次并覆盖这里刚更新的 self.positions。
        self._pre_equilibration_done_this_process = True

        # [§9 / §6.2] 膜体系：预平衡轨迹刚落盘，就在这里判膜质量门并写诊断摘要。
        # 位置选在这里而不是更晚，是因为 §9 的要求是"**进入 ABFE 前**至少保存并审查"——
        # 门没过就不该继续烧 λ 窗口。可溶体系完全不进这个分支。
        if self.environment_type == ENVIRONMENT_TYPE_MEMBRANE and save_traj:
            self._evaluate_membrane_quality_gate_after_equilibration(
                os.path.join(self.output_dir, "pre_equilibration.dcd")
            )

        return {
            "positions": self.positions,
            "box_vectors": self.box_vectors,
            "trajectory_file": traj_file if save_traj else None,
            "final_energy": final_energy,
            "resumed": resume_from_chk,
            "platform": equil_platform,
            "total_steps": actual_total_steps,
            "convergence_stopped_early": convergence_gate_result["stopped_early"],
            "convergence_stopped_at_step": convergence_gate_result["stopped_at_step"],
        }

    # =========================================================================
    # 1.5 带 Boresch 限制力的再平衡
    # =========================================================================
    def _rebalance_with_boresch(
        self,
        boresch_params: Dict,
        n_steps: int = 50_000,
        platform_name: Optional[str] = None,
        resume: bool = False,
    ) -> Dict:
        from abfe_core import LambdaDependentBoreschForce
        
        cleanup_temp_files(self.checkpoint_dir)
        self._log(f"启动带 Boresch 限制力的再平衡 ({n_steps} 步)...")
        chk_path = os.path.join(self.output_dir, "rebalance.chk")
        traj_path = os.path.join(self.output_dir, "rebalance_traj.dcd")
        state_path = os.path.join(self.output_dir, "rebalance_state.json")
        # ✅ 初始距离检查，防止拉力过载（必须在计算/比对 fingerprint 之前做，
        # 否则下面 _rebalance_fingerprint() 用的是校正前的 r0，而实际注入
        # LambdaDependentBoreschForce、写进 rebalance.chk 的却是这里校正后的
        # r0——fingerprint 描述的与 checkpoint 里真正生效的限制力对不上，缓存
        # 校验形同虚设）。
        if _has_valid_boresch_restraint(boresch_params):
            import numpy as np
            from openmm import unit

            rec_idx = boresch_params["receptor_indices"]
            lig_idx = boresch_params["ligand_indices"]
            eq = boresch_params["equilibrium_values"]

            # ✅ 替换原有 pos_nm 转换逻辑 (约第 480 行)
            # 1. 强制转为 (N, 3) float64 numpy 数组，彻底杜绝 object 数组与索引报错
            if hasattr(self.positions, 'value_in_unit'):
                raw = self.positions.value_in_unit(unit.nanometer)
                # 处理 Quantity 包裹的 Vec3 列表或嵌套列表
                if hasattr(raw, '__iter__') and len(raw) > 0 and hasattr(raw[0], 'x'):
                    pos_nm = np.array([[p.x, p.y, p.z] for p in raw], dtype=np.float64)
                else:
                    pos_nm = np.asarray(raw, dtype=np.float64)
            elif isinstance(self.positions, (list, tuple)):
                if len(self.positions) == 0:
                    pos_nm = np.empty((0, 3), dtype=np.float64)
                elif hasattr(self.positions[0], 'x'):
                    pos_nm = np.array([[p.x, p.y, p.z] for p in self.positions], dtype=np.float64)
                else:
                    pos_nm = np.asarray(self.positions, dtype=np.float64)
            elif isinstance(self.positions, np.ndarray):
                pos_nm = self.positions.astype(np.float64, copy=False)
            else:
                raise TypeError(f"不支持的 positions 类型: {type(self.positions)}")

            # 2. 形状矫正 (防一维扁平数组)
            if pos_nm.ndim == 1:
                pos_nm = pos_nm.reshape(-1, 3)
            elif pos_nm.ndim != 2 or pos_nm.shape[1] != 3:
                raise ValueError(f"positions 形状异常: {pos_nm.shape}，期望 (N, 3)")

            # 3. 安全索引 (将 ligand_indices 转为 numpy 整数数组)
            lig_idx_arr = np.array(self.ligand_indices, dtype=int)
            lig_com = pos_nm[lig_idx_arr].mean(axis=0)
            box_nm = np.asarray([v.value_in_unit(unit.nanometer) for v in self.box_vectors], dtype=np.float64)
            box_center = 0.5 * np.sum(box_nm, axis=0)
            box_lengths = np.linalg.norm(box_nm, axis=1)
            if np.linalg.norm(lig_com - box_center) > 0.4 * np.min(box_lengths):
                self.positions, self.box_vectors = self._wrap_ligand_to_box(self.positions, self.box_vectors)
                self._log("  检测到配体偏离主周期，已自动执行 PBC 居中")
                pos_nm = np.asarray(
                    self.positions.value_in_unit(unit.nanometer)
                    if hasattr(self.positions, "value_in_unit")
                    else self.positions,
                    dtype=np.float64,
                )
            # 计算实际距离 (H0-L0: 最近受体锚点 - 配体首锚点)
            H0 = pos_nm[rec_idx[0]]
            L0 = pos_nm[lig_idx[0]]
            h0_l0 = _minimum_image_displacement(H0 - L0, self.box_vectors)
            actual_dist = float(np.linalg.norm(h0_l0))
            target_r0 = eq.get("r0", 1.0)  # nm

            if abs(actual_dist - target_r0) > 0.15:
                self._log(
                    f"  [WARN] Boresch 末帧 r0 偏离系综均值: "
                    f"{target_r0*10:.2f}Å → {actual_dist*10:.2f}Å；"
                    "仅作 deviation diagnostic，不覆盖已冻结的系综均值。"
                )

        # ✅ fingerprint 必须在上面的动态 r0 校正之后计算：它要描述的是"最终
        # 实际会被注入 LambdaDependentBoreschForce、写进 rebalance.chk 的那组
        # Boresch 参数"，而不是校正前的原始值。
        expected_rebalance_fingerprint = _rebalance_fingerprint(self.system, boresch_params)

        # 🔑 rebalance_state.json 之前只记录 status/n_steps，不记录 system/
        # Boresch 锚点/力常数指纹。rebalance.chk 是绑定到具体 System（含注入的
        # LambdaDependentBoreschForce 参数）的二进制状态；如果 Boresch 锚点、
        # 平衡值或力常数变了（重新估算过、或上面的动态 r0 校正给出了
        # 不同值），加载旧 checkpoint 不会报错，只会从一个"从未在当前限制力下
        # 平衡过"的状态继续——必须显式比对指纹，不一致就整体视为缓存失效，
        # 不能只看 status/n_steps 是否对得上。
        # 🔑 [2026-09-23] 起点也是这份 checkpoint 的语义身份：NVT 再平衡不改盒，
        # 从输入坐标起跑 ⟹ 整条腿都在输入盒的密度上采样（cyclod_ligand1 复合物腿
        # 09-11 写下、此后一直被信任的那份就是这样，大 4.9%）。没有这个键的旧
        # 状态文件一律不信任——再平衡只有 50k 步，重做的代价可以忽略。
        start_state = (
            "pre_equilibrated"
            if getattr(self, "_positions_from_pre_equilibration", False)
            else "input_coordinates"
        )
        if start_state != "pre_equilibrated":
            self._log(
                "  [WARN] Boresch 再平衡的起点不是预平衡末态（坐标/盒仍是输入值）；"
                "NVT 再平衡不会修正密度，下游全部阶段将在输入盒上采样。"
            )
        rebalance_cache_trusted = True
        rebalance_cache_reject_reason = None
        if resume and os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    _cached_rebalance_state_for_fp = json.load(f)
                if _cached_rebalance_state_for_fp.get("fingerprint") != expected_rebalance_fingerprint:
                    rebalance_cache_trusted = False
                    rebalance_cache_reject_reason = "system/Boresch 锚点或力常数指纹不匹配"
                elif _cached_rebalance_state_for_fp.get("start_state") != start_state:
                    rebalance_cache_trusted = False
                    rebalance_cache_reject_reason = (
                        f"起点不符（缓存={_cached_rebalance_state_for_fp.get('start_state')!r}，"
                        f"当前={start_state!r}）"
                    )
            except Exception:
                rebalance_cache_trusted = False
                rebalance_cache_reject_reason = "rebalance_state.json 读取失败"
        if not rebalance_cache_trusted:
            self._log(
                f"  [WARN] 再平衡缓存视为无效（{rebalance_cache_reject_reason}），将忽略已有 "
                "Checkpoint/轨迹，从当前坐标重新做一次完整的 Boresch 限制力再平衡。"
            )

        # A checkpoint's byte size and a trajectory's shape are not evidence
        # that this target Simulation can restore the state.  Do not let either
        # shallow predicate decide whether reporters append or whether a
        # completed cache is reusable; the actual load below is the authority.

        # 1. 系统深拷贝 + 强制声明 Python 所有权
        rebal_sys = XmlSerializer.clone(self.system)
        rebal_sys.thisown = 1
        _ = rebal_sys.getNumParticles()  # 触发底层指针验证，固化状态
        
        # 添加 Boresch 限制力 (fixed_lam=1.0 全程开启)
        if _has_valid_boresch_restraint(boresch_params):
            rest_force = LambdaDependentBoreschForce(
                rec_idx=boresch_params["receptor_indices"],
                lig_idx=boresch_params["ligand_indices"],
                eq=boresch_params["equilibrium_values"],
                fc=boresch_params["force_constants"],
                fixed_lam=1.0,
                sign=1.0,
                use_pbc=True,
            )
            rest_force.setForceGroup(3)  # 与采样阶段一致
            rebal_sys.addForce(rest_force)
            self._log(f"  [OK] Boresch 限制力已注入 (Group 3)")
        
        # 2. 创建 Integrator + Platform
        integrator = openmm.LangevinMiddleIntegrator(
            self._ensure_temperature_quantity(self.temperature),
            1.0 / unit.picosecond,
            0.002 * unit.picosecond
        )
        rebalance_integrator_seed = self._seed_for(
            "equilibration", "boresch_rebalance", "global", "integrator"
        )
        if rebalance_integrator_seed is not None:
            integrator.setRandomNumberSeed(rebalance_integrator_seed)
        equil_platform = platform_name or self.platform_name
        
        try:
            platform = openmm.Platform.getPlatformByName(equil_platform)
            _, props = _build_platform_props(equil_platform)
        except Exception as e:
            self._log(
                f"  [WARN] Platform '{equil_platform}' 初始化失败: {e}，本阶段回退到 CPU"
            )
            platform, props = openmm.Platform.getPlatformByName("CPU"), {}
            # 只降级本阶段局部用的 equil_platform，不永久 mutate self.platform_name
            # ——理由见 pre_equilibrate 里同一模式的注释：一次瞬时故障不该把
            # 整条 pipeline 后续所有阶段焊死在 CPU 上。
            equil_platform = "CPU"
        
        # 3. 创建 Simulation
        simulation = app.Simulation(self.topology, rebal_sys, integrator, platform, props)
        
        # ✅ 续跑逻辑（rebalance_cache_trusted=False 时强制不加载旧 checkpoint，
        # 即使文件本身格式有效——它是在不同的 Boresch 限制力下产生的状态）。
        # The reporter is attached only after this real load attempt, so a
        # random/seekable checkpoint can never trigger append=True.
        resume_enabled = False
        if resume and rebalance_cache_trusted and os.path.isfile(chk_path):
            self._log(f"  检测到再平衡 Checkpoint ({chk_path})，恢复状态...")
            try:
                _how = load_checkpoint_with_platform_migration(simulation, chk_path)
                if _how != "native":
                    self._log(
                        f"  再平衡 checkpoint 由 {_how.split(':', 1)[1]} platform 写入，"
                        "已迁移物理状态到当前 platform（Integrator 随机数流除外）。"
                    )
                steps_remaining = max(0, n_steps - simulation.currentStep)
                resume_enabled = True
            except Exception as e:
                self._log(f"  [WARN] Checkpoint 加载失败 ({e})，重新开始")
                steps_remaining = n_steps
        else:
            steps_remaining = n_steps

        dcd_path, log_path, _ = attach_simulation_reporters(
            simulation, "rebalance", self.output_dir,
            traj_interval=2000, energy_interval=500, chk_interval=5000,
            append_traj=bool(resume_enabled),
        )
            
        # 如果不是续跑，才进行初始化和最小化
        if not resume_enabled:
            simulation.context.setPositions(self.positions)
            if self.box_vectors is not None:
                simulation.context.setPeriodicBoxVectors(*self.box_vectors)
            self._log("  → 能量最小化...")
            simulation.minimizeEnergy(maxIterations=1000)
            rebalance_velocity_seed = self._seed_for(
                "equilibration", "boresch_rebalance", "global", "velocity"
            )
            if rebalance_velocity_seed is not None:
                simulation.context.setVelocitiesToTemperature(
                    self.temperature, rebalance_velocity_seed
                )
        
        # 5. 运行
        if steps_remaining > 0:
            self._log(f"  → 运行 {steps_remaining} 步再平衡...")
            guarded_step(simulation, steps_remaining, "Boresch 再平衡")
        
        # 5. 提取稳态坐标
        state = simulation.context.getState(getPositions=True, getVelocities=True)
        new_positions = state.getPositions()
        new_box = state.getPeriodicBoxVectors()
        
        # 6. 清理上下文（防止污染后续采样）
        # 🔑 [0831issue P2] 用 base 平台名比较：`equil_platform` 可能是 "CUDA:1"
        # 这种显式设备写法，裸 `.upper() == "CUDA"` 匹配不上，于是显式的
        # Context/System 释放被整段跳过、显存要等 GC 才回收。
        if _split_platform_spec(equil_platform)[0].upper() == "CUDA":
            try:
                del simulation.context
                del integrator
                del rebal_sys
                import gc; gc.collect()
            except Exception as e:
                self._log(f"  [WARN] 上下文清理警告: {e}")

        try:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "status": "completed",
                        "n_steps": int(n_steps),
                        "timestamp": datetime.now().isoformat(),
                        "checkpoint": chk_path,
                        "trajectory": dcd_path,
                        "log": log_path,
                        "fingerprint": expected_rebalance_fingerprint,
                        "start_state": start_state,
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            self._log(f"  [WARN] 再平衡完成态保存失败: {e}")

        self._log(f"  [OK] 再平衡完成 | 坐标已更新")
        # 标记本进程已完成 Boresch 再平衡（见 __init__ 里的说明和
        # run_full_pipeline() 内部预平衡块对这个标记的使用）。
        self._boresch_rebalance_done_this_process = True
        return {"positions": new_positions, "box_vectors": new_box}

    # =========================================================================
    # 1.5 辅助方法：PBC 居中与收敛监控
    # =========================================================================
    def _wrap_ligand_to_box(self, positions, box_vectors, margin_nm: float = 0.3) -> Tuple[list, list]:
        """仅做整体刚性平移，绝不逐原子 round 包裹，避免跨 PBC 分子被撕裂。"""
        # --- 1. 将任意输入统一转换为 (N,3) 纯数值 (nm) ---
        # 步骤 A: 提取裸数值并转为二维数组
        if hasattr(positions, 'value_in_unit'):
            raw = positions.value_in_unit(unit.nanometer)
            pos = np.asarray(raw, dtype=np.float64)
        elif isinstance(positions, (list, tuple)):
            if len(positions) == 0:
                return positions, box_vectors
            # 检查第一个元素类型
            first = positions[0]
            if hasattr(first, 'x'):          # OpenMM Vec3
                pos = np.array([[v.x, v.y, v.z] for v in positions], dtype=np.float64)
            else:
                # 普通列表、元组、数组等，直接转为 numpy
                pos = np.asarray(positions, dtype=np.float64)
        elif isinstance(positions, np.ndarray):
            pos = positions.astype(np.float64, copy=False)
        else:
            raise TypeError(f"不支持的 positions 类型: {type(positions)}")

        # 步骤 B: 确保形状为 (N, 3)
        if pos.ndim == 1:
            # 一维数组，可能是 [x1, y1, z1, x2, y2, z2, ...] 格式
            if pos.size % 3 != 0:
                raise ValueError(f"positions 元素数 {pos.size} 不是 3 的倍数")
            pos = pos.reshape(-1, 3)
        elif pos.ndim == 2:
            if pos.shape[1] != 3:
                # 可能是 (3, N) 转置为 (N, 3)
                if pos.shape[0] == 3:
                    pos = pos.T
                else:
                    raise ValueError(f"positions 二维形状必须为 (N,3)，实际: {pos.shape}")
        else:
            raise ValueError(f"positions 维度异常: {pos.shape}")

        # --- 2. 盒子向量处理，同样转换为 (3,3) numpy ---
        if hasattr(box_vectors, 'value_in_unit'):
            box = box_vectors.value_in_unit(unit.nanometer)
            box = np.asarray(box, dtype=np.float64)
        elif isinstance(box_vectors, (list, tuple)):
            if len(box_vectors) != 3:
                raise ValueError("box_vectors 必须包含 3 个向量")
            first = box_vectors[0]
            if hasattr(first, 'x'):
                box = np.array([[v.x, v.y, v.z] for v in box_vectors], dtype=np.float64)
            else:
                box = np.asarray(box_vectors, dtype=np.float64)
        elif isinstance(box_vectors, np.ndarray):
            box = box_vectors.astype(np.float64, copy=False)
        else:
            raise TypeError(f"不支持的 box_vectors 类型: {type(box_vectors)}")

        if box.shape != (3, 3):
            # 尝试重塑
            box = box.reshape(3, 3)
        box_center = 0.5 * (box[0] + box[1] + box[2])

        # --- 3. 仅按配体质心做整体平移 ---
        lig_pos = pos[self.ligand_indices]
        lig_com = np.mean(lig_pos, axis=0)
        shift_cart = box_center - lig_com
        pos_shifted = pos + shift_cart

        # --- 4. 转回 OpenMM 格式（Vec3 列表 + 单位）---
        new_pos = [openmm.Vec3(float(v[0]), float(v[1]), float(v[2])) for v in pos_shifted] * unit.nanometer
        return new_pos, box_vectors

    def _check_equilibration_convergence(self, pressure_hist: np.ndarray, window: int = 500, tol_bar: float = 10.0) -> bool:
        """滑动窗口压力/密度波动检查"""
        if len(pressure_hist) < window: return False
        recent = pressure_hist[-window:]
        mean_p, std_p = np.mean(recent), np.std(recent)
        # 收敛判据：均值接近目标压力 且 波动 < 阈值
        target = self.pressure.value_in_unit(unit.bar) if hasattr(self.pressure, 'value_in_unit') else self.pressure
        return abs(mean_p - target) < tol_bar and std_p < tol_bar * 0.5

    # =========================================================================
    # 2. ACES 路径预优化
    # =========================================================================
    def run_preoptimization(
        self,
        decoupling_scheme: str = "dual_lambda",
        n_states: int = 12,
        n_steps_per_lambda: int = 5000,
        system_type: str = "complex",
        **kwargs,
    ) -> Dict:
        """调用预优化器生成自适应 Lambda 路径与窗口划分"""
        self._log(f"\n[预优化] 启动 ACES 路径优化 (方案: {decoupling_scheme})...")

        softcore_obj = ACESoftcorePotential.from_dict(
            ACESoftcorePotential.optimize_alpha(len(self.ligand_indices))
        )

        probe_sys = build_aces_probe_system(
            self.system, self.ligand_indices, softcore_obj
        )
        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature, 1.0 / unit.picosecond, 0.002 * unit.picosecond
        )
        preopt_integrator_seed = self._seed_for(
            "preoptimization", system_type, "global", "integrator"
        )
        if preopt_integrator_seed is not None:
            integrator.setRandomNumberSeed(preopt_integrator_seed)
        try:
            platform = openmm.Platform.getPlatformByName("CUDA")
            props = {"Precision": "mixed"}
        except Exception as e:
            self._log(f"  [WARN] CUDA 探针平台初始化失败: {e}，回退至 CPU")
            platform = openmm.Platform.getPlatformByName("CPU")  # ✅ 强制获取 CPU 平台对象
            props = {}

        context = openmm.Context(probe_sys, integrator, platform, props)
        context.setPositions(self.positions)
        if self.box_vectors is not None:
            context.setPeriodicBoxVectors(*self.box_vectors)
        context.setParameter("lam_coul", 1.0)
        context.setParameter("lam_vdw", 1.0)
        openmm.LocalEnergyMinimizer.minimize(context, maxIterations=500)

        optimizer = ABFEPreOptimizer(
            probe_sys,
            context,
            np.linspace(1.0, 0.0, max(12, n_states)),
            self.temperature.value_in_unit(unit.kelvin),
        )
        landscape = optimizer.analyze_gradient_and_optimize_path(
            n_steps_per_state=n_steps_per_lambda
        )
        opt_lambdas = optimizer.optimize_lambda_path_adaptive(
            landscape, target_n_states=n_states
        )

        # 窗口划分
        if hasattr(optimizer, "partition_ibs_windows_fixed"):
            window_ranges = optimizer.partition_ibs_windows_fixed(
                len(opt_lambdas), n_ib_windows=2, pts_per_window=6, overlap=2
            )
        else:
            window_ranges = [(0, len(opt_lambdas))]

        del context, integrator, probe_sys

        return {
            "lambdas": opt_lambdas,
            "window_ranges": window_ranges,
            "initial_weights": np.zeros(len(opt_lambdas)),
            "softcore_params": softcore_obj,
            "boresch_params": self._setup_boresch_params(system_type),
        }

    def _setup_boresch_params(self, system_type: str) -> Optional[Dict]:
        """占位：实际应由外部传入 Orb/传统 Boresch 参数字典"""
        return None  # 保持向后兼容，实际运行时通过 run_full_pipeline 注入

    # =========================================================================
    # 2.5 二面角修正 (在预平衡前应用)
    # =========================================================================
    def apply_torsion_corrections(self, torsion_params: Optional[Dict] = None):
        """
        在预平衡前应用二面角修正力
        支持两种格式：
        1. 傅里叶格式: parameters = [offset, c1, s1, c2, s2, ...]
        2. 传统格式: k, n, phi0
        """
        if not torsion_params:
            return

        self._log("应用二面角修正力...")

        # 🔑 [2026-09-09] `.get("format", ...)` 原来写在 isinstance 判断**之前**，
        # 于是 docstring 明文支持的 list 形式会先炸在
        # `AttributeError: 'list' object has no attribute 'get'` 上。
        # 先分派类型，再取 format。
        if isinstance(torsion_params, list):
            fmt = "traditional"
            torsions = torsion_params
        else:
            fmt = torsion_params.get("format", "traditional")
            torsions = torsion_params.get("torsions", [])

        if fmt == "fourier":
            self._apply_fourier_torsions(torsions)
        else:
            self._apply_traditional_torsions(torsions)

    def _apply_fourier_torsions(self, torsions: List[Dict]):
        """应用傅里叶级数格式的二面角修正"""
        from openmm import CustomTorsionForce

        # 🔑🔑 [审计 B] **这是用户直接供数、直接改哈密顿量的入口 ⟹ 全程 fail-closed。**
        # 先前整条路径是 fail-open：缺键静默取默认、畸形条目静默 `continue`
        # 且不计数、偶数长度 params 静默丢掉最后一项，而日志照样打
        # 「[OK] 已添加 N 个」—— 加错了的二面角不会有任何人知道。
        max_order = 0
        for i, t in enumerate(torsions):
            if "parameters" not in t:
                raise ValueError(
                    f"二面角修正第 {i} 条缺少 `parameters`（傅里叶格式必需）。"
                    "这是直接改哈密顿量的输入，不接受默认值。"
                )
            params = t["parameters"]
            if len(params) < 1:
                raise ValueError(f"二面角修正第 {i} 条的 `parameters` 为空。")
            # 傅里叶展开是 offset + (c_n, s_n) 成对 ⟹ 长度必须是奇数。
            # 先前 `order = (len(params) - 1) // 2` 对偶数长度**向下取整**，
            # 例如 [offset, c1, s1, c2] 得 order=1，`c2` 被静默丢掉且照样计入 applied。
            if len(params) % 2 != 1:
                raise ValueError(
                    f"二面角修正第 {i} 条的 `parameters` 长度为 {len(params)}（偶数）。"
                    "傅里叶格式是 [offset, c1, s1, c2, s2, …]，长度必须是奇数；"
                    "偶数长度会让最后一项被静默丢弃。"
                )
            max_order = max(max_order, (len(params) - 1) // 2)

        if max_order == 0:
            self._log("  [WARN] 无有效的傅里叶二面角参数")
            return

        terms = ["offset"]
        for n in range(1, max_order + 1):
            terms.append(f"c{n}*cos({n}*theta)")
            terms.append(f"s{n}*sin({n}*theta)")

        expr = " + ".join(terms)
        self._log(f"  傅里叶表达式 (阶数={max_order}): {expr}")

        force = CustomTorsionForce(expr)
        force.addPerTorsionParameter("offset")
        for n in range(1, max_order + 1):
            force.addPerTorsionParameter(f"c{n}")
            force.addPerTorsionParameter(f"s{n}")

        applied = 0
        for i, t in enumerate(torsions):
            indices = t.get("indices", [])
            if len(indices) != 4:
                raise ValueError(
                    f"二面角修正第 {i} 条的 `indices` 是 {indices!r}，必须是 4 个原子下标。"
                    "先前这里静默 `continue`：条目被丢弃、`applied` 不计数，"
                    "而日志仍报「已添加 N 个」，N 比实际请求少且无人知道。"
                )
            params = t["parameters"]
            param_values = [params[0]]
            for n in range(1, max_order + 1):
                c_idx = 2 * n - 1
                s_idx = 2 * n
                c_val = params[c_idx] if c_idx < len(params) else 0.0
                s_val = params[s_idx] if s_idx < len(params) else 0.0
                param_values.extend([c_val, s_val])

            force.addTorsion(
                indices[0], indices[1], indices[2], indices[3], param_values
            )
            applied += 1

        if applied > 0:
            self.system.addForce(force)
            self._log(
                f"  [OK] 已添加 {applied} 个傅里叶二面角修正项 (最大阶数={max_order})"
            )
        else:
            self._log("  [WARN] 无有效的二面角修正项")

    def _apply_traditional_torsions(self, torsions: List[Dict]):
        """应用传统 k/n/phi 格式的二面角修正"""
        from openmm import CustomTorsionForce

        force = CustomTorsionForce("k * (1 + cos(n*theta - phi0))")
        force.addPerTorsionParameter("k")
        force.addPerTorsionParameter("n")
        force.addPerTorsionParameter("phi0")

        # 🔑🔑 [审计 B] 同上：fail-closed。先前 `t.get("k", 0.0)` 让**键名写错**
        # 静默变成一条 k=0 的**零强度**二面角，`applied` 照样 +1、日志照样报
        # 「[OK] 已添加 N 个」—— 用户以为加上了，实际什么都没加。
        _REQUIRED = ("indices", "k", "n", "phi0", "phi0_in_degrees")
        _ALLOWED = set(_REQUIRED)
        applied = 0
        for i, t in enumerate(torsions):
            _missing = [key for key in _REQUIRED if key not in t]
            if _missing:
                raise ValueError(
                    f"二面角修正第 {i} 条缺少必需键 {_missing}。"
                    "这是直接改哈密顿量的输入，**不接受默认值** —— 键名写错时"
                    "取默认会静默生成一条零强度二面角并照常计数。"
                    + ("\n⚠️ `phi0_in_degrees` 必须显式给：它决定 `phi0` 的量纲，"
                       "把弧度当成度会放大 57.3 倍，且完全静默。"
                       if "phi0_in_degrees" in _missing else "")
                )
            _unknown = sorted(set(t) - _ALLOWED)
            if _unknown:
                raise ValueError(
                    f"二面角修正第 {i} 条含未知键 {_unknown}（可用键：{sorted(_ALLOWED)}）。"
                    "拒绝静默忽略：未知键最常见的成因就是把必需键拼错了。"
                )
            indices = t["indices"]
            if len(indices) != 4:
                raise ValueError(
                    f"二面角修正第 {i} 条的 `indices` 是 {indices!r}，必须是 4 个原子下标。"
                )
            k, n, phi0 = t["k"], t["n"], t["phi0"]
            is_degrees = bool(t["phi0_in_degrees"])
            phi0_rad = np.radians(phi0) if is_degrees else phi0
            self._log(
                f"    二面角 {i}: k={k} n={n} phi0={phi0}"
                f"（{'度' if is_degrees else '弧度'}）⟹ phi0_rad={phi0_rad:.6f}"
            )

            force.addTorsion(
                indices[0], indices[1], indices[2], indices[3], [k, n, phi0_rad]
            )
            applied += 1

        if applied > 0:
            self.system.addForce(force)
            self._log(f"  [OK] 已添加 {applied} 个传统二面角修正项")
        else:
            self._log("  [WARN] 无有效的二面角修正项")

    # =========================================================================
    # 3. IBS 生产采样
    # =========================================================================


    # =========================================================================
    # 4. 双λ解耦专用路由
    # =========================================================================
    # ================= abfe_pipeline.py -> _run_dual_lambda_optimization =================
    # ================= abfe_pipeline.py =================
    # 替换原 _run_dual_lambda_optimization 方法
    def _run_dual_lambda_optimization(
        self,
        stage_name: str,
        n_states: int = 12,
        n_steps_per_state: int = 10000,
        potential_type: str = "softcore",
        finite_difference_delta: float = 0.01,
        pilot_shadow_checkpoint_interval: Optional[int] = None,
        # 🔑 [2026-08-27] 只对 stage_name == "vanishing" 有意义——生产窗口数
        # 由 abfe_preoptimizer.VANISHING_FINAL_STATE_COUNT 单独把关，跟这里的
        # `n_states`（探针网格点数）是两个不同的量。None 时透传 optimizer 的
        # 默认值（当前生产口径 23），不改变任何既有行为。
        final_state_count: Optional[int] = None,
        # 🔑 [2026-08-27] 同样只对 vanishing 有意义。None 时用
        # optimize_stage2_vanishing 自己的默认值（4），行为不变。
        refine_extra_points_per_segment: Optional[int] = None,
        # 🔑 [2026-08-27] 只在 final_state_count 也被显式设置成非 23 时才有意义
        # ——只对 vanishing。None 时用 optimize_stage2_vanishing 自己的默认值
        # （4/6），行为不变。
        min_states_per_window: Optional[int] = None,
        max_states_per_window: Optional[int] = None,
        # 🔑 [THERMODYNAMIC_PATH_PROTOCOL_VERSION=22] 自由能定向加密点数。None/0 =
        # 关闭，布点与 v21 逐字节相同；总态数仍是 final_state_count，成本不变。
        free_energy_densify_points: Optional[int] = None,
    ) -> Dict:
        
        self._log(f"\n[PIPELINE] 开始优化 {stage_name} 阶段...")
        softcore_obj = ACESoftcorePotential.from_dict(ACESoftcorePotential.optimize_alpha(len(self.ligand_indices)))

        if stage_name == "decharging" or str(potential_type).lower() != "softcore":
            if str(potential_type).lower() != "softcore":
                self._log(
                    f"[PIPELINE] {stage_name} 预优化已禁用：当前 potential_type={potential_type}，"
                    "避免用 ACES-softcore 探针优化非 softcore 生产 Hamiltonian，改用线性 λ 路径。"
                )
            else:
                self._log(
                    "[PIPELINE] Stage 1 去电荷预优化已强制禁用自适应 Pathfinding："
                    "Cutoff 型 CustomNonbonded 探针无法保真 PME 长程静电，直接回退线性 λ 路径。"
                )
            self._log(
                f"[PIPELINE] {stage_name} 使用线性 λ 路径 ({n_states} 状态)。"
            )
            opt_n_states = int(n_states)
            if stage_name == "vanishing":
                # 🔑 [THERMODYNAMIC_PATH_PROTOCOL_VERSION=21] 无 pilot 度规可用的兜底
                # 分支：度规驱动布点在这里无从谈起，退回纯几何的平方调度，直接生成
                # 最终态数（不再走「17 基础 + 4 人工 + 2 bridge」那条链——那条链的
                # 存在理由是补救被错误 alpha 压缩到 λ≈1 的度规，已随 alpha 修正消失）。
                # 🔑 [2026-08-28] 这里原来写死 VANISHING_FINAL_STATE_COUNT(23)，
                # 无视调用方传进来的 final_state_count。配置成非 23（比如 12）
                # 时这条兜底分支会生成 23 态、再拿死 23 去校验——自己内部自洽，
                # 但跟主路径/缓存/下游窗口数全部对不上。现在跟主路径用同一个
                # 数；未显式指定才回落到生产默认 23。
                _fallback_n_states = (
                    int(final_state_count)
                    if final_state_count is not None
                    else VANISHING_FINAL_STATE_COUNT
                )
                _fallback_path = quadratic_vanishing_base_lambdas(
                    _fallback_n_states
                )
                validate_vanishing_lambda_path_invariants(
                    _fallback_path, n_states=_fallback_n_states
                )
                _fallback_range_kwargs = {}
                if min_states_per_window is not None:
                    _fallback_range_kwargs["min_states_per_window"] = int(
                        min_states_per_window
                    )
                if max_states_per_window is not None:
                    _fallback_range_kwargs["max_states_per_window"] = int(
                        max_states_per_window
                    )
                _human_ranges = vanishing_subdomain_ranges_from_lambdas(
                    _fallback_path,
                    first_ensemble_target_intervals=(
                        VANISHING_FIRST_ENSEMBLE_TARGET_INTERVALS
                    ),
                    **_fallback_range_kwargs,
                )
                validate_single_shared_boundary_ranges(
                    _human_ranges, len(_fallback_path)
                )
                return {
                    "lambdas_var": _fallback_path.tolist(),
                    "n_states": len(_fallback_path),
                    "window_ranges": _human_ranges,
                    "softcore_params": softcore_obj,
                    "path_protocol_version": THERMODYNAMIC_PATH_PROTOCOL_VERSION,
                    "path_diagnostics": {
                        "lambda_placement_method": "quadratic_geometric_fallback_v21",
                        "probe_controls_base_lambda_placement": False,
                        "adaptive_metric_disabled": True,
                    },
                    "path_optimization_disabled_reason": (
                        f"unsupported_probe_for_{potential_type}"
                    ),
                }
            return {
                "lambdas_var": np.linspace(1.0, 0.0, opt_n_states).tolist(),
                "n_states": opt_n_states,
                "window_ranges": generate_overlapping_windows(
                    n_states=opt_n_states,
                    n_windows=None,
                    pts_per_window=6,
                    overlap=2,
                ),
                "softcore_params": softcore_obj,
                "path_optimization_disabled_reason": (
                    "pme_decharging_probe_disabled"
                    if stage_name == "decharging"
                    else f"unsupported_probe_for_{potential_type}"
                ),
            }
        
        # Stage-2 pilot must consume the same frozen co-ion Hamiltonian as
        # production.  Resolve once here; the resolver is read-only after the
        # per-leg spec has been frozen by run_full_pipeline.
        coion_spec = None
        if getattr(self, "charge_treatment", None):
            coion_spec = self.resolve_co_alchemical_ion_spec()
        probe_sys = build_aces_probe_system_dual_lambda(
            self.system,
            self.ligand_indices,
            softcore_obj,
            fixed_lam_coul=0.0,
            fixed_lam_vdw=1.0,
            topology=self.topology,
            positions=self.positions,
            box_vectors=self.box_vectors,
            co_alchemical_ion_spec=coion_spec,
        )

        preopt_integrator_seed = self._seed_for(
            "preoptimization", stage_name, "dual_lambda", "integrator"
        )

        def _make_preopt_integrator():
            candidate = openmm.LangevinMiddleIntegrator(
                self.temperature,
                1.0 / unit.picosecond,
                0.002 * unit.picosecond,
            )
            if preopt_integrator_seed is not None:
                candidate.setRandomNumberSeed(preopt_integrator_seed)
            return candidate

        self._log(f"[CONTEXT] 正在创建 Context...")
        context, integrator, preopt_platform, props = (
            _create_context_with_local_cpu_fallback(
                probe_sys,
                _make_preopt_integrator,
                self.platform_name,
                self._log,
            )
        )
        self._log(
            f"[CONTEXT] pilot 实际平台={preopt_platform}, properties={props}"
        )
        context.setPositions(self.positions)
        if self.box_vectors is not None:
            context.setPeriodicBoxVectors(*self.box_vectors)
        openmm.LocalEnergyMinimizer.minimize(context, maxIterations=500)
        
        self._log(f"[CONTEXT] Context 创建完成。执行 context.getParameters()...")
        probe_params = context.getParameters()
        self._log(f"[CONTEXT] 返回值类型: {type(probe_params)}")
        self._log(f"[CONTEXT] 实际参数字典: {dict(probe_params)}")
        
        # 🔑 强制注入测试
        required = {"lam_coul": 1.0 if stage_name=="decharging" else 0.0, "lam_vdw": 1.0}
        injected = {}
        for p_name, p_val in required.items():
            if p_name not in probe_params:
                try:
                    context.setParameter(p_name, float(p_val))
                    injected[p_name] = True
                    self._log(f"[CONTEXT] [OK] 强制注入成功: {p_name}={p_val}")
                except Exception as e:
                    injected[p_name] = False
                    self._log(f"[CONTEXT] [ERR] 强制注入失败 {p_name} | 报错: {e}")
        
        optimizer = DualLambdaPreOptimizer(probe_sys, context, self.temperature.value_in_unit(unit.kelvin))
        
        self._log(f"[OPTIMIZER] 初始化完成。param_coul={optimizer.param_coul}, param_vdw={optimizer.param_vdw}")
        
        try:
            if stage_name == "decharging":
                opt_res = optimizer.optimize_stage1_decharging(n_states=n_states, n_steps_per_state=n_steps_per_state)
            else:
                _vanishing_kwargs = dict(
                    n_states=n_states,
                    n_steps_per_state=n_steps_per_state,
                    finite_difference_delta=finite_difference_delta,
                    shadow_checkpoint_interval=pilot_shadow_checkpoint_interval,
                )
                # 只在显式指定时才传，未指定时让 optimize_stage2_vanishing 自己
                # 的默认值（当前生产口径 23）生效，不在这里复制一份常量。
                if final_state_count is not None:
                    _vanishing_kwargs["final_state_count"] = int(final_state_count)
                if refine_extra_points_per_segment is not None:
                    _vanishing_kwargs["refine_extra_points_per_segment"] = int(
                        refine_extra_points_per_segment
                    )
                if min_states_per_window is not None:
                    _vanishing_kwargs["min_states_per_window"] = int(min_states_per_window)
                if max_states_per_window is not None:
                    _vanishing_kwargs["max_states_per_window"] = int(max_states_per_window)
                if free_energy_densify_points is not None:
                    _vanishing_kwargs["free_energy_densify_points"] = int(
                        free_energy_densify_points
                    )
                opt_res = optimizer.optimize_stage2_vanishing(**_vanishing_kwargs)
            self._log(f"[OUTPUT] 优化成功返回: keys={list(opt_res.keys())}")
        except Exception as e:
            self._log(f"[OUTPUT] 优化器异常捕获: {e}")
            try:
                import traceback
                self._log(traceback.format_exc())
            except Exception:
                pass
            raise RuntimeError(
                f"{stage_name} 热力学路径 pilot 失败；拒绝静默回退线性 λ 路径: {e}"
            ) from e
        
        opt_n_states = int(opt_res["n_states"])
        opt_window_ranges = opt_res.get("window_ranges")
        if opt_window_ranges is None:
            if stage_name == "vanishing":
                raise RuntimeError(
                    "vanishing 优化器未返回论文双子区间 window_ranges；"
                    "拒绝回退 overlap=2 自动划窗。"
                )
            opt_window_ranges = generate_overlapping_windows(
                n_states=opt_n_states,
                n_windows=None,
                pts_per_window=6,
                overlap=2,
            )

        # [P0-REMD-CUDA] 显式、彻底地释放 λ 预优化的 CUDA Context。
        #
        # 原来只有 `del context, integrator, probe_sys`：那只解掉三个**局部名字**，
        # 而 `optimizer` 仍然持有 `context`（`DualLambdaPreOptimizer.__init__(system,
        # context, ...)`），所以显存要等到函数返回、`optimizer` 被回收才可能释放；
        # 若 optimizer 与 context 之间存在引用环，还要等一次 gc 周期。
        # 而 Stage 1 在本函数返回后**17 秒**就开始建 12 个 replica Context —— 实测
        # 那时卡上已被占 12197/16303 MiB，12 个 Context 需要 3804 MiB 却只剩 3646 MiB。
        # 所以这里必须显式断链 + 立刻 gc，并把释放前后的显存打出来（对不上账就能看见）。
        _vram_before_release = _gpu_memory_mib()
        del optimizer, context, integrator, probe_sys
        gc.collect()
        _vram_after_release = _gpu_memory_mib()
        if _vram_before_release and _vram_after_release:
            self._log(
                f"  λ 预优化 Context 已释放 | 显存 used "
                f"{_vram_before_release[0]} → {_vram_after_release[0]} MiB "
                f"(free {_vram_before_release[1]} → {_vram_after_release[1]} MiB)"
            )
        return {
            "lambdas_var": opt_res["lambdas_coul"] if stage_name=="decharging" else opt_res["lambdas_vdw"],
            "n_states": opt_res["n_states"],
            "window_ranges": opt_window_ranges,
            "softcore_params": softcore_obj,
            "path_protocol_version": opt_res.get("path_protocol_version"),
            "path_diagnostics": opt_res.get("path_diagnostics", {}),
        }



    # ================= abfe_pipeline.py =================
    # 替换 _run_dual_lambda_stage 方法
    def _run_dual_lambda_stage(
        self,
        stage_name: str,
        fixed_lam_coul: float,
        fixed_lam_vdw: float,
        n_states: int,
        n_steps_per_window: int,
        steps_per_update: int,
        system_type: str,
        resume: bool,
        potential_type: str = "softcore",
        dexp_params: Optional[Dict] = None,
        optimized_lambdas: Optional[List[float]] = None,
        window_ranges: Optional[List[Tuple[int, int]]] = None,
        enable_early_stop: bool = False,
        boresch_params: Optional[Dict] = None,
        enable_gradual_warmup: bool = True,
        warmup_steps: int = 500000,
        # 🔑 [性能审查清理] 原来这里有 parallel/device_indices/n_workers 三个
        # 参数，函数体内从未读取——窗口管理器（IBSWindowManagerDualLambda）
        # 不接受任何 worker/device/parallel 参数，全部是死配置。已确认三个
        # 调用点（今 17947/18055/18851 一带，"decharging"/"vanishing"/
        # "vanishing_rescue"）都没有显式传过这三个名字，删除不影响任何调用。
        # 未来任何调用方仍手滑传了这几个名字，会落进下面的 **kwargs（不会
        # TypeError），只是继续被忽略——跟删除前的实际行为完全一致。
        decharge_method: str = "pme",
        shadow_bridge_lambdas: Optional[List[float]] = None,
        shadow_bridge_n_steps: int = 200000,
        shadow_bridge_exchange_interval: int = 1000,
        production_step_overrides: Optional[Dict[int, int]] = None,
        frozen_validation_step_overrides: Optional[Dict[int, int]] = None,
        frozen_validation_is_final_rung: Optional[Dict[int, bool]] = None,
        provisional_production_windows: Optional[List[int]] = None,
        pilot_lambdas: Optional[List[float]] = None,
        pilot_mean_dU_dlambda: Optional[List[float]] = None,
        pilot_std_dU_dlambda: Optional[List[float]] = None,
        pilot_n_dU_dlambda_samples: Optional[List[int]] = None,
        allow_partial_vanishing_rescue: bool = False,
        stage_output_dir_override: Optional[str] = None,
        checkpoint_dir_override: Optional[str] = None,
        # 🔑 [2026-09-10] 逐窗口 f_k 热启动种子，透传给 run_all_windows。默认 None
        # 时行为逐字不变；用于"拿上一段生产帧重解出的 f_k 起跑下一段"。
        initial_f_k_by_window: Optional[Dict[int, Any]] = None,
        # [2026-09-25] stage2 轮次控制器：逐窗固定 f_k（跳过 LEARN/VALIDATE）、段种子标签、burn-in 步数。
        fixed_f_k_by_window: Optional[Dict[int, Any]] = None,
        segment_seed_tag: Optional[str] = None,
        fixed_f_k_burn_in_steps: int = 25000,
        # [2026-10-02] stage2 接力：逐窗起跑坐标 + 是否落盘窗口末态（见 run_all_windows）。
        window_start_positions: Optional[Dict[int, Any]] = None,
        save_window_final_state: bool = False,
        # [2026-10-21] 在线 IBS 对照臂：{window_idx: {"update_every_frames": int}}，透传给 run_all_windows。
        online_ibs_by_window: Optional[Dict[int, Dict[str, Any]]] = None,
        only_window_indices: Optional[List[int]] = None,
        # 🔑 [路径演化] 调用方保证这份 window_ranges 是权威的（保前缀插点的产物，
        # 与全局分窗器重算的结果必然不同）。默认 False 时逐字保持原有严格判据。
        authoritative_window_ranges: bool = False,
        remd_max_resident_contexts: Optional[int] = None,
        # 🔑 [2026-08-28] 只对 vanishing 有意义。这两个必须跟真正生成
        # window_ranges 时用的值一致，否则本方法内部那次「重算并比对」会
        # 拿默认 4/6 去对一份用别的 min/max 生成的分窗，误判成布局不合法。
        # None 时透传 vanishing_subdomain_ranges_from_lambdas 自己的默认值。
        vanishing_min_states_per_window: Optional[int] = None,
        vanishing_max_states_per_window: Optional[int] = None,
        vanishing_last_window_max_states: Optional[int] = None,
        **kwargs,
    ) -> Dict:
        """
        执行单个双λ阶段 (去电荷 或 去VDW)
        职责：路由采样 -> 获取结果

        pilot_lambdas/pilot_mean_dU_dlambda: [IBS_BIAS_PROTOCOL_VERSION=20]
            可选的 Stage 2 pilot 探针真实测出的 λ 网格与对应的平均梯度
            （mean_dU_dlambda_kJ_mol，不是用于摆 λ 点密度的方差代理
            metric_g），透传给 IBSWindowManagerDualLambda 供
            run_all_windows 给每个全新（非 resume）窗口的 f_k 做 TI 热启动，
            而不是从 0.0 冷启动。只有 vanishing/vdw 阶段有意义；decharging
            传 None 即可（走 REMD/PME-MBAR，不消费这两个参数）。

        pilot_std_dU_dlambda/pilot_n_dU_dlambda_samples: [窗口预热状态机重构
            Stage 0] 与上面两个参数同源、同长度的精度字段
            （std_dU_dlambda_kJ_mol/n_derivative_samples，`_sample_scalar_metric`
            早就算出来了，只是之前没被提取）。单独只做 TI 热启动（warm-start）
            用不上这两个字段；未来 pilot-first 快速路径判断某个 pilot 种子
            精度够不够、能否当冻结候选时才需要（见
            `abfe_preoptimizer.pilot_ti_seed_trust_diagnostics`）。旧 preopt
            cache 没有这两个字段时传 None，等价于"精度未知，按不可信处理"，
            不影响现有的 warm-start 行为。

        production_step_overrides: 可选的 {window_idx: 该窗口实际生产步数} 覆盖表，
            透传给 ibs_engine.py::run_all_windows（仅 vdw/"vanishing" 阶段的
            manager.run_all_windows 调用会用到；decharging 走 REMD/PME-MBAR 分支，
            不消费这个参数）。供 _run_stage_with_overlap_autorepair 的
            production ESS sampling-repair 分支使用，真正延长某个窗口的采样，
            而不是删旧样本后用同样步数重采一次。

        frozen_validation_step_overrides: 可选的 {window_idx: 该窗口冻结验证的
            累计目标预算步数} 覆盖表 [IBS_BIAS_PROTOCOL_VERSION=12]，透传给
            ibs_engine.py::run_all_windows。fixed-H overlap 全通过、MBAR 校准
            探针也已达标，但冻结验证没能在默认的 mbar_calibration_reserved_steps
            内通过覆盖门时使用；供 _run_stage_with_overlap_autorepair 的
            calibration_pending_validation 分支使用，按 50k→150k→300k 阶梯延长，
            resume 时跳过 SGD 和 fixed-H 探针/重新校准，只续验累计预算里还没跑
            完的差值（ibs_engine.py 内部按 frozen_validation_cumulative_steps
            记账，不会把这个字段当成"这次要新跑多少步"）。

        provisional_production_windows: 透传给 run_all_windows —— 被显式授权在
            冻结验证撞批次上限（无结论）时进**一块**临时生产的窗口。详见
            `ibs_engine.run_all_windows` 的同名形参说明。
        frozen_validation_is_final_rung: 可选的 {window_idx: 这次是否已经是
            冻结验证阶梯的最后一档} 表，透传给 ibs_engine.py::run_all_windows。
            标记为 True 后如果仍未通过独立验证，该窗口会被直接判定为终态失败
            （bias_status="calibrated_validation_failed"，raise
            IBSFrozenCalibrationValidationError(terminal=True)），不再落盘为
            "calibrated_pending_validation"、不再暗示还能自动继续延长。

        decharge_method 只影响 stage_name == "decharging"：
          - "pme" (默认，原有接口/行为不变)：NonbondedForce ParameterOffset +
            传统 REMD/MBAR，保留完整 PME 长程静电。
          - "shadow_ibs" (实验性，尚未经物理验证)：改走 Shadow-Coulomb IBS，
            见 _run_shadow_ibs_decharging_leg。
        """
        self._log(f"\n{'=' * 60}")
        self._log(f"[双λ阶段] {stage_name.upper()} | λ_coul={fixed_lam_coul} | λ_vdw={fixed_lam_vdw}")
        self._log(f"{'=' * 60}")

        # 1. 确定 Lambda 路径
        if optimized_lambdas is not None:
            lambdas_var = optimized_lambdas
            self._log(f"  [OK] 使用自适应优化 Lambda 路径 ({len(lambdas_var)} 个状态)")
        else:
            lambdas_var = np.linspace(1.0, 0.0, n_states).tolist()
            self._log(f"  [WARN] 使用线性 Lambda 路径 ({n_states} 个状态)")

        n_states = len(lambdas_var)
        # 🔑 [ATT-23 / issue #142] 磁盘预检：在**烧 GPU 之前**判，不要等 DCDReporter
        # 写到一半才发现盘满 —— 那时轨迹已经截断，而截断的 DCD 还会被下次 resume
        # 当成"已存在"（`append_mode` 只看进程内的 _steps_completed）。
        # 原来全仓只有 `abfe_diagnostics` 的 doctor 只读体检里出现过 disk_usage。
        ensure_free_disk_for_stage(
            self.output_dir,
            estimate_stage_trajectory_bytes(
                n_states=n_states,
                n_steps=int(n_steps_per_window),
                # 与 REMDManager.run 的默认落盘间隔同源，别在这里另写一个数。
                save_interval=5000,
                n_atoms=self.system.getNumParticles(),
            ),
            f"Stage {stage_name}",
            log=self._log,
        )
        # 固定另一个 Lambda
        lambdas_fix = [
            fixed_lam_vdw if stage_name == "decharging" else fixed_lam_coul
        ] * n_states
        # Residual sampling is a Stage-2 VDW extension.  The charging/PME
        # stage remains on its established Hamiltonian even when the optional
        # feature is enabled for the same pipeline instance.
        residual_for_stage = bool(
            getattr(self, "residual_sampling_enabled", False)
            and stage_name in RESIDUAL_SAMPLING_STAGES
        )

        if stage_name == "decharging" and decharge_method == "shadow_ibs":
            return self._run_shadow_ibs_decharging_leg(
                lambdas_shadow_coul=lambdas_var,
                n_steps_per_window=n_steps_per_window,
                steps_per_update=steps_per_update,
                resume=resume,
                boresch_params=boresch_params,
                window_ranges=window_ranges,
                enable_gradual_warmup=enable_gradual_warmup,
                warmup_steps=warmup_steps,
                shadow_bridge_lambdas=shadow_bridge_lambdas or [0.0, 0.5, 1.0],
                shadow_bridge_n_steps=shadow_bridge_n_steps,
                shadow_bridge_exchange_interval=shadow_bridge_exchange_interval,
                run_kwargs=kwargs,
            )

        if stage_name == "decharging":
            self._log(
                "  [WARN] Coulomb 去电荷阶段已禁用 IBS-CustomNonbondedForce；"
                "改用 NonbondedForce ParameterOffset 路径以保留 PME 长程静电。"
            )
            stage_output_dir = os.path.join(self.output_dir, stage_name)
            os.makedirs(stage_output_dir, exist_ok=True)
            lambdas_coul = lambdas_var
            lambdas_vdw = lambdas_fix
            temp_k = self.temperature.value_in_unit(unit.kelvin)
            traj_files = _expected_remd_traj_files(stage_output_dir, stage_name, len(lambdas_coul))
            u_kn_path = os.path.join(stage_output_dir, f"{stage_name}_pme_u_kn.npy")
            n_k_path = u_kn_path + ".n_k.npy"
            # 🔑 [2026-09-30] 去电荷 REMD 原来只有 5000 步轻预热就开始生产、全部帧
            # 进 MBAR；HSP90 ligand-3 实测前 ~125 ps 均值偏高 ~5 kJ、rep 间散布最大。
            # 设了就先跑这么多步平衡（同一套副本与交换，不落盘进分析），再生产。
            _s1_equil_steps = int(kwargs.get("stage1_remd_equilibration_steps", 0) or 0)
            sampling_fingerprint = _remd_sampling_fingerprint(
                stage_name=stage_name,
                system=self.system,
                topology=self.topology,
                ligand_indices=self.ligand_indices,
                lambdas_coul=lambdas_coul,
                lambdas_vdw=lambdas_vdw,
                temperature_K=temp_k,
                n_steps=n_steps_per_window,
                exchange_interval=max(1, int(steps_per_update)),
                boresch_params=boresch_params,
                potential_type=potential_type,
                platform_name=self.platform_name,
                coion_identity=getattr(self, "_coion_runtime_identity", None),
                max_resident_contexts=remd_max_resident_contexts,
                # [P1-18] decharging 与 single/2D/traditional 分支共用同一份
                # seed 派生入口（见下方 REMDManager 的 random_seed/seed_ledger），
                # 其身份必须进 sampling fingerprint：repeat_seed 一变，旧
                # DCD/u_kn 缓存立即失效。
                seed_contract=self.seed_contract_identity(),
                equilibration_steps=_s1_equil_steps,
            )
            expected_frames = max(1, _expected_remd_frame_count(n_steps_per_window))
            sampling_cache_ok = bool(
                resume
                and _remd_sampling_metadata_matches(
                    stage_output_dir, stage_name, sampling_fingerprint
                )
                and _all_remd_trajs_valid(
                    stage_output_dir,
                    stage_name,
                    len(lambdas_coul),
                    min_frames=expected_frames,
                )
            )
            if resume and os.path.exists(u_kn_path) and _is_pme_u_kn_cache_compatible(
                stage_output_dir,
                stage_name,
                n_states,
                lambdas_coul,
                lambdas_vdw,
                temp_k,
                self.system,
                self.topology,
                self.ligand_indices,
                boresch_params,
                coion_identity=getattr(self, "_coion_runtime_identity", None),
            ) and sampling_cache_ok:
                self._log("  检测到已有 PME u_kn，跳过 REMD 采样与重算，直接求解 MBAR")
                u_kn = np.load(u_kn_path)
                analyzer = TraditionalMBARAnalyzer(temperature=temp_k)
                if not os.path.exists(n_k_path):
                    raise RuntimeError(f"PME u_kn 缓存缺少样本数 sidecar: {n_k_path}")
                analyzer._last_n_k = np.load(n_k_path)
                res = analyzer.solve(u_kn, **_CHARGING_ESTIMATOR_KWARGS(lambdas_coul))
                return {
                    "stage": stage_name,
                    "total_delta_G": float(res.get("delta_G", 0.0)),
                    "total_error": float(res.get("error", 0.0)),
                    "method": res.get("method", "PME-REMD-MBAR"),
                    "primary_estimator": res.get("primary_estimator"),
                    "estimator_analysis_protocol_version": res.get(
                        "estimator_analysis_protocol_version"
                    ),
                    "estimator_policy_fingerprint": res.get("estimator_policy_fingerprint"),
                    "crosschecks": res.get("crosschecks"),
                    "ti_gate": res.get("ti_gate"),
                    "charging_frame_selection": res.get("charging_frame_selection"),
                    "sigma_policy": res.get("sigma_policy"),
                    "sigma_suspect_underestimated": res.get(
                        "sigma_suspect_underestimated"
                    ),
                    "sigma_suspect_underestimated_reason": res.get(
                        "sigma_suspect_underestimated_reason"
                    ),
                    "n_states": int(n_states),
                    "lambda_endpoint_diagnostics": _stage_lambda_endpoint_diagnostics(
                        stage_name, lambdas_coul, lambdas_vdw
                    ),
                    # 🔑 [2026-09-15] 这是一个 **stage 结果**，要过
                    # `_assert_stage_result_sane` ⟹ 必须说新契约。
                    # REMD 按构造覆盖全部 λ 态，硬不变量只剩"数值有限"这一条，
                    # 由下面 `_pme_stage_status_fields` 判。
                    # 求解器的 `converged`（min_overlap 阈值）降级为报告，
                    # 原样留在 `min_overlap` / `min_overlap_threshold` 里。
                    **_pme_stage_status_fields(res),
                    "min_overlap": res.get("min_overlap"),
                    "min_overlap_threshold": (
                        res.get("diagnostics", {}).get("min_overlap_threshold")
                    ),
                    "diagnostics": res.get("diagnostics", {}),
                }
            elif resume and os.path.exists(u_kn_path):
                if _is_pme_u_kn_cache_compatible(
                    stage_output_dir,
                    stage_name,
                    n_states,
                    lambdas_coul,
                    lambdas_vdw,
                    temp_k,
                    self.system,
                    self.topology,
                    self.ligand_indices,
                    boresch_params,
                    coion_identity=getattr(self, "_coion_runtime_identity", None),
                ) and not sampling_cache_ok:
                    self._log(
                        "  [WARN] PME u_kn 虽匹配当前 Hamiltonian，但 REMD sampling "
                        "fingerprint 缺失/不匹配；拒绝跳过 REMD，重新采样并重算。"
                    )
                else:
                    self._log("  检测到旧版 PME u_kn 缓存，但模型版本不兼容；保留轨迹并重新执行离线 MBAR 重算。")

            if sampling_cache_ok:
                self._log("  检测到完整 REMD DCD，视为采样已完成，跳过 REMD 继续离线 MBAR")
            else:
                if resume and _all_remd_trajs_valid(
                    stage_output_dir,
                    stage_name,
                    len(lambdas_coul),
                    min_frames=expected_frames,
                ):
                    self._log(
                        "  [WARN] REMD DCD 虽完整，但 sampling fingerprint 缺失或不匹配；"
                        "拒绝用新 Hamiltonian 重算旧采样分布，重新执行 REMD"
                    )
                remd = REMDManager(
                    system_template=self.system,
                    topology=self.topology,
                    positions=self.positions,
                    box_vectors=self.box_vectors,
                    ligand_indices=self.ligand_indices,
                    lambdas_coul=lambdas_coul,
                    lambdas_vdw=lambdas_vdw,
                    temperature=temp_k,
                    platform_name=self.platform_name,
                    output_dir=stage_output_dir,
                    boresch_params=boresch_params,
                    max_resident_contexts=remd_max_resident_contexts,
                    # [MEM-00c] 所有 replica 共用同一份冻结身份。
                    co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
                    # 🔑 [P1-18] decharging 分支此前没有接入 repeat-seed
                    # contract：随机源未登记、provenance 里的 seed ledger 证明
                    # 不了这段采样真的消费了它，改 repeat_seed 还可能复用旧
                    # DCD。与 single/2D（"charging", label, "exchange",
                    # "numpy"）和 traditional（"charging", stage_name,
                    # "exchange", "numpy"）两个已接线分支用同一推导约定。
                    random_seed=self._seed_for(
                        "charging", stage_name, "exchange", "numpy"
                    ),
                    seed_ledger=self.seed_ledger,
                    seed_stage=stage_name,
                    seed_leg=self.leg_name,
                )
                if _s1_equil_steps > 0:
                    self._log(
                        f"  [stage1 平衡段] REMD 先跑 {_s1_equil_steps} 步平衡（不进 MBAR），再开始生产"
                    )
                    remd.run(
                        n_steps=_s1_equil_steps,
                        exchange_interval=max(1, int(steps_per_update)),
                        stage_name=f"{stage_name}_equil",
                    )
                    remd.begin_production_stage()
                traj_files = remd.run(
                    n_steps=n_steps_per_window,
                    exchange_interval=max(1, int(steps_per_update)),
                    stage_name=stage_name,
                )
                _write_remd_sampling_metadata(
                    stage_output_dir, stage_name, sampling_fingerprint
                )

            analyzer = TraditionalMBARAnalyzer(temperature=temp_k)
            u_kn = analyzer.compute_u_kn(
                traj_files=traj_files,
                system_template=self.system,
                ligand_indices=self.ligand_indices,
                lambdas_coul=lambdas_coul,
                lambdas_vdw=lambdas_vdw,
                platform_name="CPU",
                topology=self.topology,
                reference_positions=self.positions,
                reference_box_vectors=self.box_vectors,
                boresch_params=boresch_params,
                # [MEM-00c] 重算用动力学当时冻结的粒子，不按 reference_positions 重选。
                co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
            )
            np.save(u_kn_path, u_kn)
            np.save(n_k_path, analyzer._last_n_k)
            _write_pme_u_kn_meta(
                stage_output_dir,
                stage_name,
                n_states,
                lambdas_coul,
                lambdas_vdw,
                temp_k,
                self.system,
                self.topology,
                self.ligand_indices,
                boresch_params,
                coion_identity=getattr(self, "_coion_runtime_identity", None),
            )
            res = analyzer.solve(u_kn, **_CHARGING_ESTIMATOR_KWARGS(lambdas_coul))
            return {
                "stage": stage_name,
                "total_delta_G": float(res.get("delta_G", 0.0)),
                "total_error": float(res.get("error", 0.0)),
                "method": res.get("method", "PME-REMD-MBAR"),
                "primary_estimator": res.get("primary_estimator"),
                "estimator_analysis_protocol_version": res.get(
                    "estimator_analysis_protocol_version"
                ),
                "estimator_policy_fingerprint": res.get("estimator_policy_fingerprint"),
                "crosschecks": res.get("crosschecks"),
                "ti_gate": res.get("ti_gate"),
                "charging_frame_selection": res.get("charging_frame_selection"),
                "sigma_policy": res.get("sigma_policy"),
                "sigma_suspect_underestimated": res.get(
                    "sigma_suspect_underestimated"
                ),
                "sigma_suspect_underestimated_reason": res.get(
                    "sigma_suspect_underestimated_reason"
                ),
                "n_states": int(n_states),
                "lambda_endpoint_diagnostics": _stage_lambda_endpoint_diagnostics(
                    stage_name, lambdas_coul, lambdas_vdw
                ),
                # [2026-09-15] 同上：stage 结果说新契约，`converged` 降级为报告。
                **_pme_stage_status_fields(res),
                "min_overlap": res.get("min_overlap"),
                "min_overlap_threshold": (
                    res.get("diagnostics", {}).get("min_overlap_threshold")
                ),
                "diagnostics": res.get("diagnostics", {}),
            }

        # 2. 划分 IBS ensembles
        # Vanishing preserves every immutable human anchor while the Fisher
        # probe may insert additional states. Neighbors share one endpoint.
        if stage_name == "vanishing" and not allow_partial_vanishing_rescue:
            # 🔑 [2026-08-28] 缺 n_states 时默认校验 VANISHING_FINAL_STATE_COUNT
            # (23)；这个函数自己的 n_states 形参在调用方(run_full_pipeline 里的
            # _run_stage2_once)已经正确传成 len(optimized_lambdas_2)，final_state_count
            # 配置成非 23 时直接复用它，不重新猜。
            validate_vanishing_lambda_path_invariants(lambdas_var, n_states=n_states)
            _stage_range_kwargs = {}
            if vanishing_min_states_per_window is not None:
                _stage_range_kwargs["min_states_per_window"] = int(
                    vanishing_min_states_per_window
                )
            if vanishing_max_states_per_window is not None:
                _stage_range_kwargs["max_states_per_window"] = int(
                    vanishing_max_states_per_window
                )
            # ⚠️ [2026-09-19] 末窗上界**不进这个字典**。这个字典会被 `**` splat 进
            # `vanishing_subdomain_ranges_from_lambdas`，而那个函数（等边数贪心）
            # 没有这个形参 —— 只有 `partition_windows_by_metric_integral` 有。
            # 塞进来的后果是 stage 2 入口处 TypeError（09-19 真机 9/9 全崩）。
            # 它只被下面那道权威布局门用，按形参直接读，别再借这个字典搭车。
            expected_subdomain_ranges = vanishing_subdomain_ranges_from_lambdas(
                lambdas_var,
                first_ensemble_target_intervals=VANISHING_FIRST_ENSEMBLE_TARGET_INTERVALS,
                **_stage_range_kwargs,
            )
            normalized_ranges = [
                tuple(int(x) for x in r) for r in (window_ranges or [])
            ]
            if authoritative_window_ranges and normalized_ranges:
                # 🔑 [路径演化] 调用方显式声明这份布局是权威的（失败窗口插 λ 之后，
                # 前缀窗口被**刻意固定**，因此必然与全局分窗器重算的结果不同）。
                #
                # 这道门原本是"重算一份 → 要求逐字相等 → 再用重算的覆盖调用方"，
                # 于是保前缀的布局根本没机会存活。但它注释里要防的是**结构性**问题：
                # 共享两个节点、重复一条 λ interval 的 legacy overlap=2 / 滑动窗口。
                # 那由 validate_single_shared_boundary_ranges 直接查，比"跟分窗器
                # 算得一样"更贴题——后者会顺带禁掉一切合法的非默认布局。
                validate_single_shared_boundary_ranges(
                    normalized_ranges, len(lambdas_var)
                )
                # 配置没给时用**两个分窗器的并集**上界，不用其中一个的默认 —— 见
                # `partitioner_default_state_bounds`（自产自拒）。
                _dlo, _dhi = partitioner_default_state_bounds()
                _lo = int(_stage_range_kwargs.get("min_states_per_window", _dlo))
                _hi = int(_stage_range_kwargs.get("max_states_per_window", _dhi))
                # 🔑🔑🔑 [2026-09-18 真机] **末窗在这里不再豁免 `_hi`。**
                #
                # 先前是 `_tail_cap = 2*_hi − 1`（2026-09-12 加的），理由是「末窗是
                # 溢出槽、天然更大」。那句话对**路径版本层**成立，对**执行层**不成立
                # —— 两个上界是两个数，被写成了同一个：
                #   · `2*_hi − 1` = **可拆上限**：插 λ 时末窗允许涨到这里，因为它
                #     之后**必须**被拆回去（`_legalize_tail_window` 的 docstring
                #     原话：「stage 的权威 window_ranges 校验对所有窗口一律要求
                #     [lo, hi]，所以跑之前必须合法化」）；
                #   · `_hi` = **可跑上限**：真正拿去 `run_all_windows` 的布局。
                # 而「跑之前必须 ≤ hi」这条**只活在 `_legalize_tail_window` 里**，
                # 那个函数全仓只有两个调用点，都在 `_run_stage2_autonomous` 中 ——
                # `_run_stage2_with_path_evolution` 排在自治循环**之前**
                # （`:18196` vs `:18253`），它插完 λ 只是 `current_r = new_r` 然后
                # `continue` 回到 `run_once`，中间没有任何合法化。
                # ⟹ 这道门是那条路径上**唯一**的执行层校验，而它自己在放行。
                #
                # 真机（abfe-ibs-a5 逐行核过）：`stage2_window_max_states=6`，
                # 窗口 5 索引 `[17:24]`、**状态数 7**，`cache n_states=4` ——
                # 4 态窗口被 path evolution 喂到 7 态后直接开预热+生产，
                # f_k 已冻结、`max|F|` 安全检查全过，**一路无声跑到底**。
                # K=7 ≤ 2*6−1=11 ⟹ 这道门当时判它合法。
                #
                # ⚠️ 溢出槽语义**没有被削弱**：插点侧的 fail-closed 上限仍然是
                # `2*hi−1`（`insert_lambda_in_failed_ibs_window`），末窗照旧吸收
                # 溢出。变的只有一件事：**溢出中间态不许被拿去跑**，必须先合法化。
                # 配套改动在 `:11906`（path evolution 插完立刻合法化）——
                # 少一处都不行：只收紧这里，是把静默跑错换成必崩。
                # ⚠️ **不要拿 `stage2_window_max_states` 的值当修复手段。** 它在
                # `_PREOPT_DERIVED_PATH_KEYS` 里，改它作废全部窗口缓存；而且
                # 09-17 才从 8 改到 5，理由是死区算术，不是调参。
                _split_cap = 2 * _hi - 1
                # 🔑🔑🔑 [2026-09-18 第二轮] **两个上界，不是一个，也不是 `2*hi−1`。**
                #
                # 今天早些时候这里被收成「**所有**窗口一律 `[lo, hi]`」。那修掉了
                # 真正的洞（末窗带着溢出**无声跑完**），但对末窗过严了：末窗是
                # **溢出槽**（model B 插 λ 时非末窗 ranges 逐字冻结、多出来的态一律
                # 落到它身上），一律按 `hi` 判等于它一超就得拆，当不成槽。
                #
                # 正确的形状是两个数：
                #   · 非末窗 `_hi`      —— 要跑的窗口的上界（配置 5）；
                #   · 末窗   `_tail_hi` —— 溢出容量（配置 8）。
                # 先前它们共用一个 `hi`，所以「给末窗留空间」只能靠把 `hi` 抬高，
                # 而那把**每个非末窗**一起抬了上去 —— 真机 45 个 run 的布局里
                # `[4,8,8,4]` / `[4,7,7,5,4]` / `[4,7,7,7,4]` 就是这么来的
                # （`metric_integral` 目标 + hi=8），那些窗口并不需要溢出空间。
                #
                # `_tail_hi` 的上界是**推出来的**：末窗拆成两个共享一个边界态的子窗
                # 时 `p+q−1=K`，两个都要 ≤ `hi` ⟹ 可拆的最大 K 是 `2*hi−1`。
                # 「长到 `_tail_hi`、超了就拆」于是要求 `_tail_hi + 1 ≤ 2*hi−1`，
                # 即 **`_tail_hi ≤ 2*hi − 2`**。hi=5 ⟹ 8，而 9 正好拆成 5+5。
                # 不给这个键时 `_tail_hi = _hi`（逐位保持今天早些时候那版行为）。
                # ⚠️ 仍然**不是** `2*hi−1`：那是"可拆上限"，是插点侧的 fail-closed
                # 边界，不是"可以照跑的上限"。两者差 1，而那 1 正是「必须先拆」。
                _tail_hi = tail_window_max_states(
                    _lo, _hi, vanishing_last_window_max_states)
                _last_i = len(normalized_ranges) - 1
                _bad = [
                    (a, b) for i, (a, b) in enumerate(normalized_ranges)
                    if not (_lo <= b - a <= (_tail_hi if i == _last_i else _hi))
                ]
                if _bad:
                    # 存量布局的迁移代价写进报错：末窗 K ∈ (hi, 2hi−1] 是**插 λ 的
                    # 溢出中间态**，跑一次合法化拆开就行，**不需要重跑**。
                    _tail_mid = [
                        (a, b) for (a, b) in _bad
                        if (a, b) == normalized_ranges[-1]
                        and _tail_hi < b - a <= _split_cap
                    ]
                    raise RuntimeError(
                        f"权威 window_ranges 含越界窗口 {_bad}；非末窗态数必须落在 "
                        f"[{_lo}, {_hi}]，末窗（溢出槽）到 [{_lo}, {_tail_hi}]"
                        f"（两端各有一个与邻窗共享的边界态，内部只剩 K-2 个自由态，"
                        f"K<{_lo} 压不平占据）。"
                        + (
                            f" ⚠️ 末窗 {_tail_mid} 落在 ({_tail_hi}, {_split_cap}] —— 这是插 λ 的"
                            "**溢出中间态**，不是坏数据：末窗是溢出槽，插点允许它先涨到"
                            f"可拆上限 {_split_cap}，但**跑之前必须拆回 [{_lo}, {_tail_hi}]**。"
                            "处置是跑一次末窗合法化（`_legalize_tail_window`，"
                            f"{_tail_mid[0][1] - _tail_mid[0][0]} → 两个共享边界态的子窗），"
                            "**已采的帧一帧都不作废、不需要重跑**。"
                            "这个中间态之所以会留在盘上，是因为 2026-09-18 之前这道门"
                            f"对末窗放宽到 {_split_cap}、把它放跑了。"
                            if _tail_mid else ""
                        )
                    )
                window_ranges = normalized_ranges
            else:
                if normalized_ranges != expected_subdomain_ranges:
                    raise RuntimeError(
                        "vanishing v12 只接受热力学坐标上的 few-state IBS 子区间："
                        f"expected={expected_subdomain_ranges}, got={normalized_ranges}. "
                        "禁止共享两个节点（从而重复一条 λ interval）的 legacy overlap=2 "
                        "或滑动窗口布局。"
                    )
                validate_single_shared_boundary_ranges(
                    expected_subdomain_ranges, len(lambdas_var)
                )
                window_ranges = expected_subdomain_ranges
        if window_ranges is not None:
            covered = sorted({idx for s, e in window_ranges for idx in range(s, e)})
            if not allow_partial_vanishing_rescue and covered != list(range(n_states)):
                raise RuntimeError(
                    f"显式传入的 window_ranges 覆盖范围与 n_states={n_states} 不匹配"
                    f"（覆盖 {covered[:3]}...{covered[-3:] if covered else []}，"
                    f"共 {len(covered)} 个索引），拒绝使用可能导致漏采样/越界的窗口划分。"
                )
            _edge_ranges = [(int(s), int(e) - 1) for s, e in window_ranges]
            _shared_boundary_nodes = [
                int(window_ranges[i][0])
                for i in range(1, len(window_ranges))
                if int(window_ranges[i - 1][1]) - 1 == int(window_ranges[i][0])
            ]
            self._log(
                f"  {len(window_ranges)} 个 IBS ensemble："
                f"λ 节点范围（半开）={window_ranges}；"
                f"λ interval 分区（半开、互不重复）={_edge_ranges}；"
                f"复用的共同边界节点={_shared_boundary_nodes}"
            )
        else:
            pts_per_window, overlap = 6, 2
            window_ranges = generate_overlapping_windows(
                n_states=n_states,
                n_windows=kwargs.get("n_windows", None),
                pts_per_window=pts_per_window,
                overlap=overlap
            )
            self._log(f"  自动划分 {len(window_ranges)} 个 IBS 窗口")

        # 3. 初始化 Manager
        stage_output_dir = (
            str(stage_output_dir_override)
            if stage_output_dir_override is not None
            else os.path.join(self.output_dir, stage_name)
        )
        os.makedirs(stage_output_dir, exist_ok=True)
        
        stage_type = "coul" if stage_name == "decharging" else "vdw"
        
        alchemical_params = _resolve_alchemical_params(
            potential_type, dexp_params, self.ligand_indices
        )

        # [Stage2 charge-transfer handoff，2026-08-11] charging（decharging
        # 分支）与 vanishing 是两次独立调用，各自从同一份原始 `self.system`
        # 重新出发（charging 内部的 REMD/MBAR 用的 System 是它自己临时建的，
        # 不会存活下来给这里复用——见 Atenolol-rank11/STAGE2_CHARGE_TRANSFER_HANDOFF_PROPOSAL.md
        # §0/§1）。带净电的 charge-transfer 配体如果直接把 `self.system`
        # （配体仍是满电）传给 `build_ibs_dual_system`，会被它自己的静态电
        # 中性防御拒绝——vanishing 阶段全程 λ_coul≡0，物理上配体本该在这个
        # 阶段全程是 0 电荷、co-ion 全程满电。这里独立建一份 charging 配置
        # （只用来烘焙这一个端点，不做任何采样），再把它烘焙成没有活
        # GlobalParameter 的静态 System，喂给下面的 `IBSWindowManagerDualLambda`
        # ——不改 `build_ibs_dual_system`/`create_ligand_internal_force` 本身。
        #
        # 中性配体（`self.charge_treatment` 不是 charge-transfer，当前唯一
        # 生产路径）完全走原来的分支：`vanishing_system_template = self.system`，
        # 逐位不变。
        vanishing_system_template = self.system
        if stage_name == "vanishing" and self._charge_transfer_vanishing_handoff_active():
            _charging_snapshot = ensure_owned_system(
                XmlSerializer.clone(self.system)
            )
            configure_pme_ligand_charge_offsets(
                _charging_snapshot,
                self.ligand_indices,
                lambda_name="lambda_coul",
                allow_charged_ligand=True,
                topology=self.topology,
                positions=self.positions,
                box_vectors=self.box_vectors,
                co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
            )
            vanishing_system_template = bake_global_parameter_into_fixed_nonbonded_force(
                _charging_snapshot, "lambda_coul", 0.0
            )
            self._log(
                "  [Stage2 handoff] charge-transfer 配体：vanishing 输入已"
                "固化为 charging λ_coul=0 端点（配体 0 电荷、co-ion 满电，"
                f"protocol_version={CHARGE_TRANSFER_VANISHING_HANDOFF_PROTOCOL_VERSION}）。"
            )

        manager = IBSWindowManagerDualLambda(
            system_template=vanishing_system_template,
            topology=self.topology,
            perturbed_atom_indices=self.ligand_indices,
            lambdas_coul=lambdas_var if stage_name == "decharging" else lambdas_fix,
            lambdas_vdw=lambdas_fix if stage_name == "decharging" else lambdas_var,
            temperature=self.temperature,
            window_ranges=window_ranges,
            alchemical_params=alchemical_params,
            potential_type=potential_type,
            dispersion_protocol=self.dispersion_protocol,
            # [B6-FIX] 这条腿的环境：溶剂腿是 soluble ⟹ 纯水盒里那条**合法**的
            # 均匀体相尾项修正保留；膜复合物腿是 membrane ⟹ 关掉（口袋不均匀）。
            environment_type=self.environment_type,
            restraint_params=boresch_params,
            prefix=("abfe_dual_rescue" if allow_partial_vanishing_rescue else "abfe_dual"),
            platform_name=self.platform_name,
            output_dir=stage_output_dir,
            checkpoint_dir=(
                str(checkpoint_dir_override)
                if checkpoint_dir_override is not None
                else self.checkpoint_dir
            ),
            pilot_lambdas=pilot_lambdas,
            pilot_mean_dU_dlambda=pilot_mean_dU_dlambda,
            pilot_std_dU_dlambda=pilot_std_dU_dlambda,
            pilot_n_dU_dlambda_samples=pilot_n_dU_dlambda_samples,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
            seed_ledger=self.seed_ledger,
            leg_name=self.leg_name,
            residual_basis_force_factory=(
                self.residual_basis_force_factory if residual_for_stage else None
            ),
            residual_state_coefficients_factory=(
                self.residual_state_coefficients_factory
                if residual_for_stage
                else None
            ),
            residual_energy_offset_kj_mol=(
                self.residual_energy_offset_kj_mol if residual_for_stage else 0.0
            ),
            sampling_score_sha256=(
                self.sampling_score_sha256 if residual_for_stage else None
            ),
            residual_plugin_identity=(
                self.residual_plugin_identity if residual_for_stage else None
            ),
            residual_em_policy=(self.residual_em_policy if residual_for_stage else "no_residual_twin"),
            residual_feature_name=(self.residual_feature_name if residual_for_stage else "Outer-Lambda Local Residual for IBS"),
        )
        manager.stage_protocol_key = getattr(self, "_analysis_stage_protocols", {}).get(stage_name)

        # 🔑 关键：设置输出目录，确保窗口产物写进/读自本 stage 目录（`combine_results` 已不存在）
        manager.output_dir = stage_output_dir

        # 4. 运行采样
        manager.run_all_windows(
            positions=self.positions,
            box_vectors=self.box_vectors,
            n_steps_per_window=n_steps_per_window,
            steps_per_update=steps_per_update,
            stage_type=stage_type,
            resume=resume,
            enable_gradual_warmup=enable_gradual_warmup,
            warmup_steps=warmup_steps,
            min_bias_updates=kwargs.get("min_bias_updates", 12),
            max_bias_updates=kwargs.get("max_bias_updates", 50),
            required_consecutive_bias_updates=kwargs.get(
                "required_consecutive_bias_updates", 3
            ),
            # 🔑 [窗口预热状态机重构 Stage 1a] run_all_windows() 的形参已改名
            # max_bias_warmup_steps → max_bias_learning_steps（纯改名，语义/
            # 默认值不变）；这里查找用的 kwargs 键名 "max_bias_warmup_steps"
            # 保持不变——那是 abfe_config.json（及已移出本仓的 exp029_protocol.py）的外部契约，
            # 不随这次内部形参改名而变。
            max_bias_learning_steps=kwargs.get("max_bias_warmup_steps", 500000),
            production_step_overrides=production_step_overrides,
            frozen_validation_step_overrides=frozen_validation_step_overrides,
            frozen_validation_is_final_rung=frozen_validation_is_final_rung,
            provisional_production_windows=provisional_production_windows,
            # 🔑 [2026-09-22] **debug 路线专用**：复现模式下"预热在预算内从未收敛"
            # 不再打死整条流水线，改走临时生产（记账与撞验证上限那条完全一样）。
            # 标准生产路线不置位 ⟹ 行为逐字不变。
            debug_provisional_on_warmup_failure=bool(
                kwargs.get("stage2_frozen_layout", False)
            ),
            repro_fk_tilt_sign=kwargs.get("repro_fk_tilt_sign"),
            initial_f_k_by_window=initial_f_k_by_window,
            fixed_f_k_by_window=fixed_f_k_by_window,
            fixed_f_k_burn_in_steps=int(fixed_f_k_burn_in_steps),
            # [2026-09-26] 10 ps 一块：块长 = 总长时只有 1 块，看不出漂移（LCR 真机实测）。
            fixed_f_k_burn_in_block_steps=5000,
            segment_seed_tag=segment_seed_tag,
            window_start_positions=window_start_positions,
            save_window_final_state=bool(save_window_final_state),
            **({"online_ibs_by_window": online_ibs_by_window} if online_ibs_by_window else {}),
            # 🔑 [2026-09-11 实验开关，默认 False] 见 ibs_engine 里的参数注释。
            accept_recalibrated_f_k_without_gate=bool(
                kwargs.get("stage2_accept_recalibrated_f_k_without_gate", False)
            ),
            only_window_indices=only_window_indices,
            # 🔑 [non_mutating_v1] 显式声明非变异策略：预热完成一次足额 fixed-f
            # attempt 后即锁定 f_k 进入独立生产；不跑 fixed-H 探针、不就地重校准。
            # 最终可用性由生产后的 overlap/ESS/去相关样本/不确定度硬门判断。
            repair_policy="non_mutating_v1",
            lse_log_residual_tolerance=kwargs.get(
                "ibs_lse_log_residual_tolerance", 0.5
            ),
            # 🔑 之前 enable_early_stop 在这里是纯空转——_run_dual_lambda_stage
            # 接受这个参数，但从未转发给 run_all_windows，run_all_windows 也
            # 从未定义对应参数，打开这个开关不会有任何效果。现在真正接入；
            # 默认仍是 False，且阈值尚未做离线轨迹回放校准（见
            # ibs_engine.py::EARLY_STOP_PROTOCOL_VERSION 定义处），不要在生产
            # 配置里显式打开它。
            enable_early_stop=enable_early_stop,
            early_stop_min_steps=kwargs.get("early_stop_min_steps", 100000),
            early_stop_check_interval_steps=kwargs.get("early_stop_check_interval_steps", 20000),
            early_stop_required_consecutive_passes=kwargs.get(
                "early_stop_required_consecutive_passes", 3
            ),
            early_stop_min_ess_ratio=kwargs.get("early_stop_min_ess_ratio", 0.05),
            early_stop_min_absolute_ess=kwargs.get("early_stop_min_absolute_ess", 50.0),
            early_stop_min_decorrelated_samples=kwargs.get("early_stop_min_decorrelated_samples", 20),
            early_stop_max_delta_g_drift_kJ_mol=kwargs.get("early_stop_max_delta_g_drift_kJ_mol", 0.5),
            early_stop_max_uncertainty_kJ_mol=kwargs.get("early_stop_max_uncertainty_kJ_mol", 1.0),
        )


        # ✅【替换旧分析逻辑】直接调用 TMBAR 全局求解器
        # ✅ 动态计算 kT，避免 self.kt 未初始化报错
        kt_val = (unit.MOLAR_GAS_CONSTANT_R * self.temperature).value_in_unit(unit.kilojoule_per_mole)
        
        # ------------------------------------------------------------------
        # [INDEPENDENT_ENDPOINT_PROTOCOL_VERSION=1] λ_vdw→0 那一段改由独立固定-λ
        # 轨迹求解，不再由 IBS 窗口重加权得到。见
        # docs/archive/STAGE2_ROOT_CAUSE_2026-08-28.md §3.3：那条窗口轨迹里配体（哪怕软核）
        # 几乎总占着体积，"水填满空腔"的构型概率≈0，重加权造不出没采到的构型。
        # 末窗口的 IBS 采样**照常跑**（数据留在盘上作为对照证据），只是不参与
        # 最终拼接——两条路线对同一段 λ 给出的数字可以直接对比。
        # ------------------------------------------------------------------
        # 🔑 [P0，2026-08-30] 这里曾经挂在 kwargs.get(
        # "stage2_independent_endpoint_states", False) 上，而**整个仓库没有任何地方
        # 传这个参数**——两条腿都没传，_run_stage2_once 也没传。也就是说这条根治
        # 路径写完之后从未在生产里执行过一次，正式 vanishing 阶段一直还在跑旧的
        # IBS + WCA 单轨迹重加权。这不是"实验开关默认关"，是死代码。
        #
        # 现在改成**默认且强制**：只要是 vanishing 阶段、窗口数 >= 2，就一定走独立
        # 端点段，两条腿统一执行，不再提供关闭开关。
        # `allow_partial_vanishing_rescue` 仍然排除在外，但那条路径现在 fail-closed
        # （见下面 rescue 处的说明），不会再静默退回纯 IBS。
        # 🔑 [2026-09-01] 独立端点段（干/湿双起点装置）**默认不跑**。
        #
        # 用户决定，反复明确过：别再为它算。4W53 上它是最大的单项时间开销
        # （8 条逐态轨迹约 90 分钟，且整段**不打进度日志**，从日志上看像卡死），
        # 而它产出的判据在复合物腿上没有判别力——`count_cavity_waters` 的探针锚在
        # **配体重原子**上，λ_vdw→0 时幽灵配体与环境无 LJ、只被 Boresch 松松拴着、
        # 会漂，所以它测的是「幽灵漂到哪、那儿 0.24 nm 内有几个水」，不是空腔水合度，
        # 根本不是状态函数（v3 实测：同一 λ 上 s1|w1 转变 181 次、s1|w0 零次，
        # 同分布下单段干驻留 ≥500 帧的概率 ≈ 1e-141）。
        #
        # ⚠️ 代价必须写明：末窗口因此回到 IBS 单轨迹重加权。
        # `docs/archive/STAGE2_ROOT_CAUSE_2026-08-28.md §3.3` 在**溶剂腿**上论证过那条路径采不到
        # 「水塌进配体空腔」的构型。所以关掉它不是「那个问题不存在了」，
        # 而是「这个装置在复合物腿上解决不了它、却在持续烧时间」。
        #
        # ⚠️ [2026-09-02 归因更正] 原文在这里写「该腿实测误差 +41.87 kJ/mol」，
        # 把整个幅度记在单系综重加权头上。**错了**：见
        # `docs/archive/BUG_LOCATION_stage2_ibs_window0_shell_2026-09-01.md`（09-02 结案），
        # 该误差的 **98% 是 λ-WCA 防护壳**；壳退役后溶剂腿 stage2 从 +38.59
        # 变成 ≈ -8.3（独立参考真值 -6.58 ± 0.26，no-LRC）。
        # ⚠️ [2026-09-09 再更正] 上一版写"只对残余 1.7~4.2 kJ/mol（≈4%）负责，
        # 另一个候选是 LRC 口径"——**作废**。LRC 是掩护不是候选：口径对齐后
        # （尾项 +2.823 减在生产侧）生产 -10.898 vs 真值 -6.581 ⟹ 残差
        # **-4.318 kJ/mol，5.5σ**。拆分：生产/参考的盒体积差 2.81%（生产用 NPT
        # 预平衡末帧冻结盒 42.747，参考用建系盒 43.950）实测占 -0.86 ± 0.13（20%）；
        # 其余十一项候选逐条实测排除后，**单系综重加权是剩下 80% 的解释**。见 docs/archive/STAGE2_SOLVENT_LEG_ERROR_BUDGET.md。
        # （2026-09-24 更正：09-10 已推翻——那 −4.318 100% 是参照臂盒错了，换盒重跑残差 +0.592(0.72σ)，「20%+80%」两半都作废。）
        # 要重新启用：`stage2_independent_endpoint=True`。真正的修法是把探针锚点
        # 从配体换成蛋白腔壁参考原子，让观测量重新成为状态函数。
        _endpoint_requested = bool(kwargs.get("stage2_independent_endpoint", False))
        _independent_endpoint_enabled = bool(
            _endpoint_requested
            and stage_name == "vanishing"
            and not allow_partial_vanishing_rescue
            and window_ranges
            and len(window_ranges) >= 2
        )
        if stage_name == "vanishing" and not _independent_endpoint_enabled:
            self._log(
                "  [独立端点段] **未启用**（默认关闭）。末窗口沿用 IBS 单轨迹重加权。"
                "[WARN] 该路径在溶剂腿上被论证为采不到「水塌进配体空腔」的构型"
                "（docs/archive/STAGE2_ROOT_CAUSE_2026-08-28.md §3.3）——关闭它是"
                "「这个装置解决不了该问题且在持续烧时间」，不是「该问题已消失」。"
                "[2026-09-02] 该文档原先把 stage2 的整个误差归因于此，实测 98% 是"
                " λ-WCA 防护壳（已退役）；[2026-09-09] 壳退役后剩下的残差"
                "（-4.32 kJ/mol，5.5σ）中约 20% 是盒体积差、其余 80% 经逐项消元后归给单系综重加权，"
                "见 docs/archive/BUG_LOCATION_stage2_ibs_window0_shell_2026-09-01.md。"
                "要启用：stage2_independent_endpoint=True。"
            )
        if _endpoint_requested and stage_name == "vanishing" \
                and not _independent_endpoint_enabled \
                and not allow_partial_vanishing_rescue:
            raise RuntimeError(
                f"显式请求了独立端点段（stage2_independent_endpoint=True），但当前窗口"
                f"划分不满足前提（window_ranges={window_ranges}）：至少需要 2 个窗口，"
                "一段交给 IBS 重加权、末段交给逐态独立固定-λ 采样。"
            )
        if "stage2_independent_endpoint_states" in kwargs:
            raise RuntimeError(
                "stage2_independent_endpoint_states 已废弃，请改用 "
                "stage2_independent_endpoint（默认 False，即不跑独立端点段）。"
            )
        _endpoint_join_index = None
        if _independent_endpoint_enabled:
            _endpoint_window_index = len(window_ranges) - 1
            _endpoint_join_index = int(window_ranges[-1][0])
            self._log(
                f"  [独立端点段] λ 索引 [{_endpoint_join_index}, {n_states}) 改用"
                "逐态独立固定-λ 轨迹（无 Group-4 WCA、湿/干双起点）；"
                f"IBS 窗口 {_endpoint_window_index} 的数据保留作对照，不参与拼接。"
            )
        # 🔑 [2026-09-11] 只跑了部分窗口时（f_k 重标定的第 2 段：只重采 f_k 位移
        # 超阈值的那几个窗口），没跑的窗口在这个段目录里本来就**不该有**文件。
        # 以前这里不传 excluded_local_windows，于是段 2 的分析按"全部窗口"去要文件，
        # 撞 IBSIncompleteStageCoverageError 崩掉整个 run。那道门是对的——它要的就是
        # "显式声明覆盖范围，别让文件缺失隐式决定"——缺的是这里没声明。
        # 实例：窗口 0 去相关后只剩 6 帧被跳过重标定，段 2 只采了 [1,2,3,4]。
        _excluded_for_analysis = set()
        if _independent_endpoint_enabled:
            _excluded_for_analysis.add(int(_endpoint_window_index))
        if only_window_indices is not None:
            _only = {int(x) for x in only_window_indices}
            _not_run = set(range(len(window_ranges))) - _only
            _excluded_for_analysis |= _not_run
            if _not_run:
                self._log(
                    f"  [部分窗口段] 本段只采了窗口 {sorted(_only)}；分析显式排除"
                    f"未采的 {sorted(_not_run)}，不靠文件缺失隐式决定覆盖范围。"
                )
        window_outputs = manager.get_stage_data_for_analysis(
            stage_type=stage_type,
            excluded_local_windows=_excluded_for_analysis or None,
        )
        if not window_outputs:
            raise RuntimeError(
                f"{stage_name} 阶段未找到任何窗口能量文件，无法执行全局 TMBAR。"
                "这通常意味着窗口落盘失败或输出目录异常。"
            )

        stage_result = self._solve_stage_with_config_gates(
            window_outputs=window_outputs,
            kt=kt_val,
            stage_name=stage_name,
            run_kwargs=kwargs,
        )
        if stage_result.get("error"):
            # 🔑 [2026-09-12 真机] **窗口子集跑不产出 stage 级裁决。**
            # 调用方显式只要了几个窗口（`only_window_indices`），剩下的全被
            # `_excluded_for_analysis` 排除 —— 这种情况下"全局 TMBAR"本来就
            # 不是一个完整路径的结论，它失败**不构成致命错误**。
            #
            # 真机链条：win4 被判 HARD_INSUFFICIENT ⟹ 求解器跳过它 ⟹ 这次 run
            # 只跑了 win4 一个窗口 ⟹ 全局 TMBAR 一个可用窗口都没有 ⟹
            # `no_local_tmbAR_results` ⟹ RuntimeError 炸穿自治循环。
            # 而那个 stage 结果**根本没人用**：自治循环的 stage 裁决来自 ANALYZE
            # 的全路径合并求解，不来自补采这一次。
            #
            # 🔑🔑 [2026-09-14 真机] **窗口被跳过 ⟹ 拼不起来，是路由不是失败。**
            #
            # `window_overlap_broken` / `no_local_tmbAR_results` 的成因只有一个：
            # 某些窗口的去相关帧数不够（"有效帧数 (9) < 10，跳过"）⟹ 拼接链上
            # 缺了共享 λ 节点。按 docs/TODO.md「不许回退的约定」，
            # `SKIPPED_WINDOW` / `INSUFFICIENT_DATA` **全是路由信号**，
            # 「低支撑永远不是 FAIL，是『尚不可测』，动作是加预算」。
            # 而这里原先无条件 RuntimeError ⟹ 在自治控制器（它有分支 6b：
            # 缺窗口 → RUN_PRODUCTION 补采）接管之前就把整条管线打死。
            #
            # ⚠️ **不是把失败改成成功**：`analysis_status` 仍然是 ANALYSIS_INCOMPLETE、错误原样留在
            # `stage_solve_error_not_fatal` 里，下游 `_stage_analysis_rejection_reason` 那道
            # 门照旧拦。控制器反复补采也不会无限烧 —— 停滞保护三次之后
            # NO_FEASIBLE_ACTION 退出，带完整诊断，比一条 traceback 强。
            if str(stage_result["error"]) in STAGE_SOLVE_ROUTING_ERRORS:
                self._log(
                    f"  [{stage_name}] 全局拼接失败（{stage_result['error']}）——"
                    "成因是有窗口因去相关帧数不足被跳过，拼接链缺共享 λ 节点。"
                    "**这是路由信号不是终态**（SKIPPED_WINDOW / INSUFFICIENT_DATA）："
                    "路径不完整 ⟹ 交自治控制器补采，`converged` 保持 False。"
                )
                stage_result["stage_scope"] = "path_incomplete_windows_skipped"
                stage_result["routing_signal"] = "SKIPPED_WINDOW"
                stage_result["stage_solve_error_not_fatal"] = stage_result.pop("error")
            # 全窗口跑仍然照旧上抛 —— 那时候它是真的失败。
            elif only_window_indices is not None:
                self._log(
                    f"  [{stage_name}] 只跑了窗口 "
                    f"{sorted(int(x) for x in only_window_indices)} ⟹ "
                    f"stage 级求解不适用（{stage_result['error']}）。"
                    "**不是致命错误**：窗口子集本来就给不出完整路径的裁决，"
                    "完整裁决交全路径分析。"
                )
                stage_result["stage_scope"] = "window_subset_no_stage_verdict"
                stage_result["stage_solve_error_not_fatal"] = stage_result.pop("error")
            else:
                raise RuntimeError(
                    f"{stage_name} 阶段全局 TMBAR 失败: {stage_result['error']}"
                )
        # 🔑🔑🔑 [2026-09-14 真机事故] **窗口子集跑的结果不是 stage 裁决 —— 成功也不是。**
        #
        # 09-12 那次只给"子集求解**失败**"开了 carve-out，子集求解**成功**时结果照样
        # 一路流下去。真机 `cyclod_ligand2/rep1` 就这么出了事：
        #     stage2_vanishing.json  ΔG=-49.04  converged=True
        #     coverage_diagnostics: input/solved_window_indices = [5]
        #                           covered_lambda_indices = [17,18,…,24]
        # —— 那是**只解了末窗一个窗口**的部分和（只覆盖 λ 17 之后），却带着
        # `converged=True` 写进了 stage 缓存完成标记、`final_results` 直接采信，
        # 最终 ΔG 与同体系另一次跑差 **90 kJ/mol**（连符号都不同）。
        # 同一个 run 里 21 态全路径的中间结果是 +43.00，与对照 run 的 +44.09 只差 1.1
        # —— 所以那 90 不是重复间离散，是**部分和冒充了 ΔG**。
        #
        # 仓库铁律：**「缺窗口的和不是 ΔG，是另一个量，禁止当结果使用」**。
        # 这里不再区分成功/失败：**只要是窗口子集跑，就一律标成"非裁决"并把
        # `analysis_status` 钉成 ANALYSIS_INCOMPLETE** —— 它没有资格声称路径收敛。
        if only_window_indices is not None:
            stage_result["stage_scope"] = "window_subset_no_stage_verdict"
            stage_result["window_subset_indices"] = sorted(
                int(x) for x in only_window_indices)
            if stage_result.get("analysis_status") == ANALYSIS_COMPLETE:
                self._log(
                    f"  [{stage_name}] ⚠️ 只跑了窗口 "
                    f"{sorted(int(x) for x in only_window_indices)} 却报 "
                    f"analysis_status={ANALYSIS_COMPLETE}"
                    " ⟹ **那是部分和，不是路径裁决**。已钉成 "
                    f"{ANALYSIS_INCOMPLETE}；完整裁决只能来自全路径求解。"
                )
            # 「只跑了窗口子集」是**硬不变量**（路径不完整），不是拟合阈值。
            stage_result["analysis_status"] = ANALYSIS_INCOMPLETE
            stage_result.setdefault("analysis_incomplete_reasons", []).append(
                "window_subset_no_stage_verdict: 只求解了窗口子集 "
                f"{sorted(int(x) for x in only_window_indices)}，路径不完整 ⟹ 部分和不是 ΔG"
            )
            stage_result["subset_partial_sum_not_delta_G"] = True
        stage_result.setdefault("stage", stage_name)
        stage_result.setdefault("n_states", int(n_states))
        if _independent_endpoint_enabled:
            from ibs_engine import combine_ibs_and_independent_endpoint

            _endpoint = self._run_independent_endpoint_segment(
                lambdas_vdw_full=list(manager.lambdas_vdw),
                endpoint_join_index=_endpoint_join_index,
                potential_type=potential_type,
                dexp_params=dexp_params,
                boresch_params=boresch_params,
                stage_output_dir=stage_output_dir,
                checkpoint_dir=manager.checkpoint_dir,
                kwargs=kwargs,
            )
            if manager.stage_protocol_key is not None:
                _endpoint_analysis_artifact(
                    manager.checkpoint_dir, _endpoint,
                    stage_protocol_key=manager.stage_protocol_key,
                    lambda_path_fingerprint=self._lambda_path_fingerprint(lambdas_var, window_ranges),
                )
            _ibs_only = dict(stage_result)
            stage_result = combine_ibs_and_independent_endpoint(
                _ibs_only,
                _endpoint["solve_all"],
                _endpoint["wet_dry_gate"],
                n_states=int(n_states),
            )
            if stage_result.get("error"):
                raise RuntimeError(
                    f"{stage_name} 阶段 IBS 段与独立端点段拼接失败: "
                    f"{stage_result['error']}"
                )
            stage_result["independent_endpoint_diagnostics"] = _endpoint["diagnostics"]
            stage_result["independent_endpoint_solve_wet"] = _endpoint["solve_wet"]
            stage_result["independent_endpoint_solve_dry"] = _endpoint["solve_dry"]
            # 对照证据：同一段 λ 上 IBS 重加权给出的数字。留在结果里是刻意的——
            # 两者的差就是这次修复的量级，事后审计不必再去翻原始能量矩阵。
            stage_result["ibs_only_reference_result"] = {
                "total_delta_G": _ibs_only.get("total_delta_G"),
                "total_error": _ibs_only.get("total_error"),
                "lambdas": _ibs_only.get("lambdas"),
                "note": (
                    "只覆盖 IBS 段（末窗口已排除）的 ΔG；不是整条 λ 路径的结果。"
                ),
            }
            stage_result.setdefault("stage", stage_name)
            stage_result.setdefault("n_states", int(n_states))
        stage_result["lambda_endpoint_diagnostics"] = _stage_lambda_endpoint_diagnostics(
            stage_name,
            manager.lambdas_coul,
            manager.lambdas_vdw,
        )
        self._populate_stage_diagnostics(stage_result)
        return stage_result

    def _solve_stage_with_config_gates(
        self,
        *,
        window_outputs,
        kt: float,
        stage_name: str,
        run_kwargs: Optional[Dict] = None,
        populate_diagnostics: bool = True,
        inflate_sigma: bool = True,
    ) -> Dict:
        """stage 级 TMBAR 求解的**唯一**入口：判据阈值 + σ 口径 + 诊断填充只写一遍。

        🔑🔑🔑 [2026-09-20] **为什么必须是一个入口。**

        `solve_stage_integrated` 此前在本文件里有 **6 个**调用点，每个都得自己记得
        传 7 个判据形参、再自己记得调 `_populate_stage_diagnostics`。漏任何一样都
        不报错，只是这条路径**静默按另一套口径判、并且落盘时没有任何逐窗证据**：

          * 正常路径（`_run_dual_lambda_stage`）：全对；
          * 自治控制器的两条合并求解（`_solve_with_rewindow_children` /
            `_solve_merged_segments_if_any`）：**三样全漏** —— 而且它们是
            `from ibs_engine import solve_stage_integrated as _solve` 换名调用的，
            按函数名搜根本搜不到。09-19 cyclod 那批三条
            `analysis_mode=merged_segments` 腿的空 `diagnostics` + σ 下界
            `applied=False` 就出自这里（另一条同形状的 f_k 重标定合并路径挂在
            `AUTO_RESAMPLE_ON_FITTED_GATES=False` 后面，今天根本进不去）；
          * bridge rescue：7 个判据齐、漏 σ 口径；
          * Shadow-IBS 子腿：吃函数默认阈值。

        这个坑已经是第 4 次（前两次见 `_populate_stage_diagnostics` 的 docstring）。
        每次都修"这一个调用点"，所以每加一条新路径就再犯一次。现在收口：契约测试
        禁止本文件里除本方法外的任何地方直接调 `solve_stage_integrated`（含换名导入）。

        判据来源：`self._last_run_config["kwargs"]` 打底，`run_kwargs` 里**有的键**覆盖
        —— `run_full_pipeline` 在开跑前就把整份 kwargs 存进去了，控制器深处那些
        拿不到 kwargs 的方法因此不必逐层加形参。

        🔑 [2026-09-24] 必须是合并、不能二选一。原来写的是「给了 `run_kwargs` 就只用
        它」，而主 stage 求解（`_run_dual_lambda_stage`）传的 `run_kwargs` 是
        `run_full_pipeline` 往下**逐键点名**转发的那份，里面没有 `split_half_max_z`
        ⟹ 阈值进了 `_final_gate_thresholds`（stage 指纹），执行时却是 None，漂移门
        在主路径上从不触发，只有 merged/rewindow 那几条回落路径生效。Shadow-IBS 同形。
        run_kwargs 里已有的键逐位照旧，只是缺的键不再静默吃函数默认。

        `inflate_sigma=False` 只给 Shadow-IBS 子腿用（见该调用点注释）。
        """
        _gk = dict((getattr(self, "_last_run_config", {}) or {}).get("kwargs") or {})
        if run_kwargs:
            _gk.update(run_kwargs)
        result = solve_stage_integrated(
            window_outputs=window_outputs,
            kt=kt,
            stage_name=stage_name,
            final_min_ess_ratio=_gk.get("final_min_ess_ratio", 0.05),
            final_min_absolute_ess=_gk.get("final_min_absolute_ess", 50.0),
            final_min_decorrelated_samples=_gk.get(
                "final_min_decorrelated_samples", 20
            ),
            final_max_uncertainty_kJ_mol=_gk.get(
                "final_max_uncertainty_kJ_mol", 1.0
            ),
            final_min_target_absolute_ess=_gk.get(
                "final_min_target_absolute_ess", TARGET_SUPPORT_MIN_ABSOLUTE_ESS
            ),
            final_max_top1pct_raw_weight=_gk.get(
                "final_max_top1pct_raw_weight", TARGET_SUPPORT_MAX_TOP1PCT_WEIGHT
            ),
            split_half_max_z=_gk.get("split_half_max_z"),
            inflate_sigma_from_split_half=(
                bool(_gk.get("inflate_sigma_from_split_half", True))
                if inflate_sigma else False
            ),
        )
        if populate_diagnostics:
            self._populate_stage_diagnostics(result)
        return result

    @staticmethod
    def _populate_stage_diagnostics(stage_result: Dict) -> Dict:
        """🔑 [P1-15] 把 stage 求解结果里的收敛/覆盖证据汇进 `diagnostics`。

        抽成独立方法是因为**它此前只在 `_run_ibs_stage` 里被调用**，
        而 vanishing rescue 合并那条路径直接调 `solve_stage_integrated`、绕过了
        `_run_ibs_stage`，于是 `stage_result["diagnostics"]` 从来没被填过。
        后果是 `_build_stage_cache_payload` 存下 `diagnostics={}`、
        `final_results.json` 的 `stage_diagnostics.stage2` 也是空的——
        2026-07-27 那次 `ΔG_vdw = 145.908 ± 1.384` 因此**没有任何审计痕迹**：
        逐段 ΔG、逐窗 σ、converged、ESS、乃至"发生过 rescue"全部无处可查。

        这里只做汇总与搬运，不改任何数值。
        """
        stage_result.setdefault("diagnostics", {})
        stage_result["diagnostics"].update({
            "method": stage_result.get("method"),
            # 🔑 曾经是自由能间距的假代理指标，现在是真实的重加权有效样本比例
            # （见 ibs_engine.py::GlobalMBARAnalyzer.solve_stage_integrated，审查报告 #2）。
            "min_overlap": stage_result.get("min_overlap"),
            "min_overlap_threshold": stage_result.get("min_overlap_threshold"),
            "min_overlap_method": stage_result.get("min_overlap_method"),
            "window_overlap_diagnostics": stage_result.get("window_overlap_diagnostics"),
            "statistical_inefficiency_per_window": stage_result.get("statistical_inefficiency_per_window"),
            "offset_error_contribution": stage_result.get("offset_error_contribution"),
            "uncertainty_note": stage_result.get("uncertainty_note"),
            # 🔑 [P1-15] 以下这些原本只存在于 solve_stage_integrated 的返回顶层，
            # 从不进 diagnostics、也就从不落盘。光看 total_delta_G 无法复核为何放行。
            # [2026-09-15] `converged` 已删除，换成两个正交状态（都原样落盘）。
            "analysis_status": stage_result.get("analysis_status"),
            "analysis_incomplete_reasons": stage_result.get("analysis_incomplete_reasons"),
            "precision_status": stage_result.get("precision_status"),
            "precision_evidence": stage_result.get("precision_evidence"),
            "coverage_diagnostics": stage_result.get("coverage_diagnostics"),
            "covariance_chain_segments": stage_result.get("covariance_chain_segments"),
            "total_error_method": stage_result.get("total_error_method"),
            "ess_gate_protocol_version": stage_result.get("ess_gate_protocol_version"),
            "min_occupancy_normalized": stage_result.get("min_occupancy_normalized"),
            "min_occupancy_normalized_threshold": stage_result.get("min_occupancy_normalized_threshold"),
            "min_occupancy_normalized_diagnostic_reference": stage_result.get(
                "min_occupancy_normalized_diagnostic_reference"
            ),
            "min_occupancy_is_gate": stage_result.get("min_occupancy_is_gate"),
            "min_occupancy_gate_retired_reason": stage_result.get(
                "min_occupancy_gate_retired_reason"
            ),
            "min_decorrelated_samples": stage_result.get("min_decorrelated_samples"),
            "min_decorrelated_samples_threshold": stage_result.get("min_decorrelated_samples_threshold"),
            "max_endpoint_uncertainty_kJ_mol": stage_result.get("max_endpoint_uncertainty_kJ_mol"),
            "max_endpoint_uncertainty_kJ_mol_threshold": stage_result.get(
                "max_endpoint_uncertainty_kJ_mol_threshold"
            ),
            "min_absolute_ess": stage_result.get("min_absolute_ess"),
            "min_absolute_ess_threshold": stage_result.get("min_absolute_ess_threshold"),
            "raw_min_overlap": stage_result.get("raw_min_overlap"),
            "max_common_mode_log_sigma_kT": stage_result.get("max_common_mode_log_sigma_kT"),
            # 🔑 [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 物理目标支撑度硬门的
            # 判定结果与两项阈值。必须落盘：(a) resume 时
            # `_assert_reusable_stage_cache_sane` 要把它们拉回顶层重判一遍，
            # 少一项就会按"来自升级前的求解路径"整段拒绝复用；(b) 事后审计要能
            # 回答"这个数当时凭什么被放行"。注意 `raw_min_absolute_ess` 此前
            # **根本没有**被搬进 diagnostics——落盘的 stage2_vanishing.json 里它
            # 一直是 None，正是这次要修的证据缺口。
            "target_support_gate": stage_result.get("target_support_gate"),
            "target_support_gate_protocol_version": stage_result.get(
                "target_support_gate_protocol_version"
            ),
            "raw_min_absolute_ess": stage_result.get("raw_min_absolute_ess"),
            "raw_min_absolute_ess_threshold": stage_result.get(
                "raw_min_absolute_ess_threshold"
            ),
            "max_top1pct_raw_weight": stage_result.get("max_top1pct_raw_weight"),
            "max_top1pct_raw_weight_threshold": stage_result.get(
                "max_top1pct_raw_weight_threshold"
            ),
            # rescue provenance：只有走过 rescue 的 stage 才有，普通 stage 为 None。
            "immutable_bridge_rescue": stage_result.get("immutable_bridge_rescue"),
            "production_rescue_targets": stage_result.get("production_rescue_targets"),
            # 🔑 [P1-19] solve_stage_integrated 对整段生产/最终分析（真实物理
            # λ 窗口，与在线 TMBAR 学习那条刻意跳过诊断的滑动 minibatch 路径
            # 不是同一回事，见 Atenolol-rank11/P1-19_ONLINE_SLIDING_WINDOW_SPLITHALF_MISMATCH.md）
            # 一直都会算这些字段，但此前从未被搬进 diagnostics，因此从未落盘：
            # stage2_vanishing.json / final_results.json 只能看到 overlap、
            # 去相关样本数、endpoint σ，审计不了生产数据前后半程是否漂移。
            "split_half_diagnostics": stage_result.get("split_half_diagnostics"),
            "split_half_max_window_z": stage_result.get("split_half_max_window_z"),
            "split_half_max_z_threshold": stage_result.get("split_half_max_z_threshold"),
            "split_half_gate_failed": stage_result.get("split_half_gate_failed"),
            "sigma_inflation_from_split_half": stage_result.get("sigma_inflation_from_split_half"),
            "sigma_inflation_applied": stage_result.get("sigma_inflation_applied"),
        })
        return stage_result

    # =========================================================================
    # 4.4 Shadow-Coulomb IBS 去电荷 (实验性备选路径，见 decharge_method="shadow_ibs")
    # =========================================================================
    def _run_shadow_ibs_decharging_leg(
        self,
        lambdas_shadow_coul: List[float],
        n_steps_per_window: int,
        steps_per_update: int,
        resume: bool,
        boresch_params: Optional[Dict],
        window_ranges: Optional[List[Tuple[int, int]]],
        enable_gradual_warmup: bool,
        warmup_steps: int,
        shadow_bridge_lambdas: List[float],
        shadow_bridge_n_steps: int,
        shadow_bridge_exchange_interval: int,
        # 🔑 [2026-09-20] 调用方（`_run_dual_lambda_stage`）的 `kwargs`。本腿下面要过
        # 与正式 stage 同等级的硬门，判据阈值必须和别的调用点同源，不能吃函数默认值。
        run_kwargs: Optional[Dict] = None,
    ) -> Dict:
        """
        Shadow-Coulomb IBS 去电荷完整入口 (实验性，尚未经物理验证)。

        两段独立的热力学循环腿，ΔG 直接相加、误差按平方和开根合并：
          1. Bridge 腿：真实 PME 满电荷 -> Shadow 满电荷 端点转换
             (run_shadow_bridge_leg，传统 REMD+MBAR，只有几个窗口)。
          2. Shadow-IBS 腿：Shadow 满电荷 -> Shadow 去电荷
             (IBSWindowManagerShadowCoul，真正的 IBS 多态偏置采样)。

        与默认的 decharge_method="pme" (NonbondedForce ParameterOffset +
        REMD/MBAR) 相比，这条路径的电荷维度全程留在 IBS 偏置框架内，代价是
        多引入一段 Bridge 腿，且目前没有独立物理验证，只应视为实验性尝试。
        """
        stage_name = "decharging"
        _gate_kwargs = run_kwargs or {}
        stage_output_dir = os.path.join(self.output_dir, stage_name)
        os.makedirs(stage_output_dir, exist_ok=True)
        temp_k = self.temperature.value_in_unit(unit.kelvin)
        _bridge_nb = next(
            (f for f in self.system.getForces() if isinstance(f, openmm.NonbondedForce)),
            None,
        )
        if _bridge_nb is None:
            raise RuntimeError("Shadow-Bridge 协议指纹需要 NonbondedForce cutoff，但系统中没有")
        _bridge_cutoff_nm = float(
            _bridge_nb.getCutoffDistance().value_in_unit(unit.nanometer)
        )
        bridge_protocol_key = _protocol_fingerprint({
            "kind": "shadow_bridge_sampling",
            "system_xml_sha256": _system_xml_hash(self.system),
            "topology_sha256": _topology_hash(self.topology),
            "charge_transfer_reservoir_correction": getattr(
                self, "charge_transfer_reservoir_correction", None
            ),
            "ligand_indices": [int(i) for i in self.ligand_indices],
            "lambdas_bridge_s": [float(x) for x in shadow_bridge_lambdas],
            "temperature_K": float(temp_k),
            "reference_pme_cutoff_nm": _bridge_cutoff_nm,
            "n_steps_per_state": int(shadow_bridge_n_steps),
            "exchange_interval": int(shadow_bridge_exchange_interval),
            "platform_name": str(self.platform_name),
            "restraint_params": _preopt_boresch_protocol_payload(boresch_params),
            "seed_contract": self.seed_contract_identity(),
        })

        self._log(f"\n{'=' * 60}")
        self._log(f"[双λ阶段] {stage_name.upper()} | decharge_method=shadow_ibs (实验性)")
        self._log(f"{'=' * 60}")

        # ---------- 1. Bridge 腿：PME 满电荷 <-> Shadow 满电荷 ----------
        bridge_result_file = os.path.join(stage_output_dir, "shadow_bridge_result.json")
        if resume and os.path.exists(bridge_result_file):
            try:
                with open(bridge_result_file, encoding="utf-8") as f:
                    bridge_result = json.load(f)
                if bridge_result.get("protocol_key") != bridge_protocol_key:
                    raise ValueError("Shadow-Bridge 缓存协议指纹不匹配")
                self._log("  检测到已有 Shadow-Bridge 结果缓存，跳过重新采样")
            except Exception as exc:
                self._log(f"  [WARN] Shadow-Bridge 缓存拒绝复用: {exc}，重新采样")
                bridge_result = None
        else:
            bridge_result = None
        if bridge_result is None:
            self._log(f"  [Bridge 腿] 运行 {len(shadow_bridge_lambdas)} 个窗口 (PME↔Shadow 满电荷端点)...")
            bridge_result = run_shadow_bridge_leg(
                system=self.system,
                topology=self.topology,
                positions=self.positions,
                box_vectors=self.box_vectors,
                perturbed_indices=self.ligand_indices,
                lambdas_bridge_s=shadow_bridge_lambdas,
                temperature_k=temp_k,
                platform_name=self.platform_name,
                output_dir=os.path.join(stage_output_dir, "shadow_bridge"),
                n_steps_per_state=shadow_bridge_n_steps,
                exchange_interval=shadow_bridge_exchange_interval,
                restraint_params=boresch_params,
                random_seed=self._seed_for(
                    "charging", "shadow_bridge", "exchange", "numpy"
                ),
                seed_ledger=self.seed_ledger,
                seed_stage="shadow_bridge",
                seed_leg=self.leg_name,
            )
            bridge_result["protocol_key"] = bridge_protocol_key
            # 同上。这一份撕裂的代价更大：读不回来 ⟹ 整条 Bridge 腿重烧。
            _atomic_write_json(bridge_result_file, bridge_result)
        # 🔑 之前这里（以及缓存命中分支）从不检查 Bridge 腿自己的 converged/
        # min_overlap——run_shadow_bridge_leg 内部的 TraditionalMBARAnalyzer.solve()
        # 早就算出了这两项（min_overlap_threshold=0.03 硬门），但只要没抛异常就
        # 被当作"腿完成"直接往下用，一条重叠度低到不可信的 Bridge 腿也能悄悄
        # 混进最终 Stage1 结果。这里和下面的 Shadow-IBS 腿一样，执行与正式
        # stage（_assert_stage_result_sane）同等级的硬门。
        # Cache hits and freshly sampled results must satisfy exactly the same
        # bridge gate.  Missing ``converged``/overlap fields are old or
        # incomplete artifacts, not implicit success.
        for _field in ("total_delta_G", "total_error", "min_overlap", "min_overlap_threshold"):
            if _field not in bridge_result:
                raise RuntimeError(
                    f"Shadow-Bridge 结果缺少 {_field}，拒绝并入 Stage1（旧/不完整缓存）"
                )
            try:
                _value = float(bridge_result[_field])
            except (TypeError, ValueError) as _exc:
                raise RuntimeError(
                    f"Shadow-Bridge {_field} 不是数值，拒绝并入 Stage1"
                ) from _exc
            if not np.isfinite(_value):
                raise RuntimeError(
                    f"Shadow-Bridge {_field} 非有限，拒绝并入 Stage1"
                )
        if bridge_result.get("total_error", 0.0) < 0.0:
            raise RuntimeError("Shadow-Bridge total_error 为负，拒绝并入 Stage1")
        if bridge_result.get("min_overlap") < bridge_result.get("min_overlap_threshold"):
            raise RuntimeError(
                f"Shadow-Bridge min_overlap={bridge_result.get('min_overlap')} 低于"
                f"阈值 {bridge_result.get('min_overlap_threshold')}，拒绝并入 Stage1"
            )
        if bridge_result.get("converged") is not True:
            raise RuntimeError(
                f"Shadow-Bridge 腿报告 converged={bridge_result.get('converged')!r}，"
                "拒绝把这条子腿的结果并入 Stage1 去电荷总量。"
            )
        self._log(
            f"  [OK] Bridge 腿完成: ΔG={bridge_result['total_delta_G']:.2f} ± "
            f"{bridge_result['total_error']:.2f} kJ/mol"
        )

        # ---------- 2. Shadow-IBS 腿：Shadow 满电荷 -> Shadow 去电荷 ----------
        n_states = len(lambdas_shadow_coul)
        if window_ranges is not None:
            covered = sorted({idx for s, e in window_ranges for idx in range(s, e)})
            if covered != list(range(n_states)):
                raise RuntimeError(
                    f"显式传入的 window_ranges 覆盖范围与 n_states={n_states} 不匹配，"
                    "拒绝使用可能导致漏采样/越界的窗口划分。"
                )
        else:
            window_ranges = generate_overlapping_windows(
                n_states=n_states, n_windows=None, pts_per_window=6, overlap=2
            )
            self._log(f"  自动划分 {len(window_ranges)} 个 Shadow-IBS 窗口")

        manager = IBSWindowManagerShadowCoul(
            system_template=self.system,
            topology=self.topology,
            perturbed_atom_indices=self.ligand_indices,
            lambdas_shadow_coul=lambdas_shadow_coul,
            temperature=self.temperature,
            window_ranges=window_ranges,
            restraint_params=boresch_params,
            prefix="abfe_shadow",
            platform_name=self.platform_name,
            output_dir=stage_output_dir,
            checkpoint_dir=self.checkpoint_dir,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
        )
        manager.output_dir = stage_output_dir
        manager.stage_protocol_key = getattr(self, "_analysis_stage_protocols", {}).get("decharging")

        manager.run_all_windows(
            positions=self.positions,
            box_vectors=self.box_vectors,
            n_steps_per_window=n_steps_per_window,
            steps_per_update=steps_per_update,
            stage_type="shadow_coul",
            resume=resume,
            enable_gradual_warmup=enable_gradual_warmup,
            warmup_steps=warmup_steps,
        )

        kt_val = (unit.MOLAR_GAS_CONSTANT_R * self.temperature).value_in_unit(unit.kilojoule_per_mole)
        window_outputs = manager.get_stage_data_for_analysis(stage_type="shadow_coul")
        if not window_outputs:
            raise RuntimeError(
                "Shadow-IBS 去电荷阶段未找到任何窗口能量文件，无法执行全局 TMBAR。"
            )
        shadow_ibs_result = self._solve_stage_with_config_gates(
            window_outputs=window_outputs,
            kt=kt_val,
            stage_name="decharging_shadow_ibs",
            run_kwargs=_gate_kwargs,
            # 这条子腿的结果不是 stage 结果（它并入 Stage 1 去电荷总量），不落 stage 诊断。
            populate_diagnostics=False,
            # ⚠️ **故意关掉 σ 膨胀。** 它会改这条子腿报出的 σ、进而改 Stage 1 的误差
            # 合成 —— 那是另一条腿的物理口径决定，不该夹带在"修 stage2 合并路径"里。
            inflate_sigma=False,
        )
        if shadow_ibs_result.get("error"):
            raise RuntimeError(f"Shadow-IBS 去电荷阶段全局 TMBAR 失败: {shadow_ibs_result['error']}")
        # 🔑 之前这里只检查了 error 字段，不检查 converged/min_overlap——
        # solve_stage_integrated 已经实现了同正式 stage 一样的 ESS ratio/绝对
        # ESS/去相关样本数/不确定度四项硬门（见 GlobalMBARAnalyzer.
        # solve_stage_integrated），一个重叠不足但没有报错的 Shadow-IBS 腿会
        # 被当作成功结果直接并入 Stage1 总量。两条子腿必须都执行同等级的硬门，
        # 任一失败即整腿失败。
        # [2026-09-15] 这条子腿来自 `solve_stage_integrated` ⟹ 读新契约的硬不变量。
        # min_overlap 等仍在结果里，但只是报告，不再参与这道门。
        _shadow_reason = _stage_analysis_rejection_reason(shadow_ibs_result)
        if _shadow_reason is not None:
            raise RuntimeError(
                f"Shadow-IBS 去电荷子腿未通过硬不变量门：{_shadow_reason}"
                f"（报告项 min_overlap={shadow_ibs_result.get('min_overlap')}，阈值="
                f"{shadow_ibs_result.get('min_overlap_threshold')}）；拒绝把这条"
                "子腿的结果并入 Stage1 去电荷总量。"
            )
        self._log(
            f"  [OK] Shadow-IBS 腿完成: ΔG={shadow_ibs_result['total_delta_G']:.2f} ± "
            f"{shadow_ibs_result['total_error']:.2f} kJ/mol"
        )

        # ---------- 3. 合并两段腿 ----------
        total_delta_G = float(bridge_result["total_delta_G"]) + float(shadow_ibs_result["total_delta_G"])
        total_error = float(np.sqrt(bridge_result["total_error"] ** 2 + shadow_ibs_result["total_error"] ** 2))
        self._log(f"  Σ 去电荷总计: ΔG={total_delta_G:.2f} ± {total_error:.2f} kJ/mol")

        # 🔑 两条子腿到这里都已经各自通过了硬门（上面任一失败已经 raise），但
        # 组合后的 Stage1 结果此前从不带顶层 converged/min_overlap/
        # min_overlap_threshold——_assert_stage_result_sane 对这三个字段的检查是
        # "只在结果带有这些诊断字段时才检查"，字段缺失时会被直接跳过，一个已经
        # 用不可信数据拼出来的 Stage1 结果本该被这道门拦下，却因为字段缺失静默
        # 放行。这里显式带上"两条子腿共同的最差重叠度"，让最终写入 checkpoint
        # 的结果也过一遍同样的硬门（此处理论上恒为 converged=True【2026-09-24 更正：09-15 起不再带 `converged`，
        # 改为 `analysis_status=ANALYSIS_COMPLETE`，min_overlap 只作报告】，因为不满足
        # 就已经在上面 raise 了；这里落盘纯粹是让 _assert_stage_result_sane 和
        # 未来任何读这份 checkpoint 的代码都能看到这两条子腿真实的重叠度，而不是
        # 只能看到最终拼接后的 delta_G/error）。
        both_min_overlaps = [
            m for m in (bridge_result.get("min_overlap"), shadow_ibs_result.get("min_overlap"))
            if m is not None
        ]
        return {
            "stage": stage_name,
            "total_delta_G": total_delta_G,
            "total_error": total_error,
            "method": "Shadow-Bridge+Shadow-IBS-TMBAR",
            "n_states": int(n_states),
            # [2026-09-15] 两条子腿都已各自过了硬不变量门（不满足的在上面已经 raise）。
            # 精度是**跨重复**的事，单次 run 恒为 UNMEASURED（不是达标也不是不达标）。
            "analysis_status": ANALYSIS_COMPLETE,
            "analysis_incomplete_reasons": [],
            "precision_status": PRECISION_UNMEASURED,
            "precision_evidence": _single_run_precision_payload(),
            "min_overlap": float(min(both_min_overlaps)) if both_min_overlaps else None,
            "min_overlap_threshold": shadow_ibs_result.get("min_overlap_threshold"),
            "lambda_endpoint_diagnostics": _stage_lambda_endpoint_diagnostics(
                "decharging", lambdas_shadow_coul, [1.0] * n_states
            ),
            "diagnostics": {
                "experimental": True,
                "physically_validated": False,
                "note": (
                    "decharge_method=shadow_ibs 是实验性路径，尚未经过独立物理验证，"
                    "生产结果请优先使用默认的 decharge_method=pme。"
                ),
                "bridge_leg": bridge_result,
                "shadow_ibs_leg": shadow_ibs_result,
            },
        }

    # =========================================================================
    # 4.5 2D λ 路径采样 (对角线 / 测地线)
    # =========================================================================
    def _run_2d_lambda_stage(
        self,
        path_2d: List[Tuple[float, float]],
        label: str = "2d",
        n_steps_per_window: int = 50000,
        steps_per_update: int = 500,
        system_type: str = "complex",
        resume: bool = False,
        potential_type: str = "softcore",
        dexp_params: Optional[Dict] = None,
        enable_early_stop: bool = False,
        boresch_params: Optional[Dict] = None,
        enable_gradual_warmup: bool = True,
        warmup_steps: int = 500000,
        **kwargs,
    ) -> Dict:
        """
        执行 2D λ 路径采样 (λ_coul, λ_vdw 同时变化)
        接收预计算的 path_2d = [(lc0,lv0), (lc1,lv1), ...]
        """
        n_states = len(path_2d)
        lambdas_coul = [p[0] for p in path_2d]
        lambdas_vdw = [p[1] for p in path_2d]
        if potential_type == "dexp":
            raise NotImplementedError(
                "single_lambda / 2D 的 PME-REMD 路径当前尚未实现 DEXP Hamiltonian；"
                "请改用 IBS dual_lambda + dexp，或先切回 softcore。"
            )
        self._log(f"\n{'=' * 60}")
        self._log(f"[2D 路径] {label} | {n_states} 个状态")
        self._log(f"  λ_coul: {lambdas_coul[0]:.3f} → {lambdas_coul[-1]:.3f}")
        self._log(f"  λ_vdw:  {lambdas_vdw[0]:.3f} → {lambdas_vdw[-1]:.3f}")
        self._log(f"{'=' * 60}")

        stage_output_dir = os.path.join(self.output_dir, label)
        os.makedirs(stage_output_dir, exist_ok=True)

        traj_files = _expected_remd_traj_files(stage_output_dir, label, n_states)
        u_kn_path = os.path.join(stage_output_dir, f"{label}_pme_u_kn.npy")
        n_k_path = u_kn_path + ".n_k.npy"
        temp_k = self.temperature.value_in_unit(unit.kelvin)
        sampling_fingerprint = _remd_sampling_fingerprint(
            stage_name=label,
            system=self.system,
            topology=self.topology,
            ligand_indices=self.ligand_indices,
            lambdas_coul=lambdas_coul,
            lambdas_vdw=lambdas_vdw,
            temperature_K=temp_k,
            n_steps=n_steps_per_window,
            exchange_interval=max(1, int(steps_per_update)),
            boresch_params=boresch_params,
            potential_type=potential_type,
            platform_name=self.platform_name,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
            # [P1-18] 该分支虽然已把 random_seed 接进 REMDManager，但采样
            # 缓存身份此前不含 seed contract——repeat_seed 变了还是会复用
            # 旧 DCD。与 decharging/traditional 分支同口径补上。
            seed_contract=self.seed_contract_identity(),
        )
        expected_frames = max(1, _expected_remd_frame_count(n_steps_per_window))
        sampling_cache_ok = bool(
            resume
            and _remd_sampling_metadata_matches(
                stage_output_dir, label, sampling_fingerprint
            )
            and _all_remd_trajs_valid(
                stage_output_dir, label, n_states, min_frames=expected_frames
            )
        )
        if resume and os.path.exists(u_kn_path) and _is_pme_u_kn_cache_compatible(
            stage_output_dir,
            label,
            n_states,
            lambdas_coul,
            lambdas_vdw,
            temp_k,
            self.system,
            self.topology,
            self.ligand_indices,
            boresch_params,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
        ) and sampling_cache_ok:
            self._log("  检测到兼容的 PME u_kn 缓存，直接求解 MBAR")
            u_kn = np.load(u_kn_path)
            analyzer = TraditionalMBARAnalyzer(
                temperature=self.temperature.value_in_unit(unit.kelvin)
            )
            if not os.path.exists(n_k_path):
                raise RuntimeError(f"PME u_kn 缓存缺少样本数 sidecar: {n_k_path}")
            analyzer._last_n_k = np.load(n_k_path)
            res = analyzer.solve(u_kn)
        else:
            if sampling_cache_ok:
                self._log("  检测到完整 REMD 轨迹，跳过采样直接重算 u_kn")
            else:
                if resume and _all_remd_trajs_valid(
                    stage_output_dir, label, n_states, min_frames=expected_frames
                ):
                    self._log(
                        "  [WARN] 2D REMD DCD 虽完整，但 sampling fingerprint 缺失或不匹配；"
                        "拒绝重用旧采样分布，重新执行 REMD"
                    )
                self._log("  2D/单λ 路径改走 PME-preserving REMD+MBAR 通路")
                remd = REMDManager(
                    system_template=self.system,
                    topology=self.topology,
                    positions=self.positions,
                    box_vectors=self.box_vectors,
                    ligand_indices=self.ligand_indices,
                    lambdas_coul=lambdas_coul,
                    lambdas_vdw=lambdas_vdw,
                    temperature=temp_k,
                    platform_name=self.platform_name,
                    output_dir=stage_output_dir,
                    boresch_params=boresch_params,
                    random_seed=self._seed_for(
                        "charging", label, "exchange", "numpy"
                    ),
                    co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
                    seed_ledger=self.seed_ledger,
                    seed_stage=label,
                    seed_leg=self.leg_name,
                )
                traj_files = remd.run(
                    n_steps=n_steps_per_window,
                    exchange_interval=max(1, int(steps_per_update)),
                    stage_name=label,
                )
                _write_remd_sampling_metadata(
                    stage_output_dir, label, sampling_fingerprint
                )

            analyzer = TraditionalMBARAnalyzer(
                temperature=temp_k
            )
            u_kn = analyzer.compute_u_kn(
                traj_files=traj_files,
                system_template=self.system,
                ligand_indices=self.ligand_indices,
                lambdas_coul=lambdas_coul,
                lambdas_vdw=lambdas_vdw,
                platform_name="CPU",
                topology=self.topology,
                reference_positions=self.positions,
                reference_box_vectors=self.box_vectors,
                boresch_params=boresch_params,
                # [MEM-00c] 重算用动力学当时冻结的粒子，不按 reference_positions 重选。
                co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
            )
            np.save(u_kn_path, u_kn)
            np.save(n_k_path, analyzer._last_n_k)
            _write_pme_u_kn_meta(
                stage_output_dir,
                label,
                n_states,
                lambdas_coul,
                lambdas_vdw,
                temp_k,
                self.system,
                self.topology,
                self.ligand_indices,
                boresch_params,
                coion_identity=getattr(self, "_coion_runtime_identity", None),
            )
            res = analyzer.solve(u_kn)

        stage_result = {
            "stage": label,
            "total_delta_G": float(res.get("delta_G", 0.0)),
            "total_error": float(res.get("error", 0.0)),
            # 🔑 [P1-11] 透传 MBAR 收敛状态：solver 在 overlap 不足时只返回
            # converged=False/min_overlap，并不抛异常；此前这里把它们丢掉，
            # 不收敛的 ΔG 会被写缓存、标 completed 并在 resume 时复用。
            "converged": res.get("converged"),
            "min_overlap": res.get("min_overlap"),
            "min_overlap_threshold": (res.get("diagnostics") or {}).get(
                "min_overlap_threshold"
            ),
            "method": "PME-REMD-MBAR",
            "n_states": int(n_states),
            "lambda_path": [list(map(float, p)) for p in path_2d],
            "lambda_endpoint_diagnostics": lambda_endpoint_diagnostics(lambdas_coul, lambdas_vdw),
            "diagnostics": res.get("diagnostics", {}),
        }
        # 🔑 [P1-11] 硬检查：converged 不是 True 就当场 raise，不让不收敛结果
        # 流入任何缓存/完成标记/最终 ΔG。
        _assert_sampling_result_converged(stage_result, context=f"{label} stage")
        self._log(
            f"  [OK] {label} 路径完成: ΔG={stage_result['total_delta_G']:.2f} ± "
            f"{stage_result['total_error']:.2f} kJ/mol"
        )
        return stage_result

    # =========================================================================
    # 5. Boresch 修正与结果聚合
    # =========================================================================
    # === 替换 apply_boresch_correction ===
    # === 替换 apply_boresch_correction ===
    @staticmethod
    def _strip_unit_suffix(key: str, target_keys: Dict[str, str]) -> Optional[str]:
        """智能剥离单位后缀。

        🚨 [0831issue P2] `_deg` 必须 **fail closed**，不能只剥后缀。
        消费点（`apply_boresch_correction` 里 `float(v)`）把剥完后缀的值当**弧度**
        直接送进解析校正，所以一个 `thetaA0_deg: 89.5` 会被当成 89.5 rad，释放项错
        约 57 倍且毫无提示。本仓库当前没有任何生产者写出 `_deg`（纯潜伏），正因如此
        这里不做 deg→rad 换算而是直接拒绝：静默换算会让"到底以什么单位落盘"这件事
        变成两套并存的约定，而拒绝能把问题挡在第一次出现的地方。
        同一处修正也在 `abfe_core.UnitFormatter.format_boresch_json`（P1 #5）做过。
        """
        if key in target_keys: return target_keys[key]
        if key.endswith("_deg"):
            raise ValueError(
                f"Boresch 参数键 {key!r} 带 `_deg` 后缀：本代码路径把角度一律当**弧度**"
                "消费（apply_boresch_correction 直接 float() 后送进解析校正），"
                "按度数读入会让释放项错约 57 倍。请改用 `_rad` 后缀或裸键并提供弧度值。"
            )
        # 移除常见后缀并匹配
        suffixes = ["_kJ_mol_nm2", "_kJ_mol_rad2", "_nm", "_rad"]
        for suffix in suffixes:
            if key.endswith(suffix):
                base = key[:-len(suffix)]
                if base in target_keys.values(): return base
        return None


    def apply_boresch_correction(
        self,
        boresch_params: Optional[Dict] = None,
        autoload_from_disk: bool = True,
    ) -> Dict:
        """🔑 增强版：支持磁盘自动加载 + 严格单位清洗 + 异常不静默吞没"""
        if boresch_params is None:
            boresch_path = os.path.join(self.output_dir, "boresch_params.json")
            if autoload_from_disk and os.path.exists(boresch_path):
                self._log(f"  参数未传入，自动从磁盘加载: {boresch_path}")
                with open(boresch_path, "r", encoding="utf-8") as f:
                    boresch_params = json.load(f)
            else:
                raise RuntimeError("未提供 Boresch 参数且未找到缓存文件；拒绝以 0.0 kJ/mol 修正继续生产 ABFE。")
                
        # 1. 兼容嵌套结构提取
        fc = boresch_params.get("force_constants")
        eq = boresch_params.get("equilibrium_values")
        if not fc or not eq:
            # 尝试解包嵌套层 (兼容 Auto/Orb 输出格式)
            anchors = boresch_params.get("boresch_anchors", boresch_params)
            fc = anchors.get("force_constants", {})
            eq = anchors.get("equilibrium_values", {})
            
        if not fc or not eq:
            raise RuntimeError("Boresch 参数字典结构异常：缺失 force_constants 或 equilibrium_values。")
            
        # 2. 智能剥离单位后缀
        fc_targets = {
            "kr": "kr",
            "kthetaA": "kthetaA",
            "kthetaB": "kthetaB",
            "kphiA": "kphiA",
            "kphiB": "kphiB",
            "kphiC": "kphiC",
        }
        eq_targets = {
            "r0": "r0",
            "thetaA0": "thetaA0",
            "thetaB0": "thetaB0",
            "phiA0": "phiA0",
            "phiB0": "phiB0",
            "phiC0": "phiC0",
        }
        fc_norm = {}
        for k, v in fc.items():
            clean_k = self._strip_unit_suffix(str(k), fc_targets) or str(k)
            fc_norm[clean_k] = v
        eq_norm = {}
        for k, v in eq.items():
            clean_k = self._strip_unit_suffix(str(k), eq_targets) or str(k)
            eq_norm[clean_k] = float(v)
        fc_norm = {k: float(v) for k, v in fc_norm.items()}

        required_eq = ("r0", "thetaA0", "thetaB0", "phiA0", "phiB0", "phiC0")
        required_fc = ("kr", "kthetaA", "kthetaB", "kphiA", "kphiB", "kphiC")
        missing_eq = [k for k in required_eq if k not in eq_norm]
        missing_fc = [k for k in required_fc if k not in fc_norm]
        if missing_eq or missing_fc:
            raise RuntimeError(
                "Boresch 参数缺失必要字段："
                f"equilibrium missing={missing_eq}, force_constants missing={missing_fc}"
            )
        if not np.all(np.isfinite([eq_norm[k] for k in required_eq] + [fc_norm[k] for k in required_fc])):
            raise RuntimeError("Boresch 参数包含 NaN/Inf；拒绝计算解析修正。")
            
        # 3. 防御性拦截
        kr_val = fc_norm.get("kr", 0)
        if kr_val <= 0:
            raise RuntimeError(f"Boresch kr={kr_val} 非正；拒绝替换为默认力常数继续。")

        thA_val = float(eq_norm.get("thetaA0", 1.5708))
        thB_val = float(eq_norm.get("thetaB0", 1.5708))
        sin_guard = min(abs(np.sin(thA_val)), abs(np.sin(thB_val)))
        if sin_guard < 0.1:
            raise RuntimeError(
                f"Boresch 平衡角接近奇点: "
                f"θA={np.degrees(thA_val):.2f}°, θB={np.degrees(thB_val):.2f}° "
                f"(min|sinθ|={sin_guard:.4f})；拒绝以 0.0 kJ/mol 修正继续。"
            )
            
        # 4. 计算“restrained decoupling → 标准态释放”的修正项；失败必须中止。
        delta_g = calculate_boresch_analytical_correction(eq=eq_norm, fc=fc_norm, T=self.temperature)
        # The OpenMM restraint uses cosine angle/dihedral terms, whereas the
        # closed-form Boresch expression is a local Gaussian approximation.
        # Quantify that model discrepancy with the exact six-coordinate
        # cosine/Jacobian quadrature and propagate it as a systematic error;
        # never report an unconditional zero uncertainty for this approximation.
        try:
            from abfe_core import _boresch_cosine_release_reference
            cosine_delta_g = _boresch_cosine_release_reference(
                eq=eq_norm, fc=fc_norm, T=self.temperature
            )
            model_error = abs(float(cosine_delta_g) - float(delta_g))
        except Exception as exc:
            raise RuntimeError(
                f"Boresch cosine-vs-harmonic 模型误差评估失败，拒绝零误差释放修正: {exc}"
            ) from exc
        self._log(f"[Boresch] 标准态释放修正: {delta_g:.3f} kJ/mol ({delta_g/4.184:.3f} kcal/mol)")

        # ✅ 唯一出口：参数落盘 + 返回
        boresch_json = UnitFormatter.format_boresch_json(boresch_params)
        boresch_json_path = os.path.join(self.output_dir, "boresch_params.json")
        _atomic_write_json(
            boresch_json_path,
            _json_safe(boresch_json),
        )
        self._log(f"  [OK] Boresch 参数已保存 (JSON): {boresch_json_path}")
        
        return {
            "delta_g_rest": float(delta_g),
            "error": float(model_error),
            "diagnostics": boresch_params.get("diagnostics", {}) if isinstance(boresch_params, dict) else {},
            "method": boresch_params.get("method") if isinstance(boresch_params, dict) else None,
            "force_constants_raw": boresch_params.get("force_constants_raw", {}) if isinstance(boresch_params, dict) else {},
            "force_constant_clipped": boresch_params.get("force_constant_clipped", {}) if isinstance(boresch_params, dict) else {},
            "uses_analytical_release_formula": True,
            "cosine_release_reference_kJ_mol": float(cosine_delta_g),
            "analytical_release_model_error_kJ_mol": float(model_error),
            "analytical_release_assumption": (
                "Boresch release correction uses a local Gaussian formula; the reported error is the deterministic difference to the exact cosine/Jacobian quadrature."
            ),
        }

    def _assert_committed_boresch_still_matches_pose(
        self,
        *,
        committed_doc: Dict,
        committed_eq: Dict,
        boresch_params: Dict,
        committed_path: str,
    ) -> None:
        """🔑 [BORESCH-COMMIT] 复用已提交平衡值前，验证它仍描述当前构象。

        两道检查：

        1. **锚点身份**：committed 文件记录的 receptor/ligand 锚点必须与本次
           `boresch_params` 一致。锚点变了，平衡值就不是同一个几何量。
           （v1 裸格式没有这些字段，跳过这道，仍走第 2 道。）
        2. **几何一致性**：用当前坐标重算六个自由度，与 committed 值逐个比较，
           偏离以限制势自身的热涨落宽度 σ_i = sqrt(kT/k_i) 为单位。

        第 2 道是主判据，也是唯一能抓住"平衡值比结构还老"这类错误的。
        `update_boresch_from_last_frame` 已有的两道门（角度 40-140°、r0 漂移）
        与它正交，且对实测那组错值全部放行。

        不一致时 **fail closed**，不静默重新锚定：这条 resume 保护存在的理由
        就是防止一条腿中途换哈密顿量，自动重锚会把它变成另一个 bug。
        """
        rec = [int(i) for i in boresch_params.get("receptor_indices", [])]
        lig = [int(i) for i in boresch_params.get("ligand_indices", [])]

        schema = committed_doc.get("schema_version")
        if schema is not None:
            rec_c = [int(i) for i in committed_doc.get("receptor_indices", [])]
            lig_c = [int(i) for i in committed_doc.get("ligand_indices", [])]
            if rec_c and lig_c and (rec_c != rec or lig_c != lig):
                raise RuntimeError(
                    f"已提交的 Boresch 平衡值锚点与本次不一致，拒绝复用：\n"
                    f"  文件 {committed_path}\n"
                    f"  committed receptor={rec_c} ligand={lig_c}\n"
                    f"  本次     receptor={rec}   ligand={lig}\n"
                    "锚点变了，平衡值描述的就不是同一个几何量。"
                )
        else:
            self._log(
                f"  [WARN] {os.path.basename(committed_path)} 是无身份信息的旧格式"
                f"（schema_version 缺失），无法核对锚点来源；仍将执行几何一致性校验。"
            )

        force_constants = boresch_params.get("force_constants") or {}
        if len(rec) != 3 or len(lig) != 3 or not force_constants:
            self._log("  [WARN] 缺锚点或力常数，跳过 Boresch 平衡值几何一致性校验。")
            return

        try:
            from abfe_core import calc_boresch_from_last_frame
            # BOR-01：`self.positions` 会被 PBC 修复/居中/再平衡反复改写（见 `__init__` 冻结 `_identity_positions` 处的注释），
            # 调用时刻没有成像保证，必须带 box 解缠。
            current_eq = calc_boresch_from_last_frame(
                self.positions, rec, lig,
                box_vectors=getattr(self, "box_vectors", None),
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"无法用当前坐标重算 Boresch 几何以校验已提交平衡值：{exc}。"
                "拒绝在未经校验的情况下复用——这正是 2026-07-10 那组错值能沿用 17 天的原因。"
            ) from exc

        report = boresch_committed_deviation_sigma(
            committed_eq, current_eq, force_constants,
            self.temperature.value_in_unit(unit.kelvin),
        )
        if not report:
            self._log("  [WARN] 没有可比较的自由度，跳过 Boresch 平衡值几何一致性校验。")
            return

        worst_key = max(report, key=lambda k: report[k]["deviation_sigma"])
        worst = report[worst_key]["deviation_sigma"]
        threshold = float(BORESCH_COMMITTED_MAX_DEVIATION_SIGMA)

        if worst <= threshold:
            warn_at = float(BORESCH_COMMITTED_WARN_DEVIATION_SIGMA)
            if worst > warn_at:
                self._log(
                    f"  [WARN] 已提交 Boresch 平衡值与当前坐标偏离 {worst:.2f} σ @ {worst_key}"
                    f"（告警带 {warn_at:.1f}-{threshold:.1f} σ，未阻断）。"
                    "单帧比较本身带 ~√2σ 噪声，偶发一次可以忽略；但若每次 resume 都出现、"
                    "或多个自由度同时进入该带，说明平衡值已经在偏离当前构象，"
                    "请核对是否该重新锚定。逐自由度："
                )
                for k, v in sorted(report.items(), key=lambda kv: -kv[1]["deviation_sigma"]):
                    self._log(
                        f"       {k:>8s} committed={v['committed']:+.6f} "
                        f"current={v['current']:+.6f} ({v['deviation_sigma']:.2f} σ)"
                    )
            else:
                self._log(
                    f"  [OK] 已提交 Boresch 平衡值与当前坐标一致（最大偏离 "
                    f"{worst:.2f} σ @ {worst_key}，阈值 {threshold:.1f} σ）"
                )
            return

        lines = [
            f"    {k:>8s}  committed={v['committed']:+10.6f}  current={v['current']:+10.6f}"
            f"  Δ={v['delta']:+9.6f}  ({v['deviation_sigma']:6.2f} σ)"
            for k, v in sorted(
                report.items(), key=lambda kv: -kv[1]["deviation_sigma"]
            )
        ]
        raise RuntimeError(
            "已提交的 Boresch 平衡值已经不描述当前构象，拒绝复用（fail closed）。\n"
            f"  文件 {committed_path}\n"
            f"  最大偏离 {worst:.2f} σ @ {worst_key}，阈值 {threshold:.1f} σ\n"
            "  逐自由度（σ = sqrt(kT/k)，即该限制势自身的热涨落宽度）：\n"
            + "\n".join(lines)
            + "\n\n"
            "  这意味着限制力会把配体从它当前的构象上拽走：静电（方向性氢键）会因此\n"
            "  严重偏低，而 vdW 因为对取向不敏感看起来仍然正常——2026-07-27 实测过\n"
            "  这个组合，复合物腿去电荷偏低约 25 kJ/mol。\n\n"
            "  处理方式（二选一，不要直接放宽阈值）：\n"
            f"    A. 若该腿尚无有效采样数据：删除 {committed_path}，\n"
            "       下次运行会用当前坐标重新锚定并带身份信息落盘。\n"
            "    B. 若该腿已有采样数据：那些数据是在这组平衡值下采的，与当前结构不匹配，\n"
            "       必须连同该腿的采样输出一起作废重跑，不能只换平衡值继续拼接。"
        )

    def _diagnose_boresch_last_frame(self, boresch_params: Dict) -> Dict[str, Any]:
        """记录末帧相对系综均值的偏离，但绝不改变 Boresch 参数。"""
        if not _has_valid_boresch_restraint(boresch_params):
            return {"status": "NOT_AVAILABLE", "reason": "invalid_boresch_params"}
        try:
            from abfe_core import calc_boresch_from_last_frame

            committed_eq = dict(boresch_params["equilibrium_values"])
            current_eq = calc_boresch_from_last_frame(
                self.positions,
                boresch_params["receptor_indices"],
                boresch_params["ligand_indices"],
                box_vectors=getattr(self, "box_vectors", None),  # BOR-01
            )
            report = boresch_committed_deviation_sigma(
                committed_eq,
                current_eq,
                boresch_params.get("force_constants") or {},
                float(self.temperature.value_in_unit(unit.kelvin)),
            )
            worst_key, worst = None, 0.0
            for key, row in (report or {}).items():
                value = float(row.get("deviation_sigma", 0.0) or 0.0)
                if np.isfinite(value) and value > worst:
                    worst_key, worst = key, value
            return _json_safe({
                "status": "DIAGNOSTIC_ONLY",
                "committed_source": "boresch_simple_ensemble_mean",
                "current_equilibrium_values": current_eq,
                "deviation_sigma": report,
                "max_deviation_sigma": float(worst),
                "max_deviation_coordinate": worst_key,
                "reanchor_applied": False,
            })
        except Exception as exc:  # diagnostic failure must not create a new center
            return {
                "status": "UNAVAILABLE",
                "committed_source": "boresch_simple_ensemble_mean",
                "reanchor_applied": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _commit_ensemble_boresch_equilibrium(
        self, boresch_params: Dict, committed_path: str
    ) -> Dict:
        """提交预平衡系综均值，并把末帧几何保留为诊断字段。"""
        committed_eq = dict(boresch_params["equilibrium_values"])
        diagnostic = self._diagnose_boresch_last_frame(boresch_params)
        committed_params = dict(boresch_params)
        committed_params["equilibrium_values"] = committed_eq
        committed_params["last_frame_geometry_diagnostic"] = diagnostic

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        _atomic_write_json(
            committed_path,
            _json_safe({
                "schema_version": BORESCH_COMMITTED_SCHEMA_VERSION,
                "equilibrium_values": committed_eq,
                "receptor_indices": list(boresch_params.get("receptor_indices", [])),
                "ligand_indices": list(boresch_params.get("ligand_indices", [])),
                "force_constants": dict(boresch_params.get("force_constants", {})),
                "temperature_K": self.temperature.value_in_unit(unit.kelvin),
                "equilibrium_source": "boresch_simple_ensemble_mean",
                "last_frame_geometry_diagnostic": diagnostic,
                "reanchor_applied": False,
                "note": (
                    "本腿提交的是 boresch_simple.json 的预平衡轨迹系综均值；"
                    "末帧几何仅作为 deviation diagnostic，禁止覆盖 equilibrium_values。"
                ),
            }),
        )
        self._log(
            "  已提交 Boresch 预平衡轨迹系综均值；末帧仅作 diagnostic，"
            f"不进行 re-anchor: {committed_path}"
        )
        return committed_params

    def update_boresch_from_last_frame(self, boresch_params: Optional[Dict] = None) -> Optional[Dict]:
        """🔑 生产级修复：严格拦截奇点角度与异常漂移，防止自动更新引入 NaN 隐患"""
        if not _has_valid_boresch_restraint(boresch_params):
            return boresch_params
        try:
            from abfe_core import calc_boresch_from_last_frame
            orig_eq = boresch_params["equilibrium_values"]
            orig_r0 = float(orig_eq.get("r0", 1.0))
            
            # 基于当前坐标重新计算平衡几何量
            new_eq = calc_boresch_from_last_frame(
                self.positions,
                boresch_params["receptor_indices"],
                boresch_params["ligand_indices"],
                box_vectors=getattr(self, "box_vectors", None),  # BOR-01
            )
            new_r0 = float(new_eq.get("r0", orig_r0))
            new_thA = float(new_eq.get("thetaA0", 1.5708))
            new_thB = float(new_eq.get("thetaB0", 1.5708))
            
            # 🔑 强校验 1：角度奇点硬拦截 (安全域: 40°~140° ≈ 0.698~2.443 rad)
            thA_deg, thB_deg = np.degrees(new_thA), np.degrees(new_thB)
            if not (40.0 <= thA_deg <= 140.0) or not (40.0 <= thB_deg <= 140.0):
                self._log(f"  [WARN] 自动更新拦截：新角度 θA={thA_deg:.1f}°, θB={thB_deg:.1f}° 触及奇点 (<40° 或 >140°)")
                self._log(f"     保留原始安全平衡值 (r0={orig_r0*10:.2f}Å)，请检查预平衡轨迹或手动指定锚点")
                return boresch_params  # 🛑 拒绝更新，阻断 NaN 源头
                
            # 🔑 强校验 2：距离漂移拦截 (> 2.5 Å 视为配体脱离口袋或严重穿模)
            r0_drift = abs(new_r0 - orig_r0)
            if r0_drift > 0.25:
                self._log(f"  [WARN] 自动更新拦截：r0 漂移过大 ({r0_drift*10:.2f} Å > 2.5 Å)")
                self._log(f"     保留原始平衡值，体系可能未充分弛豫")
                return boresch_params
                
            # 🔑 强校验 3（BOR-02）：**逐自由度**的 σ 偏差，含三个二面角。
            #
            # 上面两道门只看 θ 与 r0，所以 2026-07-29 那次二面角**整体反号**
            # 畅通无阻地覆盖了正确的参考几何（ΔG(A′→A) 5.5 → 98.8 kJ/mol）。
            # 这里复用同文件已有的 `boresch_committed_deviation_sigma()`——它按
            # kT/k 把每个自由度的偏差折成 σ，二面角先过 `_wrap_to_pi`，
            # 所以反号（Δφ ≈ 2φ）会立刻表现为巨大的 σ。
            #
            # ⚠️ **超限的行为是"告警 + 保留 orig_eq"，不是 raise**，三条理由：
            #   1. 与本函数已有两道门风格一致（都是 return 原值）；
            #   2. `orig_eq` 来自 `boresch_simple.json` 的 500 帧系综均值，本来就比
            #      单帧重锚可靠，退回它是**严格更优**，不是妥协；
            #   3. 4σ 在 6 个自由度上误报率约 2.8%，硬门会以约 1/36 的概率无故杀掉
            #      一次 9 小时的生产跑。真正的守门人是
            #      `tests/test_boresch_dihedral_convention.py`（符号约定）。
            _dev = boresch_committed_deviation_sigma(
                committed_eq=orig_eq,
                current_eq=new_eq,
                force_constants=boresch_params.get("force_constants") or {},
                temperature_k=float(self.temperature.value_in_unit(unit.kelvin)),
            )
            # ⚠️ 取 `deviation_sigma`（偏离几个 σ），**不是** `sigma`（分布宽度本身）。
            # 与本文件 `_assert_committed_boresch_still_matches_pose`（8073 行）那个既有调用点同一口径。
            _worst_name, _worst = None, 0.0
            for _name, _row in (_dev or {}).items():
                _sig = float(_row.get("deviation_sigma", 0.0) or 0.0)
                if np.isfinite(_sig) and _sig > _worst:
                    _worst_name, _worst = _name, _sig
            if _worst > float(BORESCH_COMMITTED_MAX_DEVIATION_SIGMA):
                self._log(
                    f"  [WARN] 自动更新拦截（BOR-02）：{_worst_name} 偏离 {_worst:.2f}σ "
                    f"> {float(BORESCH_COMMITTED_MAX_DEVIATION_SIGMA):.1f}σ"
                )
                self._log(
                    "     保留原始平衡值（来自系综均值，比单帧重锚可靠）。"
                    "二面角出现这种量级的偏差通常意味着**反号**或采到了反转构象 —— "
                    "参见 handoffs/BORESCH_DIHEDRAL_SIGN_HANDOFF.md。"
                )
                return boresch_params
            if _worst > float(BORESCH_COMMITTED_WARN_DEVIATION_SIGMA):
                self._log(
                    f"  [WARN] Boresch 平衡值 {_worst_name} 偏离 {_worst:.2f}σ"
                    f"（告警阈值 {float(BORESCH_COMMITTED_WARN_DEVIATION_SIGMA):.1f}σ），"
                    "仍在容许范围内，已采用"
                )

            # ✅ 校验通过，安全覆盖
            boresch_params["equilibrium_values"] = new_eq
            self._log(f"  [OK] 已用最后一帧安全更新 Boresch 平衡值: r0={new_r0*10:.2f}Å, θA={thA_deg:.1f}°, θB={thB_deg:.1f}°")
            self._log(f"     逐自由度最大偏差 {_worst:.2f}σ（{_worst_name}），含三个二面角")
        except Exception as e:
            self._log(f"  [WARN] Boresch 平衡值更新失败: {e}，使用原始值")
        return boresch_params

    def compute_final_results(self, sampling_results: Dict, correction_results: Dict, system: openmm.System = None, decoupling_scheme: str = "dual_lambda") -> Dict:
        if (
            str(getattr(self, "charge_treatment", "") or "").strip().lower()
            == CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER
        ):
            reservoir = getattr(self, "charge_transfer_reservoir_correction", None)
            if reservoir is None:
                # 🔑🔑 [2026-09-18] 未闭合 charge-transfer 的**第五道**闸：逐腿
                # 最终结果落盘。诊断模式要一起解，否则两条腿都采完了却写不出
                # final_results.json —— 前四道全放行也没用。
                if not getattr(self, "unclosed_charge_transfer_diagnostics", False):
                    raise RuntimeError(
                        "charge-transfer pipeline 缺少已验证的双腿 reservoir correction；"
                        "compute_final_results 不允许把未闭合 endpoint 写成最终结果"
                        "（只要诊断数值 ⟹ `--run-unclosed-charge-transfer-diagnostics`；"
                        "产物仍标记不得发布。）"
                    )
                self._log(
                    "  [诊断模式] 本腿最终结果在**缺 carrier reservoir correction** 的"
                    "情况下落盘：已带 must_not_report_delta_g_bind=true，不得发布。"
                )
            # Re-validate at the final-result boundary as well as construction
            # time.  This protects callers that instantiate a lightweight
            # pipeline object or mutate its protocol between sampling and
            # aggregation.
            # ⚠️ 诊断模式下 `reservoir` 就是 None（上面刚放行），没有东西可校验 ——
            # 不能把 None 喂进校验器。
            if reservoir is not None:
                self.charge_transfer_reservoir_correction = (
                    validate_charge_transfer_reservoir_correction(
                        reservoir,
                        temperature_k=self.temperature.value_in_unit(unit.kelvin)
                        if hasattr(self, "temperature")
                        and hasattr(self.temperature, "value_in_unit")
                        else None,
                    )
                )
        # Constraints are present in both endpoint Hamiltonians and therefore
        # cancel in the alchemical free-energy difference. A mass-based
        # mu/mu_ref term is not a valid correction for this protocol and used
        # to inject a spurious ligand-size-dependent Delta G.
        cons_correction = 0.0

        # [P1-19] 哪条腿（complex/solvent）跑的这次计算，供下面写进 `final`
        # 供 format_results_human 选对标题——此前这条腿身份从不落盘，
        # UnitFormatter.format_results_human 只能靠字段名猜，而
        # `total_delta_G_complex_kJ_mol` 这个键在 solvent 腿里也一样存在
        # （见下方 total_dg 的构造，历史上就叫这个名字，不分腿），于是 solvent
        # 腿的人类可读报告总是打印"复合物总自由能"。
        _system_type = str(
            (getattr(self, "_last_run_config", {}) or {}).get("system_type", "complex")
        ).lower()

        stage0 = sampling_results.get("stage0")
        if correction_results.get("uses_analytical_release_formula", False) and not stage0:
            raise RuntimeError(
                "使用了 Boresch 解析释放修正，但缺少 attachment stage0；拒绝不闭合循环。"
            )
        dg_attach, err_attach = (
            validate_boresch_attachment_result(stage0) if stage0 is not None else (0.0, 0.0)
        )

        # 🔑 核心修复：严格累加物理自由能分量
        if decoupling_scheme == "dual_lambda":
            dg_decharge = sampling_results.get("stage1", {}).get("total_delta_G", 0.0)
            dg_vdw = sampling_results.get("stage2", {}).get("total_delta_G", 0.0)
            err_decharge = sampling_results.get("stage1", {}).get("total_error", 0.0)
            err_vdw = sampling_results.get("stage2", {}).get("total_error", 0.0)
            
            # 🔑 [P1-17] Boresch attachment 腿 A′→A。
            # ΔG_complex 此前是 ΔG(A→B)+ΔG_release，其中 A =「配体耦合 + 限制已打开」；
            # 但物理结合态是 A′ =「配体耦合 + 无限制」。缺的这一步会让 charging/vdW
            # 在受约束系综里测出的值无处安放，表现为与参考方法的逐项差异。
            # 补上之后循环对任意限制强度严格闭合——**不要**再单独修正 charging，
            # 那会重复计数。
            # 符号：stage0 报的是 A′→A 方向，Boresch 势处处 ≥0 ⟹ 该项恒 ≥0，
            # 直接相加，不取负号。字段名与 stage1/stage2 的 total_delta_G 刻意不同，
            # 就是为了防止被当成同一种量反号求和。

            dg_phys = dg_attach + dg_decharge + dg_vdw
            err_phys = np.sqrt(err_attach**2 + err_decharge**2 + err_vdw**2)
            if stage0:
                self._log(
                    f"  双λ解耦: ΔG_attach={dg_attach:.2f} + ΔG_charge={dg_decharge:.2f} "
                    f"+ ΔG_vdw={dg_vdw:.2f} = {dg_phys:.2f} ± {err_phys:.2f} kJ/mol"
                )
            elif _system_type == "complex":
                self._log(
                    f"  双λ解耦: ΔG_charge={dg_decharge:.2f} + ΔG_vdw={dg_vdw:.2f} "
                    f"= {dg_phys:.2f} ± {err_phys:.2f} kJ/mol"
                )
                self._log(
                    "  [WARN] [P1-17] 未提供 Boresch attachment 腿 (stage0)，"
                    "复合物腿缺 A′→A 项；该结果不是闭合循环。"
                )
        else:
            dg_phys = sampling_results.get("total_delta_G", 0.0) + dg_attach
            err_phys = np.sqrt(sampling_results.get("total_error", 0.0)**2 + err_attach**2)

        # 🔑 [P2-14] LJ 长程尾项到底有没有被附加，必须来自生产者，不能写死 True。
        # 两条生产路径各有自己的真相来源：
        #   * 传统 REMD / single_lambda：TraditionalMBARAnalyzer 已经按正确模式维护
        #     `lj_lrc_metadata`（初始化 applied=False，真算完系数才翻 True），经
        #     `result["diagnostics"]["traditional_lj_lrc"]` 上来——直接读它；
        #   * 双 λ / IBS：真相在 `ibs_wrapper.lj_tail_lrc_coeff_kj_mol is not None`，
        #     该对象不出 ibs_engine，所以与生产者共用同一个谓词
        #     `ibs_lj_tail_lrc_is_applicable`（见其 docstring：共用而不是复写，
        #     DEXP 尾项公式一旦被验证/替换只需改一处）。
        _lj_lrc_potential_type = str(
            (getattr(self, "_last_run_config", {}) or {}).get("potential_type", "softcore")
        )
        _traditional_lrc = (
            (sampling_results.get("diagnostics") or {}).get("traditional_lj_lrc")
            if isinstance(sampling_results, dict)
            else None
        )
        if isinstance(_traditional_lrc, dict) and "applied" in _traditional_lrc:
            _lj_lrc_applicable = bool(_traditional_lrc.get("applied"))
            _lj_lrc_truth_source = "traditional_mbar_analyzer_lj_lrc_metadata"
        else:
            # ⚠️ 用 getattr 而不是直接取属性：`compute_final_results` 会被
            # `ABFEPipeline.__new__` 出来的裸实例调用（tests/test_lrc_reporting_honesty.py
            # 刻意绕过 __init__ 只设必要字段）。缺属性时按 None 处理 = legacy 协议，
            # 与本改动前同义，不会让报告口径悄悄变。
            _lj_lrc_applicable = bool(
                ibs_lj_tail_lrc_is_applicable(
                    _lj_lrc_potential_type,
                    getattr(self, "dispersion_protocol", None),
                    getattr(self, "environment_type", None),
                )
            )
            _lj_lrc_truth_source = (
                "ibs_lj_tail_lrc_is_applicable(potential_type, dispersion_protocol, environment_type)"
            )

        # ✅ 显式加入 Boresch 修正与约束修正
        dg_boresch = correction_results.get("delta_g_rest", 0.0)
        total_dg = dg_phys + dg_boresch
        # `correction_results["error"]` includes the deterministic model/systematic
        # uncertainty when the cosine Boresch force is compared with the local
        # Gaussian release formula.  There is no separate constraint Jacobian
        # term in the present fixed-constraint Hamiltonian.
        total_err = np.sqrt(err_phys**2 + correction_results.get("error", 0.0)**2)

        # ⚠️ 与上面 _lj_lrc_applicable 同一个理由：`compute_final_results` 会被
        # `ABFEPipeline.__new__` 出来的裸实例调用（tests/test_lrc_reporting_honesty.py、
        # tests/test_format_results_human_leg_label.py 刻意绕过 __init__，system=None）。
        # `constraint_identity_fingerprint()` 第一件事就是 `system.getNumParticles()`，
        # 直接传 None 会在多小时运行的**最末尾**抛 AttributeError 把结果丢掉。
        # 拿不到 System 时写一份**显式的"身份不可用"**记录：它刻意**不带**
        # `comparison_sha256`，所以 `runabfe._assert_matching_result_constraint_identity`
        # 仍然会拒绝汇总（那里判的是 `if not c_hash or c_hash != s_hash: raise`）。
        # 即：把"崩掉"换成"fail closed"，不是换成"放行"。
        _constraint_identity_system = (
            system if system is not None else getattr(self, "system", None)
        )
        _constraint_identity = (
            constraint_identity_fingerprint(
                _constraint_identity_system,
                self.ligand_indices,
            )
            if _constraint_identity_system is not None
            else {
                "unavailable": "no_openmm_system_available_at_final_results",
                "note": (
                    "本次 compute_final_results 调用没有可用的 OpenMM System，"
                    "无法证明配体约束/HMR 身份；刻意不写 comparison_sha256，"
                    "下游两腿汇总会因此 fail closed。"
                ),
            }
        )

        # 🔑 [2026-09-09] 把各 stage 的 `results_untrusted` 汇总到顶层。
        #
        # 六处生产者写了这个标记（`--allow-untrusted-stage-results` 放行物理目标
        # 支撑度硬门时），但**一个消费者都没有**：既不进 stage 缓存白名单
        # （已一并修），也不进 final_results.json。结果是日志喊了"不得作为可发布
        # 结果"，而落盘产物里没有任何字段能把它和一次干净通过的运行区分开。
        _untrusted_stages = []
        _quality_failures = []
        for _stage_key in ("stage0", "stage1", "stage2"):
            _stage_result = sampling_results.get(_stage_key) or {}
            if not isinstance(_stage_result, dict):
                continue
            if _stage_result.get("results_untrusted"):
                _untrusted_stages.append(_stage_key)
            for _failure in _stage_result.get("stage_quality_failures") or []:
                _quality_failures.append({"stage": _stage_key, **_json_safe(_failure)})

        # 🔑🔑 [2026-09-15 用户拍板] **精度只由跨独立重复的样本 SD 判定。**
        # 单次 run 结构上只有一个重复 ⟹ `UNMEASURED`。
        # ⚠️ `UNMEASURED` **不是达标，也不是不达标** —— 它是"没测"。
        # ⚠️ 这里**刻意不**把单次 MBAR 的 σ（`total_error` / 逐段 σ /
        #    `max_endpoint_uncertainty_kJ_mol`）当成精度结论呈现：那是渐近估计，
        #    在本仓 `N_eff/g` 常年个位数时系统性偏小，且对「该采的构型一次都没
        #    采到」结构性失明（4W53 +32、decharging −88，两次 σ 都很小）。
        #    σ 照旧原样落在 `total_error_kJ_mol` 等字段里，那是误差棒，不是验收结论。
        _precision_evidence = _single_run_precision_payload()
        _precision_status = _precision_evidence.get("status", PRECISION_UNMEASURED)
        _publishable_reason = _stage_precision_rejection_reason({
            "precision_status": _precision_status,
            "precision_evidence": _precision_evidence,
        })
        # 🔑🔑 [2026-09-17，用户拍板 B] **`publishable` 必须显式合取 `not results_untrusted`。**
        #
        # 下面那段注释写着「必须同时满足 analysis_status == ANALYSIS_COMPLETE **且**
        # precision 达标」，但代码里 `_publishable_reason` **只来自精度那一条**：
        # analysis_status 靠「上游已拦」隐式成立，而 `results_untrusted`
        # （质量门把这份结果标了"不得作为可发布结果引用"）**根本不在合取里**。
        # 今天它侥幸不出错，只因为单次 run 的 precision 恒 UNMEASURED ⟹ 恒 False；
        # 一旦将来真有跨重复达标的 run，一份被质量门标黑的结果会直接判成可发布。
        # 正式口径统一成：`analysis_complete and precision_meets and not results_untrusted`。
        if _publishable_reason is None and bool(_untrusted_stages):
            _publishable_reason = (
                f"阶段 {_untrusted_stages} 被标记 `results_untrusted`（未标定的**临时**"
                "发布阻断条件，见各 stage 的 `stage_quality_failures`）⟹ 不得作为"
                "**已验收**结果发布。⚠️ 这些阈值都没有标定过，它是**临时**阻断、"
                "不是科学验收标准；要解除必须先标定，不是把门删掉。"
            )

        final = {
            "decoupling_scheme": decoupling_scheme,
            # 顶层可发布性标记。True 表示至少有一个阶段的质量诊断未达标；
            # [2026-09-15] 这些诊断已降级为报告（不再 raise、不再触发补帧），
            # 标记本身保留：它是"看过这些诊断的人应该知道"的那条信息。
            "results_untrusted": bool(_untrusted_stages),
            "results_untrusted_stages": _untrusted_stages,
            # ---- 精度（唯一判据：跨独立重复的样本 SD，见 abfe_core.cross_repeat_precision）----
            "precision_status": _precision_status,
            "precision_evidence": _precision_evidence,
            "precision_status_semantics": (
                "UNMEASURED 不是达标也不是不达标 —— 它是「没测」。"
                "达标(MEETS_CROSS_REPEAT_TARGET)只说明可重复，不构成真实误差 < 1 kcal/mol 的证明。"
                "本文件里的 total_error_kJ_mol / 逐段 σ 是 MBAR 误差棒，**不是**精度结论。"
            ),
            # 能不能当**已验收**结果发布：必须同时满足
            #   各 stage analysis_status == ANALYSIS_COMPLETE（硬不变量，上游已拦）
            #   且 precision_status == MEETS_CROSS_REPEAT_TARGET
            #   且 not results_untrusted（[2026-09-17] 以前**漏了这一条**，见上面）
            # 单次 run 恒不满足第二条 ⟹ 恒为 False。
            "publishable_as_accepted_result": _publishable_reason is None,
            "publishable_rejection_reason": _publishable_reason,
            "stage_quality_failures": _quality_failures,
            # [2026-09-18] 未闭合/未验收的 charge-transfer ⟹ 禁报标记跟着这条腿的
            # 产物走。中性配体返回 `{}` ⟹ 既有 final_results.json 逐字节不变。
            **charge_transfer_result_markers(getattr(self, "charge_protocol", None)),
            # [P1-19] 供 UnitFormatter.format_results_human 选人类可读标题用，
            # 也供审计时确认这份 final_results.json 到底是哪条腿产出的。
            "system_type": _system_type,
            "constraint_identity": _constraint_identity,
            "decoupling_delta_G_kJ_mol": dg_phys,
            # [P1-17] attachment 项已计入 decoupling_delta_G_kJ_mol，这里单列供审计。
            # present=False 表示这一轮没跑 attachment 腿，循环未闭合。
            "boresch_attachment": {
                "present": bool(sampling_results.get("stage0")),
                "converged": stage0.get("converged") if stage0 else None,
                "convergence_gates_enforced": (
                    bool(stage0.get("convergence_gates_enforced", True)) if stage0 else True
                ),
                "delta_G_kJ_mol": float(
                    (sampling_results.get("stage0") or {}).get("attachment_delta_G_kJ_mol", 0.0) or 0.0
                ),
                "error_kJ_mol": float(
                    (sampling_results.get("stage0") or {}).get("attachment_error_kJ_mol", 0.0) or 0.0
                ),
                "direction": "A_prime_to_A (restraint OFF -> ON), always >= 0",
                "already_included_in_decoupling_delta_G": True,
            },
            "constraint_correction_kJ_mol": cons_correction,
            "boresch_correction_kJ_mol": dg_boresch,
            # ✅ total_delta_G_complex_kJ_mol (见下方 total_dg) 恒等于
            # dg_phys + dg_boresch，即 Boresch 释放修正已经烘焙
            # 进 total_delta_G_complex_kJ_mol。runabfe.py 等下游消费者读取本文件时，
            # 不应再对 total_delta_G_complex_kJ_mol 或最终 ΔG_bind 二次扣减
            # boresch_correction_kJ_mol，否则会重复计入该修正项。
            "boresch_correction_already_included_in_total_delta_G": True,
            "boresch_correction_diagnostics": {
                "method": correction_results.get("method"),
                "diagnostics": correction_results.get("diagnostics", {}),
                "force_constants_raw": correction_results.get("force_constants_raw", {}),
                "force_constant_clipped": correction_results.get("force_constant_clipped", {}),
                "uses_analytical_release_formula": bool(correction_results.get("uses_analytical_release_formula", False)),
                "analytical_release_assumption": correction_results.get("analytical_release_assumption", ""),
            },
            # [P0-12a / §3.0] 配体构象诊断。§3.0 早就要求"记录溶剂腿配体回转半径与
            # 内部氢键随 λ 的变化"，但一直没实现 —— 2026-08-04 那轮膜运行的溶剂腿
            # 配体塌缩（0.66 nm）而复合物腿是伸展（1.28 nm），两条腿在给不同构象族
            # 做热力学循环，全程无人看见。现在每条腿都自报，跨腿门在
            # `abfe_core.combine_binding_free_energy` 里判（唯一一处）。
            "ligand_conformer_diagnostics": self._ligand_conformer_diagnostics(),
            "lj_long_range_dispersion_correction": {
                # 🔑 [P2-14] 这里原来是裸字面量 True，对 DEXP 运行无条件说谎。
                # 现在与生产者 build_ibs_dual_system 共用同一个谓词
                # （ibs_engine.ibs_lj_tail_lrc_is_applicable），所以 DEXP 的解析
                # 尾项公式一旦被验证/替换，行为和报告会一起动，不会再分叉。
                "applicable": _lj_lrc_applicable,
                "applied": _lj_lrc_applicable,
                "potential_type": _lj_lrc_potential_type,
                "truth_source": _lj_lrc_truth_source,
                "not_applied_reason": (
                    None if _lj_lrc_applicable
                    else ibs_lj_tail_lrc_inapplicable_reason(
                        _lj_lrc_potential_type,
                        getattr(self, "dispersion_protocol", None),
                        getattr(self, "environment_type", None),
                    )
                ),
                # [B6] 膜协议这一维必须一并落盘：否则看到 applied=False 只会以为
                # 是 DEXP，看不出是"膜体系按 §1.3 主动关闭了均匀密度 LRC"。
                "dispersion_protocol": getattr(self, "dispersion_protocol", None),
                "environment_type": getattr(self, "environment_type", None),
                "delta_G_kJ_mol": None,
                "status": (
                    "implemented_analytic_mean_field_switching_softcore_aware"
                    if _lj_lrc_applicable
                    else "not_applied_tail_formula_unvalidated_for_this_potential"
                ),
                "protocol_version": TRADITIONAL_LJ_LRC_PROTOCOL_VERSION,
                "note": ("" if _lj_lrc_applicable else (
                    f"NOT APPLIED for potential_type={_lj_lrc_potential_type!r}, "
                    f"dispersion_protocol={getattr(self, 'dispersion_protocol', None)!r}: "
                    f"{ibs_lj_tail_lrc_inapplicable_reason(_lj_lrc_potential_type, getattr(self, 'dispersion_protocol', None), getattr(self, 'environment_type', None))}. "
                    "ibs_engine.py::build_ibs_dual_system leaves "
                    "ibs_wrapper.lj_tail_lrc_coeff_kj_mol = None, and every consumer "
                    "short-circuits to zeros, so the reported free energy contains NO "
                    "long-range dispersion correction. The description that follows "
                    "documents what the correction does when it IS applied; it did not "
                    "run for this result. "
                )) + (
                    "OpenMM's native CustomNonbondedForce.setUseLongRangeCorrection cannot be used here: "
                    "the softcore VDW CV expression bundles LJ and Coulomb into one CustomNonbondedForce, "
                    "and OpenMM's analytic tail integral diverges (and was empirically observed to crash "
                    "the CUDA backend) once real nonzero charges are present in that combined expression "
                    "(see tools/diagnostics/probe_lrc_interaction_group_compat.py Q3). Instead, a hand-derived analytic "
                    "correction is precomputed once per window in ibs_engine.py::build_ibs_dual_system "
                    "(_lj_tail_lrc_coefficients_kj_mol) and added per-frame, per-lambda_vdw-state inside "
                    "IBSSampler.collect_energies() before MBAR sees the energies. As of protocol version 2, "
                    "this is a real switching-aware + softcore-aware numerical integral -- it restores both "
                    "the energy the 1.0-1.2nm switching function removes AND the standard tail beyond the "
                    "1.2nm cutoff, integrated against the actual softcore denominator D(r) = "
                    "alpha_lj*(1-lambda_vdw)^m_lj + r^6 (not a bare r^6), and includes both the attractive "
                    "r^-6 and repulsive r^-12 moments (S6, S12) rather than dispersion-only. (Protocol "
                    "version 1, superseded, only integrated the plain r^-6 tail beyond the hard cutoff and "
                    "ignored the switching region entirely.) Because it is folded into the raw interaction "
                    "energies feeding MBAR rather than applied as a separate additive scalar afterward, it "
                    "is not separable into its own delta_G_kJ_mol contribution the way the Boresch "
                    "correction is -- it is already included in total_delta_G_complex_kJ_mol below. Shared "
                    "by three consumers of the same per-lambda coefficient array "
                    "(ibs_wrapper.lj_tail_lrc_coeff_kj_mol): IBSSampler production sampling, the fixed-H "
                    "overlap probe, and (via a parallel construction using BeutlerSoftcoreBuilder's default "
                    "alpha_lj/power_lj) TraditionalMBARAnalyzer.compute_u_kn for the "
                    "BeutlerSoftcoreBuilder/--decoupling single_lambda REMD path, which now has an "
                    "equivalent correction rather than none."
                ),
            },
            "total_delta_G_complex_kJ_mol": float(total_dg),
            "total_delta_G_complex_kcal_mol": float(total_dg / 4.184),
            "total_error_kJ_mol": float(total_err),
            "total_error_kcal_mol": float(total_err / 4.184),
            "charge_transfer_reservoir_correction": getattr(
                self, "charge_transfer_reservoir_correction", None
            ),
            "timestamp": datetime.now().isoformat(),
            "diagnostics": sampling_results.get("diagnostics", {}),
            "stage_diagnostics": {
                "stage1": sampling_results.get("stage1", {}).get("diagnostics", {}),
                "stage2": sampling_results.get("stage2", {}).get("diagnostics", {}),
                "stage1_lambda_endpoints": sampling_results.get("stage1", {}).get("lambda_endpoint_diagnostics", {}),
                "stage2_lambda_endpoints": sampling_results.get("stage2", {}).get("lambda_endpoint_diagnostics", {}),
            },
            "provenance": _collect_pipeline_provenance(
                config=getattr(self, "_last_run_config", {}),
                # 与本函数开头 `_constraint_identity_system` 同一个理由：裸实例
                # （`object.__new__`）上没有 `system` 属性，裸取会在多小时运行的
                # **最末尾**抛 AttributeError 把结果丢掉。
                system=system if system is not None else getattr(self, "system", None),
                topology=self.topology,
                positions=self.positions,
                command_line=getattr(self, "_command_line", None),
            ),
        }
        _qualification = charge_treatment_qualification_payload(
            getattr(self, "charge_treatment", None)
        )
        if _qualification:
            final.update(_qualification)
            final["provenance"]["production_qualification"] = dict(
                _qualification
            )
        if getattr(self, "charge_transfer_reservoir_correction", None) is not None:
            final["provenance"]["charge_transfer_reservoir_correction"] = (
                self.charge_transfer_reservoir_correction
            )

        # [B5] Keep the per-leg runtime identity directly beside the result as
        # well as in the protocol key.  This is deliberately the minimal cache
        # identity (fingerprint + protocol/leg/path), never coordinates or the
        # selector's selection_provenance.
        if getattr(self, "_coion_runtime_identity", None) is not None:
            final["co_alchemical_ion_runtime_identity"] = (
                self._coion_runtime_identity
            )
            final["provenance"]["co_alchemical_ion_runtime_identity"] = (
                self._coion_runtime_identity
            )
        
        out_path = os.path.join(self.output_dir, "final_results.json")
        # 🔑 [2026-09-20] 跑了几小时的**最终交付物**必须原子写：裸 open+dump 在进程
        # 中途被杀时留下一个截断的 JSON，而下游（汇总 / `--analyze-only` / benchmark
        # 采集）读到的是"文件存在但解析失败"。同目录同级产物本来就全走 `_atomic_write_json`。
        _atomic_write_json(out_path, final, cls=NumpyEncoder)
        cycle_path = os.path.join(self.output_dir, "thermodynamic_cycle.md")
        with open(cycle_path, "w", encoding="utf-8") as f:
            f.write(THERMODYNAMIC_CYCLE_DOC + "\n")
        if _publishable_reason is not None:
            self._log(
                "\n  [报告] **这份结果不得作为已验收结果发布**："
                f"{_publishable_reason}\n"
                f"         precision_status={_precision_status}；"
                f"precision_evidence={json.dumps(_precision_evidence, ensure_ascii=False)}\n"
                "         「未测」≠「不达标」。要测出精度，需要至少 "
                f"{MIN_INDEPENDENT_REPEATS} 个**独立重复**（不同 repeat_seed 的完整 run），"
                "再由 abfe_core.cross_repeat_precision() 对它们的 ΔG_bind 求样本 SD。\n"
                "         ⚠️ 本文件里的 total_error_kJ_mol 是单次 MBAR 的误差棒，"
                "不是精度结论，不要拿它替代上面这条。"
            )
        self._log(f"\n[OK] 最终结果已保存: {out_path}")
        self._log(f"  [OK] 热力学循环说明已保存: {cycle_path}")
        self._log(UnitFormatter.format_results_human(final))
        return final

    def run_full_abfe_loop(
        self,
        decoupling_scheme="dual_lambda",
        run_solvent=True,
        solvent_gro=None,
        solvent_top=None,
        **kwargs
    ):
        """完整 ABFE 循环：复合物 + 溶剂相 → 结合自由能"""
        # 1. 复合物腿
        self._log(f"\n{'='*60}")
        self._log(f"开始复合物相 ABFE 计算...")
        self._log(f"{'='*60}")
        complex_kwargs = dict(kwargs)
        complex_kwargs.setdefault("system_type", "complex")
        complex_res = self.run_full_pipeline(decoupling_scheme=decoupling_scheme, run_equilibration=True, **complex_kwargs)
        
        # 🔑 [ATT-09] 循环闭合统一走 abfe_core.combine_binding_free_energy（见下方
        # 溶剂腿分支）。这里只先取出 complex 侧的两个量；没有溶剂腿时保持既有行为，
        # 但必须说清楚那不是一个结合自由能。
        dg_complex = complex_res.get(
            "total_delta_G_complex_kJ_mol",
            complex_res.get("total_delta_G", 0.0),
        )
        err_complex = complex_res.get(
            "total_error_kJ_mol",
            complex_res.get("total_error", 0.0),
        )
        delta_g_bind = -dg_complex
        total_err_bind = err_complex
        cycle = None

        if run_solvent and solvent_gro and solvent_top:
            print("\n启动溶剂相 (Ligand-in-Water) 计算...")
            from abfe_core import SolventLegRunner  # ✅ 修复 E10：正确导入路径
            # ✅ 修复：传递残基名称字符串而非整数索引
            ligand_resname = self.topology.atom(self.ligand_indices[0]).residue.name
            solvent_runner = SolventLegRunner(ligand_resname, platform_name=self.platform_name)
            sys_solv, top_solv, pos_solv, box_solv = solvent_runner.build_solvent_system(solvent_gro, solvent_top)
            solvent_ligand_indices = [
                atom.index for atom in top_solv.atoms()
                if atom.residue.name == ligand_resname
            ]
            
            solvent_kwargs = dict(kwargs)
            solvent_kwargs.setdefault("decoupling_scheme", decoupling_scheme)
            solvent_kwargs["system_type"] = "solvent"
            solvent_kwargs["boresch_params"] = None
            solvent_kwargs["charge_treatment"] = self.charge_treatment
            # The complex pipeline is the authority for this two-leg artifact;
            # do not let a stale/path-valued kwargs entry silently give the
            # solvent leg a different correction.
            solvent_kwargs[
                "charge_transfer_reservoir_correction"
            ] = getattr(self, "charge_transfer_reservoir_correction", None)
            # 🔑 [0831issue P2] repeat-seed contract 必须跟到溶剂腿。以前这个入口
            # 完全不传 repeat_seed/leg_name，于是溶剂腿的 `seed_ledger` 恒为 None
            # ——两条腿的随机流不是"同一个 repeat 的两条独立腿"，EXP-019 种子契约在
            # 这条路径上整段失效。leg_name 必须是 'solvent'（复合物腿是 'complex'），
            # 两者共用同一个 repeat_seed、由 leg 名做域分隔，这正是 ledger 的设计。
            # repeat_seed 为 None 时（未启用独立重复）行为逐位不变。
            _repeat_seed = getattr(self, "repeat_seed", None)
            if _repeat_seed is not None:
                solvent_kwargs["repeat_seed"] = int(_repeat_seed)
                solvent_kwargs["leg_name"] = "solvent"
            solvent_res = solvent_runner.run_solvent_decoupling(pos_solv, top_solv, solvent_ligand_indices, **solvent_kwargs)
            if str(self.charge_treatment or "").strip().lower() == CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER:
                expected_correction = getattr(
                    self, "charge_transfer_reservoir_correction", None
                )
                # 🔑🔑 [2026-09-18] 未闭合 charge-transfer 的**第六道**闸：这条
                # 内建双腿路径自己的汇总一致性检查。诊断模式下没有 correction 可对，
                # 整段跨腿一致性检查按定义不成立 ⟹ 跳过，而不是拿 None 去比。
                if expected_correction is None:
                    if not getattr(
                            self, "unclosed_charge_transfer_diagnostics", False):
                        raise RuntimeError(
                            "charge-transfer 循环缺少已验证的 reservoir correction；"
                            "拒绝汇总两条腿"
                            "（只要诊断数值 ⟹ `--run-unclosed-charge-transfer-diagnostics`；"
                            "产物仍标记不得发布。）"
                        )
                    self._log(
                        "  [诊断模式] 缺 carrier reservoir correction ⟹ 跳过跨腿一致性"
                        "核对，reservoir 项按 0 计；合成 ΔG_bind 少一整项，不得发布。"
                    )
                    expected_canonical = None
                else:
                    expected_canonical = json.dumps(
                        expected_correction, sort_keys=True, separators=(",", ":")
                    )
                # 没有 correction 可对 ⟹ 空序列，整段跨腿核对不执行。
                _cross_leg_pairs = (
                    (("complex", complex_res), ("solvent", solvent_res))
                    if expected_canonical is not None else ()
                )
                for leg_name, leg_result in _cross_leg_pairs:
                    candidate = (
                        leg_result.get("charge_transfer_reservoir_correction")
                        if isinstance(leg_result, dict)
                        else None
                    )
                    if not isinstance(candidate, dict):
                        raise RuntimeError(
                            f"charge-transfer {leg_name} leg 未返回 reservoir correction；"
                            "拒绝混合未闭合结果"
                        )
                    candidate = validate_charge_transfer_reservoir_correction(
                        candidate,
                        temperature_k=self.temperature.value_in_unit(unit.kelvin),
                    )
                    if json.dumps(candidate, sort_keys=True, separators=(",", ":")) != expected_canonical:
                        raise RuntimeError(
                            f"charge-transfer {leg_name} leg 的 reservoir correction 与主腿不一致"
                        )
            # ✅ solvent_runner 委托给同一个 run_full_pipeline，其口径与 complex 侧一致，
            # 主键是 total_delta_G_complex_kJ_mol；decoupling_delta_G_kJ_mol 只是
            # _analyze_dual_leg 等旧辅助函数使用的口径，这里只作为兜底，避免误取旧字段。
            dg_solvent = solvent_res.get(
                "total_delta_G_complex_kJ_mol",
                solvent_res.get("decoupling_delta_G_kJ_mol", solvent_res.get("total_delta_G", 0.0)),
            )
            err_solvent = solvent_res.get(
                "total_error_kJ_mol", solvent_res.get("total_error", 0.0)
            )
            # 🔑 [ATT-09] 这里此前是 `delta_g_bind += dg_solvent` 手写闭合，且
            # **完全没有 APBS 项**——runabfe.main() 和 run_post_analysis() 一直在读
            # config["apbs_correction_kJ_mol"]，只有这条路径和 traditional 路径没读，
            # 对带电配体等于静默漏掉整项有限尺寸静电修正。现在与其余三处共用
            # abfe_core.combine_binding_free_energy，并从 run kwargs 读同一个标量
            # （由离线 apbs_correction.py 的 collect 步骤算出并经
            # --apbs-correction-kj-mol 传入；本流程内不调 APBS）。
            #
            # complex 侧取的是 total_delta_G_complex_kJ_mol，Boresch 释放项已烘焙其中
            # （abfe_pipeline: total_dg = dg_phys + dg_boresch；约束项为零），
            # 所以 boresch_already_included_in_complex=True，不再减第二次。
            cycle = combine_binding_free_energy(
                dg_complex_kJ_mol=dg_complex,
                dg_solvent_kJ_mol=dg_solvent,
                err_complex_kJ_mol=err_complex,
                err_solvent_kJ_mol=err_solvent,
                dg_boresch_kJ_mol=complex_res.get("boresch_correction_kJ_mol", 0.0),
                boresch_already_included_in_complex=True,
                apbs_correction_kJ_mol=float(
                    kwargs.get("apbs_correction_kJ_mol", 0.0) or 0.0
                ),
                charge_transfer_reservoir_correction_kJ_mol=(
                    float(
                        getattr(self, "charge_transfer_reservoir_correction", {})
                        .get("delta_G_bind_correction_kJ_mol", 0.0)
                    )
                    if getattr(self, "charge_transfer_reservoir_correction", None)
                    else 0.0
                ),
                charge_transfer_reservoir_error_kJ_mol=(
                    float(
                        getattr(self, "charge_transfer_reservoir_correction", {})
                        .get("error_kJ_mol", 0.0)
                    )
                    if getattr(self, "charge_transfer_reservoir_correction", None)
                    else 0.0
                ),
            )
            delta_g_bind = cycle["delta_G_bind_kJ_mol"]
            total_err_bind = cycle["total_error_kJ_mol"]

        if cycle is None:
            print(
                "\n[WARN] 未运行溶剂腿：下面这个数只是 -ΔG_complex，**不是**结合自由能，"
                "热力学循环没有闭合。"
            )
        print(f"\n最终结合自由能 ΔG_bind = {delta_g_bind:.2f} ± {total_err_bind:.2f} kJ/mol")
        return {
            "delta_g_bind": delta_g_bind,
            "total_error": total_err_bind,
            "complex": complex_res,
            "charge_transfer_reservoir_correction": getattr(
                self, "charge_transfer_reservoir_correction", None
            ),
            # [ATT-09] 循环闭合的完整记账；未跑溶剂腿时为 None，明确表示循环未闭合。
            "thermodynamic_cycle_terms": cycle,
            "cycle_closed": cycle is not None,
        }

    _load_ibs_window_outputs_from_dir = staticmethod(load_ibs_window_outputs_from_dir)

    @staticmethod
    def _build_vanishing_rescue_ranges(
        failing_window_indices: List[int],
        base_ranges: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Replace each failed ensemble by smaller overlapping ensembles.

        The lambda grid is immutable.  These are new sampling ensembles over
        existing states, kept in a separate rescue directory.

        🔑 [REWIND-01] 实现搬到 `abfe_preoptimizer.vanishing_rescue_ranges`：
        控制器要用同一份切法判可行性 / 算子窗数，而它 import 不动本模块
        （循环依赖 + openmm）。这里只剩转发，别在这里再写一遍。
        """
        return vanishing_rescue_ranges(failing_window_indices, base_ranges)

    @staticmethod
    def _stage_quality_failure_details(result: Dict) -> List[Dict]:
        """Return per-window final-gate failures with the exact worst state."""
        diagnostics = result.get("window_overlap_diagnostics") or []
        ratio_threshold = result.get("min_overlap_threshold")
        absolute_threshold = result.get("min_absolute_ess_threshold")
        decorrelated_threshold = result.get("min_decorrelated_samples_threshold")
        uncertainty_threshold = result.get(
            "max_endpoint_uncertainty_kJ_mol_threshold"
        )
        # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 物理目标支撑度的两项阈值。
        raw_absolute_threshold = result.get("raw_min_absolute_ess_threshold")
        top1pct_threshold = result.get("max_top1pct_raw_weight_threshold")
        failures: List[Dict] = []
        for record in diagnostics:
            reasons = []
            ratio = record.get("min_ess_ratio")
            absolute = record.get("absolute_ess")
            n_decorrelated = record.get("n_frames_decorrelated")
            uncertainty = record.get("endpoint_diff_uncertainty_kJ_mol")
            raw_absolute = record.get("raw_min_absolute_ess")
            top1pct_values = record.get("top1pct_raw_weight") or []
            top1pct_finite = [
                float(x) for x in top1pct_values
                if x is not None and np.isfinite(float(x))
            ]
            worst_top1pct = max(top1pct_finite) if top1pct_finite else None
            if ratio_threshold is not None and (
                ratio is None or float(ratio) < float(ratio_threshold)
            ):
                reasons.append("ess_ratio")
            if absolute_threshold is not None and (
                absolute is None or float(absolute) < float(absolute_threshold)
            ):
                reasons.append("absolute_ess")
            if decorrelated_threshold is not None and (
                n_decorrelated is None
                or int(n_decorrelated) < int(decorrelated_threshold)
            ):
                reasons.append("decorrelated_samples")
            if uncertainty_threshold is not None and (
                uncertainty is None
                or not np.isfinite(float(uncertainty))
                or float(uncertainty) > float(uncertainty_threshold)
            ):
                reasons.append("endpoint_uncertainty")
            # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 这两项量的是"重加权到没有
            # Group-4 防护壳的物理目标态之后还剩多少真实支撑"，与上面几项（都在
            # 共模因子被除掉之后的 mixture 口径里）正交。缺值 == 失败，不是通过。
            if raw_absolute_threshold is not None and (
                raw_absolute is None
                or not np.isfinite(float(raw_absolute))
                or float(raw_absolute) < float(raw_absolute_threshold)
            ):
                reasons.append("target_support_raw_absolute_ess")
            if top1pct_threshold is not None and (
                worst_top1pct is None
                or float(worst_top1pct) > float(top1pct_threshold)
            ):
                reasons.append("target_support_top1pct_raw_weight")
            if not reasons:
                continue

            per_lambda = record.get("ess_ratio_per_lambda") or {}
            worst_state = None
            worst_ratio = None
            if per_lambda:
                worst_key, worst_value = min(
                    per_lambda.items(), key=lambda item: float(item[1])
                )
                worst_state = int(worst_key)
                worst_ratio = float(worst_value)
            global_states = [int(x) for x in (record.get("lambdas") or [])]
            state_position = (
                global_states.index(worst_state)
                if worst_state is not None and worst_state in global_states
                else None
            )
            lambdas_coul = [float(x) for x in (record.get("lambdas_coul") or [])]
            lambdas_vdw = [float(x) for x in (record.get("lambdas_vdw") or [])]
            failures.append({
                "window_index": int(record.get("window_index", -1)),
                "window_label": record.get("window_label"),
                "window_range": record.get("window_range"),
                "global_states": global_states,
                "lambdas_coul": lambdas_coul,
                "lambdas_vdw": lambdas_vdw,
                "worst_global_state": worst_state,
                "worst_lambda_coul": (
                    lambdas_coul[state_position]
                    if state_position is not None and state_position < len(lambdas_coul)
                    else None
                ),
                "worst_lambda_vdw": (
                    lambdas_vdw[state_position]
                    if state_position is not None and state_position < len(lambdas_vdw)
                    else None
                ),
                "worst_ess_ratio": worst_ratio,
                "min_ess_ratio": ratio,
                "absolute_ess": absolute,
                "n_frames_decorrelated": n_decorrelated,
                "endpoint_uncertainty_kJ_mol": uncertainty,
                "raw_min_absolute_ess": raw_absolute,
                "worst_top1pct_raw_weight": worst_top1pct,
                "failed_gates": reasons,
            })

        # 🔑 [P0-2b] **被跳过的窗口必须也出现在失败清单里。**
        # 因"去相关后有效帧数不足"被跳过的窗口，在生成 overlap 诊断记录**之前**
        # 就 continue 掉了（`ibs_engine.py` 里跳过点在 `window_overlap_records.append`
        # 之前），所以只遍历 `window_overlap_diagnostics` 会把它们整个漏掉 ——
        # 于是"补采这个窗口"这个动作对**最需要它的窗口永远不可达**。
        # 实测：win0 只跑了 250k 步，被跳过后再也没被加过帧，而同一条腿的
        # win3/win4 各自被 rescue 抬到 500k/1M。
        # 注意这里**不往 `window_overlap_diagnostics` 里塞伪记录**：那份列表是
        # 质量门与落盘统计的输入（"只有真的进了协方差链的窗口才进统计"），
        # 掺进没有诊断量的条目会污染它。失败清单是独立的下游产物，补在这里。
        for skipped in (result.get("skipped_windows") or []):
            failures.append({
                "window_index": int(skipped.get("window_index", -1)),
                "window_label": None,
                "window_range": None,
                "global_states": [
                    int(x) for x in (skipped.get("lambda_indices") or [])
                ],
                "lambdas_coul": [],
                "lambdas_vdw": [],
                "worst_global_state": None,
                "worst_lambda_coul": None,
                "worst_lambda_vdw": None,
                "worst_ess_ratio": None,
                "min_ess_ratio": None,
                "absolute_ess": None,
                "n_frames_decorrelated": skipped.get("n_frames_after_decorrelation"),
                "endpoint_uncertainty_kJ_mol": None,
                "raw_min_absolute_ess": None,
                "worst_top1pct_raw_weight": None,
                # 逐态 g 剖面（ibs_engine 侧一并落了）：区分"远端单调衰减"
                # （跨度太大）与"整体偏低"（采样不够）。
                "statistical_inefficiency": skipped.get("statistical_inefficiency"),
                "statistical_inefficiency_per_lambda": skipped.get(
                    "statistical_inefficiency_per_lambda"
                ),
                "skipped_reason": skipped.get("reason"),
                "failed_gates": ["skipped_insufficient_frames_after_decorrelation"],
            })
        return failures

    @staticmethod
    def _format_stage_quality_failure_details(details: List[Dict]) -> str:
        if not details:
            return "未能从 window_overlap_diagnostics 定位具体窗口"
        rows = []
        for item in details:
            label = item.get("window_label") or f"window {item['window_index']}"
            rows.append(
                f"{label} range={item.get('window_range')} states={item.get('global_states')} "
                f"lambda_vdw={item.get('lambdas_vdw')}；worst_state="
                f"{item.get('worst_global_state')} (lambda_vdw={item.get('worst_lambda_vdw')})，"
                f"ESS_ratio={item.get('min_ess_ratio')}, absolute_ESS="
                f"{item.get('absolute_ess')}, N_decorrelated="
                f"{item.get('n_frames_decorrelated')}, endpoint_sigma="
                f"{item.get('endpoint_uncertainty_kJ_mol')} kJ/mol, "
                f"raw_target_ESS={item.get('raw_min_absolute_ess')}, "
                f"top1%_raw_weight={item.get('worst_top1pct_raw_weight')}，failed="
                f"{item.get('failed_gates')}"
            )
        return " | ".join(rows)

    def _assert_stage_result_sane(self, stage_label: str, result: Dict) -> None:
        """
        🔑 熔断检查：MBAR/TMBAR 求解失败或协方差不可用时，此前的代码会把
        total_error=NaN、甚至 total_delta_G 精确等于 0.0 这类明显不可信的结果当作
        "合法完成"写入 checkpoint、标记 completed，并一路传播到最终 ΔG_bind——除了
        日志里一句容易被淹没的警告，没有任何硬性拦截（曾实测出现过 decharging 腿
        total_delta_G=0.0、total_error=NaN 仍被当正常结果使用）。这里把"完全没有
        误差棒"或"自由能/误差不是有限数"当作阶段失败处理，拒绝继续，逼迫先解决
        采样/重叠/Boresch 一致性问题，而不是让一个已知不可信的数字悄悄流入生产结果。

        🔑🔑 [2026-09-15] **这个函数只判硬不变量，不判精度。**
        保留的：ΔG/σ 有限、FD-TI 一致性、自治循环终态、"子集不是 ΔG"、覆盖度、
                身份/provenance 自洽 —— 全部**不依赖任何拟合阈值**。
        降级为报告的：min_overlap / target_support_gate / min_absolute_ess /
                min_decorrelated_samples / max_endpoint_uncertainty_kJ_mol。
                它们照旧原样留在结果里、照旧落盘、照旧打印，但**不再 raise、
                也不再驱动任何自动补帧**（补帧的理由必须是路径不完整，不是一个
                没标定过的阈值没够到）。
        "能不能作为**已验收**结果发布"另看 `precision_status`
                （`_stage_precision_rejection_reason`），单次 run 恒为 UNMEASURED。
        """
        dg = result.get("total_delta_G")
        err = result.get("total_error")
        if dg is None or not np.isfinite(dg):
            raise RuntimeError(
                f"{stage_label} 阶段 total_delta_G={dg} 不是有限数，拒绝标记为 completed。"
            )
        if err is None or not np.isfinite(err):
            raise RuntimeError(
                f"{stage_label} 阶段 total_error={err}（非有限，通常意味着 MBAR 协方差/BAR "
                "求解在 default 和 robust 两种 solver protocol 下均失败）。这条腿的结果不可信，"
                "拒绝标记为 completed 并写入最终 ΔG_bind；请检查窗口重叠率、采样长度，或该阶段"
                "是否跨越了一次 --resume 重启导致 Boresch/restraint 基准不一致，再重新采样该阶段。"
            )

        # 🔑 [2026-09-15] 求解器自己报的硬不变量结论。缺键 ⟹ fail-closed（老产物）。
        _analysis_status = result.get("analysis_status")
        if _analysis_status is None:
            raise RuntimeError(
                f"{stage_label} 结果缺少 analysis_status —— 这是 2026-09-15 删除 "
                "`converged` 之前的老产物，硬不变量（路径完整/数值有限/结构自洽）"
                "从未按当前口径判过。fail-closed，拒绝标记为 completed。"
                "请用当前代码重新求解该阶段（能量矩阵已落盘时不需要重新采样）。"
            )
        if _analysis_status != ANALYSIS_COMPLETE:
            raise RuntimeError(
                f"{stage_label} analysis_status={_analysis_status!r}（不是 "
                f"{ANALYSIS_COMPLETE}）：{result.get('analysis_incomplete_reasons')}。"
                "硬不变量未满足 ⟹ 这份结果不是一条完整路径上的 ΔG，拒绝标记为 completed。"
            )

        # 🔑 [2026-09-15] **临时生产窗口必须在最终结果上说出来，不只在日志里。**
        # 这条路径完整、数值有限（上面的硬不变量已经判过），所以**不拦**；
        # 但它含至少一个 f_k 从未通过冻结验证的窗口 ⟹ 绝不是可信 PASS。
        # 老产物没有这个键 ⟹ 空列表 ⟹ 不打印，行为逐字不变。
        _prov_wins = result.get("provisional_production_windows") or []
        if _prov_wins:
            self._log(
                f"  [WARN][临时生产] {stage_label} 的窗口 {list(_prov_wins)} 是用"
                "**从未通过冻结验证**的冻结 f_k 采的（Δf−ΔF 在单周期批次上限内"
                "从未被求出 ⟹ 对那份 f_k 无结论，既非通过也非被驳回）。"
                "这些帧本身是合法的 MBAR 数据（单一固定采样分布），路径也完整，"
                "但这份 ΔG **不是可信 PASS** —— 它的放行依据只有生产后的 "
                "min N_eff/g 支撑门与最终 MBAR，没有生产前的 f_k 预筛。"
                "逐窗证据见各窗口的 `*_warmup_failure.json`（刻意保留未删）。"
            )

        # charging 的 BAR 主值只有在 FD-TI 一致性门明确通过时才允许完成。
        # `passed=None` 表示 TI 缺失/异常或容差没声明，不是“软警告”。
        if result.get("primary_estimator") == "adjacent_bar":
            ti_gate = result.get("ti_gate")
            if not isinstance(ti_gate, dict) or ti_gate.get("passed") is not True:
                reason = (
                    ti_gate.get("reason")
                    if isinstance(ti_gate, dict)
                    else "ti_gate 缺失"
                )
                raise RuntimeError(
                    f"{stage_label} 使用 adjacent BAR 主值，但 FD-TI 一致性门没有明确通过"
                    f"（{reason}），拒绝标记为 completed。"
                )

        # ------------------------------------------------------------------
        # 📌 溶剂腿 stage2 的独立参考真值——**唯一权威口径在**
        #     `docs/reference_data/stage2_vanishing_truth_toluene_2026-09-02.json`
        #     （说明见 `docs/reference_data/README.md`）。
        #
        # ⚠️ 不要在代码里再转述一个裸数字。本文件这一带曾经写着
        # "ΔG_LJ = −6.26 kJ/mol"，不写方向、不写 LRC 口径、不写软核指数——
        # 那种写法已经害人两次（reference_data/README.md §用法 记了原委）。
        # 要点：
        #   * 与生产逐窗口可比的只有 **m2n2**（λ² / 0.5(1−λ)²，与生产软核指数一致），
        #     值 **−6.581 ± 0.256 kJ/mol**（λ_vdw 1→0）；m1n1 的中间态是不同的
        #     哈密顿量，只有总量可比。
        #   * 两份都是 **no-LRC**。生产 stage2 含 LJ 尾项，直接相减会**重复计 LRC**，
        #     必须按当次 `lj_tail_lrc_coeff_kj_mol` 自己折算。
        # ------------------------------------------------------------------
        # 🔑 [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 物理目标支撑度硬门。
        #
        # 下面 min_overlap 那道门用的是 mixture 覆盖度——**共模因子已经被除掉**，
        # 它证明的是"已采到的帧在窗口内各 λ 态之间分得开"，不是"这批被 Group-4
        # λ-WCA 防护壳偏置过、整窗只有一条轨迹的采样能重加权到真实物理系综"。
        # 4W53 实测（docs/archive/STAGE2_ROOT_CAUSE_2026-08-28.md）：溶剂腿 mixture 0.4684 判优、
        # raw 0.0196，converged=True，stage2 报 +35.61 而独立参考是 -6.29 kJ/mol。
        # ⚠️ [2026-09-02] 上面这组数字是**壳退役前**的。这道门的因果性在 09-02
        # 得到正面验证：壳一去掉（`WCA_SHIELD_RETIRED = True`），溶剂腿 stage2 的
        # raw ESS 从 2.93 跳到 173.33、top1% 权重从 0.828 掉到 0.047 —— 也就是说
        # "raw 支撑度崩掉"确实是被壳偏置直接引起的，不是门本身过严。
        # 见 docs/archive/BUG_LOCATION_stage2_ibs_window0_shell_2026-09-01.md。
        # 所以求解器侧已把 raw 绝对 ESS 与权重集中度升级为硬门，这里做同等级的
        # 镜像检查——不能只看 result["min_overlap"]。
        #
        # 与其它镜像检查不同，这一项对 stage2 (vanishing) 是**强制的**：字段缺失
        # 意味着结果来自升级前的求解路径，不能因为"旧路径没这个字段"就放行。
        # 阈值进了 _stage_protocol_key 的 final_gate_thresholds，所以升级前写下的
        # "completed" 缓存本来也会因指纹变化而失效、被强制重算。
        # ------------------------------------------------------------------
        # 🔑 [2026-09-01] 质量门是否 fail-closed，由**调用方显式决定**，默认仍然 fail-closed。
        #
        # 背景：4W53 复合物腿的 raw_min_absolute_ess 只有 2.8~11（阈值 20），于是
        # 复合物腿永远走不完、溶剂腿一次都没跑过 —— 而溶剂腿是**唯一**有独立参考真值
        # （ΔG_LJ，见下）能判断这套修复对错的地方。门拦住的是一个本来就无法
        # 验证对错的数，代价却是永远拿不到能验证的那个。
        #
        # 🔑🔑 [2026-09-15 用户拍板] **上面这套"fail-closed vs 显式放行"已经作废。**
        # 下面五道门（target_support_gate / min_overlap / min_absolute_ess /
        # min_decorrelated_samples / max_endpoint_uncertainty_kJ_mol）用的全是
        # **未经标定的拟合阈值**，不属于硬不变量 ⟹ 它们一律**只报告、不 raise、
        # 也不触发任何自动补帧**。证据（数值 + 阈值 + 逐窗瓶颈）一条不少照旧写进
        # `stage_quality_failures` 并落盘，`results_untrusted` 照旧打上。
        # 「这份结果能不能发布」由 `precision_status` 回答，不由它们回答。
        # ⚠️ 不要给它们设新阈值，也不要把任一条加回 `analysis_status` 的合取。

        # 🔑🔑🔑 [2026-09-14 真机事故] **覆盖度是独立的一道硬门，先于一切判据。**
        #
        # 真机 `cyclod_ligand2/rep1`：一份只解了末窗（λ 17→24）的**部分和**
        # 带着 `converged=True` 写进 stage 缓存、被 `final_results` 采信，
        # 与同体系另一次跑差 90 kJ/mol、连符号都不同。
        # 上游那道"子集不是裁决"的标记是**第一道**；这里是**第二道**，
        # 它只看一件事：**这份结果覆盖了几个 λ 态**。两道互相独立 ——
        # 上游漏标、或结果来自别的路径，这里照样拦得住。
        # 子集结果之所以会走到 stage 裁决这一步，**永远**是因为自治循环先以非 DONE
        # 终态退了（真机 cyclod_ligand1/rep2：NO_FEASIBLE_ACTION）。只报"这是子集"
        # 等于报症状，所以把循环自己的结论接在拒绝理由后面。
        _out = result.get("autonomous_outcome") or {}
        _note = ("" if not _out else
                 f"\n⟸ 上游：Stage-2 自治循环以 status={_out.get('status')} / "
                 f"exit={_out.get('exit')}（由 {_out.get('exit_emitted_by')} 发出）退出，"
                 f"用了 {_out.get('iterations_used')} 轮。理由：{_out.get('reason')}")
        # 🔑🔑 [审计 #6] **自治循环没判 DONE ⟹ 这条腿按控制器自己的结论就是没跑完。**
        # 先前这道拦截是**附带**实现的：循环把最后一次窗口子集跑交回来，撞下面
        # 那条子集门。子集结果不再外传之后，那条附带保护随之消失 —— 必须把判据
        # 显式写出来，否则一个停在 NO_FEASIBLE_ACTION / 转满迭代上限的 run
        # 会**静静地把上游那份结果发布出去**。
        # 只在 `autonomous_outcome` 存在时触发（该键只有 stage2 自治循环会写），
        # 其余调用点行为逐字不变。
        # 🔑🔑 [2026-09-15 用户拍板] **这道门原来是总闸，而单次计算在构造上过不去。**
        #
        # `DONE` 的充要条件是 `precision_status == MEETS_CROSS_REPEAT_TARGET`，
        # 而那是**跨 ≥3 个独立重复**的样本标准差（`abfe_core.cross_repeat_precision`
        # 数据不足时诚实返回 `UNMEASURED`）。单次计算永远只有 1 个重复 ⟹ 出口恒为
        # `ANALYSIS_COMPLETE_PRECISION_UNMEASURED` ⟹ 恒不在 `(DONE, DONE_UNTRUSTED)`
        # 里 ⟹ **抛**。实测：六个窗全 `min N_eff/g=50`、`ANALYSIS_COMPLETE`、
        # 无缺窗无跳窗的完美盘面，照样 `过 8461: False`，`--allow-untrusted-
        # stage-results` 也救不了（它降级的是另外 6 条质量门）。
        #
        # ⟹ 把跨重复的量当单次计算的放行条件，是拿一个它产不出来的东西拦它。
        # 判据换成**这一跑自己能回答的那个问题**：这条路径完整吗。
        #   · `ANALYSIS_COMPLETE` ⟹ 放行。精度是另一个维度，由 `precision_status`
        #     如实携带（单次 = `UNMEASURED`），谁要发布谁自己看，不在这里拦。
        #   · 否则仍然抛 —— 那**不是阈值问题**：缺窗的和是另一个量，不是 ΔG。
        #     上面 `analysis_status != ANALYSIS_COMPLETE` 那道已经拦过了。
        #
        # ⚠️ 逐窗 `min N_eff/g`、σ、overlap 一条都没少算、没少落盘（性能分析要用），
        # 只是不再**拦**。
        if _out and _out.get("exit") not in ("DONE", "DONE_UNTRUSTED"):
            self._log(
                f"  [{stage_label}] Stage-2 自治循环以 exit={_out.get('exit')!r} 退出"
                f"（用了 {_out.get('iterations_used')} 轮），**不是 DONE**。"
                "硬不变量（路径完整/数值有限/结构自洽）已在上面单独判过并通过 ⟹ "
                "放行。精度维度由 `precision_status` 如实携带："
                f"{result.get('precision_status')!r} —— 单次计算测不出跨重复离散度，"
                "这份 ΔG **不得作为已验收结果发布**。"
                + _note
            )
        _scope = result.get("stage_scope")
        if _scope == "window_subset_no_stage_verdict" or result.get(
                "subset_partial_sum_not_delta_G"):
            raise RuntimeError(
                f"{stage_label} 的结果来自**窗口子集跑**"
                f"（{result.get('window_subset_indices')}）⟹ 它是**部分和，不是 ΔG**，"
                "没有资格作为 stage 裁决。完整裁决只能来自全路径求解。"
                "拒绝标记为 completed。"
                + _note
            )
        _cov = result.get("coverage_diagnostics") or {}
        _covered = _cov.get("covered_lambda_indices")
        _n = result.get("n_states")
        if _covered is not None and _n:
            _missing = sorted(set(range(int(_n))) - {int(x) for x in _covered})
            if _missing:
                raise RuntimeError(
                    f"{stage_label} 的结果只覆盖了 {len(_covered)}/{int(_n)} 个 λ 态，"
                    f"缺 {_missing[:12]}{' …' if len(_missing) > 12 else ''} ⟹ "
                    "**缺窗口的和不是 ΔG，是另一个量**（仓库铁律）。"
                    f"逐窗输入={_cov.get('input_window_indices')}、"
                    f"解出={_cov.get('solved_window_indices')}。拒绝标记为 completed。"
                )

        target_support_gate = result.get("target_support_gate")
        if result.get("stage") == "vanishing" and not isinstance(target_support_gate, dict):
            # 🔑 [2026-09-14] **先分清「旧路径的结果」和「这个 stage 根本没解出来」。**
            # 两者都缺 `target_support_gate`，但病因和处方完全相反：前者重解一次就有
            # （能量矩阵已落盘、不用重采），后者重解一万次也不会有 —— 求解器压根
            # 没走到判门那一步。照旧文案报会把人送去反复重解，真机就这么发生过
            # （win0/win3 去相关后 7~9 帧 < 10 被跳过 ⟹ 拼接断链 ⟹ 求解器直接 fallback）。
            # 两种情况都**照旧拒绝标记 completed**，只是说真话。
            _solve_err = result.get("stage_solve_error_not_fatal")
            if _solve_err or result.get("routing_signal"):
                raise RuntimeError(
                    f"{stage_label} **没有求解出结果**（{_solve_err or result.get('routing_signal')}）"
                    "，因此没有 target_support_gate —— 求解器在判门之前就退出了。"
                    "成因通常是有窗口去相关后帧数不足被跳过、拼接链缺共享 λ 节点。"
                    "拒绝标记为 completed。**重新求解没有用**（帧还是那么多）："
                    "正解是给那些窗口加采样预算（自治控制器的 RUN_PRODUCTION），"
                    "或先处理相关时间过长的根因。"
                )
            raise RuntimeError(
                f"{stage_label} 结果缺少 target_support_gate（物理目标支撑度硬门，"
                f"TARGET_SUPPORT_GATE_PROTOCOL_VERSION="
                f"{TARGET_SUPPORT_GATE_PROTOCOL_VERSION}）。这说明它来自升级前的求解"
                "路径，其 raw 重加权支撑度从未被判定过——拒绝标记为 completed。请用"
                "当前代码重新求解该阶段（能量矩阵已落盘时不需要重新采样）。"
            )
        if isinstance(target_support_gate, dict) and target_support_gate.get("passed") is not True:
            failure_details = self._stage_quality_failure_details(result)
            # 🔑 [2026-09-01] 这道门**不再中止流程**，改为把结果标记为不可信并继续。
            #
            # 4W53 复合物腿实测 raw_min_absolute_ess 只有 2.8~11（阈值 20），
            # 于是复合物腿永远走不完、溶剂腿一次都没跑过 —— 而溶剂腿是**唯一**
            # 有独立参考真值（ΔG_LJ，口径见 docs/reference_data/README.md）、
            # 能判断这套修复对错的地方。
            # 门拦住的是一个我们本来就无法验证对错的数（复合物腿没有参考值），
            # 代价却是永远拿不到能验证的那个数。
            #
            # 所以：证据一条不少地写进结果（下面 stage_quality_failures），
            # 日志显式告警，`results_untrusted` 标记随结果落盘 —— 但不 raise。
            # ⚠️ 带此标记的 ΔG **不得**当作可发布结果，只用于把流程推进到溶剂腿。
            _msg = (
                f"{stage_label} 未通过物理目标支撑度硬门"
                f"（failure_reason={target_support_gate.get('failure_reason')!r}，"
                f"failed_checks={target_support_gate.get('failed_checks')}）："
                f"raw_min_absolute_ess={target_support_gate.get('raw_min_absolute_ess')} "
                f"(阈值 >= {target_support_gate.get('raw_min_absolute_ess_threshold')})，"
                f"max_top1pct_raw_weight={target_support_gate.get('max_top1pct_raw_weight')} "
                f"(阈值 <= {target_support_gate.get('max_top1pct_raw_weight_threshold')})。"
                f"逐窗口瓶颈：{self._format_stage_quality_failure_details(failure_details)}"
            )
            # [2026-09-15] 拟合阈值 ⟹ 只报告，不 raise、不触发补帧。
            self._log(f"  [报告] [质量诊断未达标] {_msg}")
            self._log(
                "  [ERR] 已**不中止**流程继续推进（2026-09-01 决定：为了拿到溶剂腿——"
                "唯一有独立参考真值的那条腿）。本阶段 ΔG 已标记 results_untrusted=True，"
                "不得作为可发布结果引用。"
            )
            result["results_untrusted"] = True
            result.setdefault("stage_quality_failures", []).append({
                "gate": "target_support_gate",
                "failure_reason": target_support_gate.get("failure_reason"),
                "failed_checks": target_support_gate.get("failed_checks"),
                "raw_min_absolute_ess": target_support_gate.get("raw_min_absolute_ess"),
                "raw_min_absolute_ess_threshold":
                    target_support_gate.get("raw_min_absolute_ess_threshold"),
                "max_top1pct_raw_weight": target_support_gate.get("max_top1pct_raw_weight"),
                "max_top1pct_raw_weight_threshold":
                    target_support_gate.get("max_top1pct_raw_weight_threshold"),
                "per_window": failure_details,
                "note": "门未通过但未中止；ΔG 不可发布。",
            })
        # 🔑🔑 [2026-09-15] 原来这里读 `result["converged"]`。那个键已被删除
        # （见文件顶部 `_stage_analysis_rejection_reason` 的说明），硬不变量已在
        # 本函数开头由 `analysis_status` 判过。留在这里的 min_overlap 等只是报告。
        min_overlap = result.get("min_overlap")
        min_overlap_threshold = result.get("min_overlap_threshold")
        if min_overlap is not None and min_overlap_threshold is not None and min_overlap < min_overlap_threshold:
            _qmsg = (
                f"{stage_label} 阶段单参考重要性 ESS 比值 min_overlap={min_overlap:.4g} 低于阈值 "
                f"{min_overlap_threshold:.4g}（此处 min_overlap 是 compute_effective_sample_number "
                "重要性 ESS 比值，非 fixed-H adjacent overlap）。不中止计算、不触发补帧，"
                "但**会**设 `results_untrusted`。⚠️ 那是**未标定的临时发布阻断条件**，"
                "不是科学验收标准 —— 阈值查不到出处，保留它只是因为「没有已知否决证据」"
                "目前还没有更好的表达。要解除必须先**标定**（独立重复 + 高预算参考 + "
                "降采样曲线看 ΔG 稳定性/覆盖率），不是把门删掉，也不是拿 n=6 与实验"
                "偏差的相关性去判 —— 这些量衡量的是估计器条件化与样本充分性，"
                "本来就不负责预测力场对实验的系统偏差。"
                "Reweighting-quality gate failed. Preserve data and run rescue/coverage analysis; "
                "do not mutate the sampling grid in place."
            )
            # [2026-09-01] 质量门不再中止：标记不可信并继续（见 target_support_gate 处的说明）。
            # [2026-09-15] 拟合阈值 ⟹ 只报告，不 raise、不触发补帧。
            self._log(f"  [报告] [质量诊断未达标] {_qmsg}")
            result["results_untrusted"] = True
            result.setdefault("stage_quality_failures", []).append(
                {"gate": "stage_quality", "message": str(_qmsg),
                 # [2026-09-17] 与刚降级的 `max_endpoint_uncertainty_kJ_mol` 区分开：
                 # 这三条**仍然**是发布拒绝门（用户本轮只降级了端点不确定度那一条）。
                 "drives_action": False, "affects_trust": True})

        # 🔑 [P1 修复] 最终收敛门此前只检查 ESS ratio；样本总数很少时，即使绝对
        # 有效样本数只有个位数，只要比例超过阈值仍会被判定 completed。这里对
        # ibs_engine.py::GlobalMBARAnalyzer.solve_stage_integrated 新增的三项
        # 硬门槛做同样的镜像检查（同 min_overlap 的模式：只在结果带这些字段时
        # 才检查，兼容不提供这些诊断的旧/其它求解路径）。
        # 🗄️ [2026-09-17，用户拍板 B] **LEGACY：这一条已在写侧退役，别再当第三道生产门。**
        # `ibs_engine` 的新集成 Stage-2 显式输出 `min_absolute_ess_threshold=None`
        # （它是 `min_overlap × n_decorrelated` 的重复证据；同一个量配两个阈值会让
        # ratio 那个阈值失去意义 —— 见 ibs_engine.py 约 23911 的长注释，那里明写
        # 「置 None 使 pipeline 侧两处镜像判据自动失活，无需改动 pipeline 逻辑」）。
        # ⟹ 下面这段今天**只对旧缓存 / 人工构造的结果**还能触发。
        # 别重新启用、也别把它算进"还有几道门"。以后连同分支一起删。
        min_absolute_ess = result.get("min_absolute_ess")
        min_absolute_ess_threshold = result.get("min_absolute_ess_threshold")
        if (
            min_absolute_ess is not None
            and min_absolute_ess_threshold is not None
            and min_absolute_ess < min_absolute_ess_threshold
        ):
            _qmsg = (
                f"{stage_label} 阶段最小绝对有效样本数 min_absolute_ess="
                f"{min_absolute_ess:.4g} 低于阈值 {min_absolute_ess_threshold:.4g}。"
                "不中止计算、不触发补帧，但**会**设 `results_untrusted`（LEGACY，见上）。"
                "ESS ratio 达标不代表绝对样本数足够。"
            )
            # [2026-09-01] 质量门不再中止：标记不可信并继续（见 target_support_gate 处的说明）。
            # [2026-09-15] 拟合阈值 ⟹ 只报告，不 raise、不触发补帧。
            self._log(f"  [报告] [质量诊断未达标] {_qmsg}")
            result["results_untrusted"] = True
            result.setdefault("stage_quality_failures", []).append(
                {"gate": "stage_quality", "message": str(_qmsg),
                 # [2026-09-17] 与刚降级的 `max_endpoint_uncertainty_kJ_mol` 区分开：
                 # 这三条**仍然**是发布拒绝门（用户本轮只降级了端点不确定度那一条）。
                 "drives_action": False, "affects_trust": True})
        min_decorrelated_samples = result.get("min_decorrelated_samples")
        min_decorrelated_samples_threshold = result.get("min_decorrelated_samples_threshold")
        if (
            min_decorrelated_samples is not None
            and min_decorrelated_samples_threshold is not None
            and min_decorrelated_samples < min_decorrelated_samples_threshold
        ):
            _qmsg = (
                f"{stage_label} 阶段最少去相关样本数 min_decorrelated_samples="
                f"{min_decorrelated_samples} 低于阈值 {min_decorrelated_samples_threshold}。"
                "不中止计算、不触发补帧，但**会**设 `results_untrusted`。⚠️ 那是**未标定的**"
                "**临时发布阻断条件**，不是科学验收标准（同 min_overlap 那条的说明）。"
            )
            # [2026-09-01] 质量门不再中止：标记不可信并继续（见 target_support_gate 处的说明）。
            # [2026-09-15] 拟合阈值 ⟹ 只报告，不 raise、不触发补帧。
            self._log(f"  [报告] [质量诊断未达标] {_qmsg}")
            result["results_untrusted"] = True
            result.setdefault("stage_quality_failures", []).append(
                {"gate": "stage_quality", "message": str(_qmsg),
                 # [2026-09-17] 与刚降级的 `max_endpoint_uncertainty_kJ_mol` 区分开：
                 # 这三条**仍然**是发布拒绝门（用户本轮只降级了端点不确定度那一条）。
                 "drives_action": False, "affects_trust": True})
        max_endpoint_uncertainty_kJ_mol = result.get("max_endpoint_uncertainty_kJ_mol")
        max_endpoint_uncertainty_kJ_mol_threshold = result.get("max_endpoint_uncertainty_kJ_mol_threshold")
        if (
            max_endpoint_uncertainty_kJ_mol is not None
            and max_endpoint_uncertainty_kJ_mol_threshold is not None
            and (
                not np.isfinite(max_endpoint_uncertainty_kJ_mol)
                or max_endpoint_uncertainty_kJ_mol > max_endpoint_uncertainty_kJ_mol_threshold
            )
        ):
            _qmsg = (
                f"{stage_label} 阶段最大端点自由能差不确定度 "
                f"max_endpoint_uncertainty_kJ_mol={max_endpoint_uncertainty_kJ_mol:.4g} kJ/mol "
                f"高于阈值 {max_endpoint_uncertainty_kJ_mol_threshold:.4g} kJ/mol。**仅诊断**，"
                "不拒绝、不触发补帧 —— 1.0 这个阈值抄自一个默认关闭的 early-stop 形参，"
                "全仓无依据，且它是逐段量而科学目标是两腿合成的 σ_bind。"
            )
            # 🔑🔑 [2026-09-17，用户拍板：改门] **这一条不再设 `results_untrusted`。**
            #
            # 它原来的文本自己写着「**仅诊断**，不拒绝」，代码却设了 `results_untrusted`
            # —— 而那个键会一路传到最终结合结果并打印「不得作为可发布结果引用」。
            # 所以「仅诊断」当时是**假的**：它不拒绝计算流程，但它确实是**发布拒绝门**。
            # 两种相反语义写在同一段里，删掉其中一个。删掉的是设标记那一半，理由：
            #   · 阈值 1.0 抄自一个**默认关闭**的 early-stop 形参，全仓无标定依据
            #     （这句话就写在它自己的报错文本里）；
            #   · 它是**逐段最大值**，而科学目标是两腿合成的 σ_bind；
            #   · 本仓已规定验收精度由**跨独立重复的样本标准差**判（`precision_status`）；
            # ⚠️ [2026-09-17 补正] 原来这里还列了第四条「它与实验误差的 Spearman 方向
            # 是反的（ρ=−0.600，n=6）」。**那条论证站不住，已删。** 审计自己就写明
            # （`docs/archive/AUDIT_GATES_AND_CRITERIA_2026-09-17.md` §3.0/§3.2）：这些量衡量的是
            # **估计器条件化与样本充分性**，本来就不负责预测**力场对实验的系统偏差**，
            # 所以"与实验偏差不相关"不构成降级理由；而且 n=6 下双侧 0.05 需要 |ρ|>0.88，
            # 实测最大只有 0.657，一条都不显著。上面三条（阈值无出处、逐段量 vs σ_bind、
            # 验收已归 precision_status）才是这次降级的全部依据。
            #
            # 保留的：实测值、阈值、诊断消息照常落盘，并显式标注两维语义。
            # ⚠️ **不碰 `analysis_status`**（它本来就不碰）—— 硬不变量仍是硬不变量。
            # ⚠️ 发布验收仍由硬不变量 + `precision_status` 把关：去掉这条 untrusted
            # **不等于**「已验收可发布」，单次 run 的跨重复精度仍是 UNMEASURED
            # ⟹ `publishable_as_accepted_result` 照旧 false。
            # ⚠️ **旧 JSON 里已经落盘的 `results_untrusted=True` 不会被本改动洗掉**，
            # 也**不该**全局清除（那几份产物多半还有别的真实失败）。它在该 stage
            # 结果被重新求解时自然重算。
            self._log(f"  [报告] [质量诊断未达标] {_qmsg}")
            result.setdefault("stage_quality_failures", []).append({
                "gate": "max_endpoint_uncertainty_kJ_mol",
                "message": str(_qmsg),
                "value": max_endpoint_uncertainty_kJ_mol,
                "threshold": max_endpoint_uncertainty_kJ_mol_threshold,
                # 两维分开说，别让下一个人再从「有没有设 results_untrusted」倒推语义。
                "drives_action": False,
                "affects_trust": False,
            })

    def _assert_reusable_stage_cache_sane(
        self,
        stage_label: str,
        result: Dict,
    ) -> None:
        """Re-run the scientific gates before a completed stage is reused.

        Stage checkpoints keep detailed gate values inside ``diagnostics`` to
        preserve the public result shape.  Rehydrate those values temporarily
        at the top level because ``_assert_stage_result_sane`` is also used on
        fresh in-memory solver results and therefore reads the top-level form.
        """
        # [2026-09-15] 缓存能不能**复用**问的是"结构上完整不完整"，不是"准不准"
        # ⟹ 读 analysis_status。缺键 = 老产物 ⟹ fail-closed。
        _cache_reason = _stage_analysis_rejection_reason(result)
        if _cache_reason is not None:
            raise RuntimeError(
                f"{stage_label} 缓存未通过硬不变量门，拒绝复用：{_cache_reason}"
            )
        if result.get("stage") == "vanishing" and not isinstance(
            result.get("coverage_diagnostics"), dict
        ):
            raise RuntimeError(
                f"{stage_label} 缓存缺少 coverage_diagnostics，拒绝复用。"
            )
        diagnostics = result.get("diagnostics")
        if not isinstance(diagnostics, dict):
            raise RuntimeError(f"{stage_label} 缓存 diagnostics 非法，拒绝复用。")
        for key in (
            # [2026-09-15] 新契约的两个状态：`_populate_stage_diagnostics` 会把它们
            # 写进 diagnostics，这里和其它证据一样拉回顶层供硬不变量门读。
            "analysis_status",
            "analysis_incomplete_reasons",
            "precision_status",
            "precision_evidence",
            "min_overlap",
            "min_overlap_threshold",
            "min_absolute_ess",
            "min_absolute_ess_threshold",
            "min_decorrelated_samples",
            "min_decorrelated_samples_threshold",
            "max_endpoint_uncertainty_kJ_mol",
            "max_endpoint_uncertainty_kJ_mol_threshold",
            "window_overlap_diagnostics",
            # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 复用缓存前必须把这几项也
            # 拉回顶层，否则 _assert_stage_result_sane 看不到证据，会按"缺失=来自
            # 升级前路径"直接拒绝复用（对 vanishing 而言这正是想要的行为，但对
            # 本来就带了证据的新缓存则是误伤）。
            "target_support_gate",
            "target_support_gate_protocol_version",
            "raw_min_absolute_ess",
            "raw_min_absolute_ess_threshold",
            "max_top1pct_raw_weight",
            "max_top1pct_raw_weight_threshold",
        ):
            if key not in result and key in diagnostics:
                result[key] = diagnostics[key]
        self._assert_stage_result_sane(stage_label, result)

    def _validate_stage_checkpoint(self, result, stage_name, expected_protocol_key,
                                   lambdas_var, window_ranges):
        """Single cache contract used by resume and offline analysis."""
        if not isinstance(result, dict) or result.get("stage") != stage_name:
            raise ValueError(f"阶段 checkpoint stage 与 {stage_name} 不一致")
        if result.get("n_states") != len(lambdas_var):
            raise ValueError("阶段 checkpoint 状态数不匹配")
        if not result.get("protocol_key"):
            raise ValueError("阶段 checkpoint 缺少 protocol_key")
        if _protocol_fingerprint_ignoring_code_hash(result["protocol_key"]) != _protocol_fingerprint_ignoring_code_hash(expected_protocol_key):
            raise ValueError("阶段 checkpoint protocol_key 不匹配")
        if result.get("lambda_path_fingerprint") != self._lambda_path_fingerprint(lambdas_var, window_ranges):
            raise ValueError("阶段 checkpoint lambda_path_fingerprint 不匹配")
        # [2026-09-15] stage checkpoint 走 **stage** 硬不变量门
        # （`converged` 已删除；traditional 腿的那个门在 `_assert_sampling_result_converged`）。
        _ckpt_reason = _stage_analysis_rejection_reason(result)
        if _ckpt_reason is not None:
            raise RuntimeError(
                f"[{stage_name}] 阶段 checkpoint 未通过硬不变量门：{_ckpt_reason}"
            )
        # [2026-12-06 #149] 已提交生产盒：缓存记过且与当前盒不同 ⟹ 不复用（调用方按缓存失效处理，
        # 回到窗口层，窗口层自己的盒体积门挡住旧盒窗口）。缓存没记（旧产物）⟹ 标未验证、照常复用。
        _box_status = _production_box_volume_status(
            result.get("production_box_volume_nm3"), self._production_box_volume_nm3())
        if _box_status == "mismatch":
            raise ValueError(
                f"阶段 checkpoint 生产盒体积 {result.get('production_box_volume_nm3')!r} nm³ "
                f"与当前 {self._production_box_volume_nm3()!r} nm³ 不同")
        checked = dict(result)
        checked["production_box_volume_verified"] = _box_status == "match"
        self._assert_reusable_stage_cache_sane(stage_name, checked)
        return checked

    @staticmethod
    def _is_overlap_failure(result: Dict) -> bool:
        """结果没通过 sanity check 的原因是不是"重叠不足"（而不是 NaN/求解失败）——
        只有这种失败才是 refine_stage_lambda_path_by_overlap 有能力自动修的。"""
        min_overlap = result.get("min_overlap")
        min_overlap_threshold = result.get("min_overlap_threshold")
        dg = result.get("total_delta_G")
        err = result.get("total_error")
        if dg is None or not np.isfinite(dg):
            return False
        if err is None or not np.isfinite(err):
            return False
        if (
            min_overlap is None
            or min_overlap_threshold is None
            or not np.isfinite(min_overlap)
            or not np.isfinite(min_overlap_threshold)
            or min_overlap >= min_overlap_threshold
        ):
            return False

        # converged=False alone is not an overlap failure: MBAR solver failure,
        # missing windows, NaN, and warmup failure must keep their own failure
        # types.  Auto-insertion is allowed only when every reported window has
        # the ESS detail needed to locate a concrete lambda bottleneck.
        diagnostics = result.get("window_overlap_diagnostics")
        if not isinstance(diagnostics, list) or not diagnostics:
            return False
        for record in diagnostics:
            if not isinstance(record, dict):
                return False
            ratio = record.get("min_ess_ratio")
            per_lambda = record.get("ess_ratio_per_lambda")
            lambdas = record.get("lambdas")
            if (
                ratio is None
                or not np.isfinite(ratio)
                or not isinstance(per_lambda, dict)
                or not per_lambda
                or not isinstance(lambdas, list)
                or len(lambdas) < 2
            ):
                return False
        return True

    @staticmethod
    def _window_lambda_key(lambdas: List[float], lo: int, hi: int) -> Tuple[float, ...]:
        """一个窗口的内容指纹：它包含的 λ 值（四舍五入避免浮点噪声导致误判不等）。
        跟 window_idx 无关——路径变了之后，同一段 λ 完全可能挪到不同的 idx 上，
        这个指纹才是判断"是不是同一个窗口"唯一可信的依据。原是
        `_invalidate_stage_window_files` 内部的私有嵌套函数，提出来给
        `_remap_window_by_lambda_content` 共用，避免两处各自维护一份同样的逻辑。
        """
        return tuple(round(float(x), 8) for x in lambdas[lo:hi])

    def _remap_window_by_lambda_content(
        self,
        old_range: Tuple[int, int],
        old_lambdas: List[float],
        new_lambdas: List[float],
        new_ranges: List[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        """给定一个窗口在旧方案里的 (start,end)，按它包含的 λ 值集合在新方案
        new_ranges 里找到内容完全一致的新 (start,end)——不依赖 window_idx（拆窗/
        插 λ 之后会整体重排）。找不到（比如被 canonicalize_window_ranges 归约掉、
        或被相邻拆窗的邻窗重排吞并）时返回 None，调用方必须把这种情况当成"这个
        窗口本轮暂时定位不到"来处理（跳过/推迟），不能假装还能找到一个近似匹配。
        """
        target_key = self._window_lambda_key(old_lambdas, old_range[0], old_range[1])
        for (ns, ne) in new_ranges:
            if self._window_lambda_key(new_lambdas, ns, ne) == target_key:
                return (ns, ne)
        return None

    def _apply_already_good_repairs(
        self,
        stage_name: str,
        stage_type: str,
        stage_label: str,
        threshold: float,
        repair_round: int,
        entries: List[Tuple[Tuple[int, int], Tuple[int, int], List[Tuple[int, int]]]],
        probe_results: Dict[Tuple[int, int], List[Dict]],
        pending_step_overrides: Dict[int, int],
        n_steps_per_window: Optional[int],
        resample_step_growth_factor: float,
        max_resample_step_multiplier: float,
    ) -> List[Dict]:
        """对一批 fixed-H 全通过但 production ESS 低的窗口跑
        `_diagnose_and_repair_all_pass_low_ess_window` 并落盘/打印结果。

        `entries` 是 `(probe_key, lookup_range, lookup_ranges)` 三元组列表：
        `probe_key` 用于取 `probe_results[probe_key]`（探针结果永远按探测时的
        原始 λ 内容为键，不随窗口重排变化）；`lookup_range`/`lookup_ranges` 是
        实际要传给 `_diagnose_and_repair_all_pass_low_ess_window` 的窗口范围/
        全量范围列表——路径本轮没变时就是原始 se/`effective_old_ranges`，路径
        本轮变了就必须是重映射之后的新 (start,end)/`new_ranges`（否则函数内部
        `new_ranges.index(...)` 式的 window_idx 推导会找错窗口，或找不到）。
        两条调用路径（未变路径 vs 已变路径重映射后）共用这同一段诊断/落盘/
        打印逻辑，避免维护两份几乎一样的代码。
        """
        repair_actions = []
        for probe_key, lookup_range, lookup_ranges in entries:
            action = self._diagnose_and_repair_all_pass_low_ess_window(
                stage_name, stage_type, lookup_range, probe_results[probe_key], lookup_ranges,
            )
            repair_actions.append(action)
        if not repair_actions:
            return repair_actions
        repair_file = self._persist_sampling_repair_actions(stage_name, repair_round, repair_actions)
        for action in repair_actions:
            se = tuple(action["window_range"])
            if action["decision"] == "recalibrate_f_k":
                bad_edges = [i for i, m in enumerate(action["mismatched_edges"]) if m]
                self._log(
                    f"  {stage_label}: 窗口 {se} fixed-H 全通过但 production ESS 低于阈值 "
                    f"{threshold:.4g}；相邻边 {bad_edges} 的生产冻结 f_k 增量与 fixed-H "
                    f"BAR/MBAR ΔF 差异超出各自噪声阈值（max|Δ|="
                    f"{action['max_abs_edge_diff_kJ_mol']:.3f} kJ/mol，阈值="
                    f"max({action['f_k_edge_mismatch_floor_kJ_mol']:.2f}, "
                    f"{action['f_k_edge_mismatch_sigma_multiplier']:.1f}×σ_probe)）——判定 "
                    "warmup 学到的偏置不准。已用 fixed-H 校准的 f_k 覆盖该窗口的 ibs_state "
                    "缓存（bias_converged=True），只清空该窗口自己的 production 产物，下一轮"
                    "只对它重新做冻结 burn-in + 只读验证 + 生产重采样，不影响其它窗口。"
                )
            elif action["decision"] == "reseed_resample":
                window_idx = action["window_idx"]
                if n_steps_per_window:
                    # 🔑 真正延长，而不是原地打转：每次这个窗口触发
                    # reseed_resample，把它下一轮的生产步数在当前覆盖值
                    # （首次为默认 n_steps_per_window）基础上乘以
                    # resample_step_growth_factor，封顶
                    # max_resample_step_multiplier 倍默认步数，避免
                    # 一个持续不收敛的窗口无界烧 GPU。
                    current_steps = pending_step_overrides.get(window_idx, int(n_steps_per_window))
                    current_multiplier = current_steps / float(n_steps_per_window)
                    new_multiplier = min(
                        current_multiplier * resample_step_growth_factor,
                        max_resample_step_multiplier,
                    )
                    new_steps = int(round(n_steps_per_window * new_multiplier))
                    pending_step_overrides[window_idx] = new_steps
                    self._log(
                        f"  {stage_label}: 窗口 {se} fixed-H 全通过但 production ESS 低于阈值 "
                        f"{threshold:.4g}；每条相邻边的生产冻结 f_k 增量与 fixed-H BAR/MBAR ΔF 都"
                        f"在各自噪声阈值内一致（max|Δ|={action['max_abs_edge_diff_kJ_mol']:.3f} "
                        "kJ/mol）——偏置本身没问题，更可能是构象弛豫慢/采样太短；只清空该窗口"
                        f"自己的 production 产物，下一轮用 {new_steps} 步（默认的 "
                        f"{new_multiplier:.2f}×）真正延长该窗口的生产采样，不影响其它窗口。"
                    )
                else:
                    self._log(
                        f"  {stage_label}: 窗口 {se} fixed-H 全通过但 production ESS 低于阈值 "
                        f"{threshold:.4g}；每条相邻边的生产冻结 f_k 增量与 fixed-H BAR/MBAR ΔF 都"
                        f"在各自噪声阈值内一致（max|Δ|={action['max_abs_edge_diff_kJ_mol']:.3f} "
                        "kJ/mol）——偏置本身没问题，更可能是构象弛豫慢/采样太短；但本次调用未"
                        "提供 n_steps_per_window 基准，无法计算延长后的步数，只能清空该窗口的 "
                        "production 产物，下一轮用默认步数重采一批独立样本（不是延长，只是换"
                        "一批同样长度的样本），不影响其它窗口。"
                    )
            else:
                self._log(
                    f"  [WARN] {stage_label}: 窗口 {se} fixed-H 全通过但 production ESS 低于阈值 "
                    f"{threshold:.4g}，且无法自动诊断/修复（{action.get('note')}）——详情见 "
                    f"{repair_file}，需要人工检查；不插 λ、不拆窗，production 结果保留不动。"
                )
        return repair_actions

    def _invalidate_stage_window_files(
        self,
        stage_name: str,
        stage_type: str,
        old_lambdas: Optional[List[float]] = None,
        old_ranges: Optional[List[Tuple[int, int]]] = None,
        new_lambdas: Optional[List[float]] = None,
        new_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        """⚠️⚠️ **死代码：全仓零调用点。不要接上它，也不要因为「零调用」就删它。**

        （2026-09-14 审计 #18 执行器半边，维护者已裁决 WONTFIX。别重新论证。）

        它是 `non_mutating_v1` 删掉 overlap-autorepair 变异循环之后留下的孤儿
        （老调用点见 `docs/archive/removed_overlap_autorepair_mutation_loop.md`），
        **不是「忘了接」**。

        **为什么不接**（审计原文建议「布局变更处应该真的调它」，那条是错的）：

        1. 它的第二阶段是无条件 `os.remove` 已经烧过 GPU 的
           `dual_window_*_{energies,bias,base}.npy` / `convergence.json` /
           `ibs_state_*.json`，直接撞本仓明文规矩 —— 见
           `_reconcile_rewindow_intents` 的 docstring：「**不删目录。** 本仓库规矩：
           不原地删实验产物」。
        2. 它**只认基准段目录**。自治循环的盘面是
           `vanishing` + `vanishing_2…N` + `vanishing_rewindow_<identity>`；
           在循环里调它只会削掉基准段，段目录与子系综原样留着 ⟹ 制造不对称盘面，
           比不调更糟。
        3. **不传 old/new 四个参数就是全清**（`reuse_map` 为空 ⟹ 第二阶段删光该
           stage 的全部窗口产物）。这个默认行为对任何「顺手调一下」的调用点都是陷阱。
        4. 它要防的失效模式**已经被三道语义身份门各自挡住了**，剩下的只是磁盘
           占用、不是正确性：
             · 控制器读证据 —— `abfe_preoptimizer.classify_layout_evidence()` 按窗口
               `convergence.json` 里的 `lambdas_vdw` 与当前布局在
               `LAMBDA_GRID_DECIMALS` 栅格上逐项比，对不上就剔除、换成
               `stale_layout_evidence_only=True` 的空壳占位；
             · 采样侧 resume —— 缓存门校验 convergence 里的真实 λ，不匹配判无效
               缓存并重采；
             · 求解侧 —— `load_ibs_window_outputs_from_dir` 对
               `_grid(lambdas_vdw) != _grid(lv)` 直接 `raise`，fail-closed，
               旧 λ 的帧进不了 MBAR；窗口数变少时残留的高 idx 文件也进不了
               （loader 只遍历 `range(len(ranges))`）。

        **为什么也不删**：爆炸半径不抵收益 —— 本体 139 行、
        `tests/test_resume_reuse_contracts.py` 里 7 个测试 + 专用
        `_make_fake_pipeline` helper、`tests/test_non_mutating_policy.py` 的
        mutator 名单一条、`lambda_path_versions.py` 与本文件各一处文档指路。
        为清一个**不在任何执行路径上**的函数动这么多测试，风险大于收益。

        🔑 **留给下一个人的规矩**：「某函数零调用点」≠「忘了接，接上就好」。
        接之前先问两件事 —— 接上去会不会违反已经成文的规矩；它要防的失效模式
        是不是已经被别的机制挡住了。这一条**两个方向都栽过**。

        ---
        以下是它原本的行为说明（保留备查，不代表它应该被调用）：

        λ 路径/窗口边界被自动修复改变后，旧的每窗口产物（能量/偏置/基准能量、
        收敛诊断、IBS 断点状态）按新方案的窗口编号可能对不上号——window_idx 相同
        不代表覆盖同一段 λ，必须显式清掉，不能依赖隐式的形状校验（ibs_engine.py
        run_all_windows 的 resume 判断现在会额外校验 convergence.json 里记的真实
        λ 值，见该文件改动，但这里如果留着"位置对得上、λ 对不上"的旧文件，至少也
        是白占磁盘、且容易在别处被误读）。

        但"λ 路径变了"不代表*每个*窗口都变了：插值加密通常只让重叠不足的那一段
        λ 区间受影响，其余窗口在新方案里往往覆盖的还是完全相同的一段 λ（可能挪到
        了不同的 window_idx）。如果调用方提供了 old_lambdas/old_ranges/new_lambdas/
        new_ranges，就按"这个窗口包含的 λ 值集合"逐一比对旧窗口与新窗口——集合
        完全相同的直接重命名旧产物到新 window_idx（不重新采样），只有真正内容变了
        的窗口才清掉、留给重新采样。不提供这些参数时退化为原来的"全部清空"行为。
        """
        stage_dir = os.path.join(self.output_dir, stage_name)
        _window_key = self._window_lambda_key

        def _paths_for(idx: int) -> List[str]:
            return [
                os.path.join(stage_dir, f"dual_window_{idx}_{stage_type}_energies.npy"),
                os.path.join(stage_dir, f"dual_window_{idx}_{stage_type}_bias.npy"),
                os.path.join(stage_dir, f"dual_window_{idx}_{stage_type}_base.npy"),
                os.path.join(stage_dir, f"dual_window_{idx}_{stage_type}_convergence.json"),
                os.path.join(self.checkpoint_dir, f"ibs_state_{stage_type}_window_{idx}.json"),
            ]

        def _old_window_accounting_ok(old_idx: int) -> bool:
            """旧窗口的 base/bias 力组切分口径（WCA_ACCOUNTING_VERSION）、IBS 偏置
            预热/冻结协议（IBS_BIAS_PROTOCOL_VERSION）和 LJ 长程尾项修正公式版本
            （TRADITIONAL_LJ_LRC_PROTOCOL_VERSION，均见 ibs_engine.py）是否都跟
            当前一致——λ 集合再怎么完全相同，任一口径变了就是不同/不可信的数值，
            绝不能复用。读不到 convergence.json 或缺字段的一律保守地判"不一致"。

            🔑 [ligand_com_restraint_protocol_version] 这是**第二条**窗口复用路径
            （λ 路径重划分、窗口重编号时走这里；另一条是 ibs_engine 的
            `_resume_cached_window_gate_status`）。v1 的 Group 5 配体 COM 限制力在
            CUDA 上产生永久激活、跨边界跳变的定向拖拽，那种窗口的 energies/bias/base
            不满足 MBAR 的平衡采样前提，两条路径都必须拒绝。见
            4W53/STAGE2_GROUP5_CUDA_PBC_ROOT_CAUSE_2026-08-29.md。"""
            conv_path = os.path.join(stage_dir, f"dual_window_{old_idx}_{stage_type}_convergence.json")
            try:
                with open(conv_path, "r", encoding="utf-8") as f:
                    conv = json.load(f)
            except Exception:
                return False
            return (
                conv.get("wca_accounting_version") == WCA_ACCOUNTING_VERSION
                and conv.get("ibs_bias_protocol_version") == IBS_BIAS_PROTOCOL_VERSION
                and conv.get("lj_tail_lrc_protocol_version") == TRADITIONAL_LJ_LRC_PROTOCOL_VERSION
                # 🔑 [non_mutating_v1] 旧变异策略缓存（f_k 可能被就地重校准过）不得复用。
                and conv.get("sampling_repair_policy") == "non_mutating_v1"
                # 🔑 [ligand_com_restraint_protocol_version] v1 的 Group 5 COM 限制力
                # 使该窗口轨迹不满足平衡采样前提；缺字段（v1 及更早根本不写）判不一致。
                and conv.get("ligand_com_restraint_protocol_version")
                == LIGAND_COM_RESTRAINT_PROTOCOL_VERSION
            )

        reuse_map: Dict[int, int] = {}  # new_idx -> old_idx，λ 集合 + 记账口径完全一致
        if old_lambdas is not None and old_ranges is not None and new_lambdas is not None and new_ranges is not None:
            old_keys = {
                old_idx: _window_key(old_lambdas, lo, hi)
                for old_idx, (lo, hi) in enumerate(old_ranges)
                if _old_window_accounting_ok(old_idx)
            }
            new_keys = {new_idx: _window_key(new_lambdas, lo, hi) for new_idx, (lo, hi) in enumerate(new_ranges)}
            used_old = set()
            for new_idx, key in new_keys.items():
                for old_idx, okey in old_keys.items():
                    if old_idx in used_old:
                        continue
                    if okey == key:
                        reuse_map[new_idx] = old_idx
                        used_old.add(old_idx)
                        break

        # 第一阶段：把要复用的旧窗口产物先挪到临时文件名，避免 new_idx/old_idx
        # 数字发生交换（比如新窗口1要用旧窗口3的数据，同时新窗口3要用旧窗口1的
        # 数据）时互相覆盖。
        pending_moves = []  # (tmp_path, final_path, new_idx)
        for new_idx, old_idx in reuse_map.items():
            if old_idx == new_idx:
                continue
            for old_path, new_path in zip(_paths_for(old_idx), _paths_for(new_idx)):
                if os.path.exists(old_path):
                    tmp_path = old_path + ".reuse_tmp"
                    os.replace(old_path, tmp_path)
                    pending_moves.append((tmp_path, new_path, new_idx))

        for tmp_path, final_path, new_idx in pending_moves:
            os.replace(tmp_path, final_path)
            if final_path.endswith("_convergence.json"):
                try:
                    with open(final_path, "r", encoding="utf-8") as f:
                        conv = json.load(f)
                    conv["window_idx"] = int(new_idx)
                    with open(final_path, "w", encoding="utf-8") as f:
                        json.dump(conv, f, indent=2)
                except Exception:
                    pass  # 元数据字段更新失败不影响正确性，文件名/内容才是真正依据

        reused_new_idx = set(reuse_map.keys())

        # 第二阶段：清掉所有不在"本轮被复用"名单里的窗口产物——包括真正内容变了
        # 的窗口，以及没被任何新窗口认领的旧编号残留。
        import re as _re
        removed = []
        patterns_with_regex = (
            (os.path.join(stage_dir, f"dual_window_*_{stage_type}_energies.npy"), rf"dual_window_(\d+)_{stage_type}_energies\.npy$"),
            (os.path.join(stage_dir, f"dual_window_*_{stage_type}_bias.npy"), rf"dual_window_(\d+)_{stage_type}_bias\.npy$"),
            (os.path.join(stage_dir, f"dual_window_*_{stage_type}_base.npy"), rf"dual_window_(\d+)_{stage_type}_base\.npy$"),
            (os.path.join(stage_dir, f"dual_window_*_{stage_type}_convergence.json"), rf"dual_window_(\d+)_{stage_type}_convergence\.json$"),
            (os.path.join(self.checkpoint_dir, f"ibs_state_{stage_type}_window_*.json"), rf"ibs_state_{stage_type}_window_(\d+)\.json$"),
        )
        for glob_pattern, regex in patterns_with_regex:
            for path in glob.glob(glob_pattern):
                m = _re.search(regex, path)
                idx = int(m.group(1)) if m else None
                if idx is not None and idx in reused_new_idx:
                    continue
                os.remove(path)
                removed.append(path)

        if reused_new_idx:
            self._log(
                f"  λ 路径已变更，其中 {len(reused_new_idx)} 个窗口覆盖的 λ 集合与之前完全一致，"
                "直接复用旧产物（未重新采样）"
            )
        if removed:
            self._log(f"  λ 路径已变更，清理 {len(removed)} 个受影响的旧窗口产物，强制重新采样")

    def _load_window_bias_warmup_status(
        self,
        stage_name: str,
        stage_type: str,
        window_ranges: List[Tuple[int, int]],
        window_range: Tuple[int, int],
    ) -> Optional[str]:
        """Read one window's own bias_warmup.status from its convergence.json.

        The on-disk window index is its position in ``window_ranges`` -- that
        list IS exactly ``self.ranges`` as passed to the manager for this run
        (``effective_old_ranges`` at the call site), so this matches the same
        enumeration ``run_all_windows`` used when naming
        ``dual_window_{idx}_{stage_type}_convergence.json``. Returns None if
        the window isn't found, the file is missing, or it can't be parsed --
        callers must treat None as "not confirmed", not as a pass.
        """
        try:
            window_idx = window_ranges.index(tuple(window_range))
        except ValueError:
            return None
        conv_path = os.path.join(
            self.output_dir, stage_name, f"dual_window_{window_idx}_{stage_type}_convergence.json"
        )
        try:
            with open(conv_path, "r", encoding="utf-8") as f:
                conv = json.load(f)
            return conv.get("bias_warmup", {}).get("status")
        except Exception:
            return None

    @staticmethod
    def _merge_overlapping_ranges_into_components(
        ranges: List[Tuple[int, int]],
    ) -> List[List[Tuple[int, int]]]:
        """Group ranges into connected components by state-index overlap.

        Two windows are "connected" here iff their global lambda-index spans
        overlap -- true by construction for any two IBS-adjacent windows,
        since neighboring windows always share states. Windows failing in one
        contiguous stretch of the path form one component; windows failing in
        separate, non-adjacent stretches (with passing windows in between)
        form separate components.
        """
        ordered = sorted(tuple(r) for r in ranges)
        components: List[List[Tuple[int, int]]] = []
        current: List[Tuple[int, int]] = []
        current_end = None
        for (s, e) in ordered:
            if current and s >= current_end:
                components.append(current)
                current = []
                current_end = None
            current.append((s, e))
            current_end = e if current_end is None else max(current_end, e)
        if current:
            components.append(current)
        return components

    def _fixed_h_probe_file(self, stage_name: str) -> str:
        return os.path.join(self.output_dir, stage_name, "production_fixed_h_overlap.json")

    def _fixed_h_probe_fingerprint(
        self,
        protocol_key: Optional[Dict],
        window_range: Tuple[int, int],
        current_lambdas: List[float],
        threshold: float = 0.03,
    ) -> str:
        """Content-based cache key for one window's fixed-H overlap probe.

        Keyed on the window's actual lambda_vdw values (not its (start,end)
        global-state indices, which shift whenever a lambda is inserted
        elsewhere in the path) plus the stage protocol fingerprint and the
        probe threshold, so a cached result is only reused when the physical
        Hamiltonian and window content are unchanged -- including across a
        fresh process (resume), where recomputing every probe from scratch
        would otherwise burn the same expensive burn-in + sampling per edge
        again for no reason.
        """
        start, end = window_range
        payload = {
            "protocol_key": protocol_key,
            "lambda_vdw_window": [round(float(x), 10) for x in current_lambdas[start:end]],
            "probe_threshold": float(threshold),
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _load_fixed_h_probe_cache(self, stage_name: str) -> Dict[str, Dict]:
        probe_file = self._fixed_h_probe_file(stage_name)
        if not os.path.exists(probe_file):
            return {}
        try:
            with open(probe_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            return payload.get("windows", {})
        except Exception:
            return {}

    def _persist_fixed_h_probe_edge(
        self,
        stage_name: str,
        stage_type: str,
        attempt: int,
        fingerprint: str,
        window_range: Tuple[int, int],
        pairs_so_far: List[Dict],
        complete: bool,
    ) -> str:
        """Write one window's fixed-H probe entry to disk immediately after
        each edge finishes (called as the per-edge callback from
        ``_probe_vdw_window_fixed_overlap``), keyed by the content fingerprint
        computed in ``_fixed_h_probe_fingerprint`` so a later resume/round can
        find and reuse it.

        Each edge burns real GPU time (independent NVT burn-in + sampling);
        previously all edges for a window only lived in a local list held by
        the caller, so a crash on (say) the last edge of a multi-edge window
        threw away every earlier edge's result too. Writing after every edge
        means a crash never loses more than the one in-flight edge.
        """
        probe_file = self._fixed_h_probe_file(stage_name)
        os.makedirs(os.path.dirname(probe_file), exist_ok=True)
        payload = {"stage_name": stage_name, "stage_type": stage_type, "windows": {}}
        if os.path.exists(probe_file):
            try:
                with open(probe_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                pass
        windows = payload.setdefault("windows", {})
        entry = windows.setdefault(fingerprint, {
            "window_range": [int(window_range[0]), int(window_range[1])],
            "pairs": [],
            "all_passed": None,
            "complete": False,
            "first_round": int(attempt) + 1,
            "rounds_seen": [],
        })
        entry["window_range"] = [int(window_range[0]), int(window_range[1])]
        entry["pairs"] = pairs_so_far
        entry["complete"] = bool(complete)
        if complete:
            entry["all_passed"] = bool(pairs_so_far) and all(p.get("passed") for p in pairs_so_far)
        if (int(attempt) + 1) not in entry["rounds_seen"]:
            entry["rounds_seen"].append(int(attempt) + 1)
        # 🔑 每条边都要落盘一次，中途被杀不能损坏整份 JSON——否则下一次加载
        # 失败后又会以空 payload 覆写，丢掉其它窗口已经跑完的昂贵探针结果。
        # 用临时文件+os.replace 保证要么是旧的完整版本，要么是新的完整版本。
        _atomic_write_json(probe_file, payload)
        return probe_file

    def _invalidate_single_window_production(
        self,
        stage_name: str,
        stage_type: str,
        window_idx: int,
        keep_ibs_state: bool = False,
        keep_production_data: bool = False,
    ) -> None:
        """Force exactly one window (by its current on-disk index) to
        resample, without touching any other window's cached production
        files, renumbering anything, or going through the λ-content
        reuse-mapping in ``_invalidate_stage_window_files`` (which is for
        whole-path λ/window changes, not a single targeted resample).

        Used by the fixed-H-all-pass / production-ESS-low sampling repair
        path below, which only ever targets one already-identified window
        index and must leave the rest of the stage's already-good production
        data completely alone.

        🔑 [reseed_resample 真续算修复] ``keep_production_data=True`` is for
        the ``reseed_resample`` decision specifically: that branch's whole
        premise is "the frozen f_k is confirmed correct (matches fixed-H
        BAR/MBAR ΔF within noise), production ESS is just low because
        sampling hasn't run long enough yet" -- the physical Hamiltonian and
        sampling distribution have NOT changed, so the already-collected
        ``energies``/``bias``/``base``/``convergence.json`` are still valid
        data from the SAME distribution, not stale data from a different one.
        Deleting them (the old behaviour, still the default here) meant every
        "extend the step budget" repair actually threw away everything
        already sampled and resampled an independent batch from scratch at
        the new (larger) budget -- not a real extension, just a bigger
        from-scratch resample every time. With ``keep_production_data=True``,
        these files are left alone; ``run_all_windows``'s production-entry
        checkpoint-continuation logic (see ``_build_production_window_checkpoint_manifest``/
        ``_production_window_checkpoint_is_usable`` in ``ibs_engine.py``) then
        detects the still-present files + a still-valid, content-matching
        production checkpoint and genuinely continues the same trajectory
        instead of resampling. ``recalibrate_f_k`` must keep the default
        ``False`` -- there, the frozen f_k is being OVERWRITTEN because it was
        found wrong, so any production data sampled under the old (wrong) f_k
        really is from a different distribution and must be discarded; the
        production checkpoint is invalidated alongside it for the same reason
        (a checkpoint's saved state is a snapshot taken under the old f_k).
        """
        stage_dir = os.path.join(self.output_dir, stage_name)
        if not keep_production_data:
            for suffix in ("energies", "bias", "base"):
                p = os.path.join(stage_dir, f"dual_window_{window_idx}_{stage_type}_{suffix}.npy")
                if os.path.exists(p):
                    os.remove(p)
            conv_path = os.path.join(stage_dir, f"dual_window_{window_idx}_{stage_type}_convergence.json")
            if os.path.exists(conv_path):
                os.remove(conv_path)
            _invalidate_production_window_checkpoint(self.checkpoint_dir, stage_type, window_idx)
        if not keep_ibs_state:
            ibs_path = os.path.join(self.checkpoint_dir, f"ibs_state_{stage_type}_window_{window_idx}.json")
            if os.path.exists(ibs_path):
                os.remove(ibs_path)

    def _diagnose_and_repair_all_pass_low_ess_window(
        self,
        stage_name: str,
        stage_type: str,
        window_range: Tuple[int, int],
        pairs: List[Dict],
        effective_old_ranges: List[Tuple[int, int]],
        f_k_edge_mismatch_floor_kJ_mol: float = 1.0,
        f_k_edge_mismatch_sigma_multiplier: float = 2.0,
    ) -> Dict:
        """For one window whose fixed-H probe passed but production ESS is
        still low, decide whether the SGD-learned production f_k is actually
        wrong or the bias is fine and the problem is short sampling/slow
        relaxation, then trigger the corresponding repair. "fixed-H all
        passed" only means the λ grid has reached the minimum connectivity
        bar (threshold 0.03) -- it is not evidence the production f_k (learned
        under a different, possibly-still-oscillating SGD threshold of 0.05)
        is actually correct, so this must not be silently treated as "stage
        converged" while the final free energy still comes from low-ESS
        production data.

        Decision rule: compare PER-EDGE increments, not absolute (de-meaned)
        state values -- ``diff(production_f_k)[i]`` (the increment the
        production-frozen f_k implies for edge i) vs. that edge's own
        ``delta_f_bias_kJ_mol`` from ``pairs`` (the WCA-preserving, no-LRC
        bias-calibration sub-probe that ``_probe_vdw_window_fixed_overlap``
        now runs on every edge whose path-overlap probe already passed --
        NOT ``delta_f_kJ_mol``, which comes from the path-overlap probe
        itself: WCA-less dynamics, LRC-inclusive energy, i.e. a different
        ensemble/energy than what the production Group 1 bias CV's f_k
        actually needs to reproduce. Using ``delta_f_kJ_mol`` here used to be
        the same "wrong ensemble, wrong energy" bug the warmup-time
        calibration probe had [see IBS_BIAS_PROTOCOL_VERSION=10] -- it just
        surfaced during production-ESS repair instead of during warmup, and
        directly overwrote production f_k with values derived from it).
        Comparing diffs rather than absolute f_k makes the test invariant to
        the arbitrary additive constant either vector is defined up to,
        without needing to force a shared zero-point convention first. The
        mismatch threshold is per-edge and noise-aware: ``max(
        f_k_edge_mismatch_floor_kJ_mol, f_k_edge_mismatch_sigma_multiplier *
        delta_f_bias_uncertainty_kJ_mol)`` -- a flat floor alone (e.g. 1.0
        kJ/mol) is too tight when the probe itself is noisy (real fixed-H ΔF
        uncertainties observed here run ~2-3 kJ/mol/edge), which would make
        recalibration trigger on probe noise almost every time; scaling by
        the probe's own reported uncertainty keeps the comparison honest
        about how well the "independent ground truth" is actually known. Any
        edge exceeding its own threshold is enough to call the warmup bias
        unreliable.

        Every edge in ``pairs`` must have ``bias_calibration_sufficient is
        True`` (the calibration sub-probe met its decorrelated-sample-count
        and ΔF-uncertainty gates, extending sampling up to 3 times first) --
        if any edge is missing this or has it False/None, this function
        refuses to compare or recalibrate at all
        (``decision="skipped_insufficient_bias_calibration"``): with no
        trustworthy independent ΔF for at least one edge, neither branch of
        the decision (recalibrate vs. reseed) is safe to take automatically.

        If any edge mismatches: overwrite the cached ibs_state with the
        f_k implied by cumulating the probe's edge deltas (f_0=0, de-meaned
        for reporting only -- the decision itself never depended on this
        choice of zero-point), bias_converged=True, so the next repair round
        skips learning and goes straight to frozen burn-in + read-only
        validation on the better f_k, then invalidate only this window's
        production files so it is the only one resampled
        (``decision="recalibrate_f_k"``). If every edge agrees within its
        threshold, the bias is judged fine and the likely cause is slow
        relaxation/short sampling: keep the existing ibs_state as-is and
        call ``_invalidate_single_window_production`` with
        ``keep_production_data=True`` (``decision="reseed_resample"``).

        🔑 [production checkpoint 续采 fix] This USED to be a true reseed, not
        a longer run: the old code path deleted the existing production
        files unconditionally and ``_run_dual_lambda_stage``'s window
        ``Simulation``/``setVelocitiesToTemperature`` calls never pass an
        explicit seed, so a from-scratch resample drew an independent batch
        at the (possibly larger, via the caller's step-count growth factor)
        target budget -- not an extension, a discard-and-redo every time.
        That is fixed now: ``keep_production_data=True`` leaves
        ``energies``/``bias``/``base``/``convergence.json`` and the
        production-window OpenMM checkpoint in place (the physical
        Hamiltonian/sampling distribution is unchanged here, unlike
        ``recalibrate_f_k``), and ``run_all_windows``'s production-entry
        checkpoint-continuation logic (see
        ``_build_production_window_checkpoint_manifest``/
        ``_production_window_checkpoint_is_usable`` in ``ibs_engine.py``)
        detects the still-present, content-matching checkpoint and genuinely
        continues the same trajectory from where it left off, appending new
        samples instead of resampling independently from scratch.

        Caller contract [starvation fix]: this MAY be called in the same
        round as a split/insert, but only *after* ``_invalidate_stage_window_
        files`` has fully completed its rename/purge pass for that round --
        it depends on each window's ``convergence.json`` still existing at
        the position it runs at, and this function's own repair branches
        delete that same file, so running it first would get the just-
        recalibrated window caught in that same purge (misread as "unmatched
        leftover"). ``window_range``/``effective_old_ranges`` must be this
        window's CURRENT (post-split/insert) position/range list, resolved
        via ``_remap_window_by_lambda_content`` against its pre-round
        position if the path changed this round -- not blindly the pre-round
        tuple, which may no longer exist positionally. ``pairs`` (probe
        results) stays keyed by the window's pre-round identity regardless
        (probe results describe sampled lambda content, not a position).
        This function never slices any lambda array by position -- only
        ``effective_old_ranges.index(tuple(window_range))`` (to locate the
        on-disk ``ibs_state_*.json``) and a size check against ``pairs`` --
        so passing the post-remap range/ranges list here needs no other
        change on the caller's part.

        Never touches any window other than ``window_range``. Returns a dict
        describing what was decided/done, for the caller to log/persist.
        """
        start, end = window_range
        # 🔑 [IBS_BIAS_PROTOCOL_VERSION=10] fail closed：任何一条边的 bias 校准
        # 子探针没跑（None，path-overlap 本身没过）或跑了但延长采样 3 次后仍
        # 不够精确（False）都拒绝继续——两个分支（recalibrate_f_k/
        # reseed_resample）都需要对每条边的独立 ΔF 有信心，其中任何一条边缺失
        # 都会让下面的比较不完整、决策不可信。这不应该发生：本函数的调用点
        # 只在 all(p["passed"] for p in probe_results[se]) 之后才调用，也就是
        # 每条边的 path-overlap 都通过了，calibration 子探针理应都跑过；这里
        # 仍显式校验，防止调用契约将来被违反时静默用错误字段。
        insufficient = [
            i for i, p in enumerate(pairs) if p.get("bias_calibration_sufficient") is not True
        ]
        if insufficient:
            return {
                "window_range": [int(start), int(end)],
                "decision": "skipped_insufficient_bias_calibration",
                "note": (
                    f"边 {insufficient} 的 bias 校准子探针未达标（去相关样本数/ΔF"
                    "不确定度门槛，延长采样 3 次后仍不够，或 path-overlap 本身未通过），"
                    "拒绝用其 delta_f_bias_kJ_mol 做 f_k 比较/覆盖，跳过自动修复，需人工检查。"
                ),
            }
        delta_f_edges = np.asarray([float(p["delta_f_bias_kJ_mol"]) for p in pairs], dtype=np.float64)
        delta_f_sigmas = np.asarray([float(p["delta_f_bias_uncertainty_kJ_mol"]) for p in pairs], dtype=np.float64)
        # 🔑 fail closed，不静默传播：ibs_engine.py::_compute_bidirectional_overlap_from_u_kn
        # 已经对这个不确定度做了 isfinite/>=0 校验并 fail closed，这里是第二道防线
        # （防止将来有其它 probe 实现路径绕过那处校验）。若放过 NaN/负值，下面
        # edge_mismatch_thresholds = max(floor, sigma_multiplier * sigma) 会是 NaN，
        # Python 的 `>` 比较对 NaN 恒为 False，会让任何真实差异都被误判为"在噪声
        # 阈值内"、错误地把该 recalibrate_f_k 的窗口放行成 reseed_resample。
        if not np.all(np.isfinite(delta_f_sigmas)) or np.any(delta_f_sigmas < 0.0):
            return {
                "window_range": [int(start), int(end)],
                "decision": "skipped_invalid_probe_uncertainty",
                "note": (
                    f"fixed-H 校准探针返回的 delta_f_bias_uncertainty_kJ_mol 存在非有限或负值"
                    f"（{delta_f_sigmas.tolist()}），拒绝用它做噪声感知阈值比较，跳过自动"
                    "修复，需人工检查探针本身。"
                ),
            }
        f_calibrated = np.concatenate(([0.0], np.cumsum(delta_f_edges)))
        f_calibrated = f_calibrated - np.mean(f_calibrated)

        base_info = {
            "window_range": [int(start), int(end)],
            "calibrated_f_k_kJ_mol": f_calibrated.tolist(),
        }
        try:
            window_idx = effective_old_ranges.index(tuple(window_range))
        except ValueError:
            return {
                **base_info,
                "decision": "skipped_window_index_not_found",
                "note": "窗口范围在当前 effective_old_ranges 里找不到匹配的 window_idx，无法定位 ibs_state 缓存。",
            }

        ibs_state_path = os.path.join(
            self.checkpoint_dir, f"ibs_state_{stage_type}_window_{window_idx}.json"
        )
        cached_state = None
        production_f_k = None
        if os.path.exists(ibs_state_path):
            try:
                with open(ibs_state_path, "r", encoding="utf-8") as f:
                    cached_state = json.load(f)
                cached_f_k = cached_state.get("f_k")
                if cached_state.get("bias_converged") and cached_f_k is not None and len(cached_f_k) == (end - start):
                    production_f_k = np.asarray(cached_f_k, dtype=np.float64)
            except Exception:
                cached_state = None
                production_f_k = None

        if production_f_k is None:
            return {
                **base_info,
                "window_idx": int(window_idx),
                "decision": "skipped_missing_production_f_k",
                "note": (
                    f"无法从 {ibs_state_path} 读取该窗口生产冻结的 f_k"
                    "（文件缺失/不是 bias_converged 状态/态数不匹配），无法比较，跳过自动修复，需人工检查。"
                ),
            }

        production_edge_diffs = np.diff(production_f_k)
        edge_abs_diffs = np.abs(production_edge_diffs - delta_f_edges)
        edge_thresholds = np.maximum(
            float(f_k_edge_mismatch_floor_kJ_mol),
            float(f_k_edge_mismatch_sigma_multiplier) * delta_f_sigmas,
        )
        mismatched_edges = edge_abs_diffs > edge_thresholds
        decision = "recalibrate_f_k" if bool(np.any(mismatched_edges)) else "reseed_resample"

        if decision == "recalibrate_f_k":
            new_state = dict(cached_state)
            new_state["f_k"] = f_calibrated.tolist()
            new_state["bias_converged"] = True
            new_state["t"] = 0
            with open(ibs_state_path, "w", encoding="utf-8") as f:
                json.dump(new_state, f, indent=2)
            # 🔑 f_k 真的被覆盖了——旧 production 数据是在错误 f_k 下采的，
            # 不是同一个采样分布，必须丢弃（keep_production_data 默认 False）。
            self._invalidate_single_window_production(stage_name, stage_type, window_idx, keep_ibs_state=True)
        else:
            # 🔑 [reseed_resample 真续算修复] f_k 已确认没问题（跟 fixed-H
            # BAR/MBAR ΔF 在噪声阈值内一致），production ESS 低只是采样还不够
            # 长——物理 Hamiltonian/采样分布完全没变，不能再像以前一样把已经
            # 采到的样本整批扔掉重采。保留 energies/bias/base/convergence.json
            # 和生产 checkpoint，run_all_windows 的续算检测会用它们真正接着跑，
            # 而不是从头开始独立重采一批。
            self._invalidate_single_window_production(
                stage_name, stage_type, window_idx, keep_ibs_state=True, keep_production_data=True,
            )

        payload = {
            **base_info,
            "window_idx": int(window_idx),
            "decision": decision,
            "production_f_k_kJ_mol": production_f_k.tolist(),
            "production_edge_diffs_kJ_mol": production_edge_diffs.tolist(),
            "probe_delta_f_bias_edges_kJ_mol": delta_f_edges.tolist(),
            "probe_delta_f_bias_sigmas_kJ_mol": delta_f_sigmas.tolist(),
            "edge_abs_diffs_kJ_mol": edge_abs_diffs.tolist(),
            "edge_mismatch_thresholds_kJ_mol": edge_thresholds.tolist(),
            "mismatched_edges": mismatched_edges.tolist(),
            "max_abs_edge_diff_kJ_mol": float(np.max(edge_abs_diffs)),
            "f_k_edge_mismatch_floor_kJ_mol": float(f_k_edge_mismatch_floor_kJ_mol),
            "f_k_edge_mismatch_sigma_multiplier": float(f_k_edge_mismatch_sigma_multiplier),
        }
        # 🔑 [2026-09-09] 原来这里**漏了 return**，成功分支走完返回 None。
        # `_apply_already_good_repairs` 会把这个 None 塞进 repair_actions，
        # 下一行 `tuple(action["window_range"])` 立刻 TypeError。
        # 当前不可达（非变异修复策略在 `_run_stage_with_overlap_autorepair` 里就
        # 提前 return 了，tests/test_non_mutating_policy.py 钉着这一点），
        # 所以这是死代码里的定时炸弹——恢复变异修复循环时会立刻踩到。
        return payload

    def _persist_sampling_repair_actions(
        self, stage_name: str, attempt: int, actions: List[Dict],
    ) -> str:
        """Append this round's fixed-H-all-pass/low-ESS diagnosis+repair
        decisions to disk (recalibrate_f_k / reseed_resample / skipped_*, with
        the per-edge diffs/thresholds and calibrated vs. production f_k
        values that drove the decision), alongside the raw probe results, so
        the reasoning behind each repair is auditable without re-deriving it
        from ibs_state snapshots later.
        """
        repair_file = os.path.join(self.output_dir, stage_name, "sampling_repair_decisions.json")
        os.makedirs(os.path.dirname(repair_file), exist_ok=True)
        payload = {"stage_name": stage_name, "rounds": []}
        if os.path.exists(repair_file):
            try:
                with open(repair_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                pass
        payload.setdefault("rounds", []).append({"round": int(attempt) + 1, "actions": actions})
        # 🔑 同上（见 _persist_fixed_h_probe_edge）：原子写，避免写入中途被杀
        # 损坏整份 JSON、下一次加载失败后又以空 payload 覆写掉之前几轮的记录。
        _atomic_write_json(repair_file, payload)
        return repair_file

    def _run_independent_endpoint_segment(
        self,
        *,
        lambdas_vdw_full: List[float],
        endpoint_join_index: int,
        potential_type: str,
        dexp_params,
        boresch_params,
        stage_output_dir: str,
        checkpoint_dir: str,
        kwargs: Dict,
    ) -> Dict:
        """[INDEPENDENT_ENDPOINT_PROTOCOL_VERSION=1] 为 λ_vdw→0 那一段建立真正独立的
        固定-λ 生产轨迹，并解出这一段的自由能。

        见 docs/archive/STAGE2_ROOT_CAUSE_2026-08-28.md：IBS 每个窗口只跑一条轨迹，窗口内所有
        λ 态靠重加权得到，采不到"水塌进配体空腔"这个构型。

        ⚠️ [2026-09-02 归因更正] 原文这句结尾是"**而它正是 ΔG 的主要来源**"。
        那个定级已被超越：`docs/archive/BUG_LOCATION_stage2_ibs_window0_shell_2026-09-01.md`
        把 stage2 误差的 **98% 定罪为 λ-WCA 防护壳**（已退役）。这个构型采样问题
        仍然真实存在。⚠️ [2026-09-09 再更正] 上一版写"只对残余 1.7~4.2 kJ/mol
        （≈4%）负责"——**作废**（那个区间是 LRC 口径没对齐造成的）。口径对齐后
        残差是 **-4.318 kJ/mol（5.5σ）**：其中约 20% 是生产/参考的盒体积差 2.81%
        （实测 -0.86 ± 0.13），其余十一项候选逐条实测排除后
        ⟹ 壳退役之后，这个构型采样问题是剩下 **80%** 的误差来源。见 docs/archive/STAGE2_SOLVENT_LEG_ERROR_BUDGET.md。
        这里对 [endpoint_join_index, n_states) 这一段的每个 λ 态各建独立 Context、
        各自平衡、各自采样，并**不含 Group-4 WCA**——防护壳的全部作用就是把水挡在
        空腔外，留着它等于继续采不到那个构型。

        起始构型两组：
          * dry —— 用本段最耦合的那个态自己的哈密顿量最小化 self.positions 得到，
            空腔里没有水（配体还占着体积）。
          * wet —— 在本段**最解耦**的态上长平衡，等水自己灌进空腔（见
            `prepare_wet_cavity_seed`），再拿它当所有态的湿起点。
        两组各跑 `n_walkers_per_mode` 个独立 walker，最后由
        `endpoint_wet_dry_hysteresis_gate` 判"两个模态是否真的连通、ΔF 是否一致"。

        ⚠️ 弛豫方向是有讲究的：可以"带着防护壳弛豫、不带防护壳采样"，反过来不行。
        防护壳只把粒子推开，去掉它不会凭空造出重叠；而在没有防护壳的势能面上
        弛豫、再突然把防护壳打开，会让力从 0 跳到全强度（
        `_probe_vdw_window_fixed_overlap` 里那段 live crash 注释记的就是这个）。
        本函数全程无防护壳，两边都不涉及这个跳变。
        """
        from ibs_engine import (
            _build_fixed_state_simulation,
            # ⚠️ [2026-09-01] `endpoint_wet_dry_hysteresis_gate` / `prepare_wet_cavity_seed`
            # 仍然 import，但生产路径**已不再调用**它们（干/湿诊断退役，见
            # `ibs_engine.WET_DRY_DIAGNOSTIC_RETIRED`）。刻意保留这两个名字：
            # 删掉会同时删掉那条湿臂曾经存在过的线索，而它们是历史结果的解释依据。
            endpoint_wet_dry_hysteresis_gate,  # noqa: F401  (retired, kept importable)
            prepare_wet_cavity_seed,  # noqa: F401  (retired, kept importable)
            retired_wet_dry_gate_record,
            run_independent_endpoint_states,
            solve_independent_endpoint_states,
        )

        n_states = len(lambdas_vdw_full)
        join = int(endpoint_join_index)
        block = list(range(join, n_states))
        if len(block) < 2:
            raise ValueError(
                f"独立端点段至少需要两个 λ 态，当前 join={join}, n_states={n_states}"
            )

        lv_win = [float(lambdas_vdw_full[k]) for k in block]
        lc_win = [0.0] * len(block)
        alchemical_params = _resolve_alchemical_params(
            potential_type, dexp_params, self.ligand_indices
        )
        manager = IBSWindowManagerDualLambda(
            system_template=self.system,
            topology=self.topology,
            perturbed_atom_indices=self.ligand_indices,
            lambdas_coul=[0.0] * n_states,
            lambdas_vdw=list(lambdas_vdw_full),
            temperature=self.temperature,
            window_ranges=[(join, n_states)],
            alchemical_params=alchemical_params,
            potential_type=potential_type,
            dispersion_protocol=self.dispersion_protocol,
            environment_type=self.environment_type,
            restraint_params=boresch_params,
            prefix="abfe_dual",
            platform_name=self.platform_name,
            output_dir=stage_output_dir,
            checkpoint_dir=checkpoint_dir,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
            seed_ledger=self.seed_ledger,
            leg_name=self.leg_name,
            residual_basis_force_factory=(
                self.residual_basis_force_factory
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_state_coefficients_factory=(
                self.residual_state_coefficients_factory
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_energy_offset_kj_mol=(
                self.residual_energy_offset_kj_mol
                if getattr(self, "residual_sampling_enabled", False)
                else 0.0
            ),
            sampling_score_sha256=(
                self.sampling_score_sha256
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_plugin_identity=(
                self.residual_plugin_identity
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_em_policy=(self.residual_em_policy if getattr(self, "residual_sampling_enabled", False) else "no_residual_twin"),
            residual_feature_name=(self.residual_feature_name if getattr(self, "residual_sampling_enabled", False) else "Outer-Lambda Local Residual for IBS"),
        )
        resolved_box = _resolve_periodic_box_vectors(
            self.box_vectors, topology=self.topology, system=self.system
        )
        _win_sys, ibs_wrap = manager._build_window_system(
            lc_win, lv_win, resolved_box, self.positions
        )
        # group 1（IBS 混合偏置）与 group 4（WCA 防护壳）都已被剥掉；
        # `_build_fixed_state_simulation(require_group4=False)` 会再硬断言一次。
        common_xml = ibs_wrap._common_system_xml
        cv_xmls = list(ibs_wrap._int_cv_force_xmls)

        temperature_q = self.temperature
        local_indices = list(range(len(block)))
        most_coupled_local = 0
        most_decoupled_local = len(block) - 1

        # ---- dry 起点：在本段最耦合态自己的哈密顿量上最小化 ----
        dry_sim = _build_fixed_state_simulation(
            topology=self.topology,
            system_xml=common_xml,
            cv_xml=cv_xmls[most_coupled_local],
            require_group4=False,
            platform_name=self.platform_name,
            temperature_q=temperature_q,
            positions=self.positions,
            box_vectors=resolved_box,
            # 🔑 [P1] 种子由 seed ledger 派生，不用写死常量——否则不同 repeat_seed
            # 会产生逐字节相同的端点随机流。
            integrator_seed=int(
                self._seed_for("sampling", "vanishing", "endpoint_dry_seed", "integrator")
                or 90_011),
            velocity_seed=int(
                self._seed_for("sampling", "vanishing", "endpoint_dry_seed", "velocity")
                or 90_012),
        )
        try:
            dry_sim.minimizeEnergy(maxIterations=2000)
            dry_state = dry_sim.context.getState(getPositions=True)
            dry_seed = {
                "positions": dry_state.getPositions(),
                "box_vectors": dry_state.getPeriodicBoxVectors(),
                "origin": "minimized_at_most_coupled_state_no_wca",
            }
        finally:
            del dry_sim

        # ---- wet 起点：在最解耦态上长平衡，等水自己进空腔 ----
        from ibs_engine import ligand_heavy_atom_indices, water_oxygen_indices

        # 🔑 [2026-08-31 P1] 湿种子搜索接入 repeat-seed contract + 结论落盘。
        # 旧写法既不传 seed（于是 prepare_wet_cavity_seed 吃写死常量、不同 repeat_seed
        # 产生逐字节相同的 50 万步随机流），也不落盘（于是每次 resume 都重跑 50 万步，
        # 即使 bank 完全可复用）。key 里带种子，两面一起解决：命中就不跑，
        # 换种子必然不命中、重新搜索，绝不让新种子继承上一颗种子"永远是干的"结论。
        # getattr 兜底的理由同 seed_contract_snapshot()：测试 stub 可能没有 seed_ledger。
        # ⚠️ [2026-09-01] 下面除 `WET_DRY_*` 两个常量外，**全部只被死代码引用**
        # （干/湿双起点装置已退役）。刻意不删这些 import：删了那段 `else` 里的
        # 湿臂代码就不再可编译，"保留但不执行"也就无从谈起。
        from ibs_engine import (
            WET_DRY_DIAGNOSTIC_RETIRED,
            WET_DRY_RETIRED_REASON,
            build_wet_cavity_seed_key,  # noqa: F401  (retired path only)
            load_wet_cavity_seed_cache,  # noqa: F401  (retired path only)
            save_wet_cavity_seed_cache,  # noqa: F401  (retired path only)
            INDEPENDENT_ENDPOINT_INTEGRATOR_SEED_BASE,  # noqa: F401
            INDEPENDENT_ENDPOINT_VELOCITY_SEED_BASE,  # noqa: F401
            CAVITY_PROBE_RADIUS_NM,  # noqa: F401  (retired path only)
            CAVITY_WET_MIN_WATERS,  # noqa: F401  (retired path only)
        )

        # 🔑 [2026-09-01] 湿盆搜索**默认不执行**。
        #
        # 干/湿双起点是一个**诊断装置**，不是生产判据。它在生产路径上无条件跑
        # 50 万步，而 4W53 复合物腿连续三天每轮都跑、每轮都得出"没找到"——
        # 那是纯粹的 GPU 浪费。更根本的是（见 `solve_independent_endpoint_states`
        # 里 cavity_guard 的长注释）：`count_cavity_waters` 的探针锚在**配体**上，
        # 而配体在 λ_vdw→0 只被 Boresch 松松拴着、会漂，所以那个观测量在复合物腿上
        # 不是状态函数，跑出来也没有判别力。
        #
        # 🔑 [2026-09-01 退役] 上面那条"要当测试跑时打开
        # `independent_endpoint_wet_search=True`"的出口**已经关闭**：干/湿双起点
        # 诊断整体退役（见 `ibs_engine.WET_DRY_DIAGNOSTIC_RETIRED` 的长注释）。
        # 理由是这个观测量本身错——空腔水探针锚在会漂的配体上，在复合物腿上
        # 不是状态函数，所以无论跑多久都没有判别力，不是"跑得起就有用"的东西。
        # 因此这里**硬编码 False**，不再从 kwargs 读：留一个能把错误诊断重新
        # 打开的开关，等于留一条会再次烧掉几天 GPU 的路。
        _wet_search_enabled = False
        if bool(kwargs.get("independent_endpoint_wet_search", False)):
            self._log(
                "  [ERR] [独立端点段] 收到 independent_endpoint_wet_search=True，但干/湿"
                "双起点诊断已于 2026-09-01 退役（空腔水数探针锚在会漂移的配体上，"
                "在复合物腿上不是状态函数 ⇒ 无判别力），**该开关已失效**、本次忽略。"
                "湿/干门返回退役记录 passed=None，不参与 converged。"
            )

        # ====================================================================
        # 干/湿双起点装置：**整段死代码**（保留、永不执行）
        # --------------------------------------------------------------------
        # `WET_DRY_DIAGNOSTIC_RETIRED` 是 ibs_engine 里硬编码的 True，所以下面
        # `else` 分支里的全部湿臂机制（种子派生、缓存键、缓存目录、湿盆搜索、
        # 负结论落盘）从此**一行都不执行**，但原样留在这里可读、可复查。
        #
        # 为什么连"只是算个缓存键"也一起停掉：`self._seed_for(...)` 不是纯函数，
        # 它会 `seed_ledger.derive(...)` 把派生记录写进 ledger。留着它会让每份
        # provenance 里继续出现两条 `independent_endpoint_wet_seed` 种子——一个
        # 已经退役、永远不会被用来跑任何动力学的种子。那正是本项目反复出现的
        # "字段说谎"：记录声称派生过的东西，其实没有任何消费者。
        #
        # 安全性依据（为什么删掉这两次 derive 不会让 resume 失配）：
        # `Exp019SeedLedger.snapshot()` 的 docstring 明确写着 `derived_seed_map`
        # **只能用于 provenance、不能进任何缓存/协议指纹**，且它本来就随执行路径
        # 增长（首跑与 resume 下就不同）；进缓存键的是 `identity()`，只含
        # protocol_version / repeat_seed / leg。所以少派生两个种子不改变任何身份。
        # ====================================================================
        if WET_DRY_DIAGNOSTIC_RETIRED:
            # ⚠️ 这条 reason 与历史上的 `wet_search_disabled_by_default_...` 刻意不同：
            # 那是"这次没跑"，这是"这个诊断已作废"。两者不能压成同一个字符串。
            wet_seed = {
                "reached_wet": False,
                "search_skipped": True,
                "skip_reason": WET_DRY_RETIRED_REASON,
                "positions": None,
                "box_vectors": None,
                "cavity_water_counts": [],
                "cavity_diagnostics": None,
                "equilibration_steps": 0,
                "dynamics_hamiltonian": None,
            }
            self._log(
                "  [ERR] [独立端点段] 干/湿双起点诊断**已退役**，湿臂整段不执行："
                "空腔水数探针锚在 λ_vdw→0 只被 Boresch 松松拴住、会漂移的配体上，"
                "该观测量在复合物腿上不是状态函数 ⇒ 无判别力。只跑干起点；"
                "湿/干门返回退役记录（passed=None，不参与 converged）。"
                "端点段遍历性改由 raw ESS / top-1% 权重 / 独立 walker-种子一致性 / "
                "去相关样本数判定。"
            )
            _wet_equil_steps = 0
            _wet_key = None
            _wet_cache_dir = None
            _wet_seed_resolved = True
        else:
            _wet_equil_steps = int(
                kwargs.get("independent_endpoint_wet_equilibration_steps", 500_000)
            )
            _wet_check_interval = 5_000
            _has_ledger = getattr(self, "seed_ledger", None) is not None
            _wet_int_seed = (
                self._seed_for("vanishing", "independent_endpoint_wet_seed", "global",
                               "integrator")
                if _has_ledger else INDEPENDENT_ENDPOINT_INTEGRATOR_SEED_BASE - 1
            )
            _wet_vel_seed = (
                self._seed_for("vanishing", "independent_endpoint_wet_seed", "global",
                               "velocity")
                if _has_ledger else INDEPENDENT_ENDPOINT_VELOCITY_SEED_BASE - 1
            )
            _wet_key = build_wet_cavity_seed_key(
                # 与下面 run_independent_endpoint_states(stage_type="vdw") 同一口径，
                # 这样湿种子缓存目录是 bank 目录（independent_endpoint/vdw）的兄弟。
                stage_type="vdw",
                common_system_xml=common_xml,
                cv_xml_decoupled=cv_xmls[most_decoupled_local],
                temperature_K=temperature_q.value_in_unit(unit.kelvin),
                platform_name=self.platform_name,
                equilibration_steps=_wet_equil_steps,
                check_interval=_wet_check_interval,
                cavity_probe_radius_nm=CAVITY_PROBE_RADIUS_NM,
                cavity_wet_min_waters=CAVITY_WET_MIN_WATERS,
                integrator_seed=int(_wet_int_seed),
                velocity_seed=int(_wet_vel_seed),
                # 同上：缓存键只能带稳定身份，不能带 derived_seed_map
                seed_identity=self.seed_contract_identity(),
            )
            _wet_cache_dir = os.path.join(
                checkpoint_dir, "independent_endpoint", "vdw_wet_seed"
            )
            if not _wet_search_enabled:
                # ⚠️ 必须与"跑了但没找到"严格区分：那是物理断言，这里只是没跑。
                wet_seed = {
                    "reached_wet": False,
                    "search_skipped": True,
                    "skip_reason": "wet_search_disabled_by_default_diagnostic_not_production",
                    "positions": None,
                    "box_vectors": None,
                    "cavity_water_counts": [],
                    "cavity_diagnostics": None,
                    "equilibration_steps": 0,
                    "dynamics_hamiltonian": None,
                }
                self._log(
                    "  [独立端点段] 湿盆搜索**未执行**（默认关闭：干/湿双起点是诊断装置、"
                    f"不是生产判据；开启用 independent_endpoint_wet_search=True）。"
                    f"省下 {_wet_equil_steps} 步平衡。只跑干起点；湿/干门本就不参与 converged。"
                )
                _wet_seed_resolved = True
            else:
                _wet_seed_resolved = False
                wet_seed = load_wet_cavity_seed_cache(_wet_cache_dir, _wet_key)
            if _wet_seed_resolved:
                pass
            elif wet_seed is not None:
                self._log(
                    "  [独立端点段] 湿空腔搜索结论命中缓存（key 含种子）："
                    f"reached_wet={wet_seed['reached_wet']}，跳过 {_wet_equil_steps} 步重搜。"
                )
            else:
                wet_seed = prepare_wet_cavity_seed(
                    topology=self.topology,
                    common_system_xml=common_xml,
                    cv_xml_decoupled=cv_xmls[most_decoupled_local],
                    positions=dry_seed["positions"],
                    box_vectors=dry_seed["box_vectors"],
                    temperature=temperature_q,
                    platform_name=self.platform_name,
                    ligand_heavy_idx=ligand_heavy_atom_indices(
                        self.topology, self.ligand_indices
                    ),
                    water_oxygen_idx=water_oxygen_indices(self.topology),
                    equilibration_steps=_wet_equil_steps,
                    check_interval=_wet_check_interval,
                    integrator_seed=int(_wet_int_seed),
                    velocity_seed=int(_wet_vel_seed),
                )
                # 负结论同样落盘：只存"找到了"会让"没找到"每次都重搜 50 万步。
                save_wet_cavity_seed_cache(_wet_cache_dir, _wet_key, wet_seed)
        # 🔑 [2026-08-31] 这里曾经在 reached_wet=False 时 raise，把整条腿打断。
        # 那是错的：湿/干双起点是为溶剂腿的空腔灌水问题引入的**条件性诊断**，
        # 而 T4 L99A 这类本来就干的埋藏疏水腔根本不存在湿盆
        # （实测：复合物腿 λ_vdw=0 平衡 1 ns，空腔水数 100 次检查全为 0）。
        # 不能把「水」变成整个 ABFE 管线的普遍物理假设，也不该要求调用方预先
        # 知道每个体系是干腔还是湿腔。
        # 现在：观察不到湿盆就只跑干起点，walker 数翻倍以保持总采样量不变，
        # 湿/干门返回 evaluated=False / passed=None（不算通过也不算失败）。
        # ⚠️ 这里**刻意不**因为缺少湿盆而调整 walker 数。
        # 曾经写成「只跑干起点时 walker 翻倍以保持总采样量」，那是错的：
        # 它让实际采样预算取决于「这个体系的空腔会不会进水」，等于把体系依赖
        # 从门里赶出去、又从预算的后门放回来——而本决定的全部要点就是
        # 不要求预先判断体系特殊性。而且 n_walkers_per_mode 进 manifest 指纹，
        # 临界体系（湿盆时有时无）会产生不可预测的缓存失效。
        # 采样预算由 independent_endpoint_walkers_per_mode 显式决定，对所有体系一致。
        _wet_ok = bool(wet_seed.get("reached_wet"))
        _walkers = int(kwargs.get("independent_endpoint_walkers_per_mode", 2))
        # 🔑 [2026-09-01] 「没跑」与「跑了没找到」必须分开说。
        # 搜索被跳过时这里曾照样打「平衡 0 步未观察到湿盆（空腔水数始终为 0）」——
        # 那是在断言一件我们根本没去看的事，而且紧跟在「未执行」那行后面自相矛盾。
        # 跳过的情形上面已经打过一条如实的日志，这里不再重复。
        if not _wet_ok and not wet_seed.get("search_skipped"):
            self._log(
                f"  [独立端点段] 最解耦态平衡 {wet_seed.get('equilibration_steps')} 步"
                "未观察到湿盆（空腔水数始终为 0）——只跑干起点。"
                "湿/干双起点门标记为**未评估**：不算通过也不算失败，"
                "不参与 converged 判定，结果里会带一条显式警告。"
            )

        bank = run_independent_endpoint_states(
            topology=self.topology,
            common_system_xml=common_xml,
            ibs_wrapper=ibs_wrap,
            state_indices=local_indices,
            dry_seed=dry_seed,
            wet_seed=wet_seed,
            temperature=temperature_q,
            platform_name=self.platform_name,
            checkpoint_dir=checkpoint_dir,
            stage_type="vdw",
            ligand_indices=self.ligand_indices,
            global_state_indices=block,
            # 湿空腔阶梯要按耦合强弱排序，别让它退回"倒序"那个约定假设。
            lambdas_vdw_for_states=lv_win,
            # 🔑 [P1] 端点采样的两个种子基数同样由 seed ledger 派生并写进
            # manifest —— 换 repeat_seed 必须重采，不得复用旧 bank。
            integrator_seed_base=self._seed_for(
                "sampling", "vanishing", "independent_endpoint", "integrator"),
            velocity_seed_base=self._seed_for(
                "sampling", "vanishing", "independent_endpoint", "velocity"),
            seed_identity={
                "source": "ABFEPipeline._seed_for",
                "stage": "vanishing",
                "purpose": "independent_endpoint",
                "leg_name": getattr(self, "leg_name", None),
            },
            burn_in_steps=int(
                kwargs.get("independent_endpoint_burn_in_steps", 100_000)
            ),
            sample_steps=int(
                kwargs.get("independent_endpoint_sample_steps", 500_000)
            ),
            sample_interval=int(
                kwargs.get("independent_endpoint_sample_interval", 1_000)
            ),
            n_walkers_per_mode=_walkers,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
        )

        kt_val = (unit.MOLAR_GAS_CONSTANT_R * self.temperature).value_in_unit(
            unit.kilojoule_per_mole
        )
        lrc_coeff = getattr(ibs_wrap, "lj_tail_lrc_coeff_kj_mol", None)
        solve_kwargs = dict(
            kt=kt_val,
            lrc_coeff=lrc_coeff,
            min_decorrelated_samples=int(
                kwargs.get("independent_endpoint_min_decorrelated_samples", 20)
            ),
        )
        solved_all = solve_independent_endpoint_states(bank, **solve_kwargs)
        # 🔑 [2026-09-01 退役] 干/湿双起点诊断已退役 ⇒ 这里不再做 wet/dry 拆分求解、
        # 不再调用 `endpoint_wet_dry_hysteresis_gate`（函数本身保留、仍可导入，
        # 只是生产路径不再走到它 —— 死代码，不是删除）。
        #
        # 两次多余的拆分求解一并去掉：湿臂从不存在，`init_modes=["wet"]` 恒为空子集；
        # 而所有记录都是干起点，`init_modes=["dry"]` 的结果与 `solved_all` 逐字段相同，
        # 留着只是把同一个数算两遍、再摆成一个"对照"的样子。
        # `solve_wet`/`solve_dry` 显式置 None：宁可字段是空的，也不要让读结果的人
        # 以为这里真做过双起点对照（本项目反复出现的"字段说谎"）。
        solved_wet = None
        solved_dry = None
        gate = retired_wet_dry_gate_record()
        return {
            "solve_all": solved_all,
            "solve_wet": solved_wet,
            "solve_dry": solved_dry,
            "wet_dry_gate": gate,
            "diagnostics": {
                "join_lambda_index": join,
                "lambda_indices": block,
                "lambdas_vdw": lv_win,
                "per_walker_cavity": bank["per_walker_cavity"],
                "wet_basin_found": bool(bank.get("wet_basin_found")),
                "init_modes_used": bank.get("init_modes"),
                "n_walkers_per_mode_used": _walkers,
                "wet_seed_cavity": wet_seed.get("cavity_diagnostics"),
                "wet_seed_equilibration_steps": wet_seed.get("equilibration_steps"),
                "wet_seed_cavity_water_counts": wet_seed.get("cavity_water_counts"),
                "dynamics_hamiltonian": bank["dynamics_hamiltonian"],
                "wca_present_in_production_dynamics": bank[
                    "wca_present_in_production_dynamics"
                ],
                "n_walkers_per_mode": bank["n_walkers_per_mode"],
                # 🔑 [2026-09-09] 原来是 `solved_wet.get(...)` / `solved_dry.get(...)`，
                # 而这两个变量在 25 行前刚被显式置成 None（干/湿双起点诊断已退役）
                # ⇒ 必然 `AttributeError: 'NoneType' object has no attribute 'get'`。
                # 这条路径默认关闭（stage2_independent_endpoint），所以是"一开就炸"：
                # 会先跑完全部端点采样（每态 100k burn-in + 500k sample × walkers ×
                # 状态数），在函数 return 的最后一刻整段崩掉，成果只剩在 bank 目录里。
                # 退役后这两个字段本来就该是 None，直接写 None，不要再去 .get。
                "delta_G_wet_kJ_mol": None,
                "delta_G_dry_kJ_mol": None,
                "bank_dir": bank["bank_dir"],
            },
        }

    def _probe_vdw_window_fixed_overlap(
        self,
        window_range: Tuple[int, int],
        lambdas_vdw_full: List[float],
        potential_type: str,
        dexp_params,
        boresch_params,
        threshold: float = 0.03,
        on_edge_done=None,
        resume_pairs: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """Measure real fixed-Hamiltonian bidirectional overlap on every adjacent
        pair of an already-completed vdw window, for production-time ESS
        auto-repair (mirrors the warmup-time probe in ibs_engine.py's
        ``run_all_windows``, which cannot be reused directly here because by the
        time production ESS diagnostics exist, that window's live Simulation is
        long gone -- ``run_all_windows`` explicitly deletes it, ibs_engine.py
        ~20283-20292).

        Two-phase edge processing (see inline comments below for the full
        rationale): phase 1 runs every edge's cheap path-overlap probe first,
        with NO calibration attempted yet; only if *every* edge in the window
        passes path-overlap does phase 2 run the expensive bias-calibration
        probe per edge. Any single failing edge means the window is very
        likely about to be split/have a lambda inserted, so calibration on
        the edges that did pass would be wasted GPU time -- skip it entirely
        for the whole window rather than partially calibrating.

        ``on_edge_done``, if given, is called with each edge's result dict as
        soon as that edge's *current phase* result is ready (path result in
        phase 1, then again with the final calibration result in phase 2 if
        the window proceeds to phase 2) -- so it may be called twice for the
        same edge (identified by its ``global_edge`` field), once per phase.
        The caller must upsert by ``global_edge`` (replace an existing entry
        with the same ``global_edge``, not blindly append) to avoid
        duplicating that edge in its accumulated list -- see
        ``_run_stage_with_overlap_autorepair``'s ``_on_edge_done`` closure
        （2026-09-24 注：该闭包已随 2026-07-27 移除的变异修复循环一起删除，原文见
        docs/archive/removed_overlap_autorepair_mutation_loop.md）.
        Persisting after every phase-1 edge means a crash partway through the
        (cheap) path-probe loop only loses the one in-flight edge, not
        anything computed so far; a crash during phase 2 similarly only
        loses the one in-flight edge's calibration attempt, with every
        edge's phase-1 path result already safely on disk.

        ``resume_pairs``, if given, seeds the result with edges already
        computed in an earlier (possibly interrupted) call for this exact
        window content -- every edge is independent (all start from the same
        ``relaxed_positions``/``relaxed_box`` computed once below, regardless
        of edge order), so skipping already-cached leading edges and only
        computing the remaining ones is exactly equivalent to computing all
        of them in one pass. Without this, a crash after edge 5 of 9 would
        recompute all 9 edges from scratch on the next attempt even though
        the caller's fingerprint-keyed cache still has edges 0-4 on disk.
        Resumed pairs whose ``bias_calibration_sufficient`` is still ``None``
        (phase 1 only, from an interrupted earlier call, or because that
        earlier call's window failed path-overlap) are re-examined by phase 2
        exactly like freshly-computed phase-1 pairs -- if the window later
        turns out all-passed, they get calibrated; if not, they stay ``None``.

        No per-window final configuration is ever persisted to disk -- every
        window, including the original production run, starts from the same
        stage-wide ``self.positions``/``self.box_vectors`` and relaxes
        internally (confirmed: the resume path rebuilds from the same stage-wide
        input too, never from a saved per-window frame). So this rebuilds the
        window via the identical ``IBSWindowManagerDualLambda`` construction
        ``_run_dual_lambda_stage`` uses for the vdw stage (same kwargs, same
        ``alchemical_params``/``potential_type``/``restraint_params``), which
        guarantees the same Hamiltonian rather than an accidentally-different
        one, then does its own short minimization before handing frames to
        ``probe_bidirectional_overlap``.
        """
        start, end = window_range
        lc_win = [0.0] * (end - start)
        lv_win = list(lambdas_vdw_full[start:end])
        alchemical_params = _resolve_alchemical_params(
            potential_type, dexp_params, self.ligand_indices
        )
        stage_output_dir = os.path.join(self.output_dir, "vanishing")
        manager = IBSWindowManagerDualLambda(
            system_template=self.system,
            topology=self.topology,
            perturbed_atom_indices=self.ligand_indices,
            lambdas_coul=[0.0] * len(lambdas_vdw_full),
            lambdas_vdw=list(lambdas_vdw_full),
            temperature=self.temperature,
            window_ranges=[window_range],
            alchemical_params=alchemical_params,
            potential_type=potential_type,
            dispersion_protocol=self.dispersion_protocol,
            # [B6-FIX] 这条腿的环境：溶剂腿是 soluble ⟹ 纯水盒里那条**合法**的
            # 均匀体相尾项修正保留；膜复合物腿是 membrane ⟹ 关掉（口袋不均匀）。
            environment_type=self.environment_type,
            restraint_params=boresch_params,
            prefix="abfe_dual",
            platform_name=self.platform_name,
            output_dir=stage_output_dir,
            checkpoint_dir=self.checkpoint_dir,
            coion_identity=getattr(self, "_coion_runtime_identity", None),
            seed_ledger=self.seed_ledger,
            leg_name=self.leg_name,
            residual_basis_force_factory=(
                self.residual_basis_force_factory
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_state_coefficients_factory=(
                self.residual_state_coefficients_factory
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_energy_offset_kj_mol=(
                self.residual_energy_offset_kj_mol
                if getattr(self, "residual_sampling_enabled", False)
                else 0.0
            ),
            sampling_score_sha256=(
                self.sampling_score_sha256
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_plugin_identity=(
                self.residual_plugin_identity
                if getattr(self, "residual_sampling_enabled", False)
                else None
            ),
            residual_em_policy=(self.residual_em_policy if getattr(self, "residual_sampling_enabled", False) else "no_residual_twin"),
            residual_feature_name=(self.residual_feature_name if getattr(self, "residual_sampling_enabled", False) else "Outer-Lambda Local Residual for IBS"),
        )
        resolved_box = _resolve_periodic_box_vectors(
            self.box_vectors, topology=self.topology, system=self.system
        )
        win_sys, ibs_wrap = manager._build_window_system(
            lc_win, lv_win, resolved_box, self.positions
        )

        resolved_platform, props = _build_platform_properties(self.platform_name)
        platform = openmm.Platform.getPlatformByName(resolved_platform)
        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature, 1.0 / unit.picosecond, 0.001 * unit.picoseconds
        )
        probe_integrator_seed = self._seed_for(
            "sampling", "vanishing", f"probe_{start}_{end}", "integrator"
        )
        if probe_integrator_seed is not None:
            integrator.setRandomNumberSeed(probe_integrator_seed)
        relax_sim = app.Simulation(self.topology, win_sys, integrator, platform, props)
        relax_sim.context.setPeriodicBoxVectors(*resolved_box)
        relax_sim.context.setPositions(self.positions)
        # 🔑 [live crash fix] lambda_shield 必须在最小化*之前*就同步成这个窗口
        # 校准探针实际会用的 mean(lv_win)——否则 Group 4 WCA 力的
        # addGlobalParameter 默认值 0.0 会让最小化在"防护壳完全关闭"的势能面上
        # 进行，允许溶剂原子逼近到防护壳生效距离以内；随后
        # probe_bidirectional_overlap_for_bias_calibration 用同一份
        # relaxed_positions 但把 lambda_shield 显式设成 mean(lv_win)（非零），
        # 防护壳在动力学开始的第一步就从 0 跳到全强度，对着一个从未在该力下
        # 弛豫过的构型——真实运行中在窗口 (5,9) 边 [7,8] 上正是这样炸成
        # "Particle coordinate is NaN"。run_all_windows 里对应的活体 warmup
        # 路径（ibs_engine.py ~15707-15710）在最小化前就做了这个同步，这里必须
        # 保持一致。
        lam_vdw_shield_for_calibration = float(np.mean(lv_win))
        if _system_has_global_parameter(win_sys, "lambda_shield"):
            relax_sim.context.setParameter("lambda_shield", lam_vdw_shield_for_calibration)
        # The stage-wide starting configuration was equilibrated under the fully
        # interacting force field, not this window's (possibly heavily
        # decoupled) lambda -- unlike the warmup-time probe, which reuses an
        # already-relaxed live configuration, this one must minimize first or
        # the fixed-H burn-in below can start from a clashing configuration.
        relax_sim.minimizeEnergy(maxIterations=2000)
        relaxed_state = relax_sim.context.getState(getPositions=True)
        relaxed_positions = relaxed_state.getPositions()
        relaxed_box = relaxed_state.getPeriodicBoxVectors()
        del relax_sim, integrator

        n_edges = len(lv_win) - 1
        # Truncate defensively if a corrupted/stale cache entry somehow has
        # more entries than this window actually has edges.
        pairs = list(resume_pairs)[:n_edges] if resume_pairs else []
        resume_count = len(pairs)

        # =====================================================================
        # 阶段一：先把这个窗口全部 path edge 的双向 overlap 探针跑完（不碰任何
        # bias calibration）。理由：只要窗口里*任意*一条边 path-overlap 没过，
        # 这个窗口大概率马上要被拆分/插 λ，此时花在其它已经通过的边上的
        # 校准探针（burn-in + 最多 3 次翻倍重试的采样，比 path-overlap 贵得多）
        # 就白烧了——先把全部边的 path 结果收集齐，既给下游拆窗/插 λ 的诊断
        # 提供完整信息，又避免在窗口即将改变形状时提前投入昂贵的校准算力。
        # 每条边算完仍然立刻通过 on_edge_done 落盘（crash 只丢这一条 path
        # 探针，不丢calibration，因为 calibration 这一阶段还没开始）。
        # =====================================================================
        for local_i in range(resume_count, n_edges):
            pair = probe_bidirectional_overlap(
                topology=self.topology,
                common_system_xml=ibs_wrap._common_system_xml,
                ibs_wrapper=ibs_wrap,
                state_i=local_i,
                state_j=local_i + 1,
                positions=relaxed_positions,
                box_vectors=relaxed_box,
                temperature=self.temperature,
                platform_name=self.platform_name,
                threshold=threshold,
            )
            pair["global_edge"] = [int(start + local_i), int(start + local_i + 1)]
            # 占位：这一阶段还不知道窗口是否会进入 calibration，先标 None
            # （跟"path 本身没过、calibration 无意义"用的是同一个值，但含义
            # 不同——None 在这里只表示"calibration 阶段尚未处理"，阶段二
            # 会按需要改写成 True/False，或者在 all_passed=False 时保持
            # None 作为最终值）。
            pair["bias_calibration_sufficient"] = None
            pairs.append(pair)
            if on_edge_done is not None:
                on_edge_done(pair)

        # 🔑 只有全部 path edge 都通过，才进入阶段二的 bias calibration；任意
        # 一条边失败，立刻返回，完全跳过整个窗口的 calibration。
        all_path_edges_passed = bool(pairs) and all(p.get("passed") for p in pairs)
        if not all_path_edges_passed:
            return pairs

        # =====================================================================
        # 阶段二：全部 path edge 都通过后，才对每条边做 bias calibration。
        # 跳过已经有真实校准结果（True/False，来自更早一轮已完整跑过 calibration
        # 的缓存）的边，只对仍是 None 占位的边补算——这样 resume 时不会重复烧
        # 已经算好的 calibration。
        # =====================================================================
        for local_i in range(n_edges):
            pair = pairs[local_i]
            if pair.get("bias_calibration_sufficient") is not None:
                continue
            # 🔑 [IBS_BIAS_PROTOCOL_VERSION=10] pair["delta_f_kJ_mol"] 上面来自
            # probe_bidirectional_overlap：WCA-less 动力学 + LRC-inclusive 能量——
            # 这正是校准 f_k 时用错的 ensemble/能量定义（见该函数与
            # probe_bidirectional_overlap_for_bias_calibration 的 docstring）。
            # _diagnose_and_repair_all_pass_low_ess_window 会用这个窗口每条边
            # 的探针 ΔF 去判断是否要覆盖生产冻结的 f_k，这跟 warmup 阶段校准
            # f_k 是同一件事、同一个正确性要求，必须用同一个 WCA-preserving、
            # 不含 LRC 的校准探针，不能继续用 path-overlap 探针的 delta_f_kJ_mol。
            # 不达标（去相关样本数/ΔF 不确定度）就延长采样重试，最多 3 次
            # （每次采样步数翻倍），仍不达标就把 bias_calibration_sufficient
            # 标为 False，交给调用方决定如何处理，绝不用不够精确的估计去
            # 覆盖 f_k。
            calib_pair = None
            attempt_sample_steps = 20000
            for _extend_attempt in range(3):
                calib_pair = probe_bidirectional_overlap_for_bias_calibration(
                    topology=self.topology,
                    common_plus_wca_system_xml=ibs_wrap._common_plus_wca_system_xml,
                    ibs_wrapper=ibs_wrap,
                    state_i=local_i,
                    state_j=local_i + 1,
                    positions=relaxed_positions,
                    box_vectors=relaxed_box,
                    temperature=self.temperature,
                    platform_name=self.platform_name,
                    lambda_shield=lam_vdw_shield_for_calibration,
                    sample_steps=attempt_sample_steps,
                )
                if calib_pair is not None:
                    break
                attempt_sample_steps *= 2
            if calib_pair is not None:
                pair["delta_f_bias_kJ_mol"] = calib_pair["delta_f_bias_kJ_mol"]
                pair["delta_f_bias_uncertainty_kJ_mol"] = calib_pair["delta_f_bias_uncertainty_kJ_mol"]
                pair["bias_calibration_sufficient"] = True
                pair["bias_calibration_lambda_shield"] = lam_vdw_shield_for_calibration
                pair["bias_calibration_n_k_decorrelated"] = calib_pair.get("n_k_decorrelated")
            else:
                pair["bias_calibration_sufficient"] = False
                pair["bias_calibration_lambda_shield"] = lam_vdw_shield_for_calibration
            if on_edge_done is not None:
                on_edge_done(pair)
        return pairs

    def _run_stage_with_overlap_autorepair(
        self,
        stage_label: str,
        stage_name: str,
        preopt_file: str,
        n_states: int,
        lambdas_var: List[float],
        window_ranges: Optional[List[Tuple[int, int]]],
        run_once,
        protocol_key: Optional[Dict] = None,
        max_repair_rounds: int = 5,
        probe_window_overlap_fn=None,
        n_steps_per_window: Optional[int] = None,
        preopt_protocol_key: Optional[Dict] = None,
    ) -> Tuple[Dict, int, List[float], Optional[List[Tuple[int, int]]]]:
        """运行一个双 lambda 阶段；如果失败原因是 ESS 重叠不足，就用这次采样
        自己算出的 window_overlap_diagnostics（而不是任何手填的数字）自动在
        重叠最差的 λ 区间插点、重新划分窗口、清掉旧窗口产物，然后重新采样，
        最多重复 max_repair_rounds 轮。（2026-09-24 更正：这套插点/重采循环已于
        2026-07-27 移除（ATT-27），现在只跑一次 run_once 并过 _assert_stage_result_sane；
        下文关于修复轮次的描述是历史。）

        probe_window_overlap_fn: Optional[Callable[[Tuple[int,int], List[float], Optional[Callable]], List[Dict]]]。
        只有 vdw（"vanishing"）阶段的调用方会传入这个闭包（见 run_full_pipeline
        里的 _probe_stage2_window_overlap（2026-09-24 更正：已不存在，现唯一调用点是 Stage 1、无人传此参数），它闭包住了跟 run_once 完全相同的
        potential_type/dexp_params/boresch_params，保证探针重建的是同一个
        Hamiltonian）。第二个参数是调用时刻的 current_lambdas（每轮修复都可能
        变，必须显式传，不能让闭包捕获修复循环开始前的旧值）。第三个可选参数
        是逐边完成回调（on_edge_done），本方法用它在每条边算完后立即落盘，不
        依赖窗口整体算完才持久化。传入后，
        production ESS 低的分支改用「先拆窗、最小窗口才做 fixed-H 双向 overlap
        探针、探针证实真有缺口才插 λ」，跟 warmup 失败分支统一；不传（目前是
        coul/"decharging" 阶段）则维持 refine_stage_lambda_path_by_overlap 的旧
        行为，因为 fixed-H 探针依赖的 ibs_wrap._common_system_xml 目前只有 vdw
        builder 会构造。

        max_repair_rounds 是有限的，不是"重试到天荒地老"：如果 5 轮加密过后
        重叠依然不达标，说明问题很可能不是 λ 密度不够（比如 IBS 偏置本身没
        收敛、构象弛豫太慢、restraint 有问题），继续无限加密只会无意义地烧
        GPU 时间，此时应该交回人工检查，而不是让流水线在一个真实的采样问题
        上假装"自动修复"、无限重跑。

        run_once(n_states, lambdas_var, window_ranges, production_step_overrides=None,
        frozen_validation_step_overrides=None, frozen_validation_is_final_rung=None)
        -> stage_result dict，由调用方决定具体怎么跑（串行直接调用
        _run_dual_lambda_stage，并行则走子进程 worker），本方法只负责判断失败
        原因、生成新方案、清理产物、更新 preopt 缓存并重试。第四、五、六个参数
        只有 vdw/"vanishing" 阶段会用到（分别对应生产 ESS 的 reseed_resample
        分支、warmup 阶段 MBAR 校准后冻结验证的 calibration_pending_validation
        分支 [IBS_BIAS_PROTOCOL_VERSION=12]、该分支的阶梯终态标记），decharging
        的 run_once 接受但忽略它们。

        返回最终通过（或耗尽重试后抛出异常前）的
        (stage_result, n_states, lambdas_var, window_ranges)，调用方应当用
        返回的 n_states/lambdas_var/window_ranges（而不是调用前的原值）去写
        stage 结果缓存，因为它们可能已经被自动修复改写过。

        n_steps_per_window: 本阶段每窗口默认生产步数，只用作 reseed_resample
        判定"该延长多少步"的基准（乘上增长倍数后写入下一轮的
        production_step_overrides）；不传时 reseed_resample 只能退化为按默认
        步数重采一次（不真正延长），并会打印一条说明。

        preopt_protocol_key: [预优化缓存范围收窄] 落盘到 preopt_file 里
        "protocol_key" 字段用的指纹——必须是 `_preopt_protocol_key()` 算出的窄
        指纹，不能是这里的 `protocol_key` 参数本身（那是宽指纹，服务
        `_fixed_h_probe_fingerprint` 这个探针结果缓存，两者用途不同：探针结果
        依赖实际探针构建代码，理应在代码变了之后失效；但 preopt_file 存的是
        λ 路径/窗口边界这份纯数据，不应该因为修了窗口修复循环/reseed_resample
        续采这类无关代码就连带失效）。不传时退化为跟 protocol_key 相同（向后
        兼容旧调用方），但两个真正的调用点（stage1/stage2）都应显式传入窄
        指纹。（2026-09-24 更正：现在只剩 stage1 一个调用点，stage2 走
        `_run_stage2_with_path_evolution`。）
        """
        if preopt_protocol_key is None:
            preopt_protocol_key = protocol_key
        stage_type = "vdw" if stage_name == "vanishing" else "coul"
        current_n_states = n_states
        current_lambdas = list(lambdas_var)
        current_ranges = window_ranges

        # ════════════════════════════════════════════════════════════════
        # [deprecated_non_mutating_policy]  IBS non-mutating stage policy.
        #
        # IBS recovers each state's ΔG by reweighting ONE frozen integrated
        # mixture → each target state; adjacent-state fixed-H overlap is NOT a
        # correctness criterion for it. The stage therefore runs ONCE:
        #   • f_k convergence (the frozen OCCUPATION gate) is validated inside
        #     run_once (ibs_engine.run_all_windows, repair_policy="non_mutating_v1");
        #     if it fails it raises IBSWarmupConvergenceError → surfaced for
        #     human / rescue-audit review (nothing mutated).
        #   • _assert_stage_result_sane then applies ONLY the legitimate hard
        #     gates on the frozen production: single-reference importance-ESS
        #     ratio (result["min_overlap"] == compute_effective_sample_number
        #     ratio from GlobalMBARAnalyzer, NOT fixed-H overlap), absolute ESS,
        #     decorrelated samples, endpoint uncertainty.
        # On any hard-gate failure all data is preserved, the stage is NOT
        # marked completed, and the failure is surfaced — λ / f_k / ensemble
        # fingerprint are never touched.
        #
        # ALL ensemble-MUTATING auto-repair below (split window, insert
        # sampling λ, tail renumber, invalidate/remap production,
        # recalibrate_f_k, auto-extend/re-run) is DISABLED: the entire
        # `while True` loop that follows is now UNREACHABLE. It is kept verbatim
        # for review and will be excised in a separate change after code review
        # + one maintainer-run GPU verification. Adjacent fixed-H overlap and
        # (2026-09-24 correction: the loop was excised on 2026-07-27, see the
        # E-03 / ATT-27 note right below.)
        # the asymmetric-overlap / ΔF-slope arbiter live only inside that dead
        # loop (and inside run_all_windows' now-gated branch), so they are
        # hereby demoted to unused diagnostics.
        # Plan: a-relative-binding-free-energy-framewor-immutable-starlight.md
        # ════════════════════════════════════════════════════════════════
        result = run_once(current_n_states, current_lambdas, current_ranges)
        self._assert_stage_result_sane(stage_label, result)
        return result, current_n_states, current_lambdas, current_ranges


        # 🔑 [E-03 / ATT-27] 上面那个 `return` 之后原本还有 881 行
        # ensemble 变异自动修复逻辑（拆窗 / 插 λ / tail renumber /
        # invalidate-remap production / recalibrate_f_k / auto-extend），
        # 全部不可达。2026-07-27 已移除，逐字归档在
        #   docs/archive/removed_overlap_autorepair_mutation_loop.md
        # 不要搬回来：把相邻态 fixed-H overlap 当成 IBS 收敛仲裁是设计错误，
        # 那套循环曾烧掉约一周 GPU 而没产出任何 ΔG。守护见
        # test_att27_dead_code_removed.py。

    def _run_stage2_with_path_evolution(
        self,
        run_once,
        lambdas_var: List[float],
        window_ranges: List[Tuple[int, int]],
        *,
        checkpoint_dir: str,
        preopt_file: str,
        repair_policy: str,
        max_insertions: int = 3,
        min_states_per_window: int = 4,
        max_states_per_window: int = 5,
        last_window_max_states: Optional[int] = None,
        explicit_window_ranges_pinned: bool = False,
        partition_criterion: str = "arclength",
        route_to_controller: bool = False,
    ):
        """vanishing 的路径演化闭环：f_k 真的调不动时插一个 λ、登记新版本、重试。

        ⚠️ 这**不是** ATT-27 移除的那 881 行变异循环复活。两点关键区别，写在这里
        免得以后被误认：
          · 触发条件是 `IBSWarmupConvergenceError`（f_k 从未收敛，代码自己在
            `IBSFrozenCalibrationValidationError` 的 docstring 里把它列为"真正需要
            拆窗/插 λ"的那类失败），**不是**相邻态 fixed-H overlap。把 overlap 当
            IBS 收敛仲裁是那次被否掉的设计错误，这里一个 overlap 判据都没有。
          · 不就地改任何已有 ensemble：插点产生**新的路径版本**（不可变记录 +
            原子指针），插点之前 λ 逐位未变的窗口照常命中缓存。

        策略不是 `path_evolution_v1` 时退化成"跑一次、原样返回"，逐字保持既有行为。

        Returns ``(result, lambdas_var, window_ranges)`` —— 后两个可能已经演化过，
        调用方必须用返回值覆盖自己的局部变量，否则下游会拿旧路径去对指纹。
        """
        import ibs_engine as _ie
        import lambda_path_versions as _lpv
        from abfe_preoptimizer import insert_lambda_in_failed_ibs_window

        current_l = [float(x) for x in lambdas_var]
        current_r = [tuple(int(i) for i in r) for r in window_ranges]

        def _routing_marker(err):
            """两个路由信号的统一交回值（见下面 except 的长注释）。"""
            _sig = ("WARMUP_F_K_NOT_CONVERGED"
                    if isinstance(err, _ie.IBSWarmupConvergenceError)
                    else "LOCAL_VALIDATION_CAP")
            self._log(
                f"  [路径演化] 收到路由信号 {_sig} ⟹ "
                f"**不是终态**，交顶层自治控制器重判：{str(err)[:200]}"
            )
            return {
                # [2026-09-15] 路由信号 = 路径没跑完 = 硬不变量不满足。
                "analysis_status": ANALYSIS_INCOMPLETE,
                "analysis_incomplete_reasons": [f"routing_signal={_sig}: {str(err)[:200]}"],
                "precision_status": PRECISION_UNMEASURED,
                "error": ("warmup_f_k_not_converged"
                          if _sig == "WARMUP_F_K_NOT_CONVERGED"
                          else "validation_budget_indeterminate"),
                "routing_signal": _sig,
                "detail": str(err)[:600],
                "total_delta_G": 0.0,
                "total_error": 999.9,
            }

        def _collect_indeterminate(call, first_error=None):
            """跑 `call(pending)`，把"无结论"的窗口记下来并继续跑其余窗口。

            `call(pending)` 里 `pending=None` 表示全部窗口，否则是窗口下标列表。
            返回 `(result_or_None, indeterminate_list)`；调用方再过
            `_finalize_with_indeterminate`。**只做路由与状态收集，不延长任何预算。**

            🔑🔑 [2026-09-17 真机] **两条调用路径都要走这里。**
            先前只在 `_guarded_once` 里做了，而那条早退的进入条件是
            `not should_run_path_evolution(repair_policy)`。固定预算实验里
            `stage2_autonomous_controller=false`，于是 run_full_pipeline 里 ~16102 那个降级
            （`path_evolution_v1` → `non_mutating_v1`）**不触发** —— 它只在控制器
            **开启**时降级。策略仍是 `path_evolution_v1` ⟹ 早退不走 ⟹ 收集逻辑
            整个够不着，异常照旧从下面的主循环炸穿（真机 sweep2 A_20260916 窗口 4）。
            """
            indeterminate: List[Dict[str, Any]] = []
            pending = None
            first = first_error            # 已经被外层 except 接住的那一个
            while True:
                try:
                    if first is not None:
                        _e, first = first, None
                        raise _e
                    return call(pending), indeterminate
                except _ie.IBSValidationBudgetIndeterminateError as _ind_err:
                    _widx = getattr(_ind_err, "window_idx", None)
                    if _widx is None:
                        raise                      # 定位不到就不猜，fail closed
                    _widx = int(_widx)
                    if any(int(x["window_idx"]) == _widx for x in indeterminate):
                        raise                      # 子集机制没推动它，别转圈
                    indeterminate.append({
                        "window_idx": _widx,
                        "reason": "frozen_validation_budget_indeterminate",
                        "detail": str(_ind_err)[:800],
                        "diagnostics": getattr(_ind_err, "diagnostics", None),
                    })
                    _rest = [i for i in range(len(current_r))
                             if i > _widx and (pending is None or i in pending)]
                    self._log(
                        f"  [固定预算] 窗口 {_widx} 冻结验证**无结论**"
                        "（Δf−ΔF 从未求出）⟹ 记为 indeterminate，诊断已落盘；"
                        "**不延长预算、不改 f_k、不动布局**，继续跑其余窗口 "
                        f"{_rest or '（无）'}。"
                    )
                    if not _rest:
                        return None, indeterminate
                    pending = _rest

        def _finalize_with_indeterminate(result, indeterminate):
            """见模块级 `_finalize_stage_with_indeterminate`（唯一实现）。"""
            return _finalize_stage_with_indeterminate(result, indeterminate)

        def _guarded_once():
            """不演化路径的那两条早退路径**也要**接住路由信号。

            ⚠️ 这两条早退在 `return` 里，**不在**下面那个 try 的覆盖范围内。
            自治控制器启用时策略已被降级成 `non_mutating_v1`（见 run_full_pipeline），
            于是第一条早退**就是**实际走的那条 —— 不包住它等于路由修复整个失效。
            """
            # 🔑🔑 [2026-09-16] **固定预算模式：路由/收集开，自适应加预算关。**
            #
            # 自治控制器关闭（`stage2_autonomous_controller=false`，做「固定预算、
            # 不按中间结果提前停」的对照实验）时，`route_to_controller` 为假 ⟹
            # 下面的 `raise` 把 `IBSValidationBudgetIndeterminateError` 变成致命错误，
            # 整条管线在第 k 个窗口断掉，**k 之后的窗口一个都不跑**
            # （真机 cmet_ligand2 B 臂 seed=20260916：窗口 6 无结论 ⟹ 整个 run 崩）。
            #
            # 但这个信号的语义是「**没测出来**，对这份 f_k 无结论」——既不是收敛也不是
            # 不收敛。把它当致命错误，等于让一个窗口的"无结论"吞掉整个 run 的观测。
            #
            # 处置（语义由用户定死，四条都不许放松）：
            #   1. 把该窗口记成 `indeterminate`，完整诊断已由 ibs_engine 落盘
            #      （`*_warmup_failure.json` + ibs_state + checkpoint，raise 之前就写完了）；
            #   2. 继续跑**其余窗口**（用已有的 `_only_window_indices` 子集机制）；
            #   3. **禁止**把它当失败值/零值，也**禁止**从配对分析里静默删掉 ——
            #      所以结果里显式带 `indeterminate_windows`，且 `analysis_status`
            #      置为 ANALYSIS_INCOMPLETE、**不产出 ΔG**；
            #   4. 关键对齐窗口无结论时，该 run 的配对指标就是"不可判定"，
            #      由下游报告按 `indeterminate_windows` 判，不在这里硬算差值。
            # ⚠️ 这里**不延长任何预算、不改 f_k、不动布局** —— 那是"自适应"，正是
            # 固定预算设计要关掉的东西。只做路由与状态收集。
            if not route_to_controller:
                _res, _ind = _collect_indeterminate(
                    lambda pending: run_once(
                        len(current_l), current_l, current_r,
                        **({} if pending is None
                           else {"_only_window_indices": list(pending)})))
                return _finalize_with_indeterminate(_res, _ind)
            try:
                return run_once(len(current_l), current_l, current_r)
            except (_ie.IBSValidationBudgetIndeterminateError,
                    _ie.IBSWarmupConvergenceError) as _route_err:
                # 🔑🔑 [2026-09-14 真机] **两个路由信号都要接，不只是 LOCAL_VALIDATION_CAP。**
                #
                # `IBSWarmupConvergenceError`（一个 bias 压不平这个跨度）在下面那个
                # `while True` 里本来是被接住并演化路径的 —— 但自治控制器启用时
                # `repair_policy` 已被降级成 `non_mutating_v1`（单控制器，布局动作归
                # `decide()`），于是**早退这条路成了实际路径**，那个 handler 变得不可达，
                # 异常直接炸穿 `run_full_pipeline`（真机 `cyclod_ligand2/rep2` win4）。
                #
                # 自治循环对这两个异常**都**有路由分支（`WARMUP_F_K_NOT_CONVERGED` /
                # `LOCAL_VALIDATION_CAP`），所以这里同样是"交回上层重判"，
                # 不是吞掉：`converged` 保持 False，路径一个字节不动。
                if not route_to_controller:
                    raise
                return _routing_marker(_route_err)
            except _ie.ExistingEnsembleRequiresRescueAudit as _ens_err:
                # 🔑🔑🔑 [2026-09-18] **这一侧只能「分类」，不能「路由」。**
                #
                # 本函数排在自治循环**之前**（`run_full_pipeline` 里先 path
                # evolution、后 `_run_stage2_autonomous`），此刻还没有控制器可以交回
                # 去重判 —— 而且这个异常的语义本来就是终态（ensemble 身份不成立，
                # 换个动作也没用）。所以这里**照旧上抛**，不返回 routing marker：
                # 把它压成 marker 等于让下游拿一个身份不成立的 ensemble 继续跑。
                #
                # 缺的那一半是**分类**：先前它直接穿出 `run_full_pipeline`，只留一条
                # 裸 traceback，既没说"这属于哪一类结局"，也没留下**该审哪个文件**。
                # 而它的七个抛出点里有四条守卫是 `non_mutating_v1` —— 正是自治模式的
                # 常态策略，所以这条路一点也不偏。
                # 处置与自治循环那一侧共用同一条注册表记录，措辞不另写。
                _spec_ens = ENGINE_SIGNAL_SPECS[
                    "ExistingEnsembleRequiresRescueAudit"]
                self._log(
                    "  [路径演化] **ensemble 身份不成立**："
                    f"{str(_ens_err)[:200]} ⟹ {_spec_ens.exit_}。"
                    "这不是执行器崩溃，是一个可分类的终局；原文件全部保留，"
                    "交 rescue/provenance audit。诊断落盘后原样上抛。"
                )
                try:
                    _atomic_write_json(
                        os.path.join(checkpoint_dir, "stage2_engine_halt.json"),
                        {
                            "exit": _spec_ens.exit_,
                            "signal": _spec_ens.signal,
                            "exception": type(_ens_err).__name__,
                            "requires_rescue_audit": True,
                            "raised_by": "path_evolution",
                            "message": str(_ens_err)[:2000],
                            "diagnostics": json.loads(json.dumps(
                                getattr(_ens_err, "diagnostics", None) or {},
                                default=str)),
                        },
                    )
                except Exception:  # noqa: BLE001 —— 落盘失败不改变结局
                    pass
                raise

        if not _ie.should_run_path_evolution(repair_policy):
            return _guarded_once(), current_l, current_r

        if explicit_window_ranges_pinned:
            # 🔑 `stage2_window_ranges` 是绝对节点下标，插一个 λ 之后态数就变了，
            # 这组下标不再描述这条路径。而显式布局的语义本来就是"就要测这个"——
            # 让插点把它改掉会直接毁掉那次对照实验。所以钉住布局、关掉演化，
            # 并且**明说**，不静默。
            self._log(
                "  [路径演化] 已配置 stage2_window_ranges（显式分窗），本阶段**不做**"
                "自动插 λ —— 显式布局是绝对节点下标，插点会让它不再描述这条路径。"
                "要用自动插点请移除 stage2_window_ranges。"
            )
            return _guarded_once(), current_l, current_r

        # 当前有效路径优先于刚预优化出来的那份：已经插过点就不能被打回 v1。
        record, _lc, current_l, ranges = _lpv.resolve_path(
            checkpoint_dir, [0.0] * len(current_l), current_l, current_r
        )
        current_r = [tuple(r) for r in ranges]
        if int(record["version"]) > 1:
            self._log(
                f"  [路径演化] 采用已演化的路径 v{record['version']}"
                f"（{len(current_l)} 态、{len(current_r)} 窗口），不重新预优化回 v1。"
            )

        # 🔑 [2026-09-11] max_insertions 现在是**跨 resume 的累计插点轮次**，从不可变
        # 的路径版本链里数 kind="insert_lambda" 得到。原来按"本次调用里的循环次数"
        # 计，重启后归零：既不是新增态数上限，也不是总回退次数上限，于是既拦不住
        # "越跑越多"，也看不出是不是在重复补救同一个地方。
        # local_attempts 是另一回事，只用来决定"本次调用内部的重试要不要复用刚跑完
        # 的窗口"——那跟"首次启动要不要接着历史任务跑"必须分开。
        rounds_done = _lpv.count_events(checkpoint_dir, "insert_lambda")
        if rounds_done:
            self._log(
                f"  [路径演化] 这条路径此前已累计补救 {rounds_done} 轮"
                f"（跨 resume，从版本链数出）；本次预算 max_path_insertions="
                f"{max_insertions}。"
            )
        local_attempts = 0
        while True:
            try:
                # 演化过的路径（v>1）刻意固定了前缀窗口，与全局分窗器重算的结果
                # 必然不同；声明为权威，改由结构判据校验。
                # ⚠️ 未演化时必须传 **None** 而不是 False：False 会盖掉闭包里
                # "未指定就跟随 config 显式分窗"的兜底，于是 `stage2_window_ranges`
                # 在**首跑**（record 还是 v1）时被送进严格比对那条路、必被拒。
                result = run_once(
                    len(current_l), current_l, current_r,
                    _authoritative_window_ranges=(
                        True if int(record["version"]) > 1 else None
                    ),
                    # 🔑 [2026-09-11] 本次调用内部的重试**必须**复用刚跑完的窗口，
                    # 这跟"首次启动要不要接着历史任务跑"是两件事。外层不带 --resume
                    # 时 resume=False，窗口级缓存跳过整个不执行（ibs_engine 里那段
                    # 只在 resume 为真时才查），于是插一个 λ 之后前缀窗口——λ 一位
                    # 没变、产物就在盘上——被从头重采一遍。
                    # 不是"信任磁盘"：窗口级复用要过 λ 值逐位相等 + 协议版本 +
                    # repair_policy + co-ion 身份等 10 道门（_resume_cached_window_
                    # gate_status），λ 变过的尾段窗口一律不匹配、照常重采。
                    _resume_override=True if local_attempts > 0 else None,
                )
                self._log_controller_shadow(
                    checkpoint_dir, stage_name="vanishing",
                    min_states_per_window=int(min_states_per_window),
                    max_states_per_window=int(max_states_per_window),
                )
                return result, current_l, current_r
            except _ie.IBSValidationBudgetIndeterminateError as _cap_err:
                # 🔑🔑 `LOCAL_VALIDATION_CAP` 是**路由信号，不是终态**
                # （docs/TODO.md「不许回退的约定」）。「单周期预算内 Δf−ΔF 没求出来」
                # 对这份 f_k **无结论** —— 既非收敛也非不收敛 ⟹ 不改 f_k、不插 λ、
                # 不拆窗，冻结状态已落盘、resume 接着验。
                #
                # 这里先前一个 handler 都没有，于是它**直接炸穿 run_full_pipeline**：
                # 这次调用只是「第一次执行」，顶层自治控制器就在它返回之后接管
                # （`_run_stage2_autonomous` 对同一个异常有 `continue` 到重判的路由），
                # 而信号在控制器拿到方向盘**之前**就把整条管线打死了。
                #
                # ⚠️ 只有**确实有控制器在下游**时才咽下去（`route_to_controller`）。
                # 没有控制器就没人去延长那个窗口的验证预算，静默返回等于把一个
                # 「没结论」伪装成一次执行完毕 —— 那时照旧抛。
                if not route_to_controller:
                    # 🔑🔑 [2026-09-17] **固定预算模式走的是这条路，不是早退那条。**
                    # 见 `_collect_indeterminate` 的长注释：控制器关闭时
                    # `path_evolution_v1` 不会被降级，所以早退分支够不着。
                    # 语义与那边逐字相同：记 indeterminate + 继续其余窗口 +
                    # 不产出 ΔG + 不延长任何预算。
                    _res, _ind = _collect_indeterminate(
                        lambda pending: run_once(
                            len(current_l), current_l, current_r,
                            _authoritative_window_ranges=(
                                True if int(record["version"]) > 1 else None),
                            **({"_only_window_indices": list(pending)}
                               if pending is not None else {})),
                        first_error=_cap_err)
                    return (_finalize_with_indeterminate(_res, _ind),
                            current_l, current_r)
                return _routing_marker(_cap_err), current_l, current_r
            except _ie.IBSWarmupConvergenceError as err:
                # 🔑 [2026-09-11] 拆窗的依据只有一个：**f_k 压不平**（这个窗口一个
                # bias 扛不住这么大的自由能跨度）。
                # ⚠️ 曾经把 IBSValidationBudgetIndeterminateError（去相关后有效帧数
                # 不够、Δf−ΔF 根本没测出来）也接到这里 —— 那是错的：
                # **ESS/帧数不够是采样问题，拆窗治不了它。** 拆完照样测不出来，
                # 只会每轮拆一次直到预算耗尽，还把实验布局改了。"没测出来"的结局
                # 就是报"无法判定"，交人决定，不触发任何布局改动。
                _evolve_reason = "ibs_warmup_f_k_not_converged"
                _evolve_label = "f_k 未收敛（一个 bias 压不平这个跨度）"
                diagnostics = getattr(err, "diagnostics", None) or {}
                if rounds_done >= int(max_insertions):
                    self._log(
                        f"  [路径演化] 累计已插点 {rounds_done} 轮仍未收敛，达到上限"
                        f"（max_path_insertions={max_insertions}，跨 resume 累计）；"
                        f"保留当前路径 v{_lpv.load_current(checkpoint_dir)['version']} "
                        "与全部进度后中止。"
                    )
                    raise
                if "global_state_range" not in diagnostics:
                    # fail-closed：定位不到失败窗口就不猜插哪里。
                    self._log(
                        "  [路径演化] 预热失败诊断里没有 global_state_range，"
                        "无法定位插点区间；原样上抛，不猜。"
                    )
                    raise

                # 🔑 [2026-09-11] **失败窗口是末窗时，插点对它无效 —— 必须拆。**
                #
                # model B 的插点是靠"窗口区间不动、λ 内容左移"来缩小失败窗口的
                # 跨度的；而末窗是**溢出槽**，新态落进它自己，它的两端 λ 一个不动
                # ⟹ 跨度不变、bias 要压平的总落差一分没少
                # （`insert_lambda_in_failed_ibs_window` 的后置断言对末窗**跳过**
                # "跨度必须缩小"那一条，就是因为它本来就缩不了）。
                # 所以对末窗继续插点是把预算烧在一个对症无效的动作上。
                #
                # 可行性**问 `feasible_repair_actions`**，不在这里另写一遍规则：
                # 拆窗要求 K_tail ∈ [2·lo−1, 2·hi−1]（两子窗共享一个边界态）。
                # K 还不够拆时才退回插点 —— 那时插点的作用是"把末窗喂大到可拆"，
                # 而不是"缩它的跨度"，日志里要说清楚，别让人以为在缩跨度。
                #
                # ⚠️ 已知缺口（PLAN §3ter.4 / P3 待定 A）：设计要求"末窗 f_k
                # **重标定后**仍压不住"才准拆，而 f_k 重标定发生在另一条循环
                # （`_recalibrate_f_k_and_resample_segment`），本处读不到它的结论。
                # 这里的触发条件只有"末窗的 f_k 未收敛 + 拆得开"。
                _failed_rng = tuple(int(x) for x in diagnostics["global_state_range"])
                _is_tail = bool(current_r) and _failed_rng == tuple(current_r[-1])
                # 🔑🔑 [审计 #29] **`tail_exempt_from_max` 先前是个死参数。**
                # 它的语义是「末窗是 model B 的溢出槽，**在被拆过之前**豁免
                # `max_states_per_window`；拆过之后两个孩子都受约束、溢出槽消失」。
                # 而全仓没有任何调用方传过它 ⟹ 恒为默认 `True` ⟹「溢出槽已经用尽
                # ⟹ 插点无处可去 ⟹ `HALT_LAMBDA_BUDGET_INSUFFICIENT`」那条分支
                # **结构上不可达**，插 λ 在拆过末窗之后仍被判成可行。
                # ⚠️ 两种拆窗事件都要数：路径演化分支写 `split_tail_window`，
                # 自治分支写 `tail_repartition`（`record_tail_repartition_version`）
                # —— 只数一种等于漏掉自治循环拆的每一次。判据本身在
                # `tail_overflow_exemption_active` 里，这里不另写一遍。
                _path_events = {
                    _k: _lpv.count_events(checkpoint_dir, _k)
                    for _k in ("split_tail_window", "tail_repartition")
                }
                _feas = feasible_repair_actions(
                    current_r, len(current_l),
                    min_states_per_window=int(min_states_per_window),
                    max_states_per_window=int(max_states_per_window),
                    tail_exempt_from_max=tail_overflow_exemption_active(_path_events),
                    n_insert=1,
                )
                # 🔑🔑 [审计 #24 的连带] **这里问的是「末窗能不能一分为二」，
                # 不是「从 anchor 起重分整个尾段」。** 本分支的执行器是
                # `split_window_from_ibs_lse_failure`（末窗一分为二）；而 #24 把
                # `feasible_repair_actions["split_tail_window"]` 的语义改成了控制器
                # 那个动作真正做的事（`repartition_tail_from_anchor`），不给
                # `tail_repartition_start_state` 就如实返回「判不了」。
                # 若继续读那个键，这条分支会因为一个**与它无关**的问题判不了而
                # 永远不触发 —— 静默掐死。对应的键是 `split_last_window_in_two`。
                if _is_tail and _feas.get("split_last_window_in_two") is None:
                    _k_tail = _failed_rng[1] - _failed_rng[0]
                    try:
                        _new_r, _split_diag = split_window_from_ibs_lse_failure(
                            current_r, diagnostics, len(current_l)
                        )
                    except RuntimeError as _sp_err:
                        self._log(
                            f"  [路径演化] 末窗 {_failed_rng} 的 f_k 未收敛、可行性判为"
                            f"可拆，但执行器拒绝：{_sp_err}；原样上抛原异常。"
                        )
                        raise err
                    _new_record = _lpv.append_version(
                        checkpoint_dir,
                        [0.0] * len(current_l), list(current_l), _new_r,
                        kind="split_tail_window",
                        reason="ibs_warmup_f_k_not_converged_tail_window",
                        detail={
                            "failed_global_state_range": list(_failed_rng),
                            "k_tail_before": int(_k_tail),
                            "children": [list(r) for r in _new_r
                                         if r not in [tuple(x) for x in current_r]],
                            "splittable_range": [
                                2 * int(min_states_per_window) - 1,
                                2 * int(max_states_per_window) - 1,
                            ],
                            "note": ("末窗是溢出槽，插点不改变它的 λ 跨度 ⟹ 插点对它"
                                     "无效，拆窗才对症（PLAN §3ter.2）"),
                        },
                    )
                    self._log(
                        f"  [路径演化] 末窗 {_failed_rng}（{_k_tail} 态）f_k 未收敛 → "
                        f"**拆窗**（λ 表一位不动）：{current_r} → {_new_r}；"
                        f"路径 v{record['version']} → v{_new_record['version']}。"
                        "插点对末窗无效（它是溢出槽，跨度不变），所以这里不插点。"
                    )
                    record = _new_record
                    current_r = [tuple(int(i) for i in r) for r in _new_r]
                    rounds_done += 1
                    local_attempts += 1
                    continue
                if _is_tail:
                    self._log(
                        f"  [路径演化] 末窗 {_failed_rng} f_k 未收敛，但还拆不开："
                        # 分支判据是 `split_last_window_in_two`（末窗一分为二）；
                        # `split_tail_window` 是**另一个**动作（从 anchor 起重分尾段）
                        # 的可行性，打它等于报了个跟本分支无关的理由。
                        f"{_feas.get('split_last_window_in_two')} ⟹ 先插点把末窗喂大到可拆"
                        "（注意：这一步**不缩末窗跨度**，末窗是溢出槽）。"
                    )

                pilot = self._load_pilot_for_path_evolution(preopt_file)
                if pilot is None:
                    self._log(
                        f"  [路径演化] 读不到 {os.path.basename(preopt_file)} 的 pilot "
                        "热力学坐标，无法按实测中点插点；原样上抛。"
                    )
                    raise

                failed_range = [int(x) for x in diagnostics["global_state_range"]]
                # 🔑 动作是"插 λ **并把这个窗口拆小**"——
                # insert_lambda_in_failed_ibs_window 现在以"尾段实际窗口数 +1"为硬
                # 目标，并在重划后断言失败窗口真的变小了。窗口两端各有一个与邻窗
                # 共享的边界态，两个子窗共享一个边界 ⟹ p+q-1 = K+n，两侧都要 >= min
                # （min=4 是**工程下限**，不是已证明的必要条件）。
                # 实例：window 4 [15:21] 六态测不出来 → 插 1 个 λ → 7 态 → 4+4。
                # （`split_window_from_ibs_lse_failure` 允许两态子窗，那是设计精修档
                # 的下限，生产压不齐，别拿它当依据。）
                if (str(partition_criterion).lower()
                        in ("metric_integral", "state_count") and not pilot[2]):
                    self._log(
                        f"  [路径演化] 分窗判据是 metric_integral，但 "
                        f"{os.path.basename(preopt_file)} 里没有 metric_g，"
                        "补救无法沿用同一判据；原样上抛，不退回等弧长。"
                    )
                    raise
                try:
                    # 插点**之前**的布局：下面合法化要靠它把失败窗口的**下标**
                    # 找出来（插完那个区间的边界可能已经变了，见那里的注释）。
                    _ranges_before_insert = [tuple(r) for r in current_r]
                    new_l, new_r, step_diag = insert_lambda_in_failed_ibs_window(
                        list(current_l), list(current_r), tuple(failed_range),
                        pilot[0], pilot[1],
                        min_states_per_window=int(min_states_per_window),
                        max_states_per_window=int(max_states_per_window),
                        # 初始布局按哪个度量定的布点，补救就按哪个选边/定位。否则
                        # 第一次自动回退就把刚调好的度量换回等弧长。
                        partition_criterion=str(partition_criterion).lower(),
                        pilot_metric_g=pilot[2],
                        # 🔑 [2026-09-11] **窗口级的 n，每轮 1 个。**
                        # 触发本函数的唯一证据是 IBSWarmupConvergenceError
                        # （"f_k 在整个窗口上压不平"），那是**窗口级**的，不是
                        # "某条边太长"。（IBSValidationBudgetIndeterminateError
                        # **不**触发布局动作 —— 老板裁定"ESS/帧数不够是采样问题，
                        # 结构改动治不了"，见上面那段注释，别接回来。）而布局
                        # 本来就是按热力学长度等分的 ⟹ 窗内没有任何边超过 L_target
                        # ⟹ 插点函数的**边级**默认判据会算出 n=0 并明着报错。那个
                        # 报错是对的（边级证据确实不支持插点），但这条路径需要的是
                        # 窗口级的量，所以由调用方给。
                        #
                        # 为什么是 1 而不是某个公式：model B 下每插一个点，失败窗口
                        # 的 λ 跨度就缩掉原来的一条边（见 PLAN §2 更正的对照表），
                        # 而"跨度要缩到多少才够"是一个**尚未定下来的判据**
                        # （PLAN §8 待定 B）。每轮缩一条边、由外层 max_insertions
                        # 限制轮数，是不引入未验证阈值的最小选择：不够就下一轮再缩，
                        # 轮数用尽即如实上抛，不靠一个拍出来的公式一次缩到底。
                        n_insert=1,
                    )
                except RuntimeError as _insert_err:
                    # [model B] 插不动。最常见的一种是**边级证据不支持插点**：
                    # 窗内没有任何一条边超过全路径平均热力学长度 —— 那说明这个
                    # 窗口的缺陷是窗口级的（跨度 / 混合 / f_k），对症动作是重标定
                    # f_k 或由控制器按窗口级判据给出 n_insert，不是在这里瞎插一个。
                    # 如实上抛**原**异常："没测出来"不能被改写成"补救失败"，
                    # 两者要在诊断里分得清。
                    self._log(
                        f"  [路径演化] 窗口 {failed_range} {_evolve_label}，但插不动："
                        f"{_insert_err}；原样上抛原异常。"
                    )
                    raise err
                inserted = [float(x) for x in step_diag["inserted_lambdas"]]
                new_record = _lpv.append_version(
                    checkpoint_dir,
                    [0.0] * len(new_l), new_l, new_r,
                    kind="insert_lambda",
                    reason=_evolve_reason,
                    detail={
                        "failed_global_state_range": failed_range,
                        "inserted_lambda_vdw": inserted,
                        "n_inserted": int(step_diag["n_inserted"]),
                        "inserted_global_edges": step_diag["inserted_global_edges"],
                        "failed_global_edge": step_diag["failed_global_edge"],
                        "partition_criterion": step_diag["partition_criterion"],
                        "n_windows_before": step_diag["n_windows_before"],
                        "n_windows_after": step_diag["n_windows_after"],
                        # [model B] 插点的效果就是这两项：失败窗口跨度缩小、
                        # 末窗吸收溢出。窗口数不变（不拆窗）。
                        "accounting": step_diag["accounting"],
                        "failed_window_span_before": step_diag["failed_window_span_before"],
                        "failed_window_span_after": step_diag["failed_window_span_after"],
                        "tail_window_before": step_diag["tail_window_before"],
                        "tail_window_after": step_diag["tail_window_after"],
                        "n_insert_source": step_diag["n_insert_source"],
                    },
                )
                self._log(
                    f"  [路径演化] 窗口 {failed_range} {_evolve_label} → 按 "
                    f"{step_diag['partition_criterion']} 判据插入 "
                    f"{step_diag['n_inserted']} 个 λ_vdw="
                    + ", ".join(f"{x:.6f}" for x in inserted)
                    + f"（边 {step_diag['inserted_global_edges']} 的实测中点，"
                    f"n 来自 {step_diag['n_insert_source']}）；失败窗口 λ 跨度 "
                    f"{step_diag['failed_window_span_before']:.6f} → "
                    f"{step_diag['failed_window_span_after']:.6f}；末窗 "
                    f"{step_diag['tail_window_before']} → "
                    f"{step_diag['tail_window_after']}（吸收溢出，豁免 max_states）；"
                    f"窗口总数不变（{step_diag['n_windows_after']} 个，不拆窗）；"
                    f"路径 v{record['version']} → v{new_record['version']}"
                    f"（{len(new_l)} 态、{len(new_r)} 窗口）。"
                    "插入点之前的窗口 λ 逐位未变，继续复用。"
                )
                record = new_record
                current_l = [float(x) for x in new_l]
                current_r = [tuple(int(i) for i in r) for r in new_r]
                # 🔑🔑🔑 [2026-09-18 真机] **插完必须就地合法化，不能直接 `continue`。**
                #
                # 下一行 `continue` 回到 ~:11580 的 `run_once(..., current_r,
                # _authoritative_window_ranges=True)` —— 也就是**立刻拿这份布局去跑**。
                # 而插 λ 的语义是「末窗吸收溢出、豁免 max_states」，所以这里的末窗
                # 完全可能是 K ∈ (hi, 2hi−1] 的**溢出中间态**。
                #
                # 「跑之前必须拆回 [lo, hi]」这条规则此前只挂在 `_run_stage2_autonomous`
                # 的两个调用点上（~`:12277` 启动校验、~`:12953` 自治插 λ 执行器），而本函数
                # 排在自治循环**之前**（~`:18196` vs ~`:18253`）⟹ 本条路径上一次都不合法化。
                # 真机后果：`stage2_window_max_states=6` 的 run 里窗口 5 从 4 态被喂到
                # 7 态，然后直接开预热+生产，f_k 冻结、`max|F|` 全过，无声跑到底
                # （缓存那边只留下一句 `缓存能量形状 (4,500) 与期望 (7,N) 不符`）。
                #
                # 与 `_run_dual_lambda_stage` 里 `_split_cap = 2 * _hi - 1` 那道执行层门是**一对**：那边把末窗上界从 `2*hi−1` 收回
                # `hi`（不再放跑中间态），这边保证插点之后**确实**有人把它拆回去。
                # 只做一边：只收紧门 = 必崩；只加合法化 = 别的入口照样漏。
                # ⚠️ 末窗没超 `hi` 时 `_legalize_tail_window` 第一行就 return，零成本。
                # ⚠️ 它内部所有失败路径都是 `raise`（不会原样返回非法布局），
                #    所以这里**不加 try** —— 拆不开就该响，别把它吞成"跑一个非法布局"。
                # ⚠️ **传插点之后的失败窗口区间，不是 `failed_range` 本身。**
                # 合法化的死区分支会拿它再调 `insert_lambda_in_failed_ibs_window`，
                # 而那个函数要求区间**存在于当前窗口列表里**（否则
                # `RuntimeError: 失败窗口 … 不在当前窗口列表 … 中`）。失败窗口
                # 就是末窗时它刚刚吸收完溢出、边界已经变了 —— 实测 failed=(6,11)
                # 插完变成 (6,12)，拿旧元组去查必炸。
                # 窗口**下标**在 model B 下不变（非末窗 ranges 逐字冻结、窗口数不变，
                # `insert_lambda_in_failed_ibs_window` 有后置断言），所以按下标取。
                _fw_i = next(
                    (i for i, r in enumerate(_ranges_before_insert)
                     if tuple(r) == tuple(failed_range)), None)
                _fr_now = (tuple(current_r[_fw_i])
                           if _fw_i is not None and _fw_i < len(current_r)
                           else None)
                current_l, current_r = self._legalize_tail_window(
                    current_l, current_r,
                    failed_range=_fr_now, pilot=pilot,
                    checkpoint_dir=checkpoint_dir,
                    min_states_per_window=int(min_states_per_window),
                    max_states_per_window=int(max_states_per_window),
                    last_window_max_states=last_window_max_states,
                    # 合法化用的是**末窗首态**这个共享节点，与"谁不可信"无关
                    # （2026-09-17 改动）；这个参数现在只作审计元数据。
                    first_untrusted=None,
                    partition_criterion=partition_criterion,
                )
                current_r = [tuple(int(i) for i in r) for r in current_r]
                # 合法化可能又推了版本链（死区补点 / tail_repartition）⟹ `record`
                # 会过期，而下一圈 `run_once` 要按它判 `_authoritative_window_ranges`。
                record = _lpv.load_current(checkpoint_dir) or record
                rounds_done += 1
                local_attempts += 1
            except _ie.IBSFrozenCalibrationValidationError as _fk_err:
                # 🔑 [2026-09-11] **f_k 被验证驳回 = 终态，但不能裸炸。**
                #
                # 这条出口此前**全仓库零个 except**：`IBSFrozenCalibrationValidationError`
                # 在 abfe_pipeline 里只被 import，于是它直接穿透整个 run，什么诊断
                # 都不留（三轴耦合文档 C3）。
                #
                # 这里**只做两件事**：落盘诊断、把结论说清楚，然后**原样上抛**。
                # 刻意不决定策略 —— "驳回之后是终态交人工，还是回 LEARN 换一份
                # f_k 重来"是 PLAN P3 待定 A，没定之前在这里自己发明一个策略，
                # 等于把一个需要人判断的科学决定藏进代码。
                # （2026-09-24 更正：P3-A 已于 2026-09-12 裁定——只终止这份候选，
                # 由自治循环 RELEARN_FK_EPOCH，见 `_run_stage2_autonomous` 里
                # 「老板裁决 P3-A 已定」；本处仍照旧原样上抛。）
                #
                # 也**绝不**把它接到插 λ / 拆窗上：那是有统计功效的 f_k 否决，
                # 不是"λ 太稀"，更不是"窗口太宽"。证据类型 → 允许的动作集合是
                # 固定映射，不得跨类回答（PLAN §6.4 verdict 词汇表）。
                _fk_diag = getattr(_fk_err, "diagnostics", None) or {}
                _fk_path = os.path.join(
                    checkpoint_dir, "stage2_fk_refuted.json"
                )
                try:
                    _atomic_write_json(_fk_path, {
                        "verdict": "STATISTICALLY_REJECTED",
                        "f_k_evidence_status": "refuted",
                        "exit": "HALT_FK_REFUTED",
                        "path_version": int(record["version"]),
                        "lambdas_vdw": [float(x) for x in current_l],
                        "window_ranges": [list(r) for r in current_r],
                        "terminal": bool(getattr(_fk_err, "terminal", True)),
                        "diagnostics": _fk_diag,
                        "pending_decision": (
                            "PLAN_PATH_REPAIR_2026-09-11.md P3 待定 A：驳回之后是"
                            "终态交人工，还是回 LEARN 换一份 f_k 重来。未定，"
                            "所以这里不自行决定策略，原样上抛。"
                        ),
                    })
                except Exception:
                    pass
                self._log(
                    "  [路径演化] **f_k 被冻结验证驳回**（有统计功效的否决，"
                    "不是『没测出来』）⟹ 这不是 λ 太稀、也不是窗口太宽，"
                    "**不触发任何布局动作**。诊断已落盘："
                    f"{_fk_path}；原样上抛。"
                    "下一步策略未定（PLAN P3 待定 A），需人工决定：终态交人工，"
                    "还是回 LEARN 换一份 f_k 重来。"
                )
                raise

    def _log_controller_shadow(
        self,
        checkpoint_dir: str,
        *,
        stage_name: str = "vanishing",
        stage_type: str = "vdw",
        min_states_per_window: Optional[int] = None,
        max_states_per_window: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """把 `Stage2RepairController` 的判断**影子记录**下来，不据此做任何事。

        🔑 [2026-09-11] 这是 PLAN P2 的"影子运行"：控制器已经能读状态、判动作，
        但**方向盘还在老代码手里**（`ibs_engine.run_all_windows` 尾部裁决、本函数的
        异常分诊、run_full_pipeline 里 ~`:18502` 的 rescue 循环）。先让两套判断**并排跑**、把分歧落盘，
        才有对账数据；对账一致之前换接线就是拿生产 run 赌一个没验证过的判断。

        **绝不允许影子把 run 弄坏**：整块 try/except，任何异常只留一行日志。
        控制器本身只读盘、不落盘，所以它也不会污染任何产物。
        """
        try:
            base = os.path.normpath(checkpoint_dir)
            run_dir = (
                os.path.dirname(base)
                if os.path.basename(base) == "checkpoints"
                else getattr(self, "output_dir", base)
            )
            # 🔑🔑 [审计 #26] **影子对账必须走 `for_physical_stage`，不能用普通构造。**
            # 普通构造得到的是**单段**视图，而以下几项只在**合并视图**里产出：
            #   · `min_n_eff_over_g_history` —— 边际增益判据（「加帧已被本窗口自己的
            #     数据证伪」）唯一的输入，单段视图里恒为 None ⟹ 那条刹车在对账路径上
            #     **结构性关闭**；
            #   · `stale_layout_evidence` / `window_provenance` —— 过期证据保护同理。
            # 而对账的**全部意义**就是「影子与生产在同一份盘面上给出同一个判断」；
            # 两边视图口径不同，对出来的差异说明不了任何事。
            ctl = Stage2RepairController.for_physical_stage(
                run_dir, stage_name, stage_type,
                min_states_per_window=min_states_per_window,
                max_states_per_window=max_states_per_window,
                allow_untrusted_stage_results=bool(
                    (getattr(self, "_last_run_config", {}) or {}).get(
                        "allow_untrusted_stage_results", False
                    )
                ),
            )
            view = ctl.read()
            plan = ctl.decide(view)
            self._log(
                "  [控制器·影子] 不据此做任何事，只记录以便对账：动作="
                f"{plan['action']}"
                + (f" 出口={plan['exit']}" if plan.get("exit") else "")
                + f" 窗口={plan['windows'] or '-'}"
                f" | execution={plan['execution_status']}"
                f" evidence={plan['evidence_status']}"
                f" trust={plan['trust_level']}"
                + (f" | 缺证据={plan['missing_evidence']}"
                   if plan.get("missing_evidence") else "")
                + (f" | 结构动作可行={plan['feasible_structural_actions']}")
            )
            if (view.get("missing_windows") or view.get("skipped_windows")
                    or view.get("skipped_sampling_units")):
                self._log(
                    f"  [控制器·影子] ⚠️ 缺窗口={view.get('missing_windows')} "
                    f"被踢出协方差链（物理窗口）={view.get('skipped_windows')} "
                    f"（采样单元）={view.get('skipped_sampling_units')} —— "
                    "缺窗口的总和不是完整 ΔG；子窗被跳同理，它那段 λ 没被覆盖。"
                )
            return plan
        except Exception as _shadow_err:  # noqa: BLE001 —— 影子绝不阻断生产
            self._log(
                f"  [控制器·影子] 读取/判断失败（不影响本次 run）：{_shadow_err!r}"
            )
            return None

    def _run_stage2_autonomous(
        self,
        run_once,
        *,
        lambdas_var,
        window_ranges,
        checkpoint_dir: str,
        stage_dir: str,
        kt: float,
        n_steps_per_window: int,
        min_states_per_window: int,
        max_states_per_window: int,
        last_window_max_states: Optional[int] = None,
        max_iterations: int = 40,
        allow_untrusted_stage_results: bool = False,
        f_k_reanchor_cadence_steps: int = 500_000,
        effective_config: Optional[Dict[str, Any]] = None,
    ):
        """**顶层自治循环**：读证据 → 决定动作 → 执行 → 重读，直到真终态。

        🔑 [2026-09-11] 老板的要求：「**一次启动，无人干预；遇到采样/收敛问题，
        自己读证据、诊断原因、选择动作、执行、复验，直到完整结果。**」

            while not DONE:
                evidence = read()
                action   = decide(evidence)
                execute(action)

        **只有三个真终态**（2026-09-24 更正：终态集现以 `abfe_preoptimizer.EXIT_SPECS` 中
        terminal=True 的条目为准，已不止下面这几个），其余一律是路由信号、**不得退出循环**::

            DONE / DONE_UNTRUSTED
            GLOBAL_BUDGET_EXHAUSTED
            HALT_INVALID_INPUT / NO_FEASIBLE_ACTION

        `LOCAL_VALIDATION_CAP` / `INSUFFICIENT_DATA` / `CUMULATIVE_FK_MISALIGNMENT` /
        `SKIPPED_WINDOW` 都只是路由。

        **停滞保护**：同一个 (action, windows) 连续重复且盘上状态没变 ⟹ 说明这个
        动作推不动，自动降级到下一个可行动作；都推不动才 `NO_FEASIBLE_ACTION`。
        没有它，一个路由信号会把循环转死 —— 那比炸出流水线更糟（烧 GPU 且无产出）。
        """
        from abfe_preoptimizer import (
            Stage2RepairController,
            repartition_tail_from_anchor,
            record_tail_repartition_version,
        )
        import ibs_engine as _ie_exc
        import abfe_preoptimizer as _pre
        import lambda_path_versions as _lpv

        lam = [float(x) for x in lambdas_var]
        ranges = [tuple(int(i) for i in r) for r in window_ranges]
        run_dir = (
            os.path.dirname(os.path.normpath(checkpoint_dir))
            if os.path.basename(os.path.normpath(checkpoint_dir)) == "checkpoints"
            else self.output_dir
        )
        base_unit = int(n_steps_per_window)
        # 🔑🔑 [审计 #6，2026-09-14] **只有覆盖全路径的执行才配当 stage 结果。**
        #
        # 本函数的返回值被调用方按 `if _auto_result is not None: stage2 = _auto_result`
        # 直接当成 Stage-2 的结果用。而循环里大多数动作跑的是**窗口子集**
        # （补帧、续预热、换 Epoch、子窗续跑、全新 Epoch），它们的返回值是
        # **子集的部分和，不是 ΔG**。先前这些全都写进同一个 `result`，于是：
        #   · 多段补帧循环里 `result` 被每一段覆盖，只有最后一段活下来；
        #   · 交出去之后还会**覆盖 `_run_stage2_with_path_evolution` 已经算好的
        #     完整 stage2**；
        #   · 下游 `_assert_stage_result_sane` fail-closed 抛 `subset_partial_sum_not_delta_G`。
        #
        # 现在：子集执行一律赋给 `_subset_only`（只用于判「这次有没有产出新段」
        # 之类的局部逻辑），**永不外泄**；只有 `INSERT_LAMBDA` / `SPLIT_TAIL_WINDOW` /
        # `ANALYZE`（含 merged 全路径求解）/ `IMMUTABLE_REWINDOW`（它内部做的是
        # 合并求解）这几处全路径执行才写 `result`。
        # ⟹ 一整跑只发过子集动作时 `result` 保持 None，调用方按 `is not None` 判，
        #    自然保留它自己已经算好的那份完整结果 —— 这正是想要的行为。
        result = None
        _subset_only = None   # 子集执行的返回值落这里，**不得**赋给 `result`
        history: List[Dict[str, Any]] = []
        seen: Dict[Tuple[str, Tuple[int, ...]], int] = {}
        # **不该被降级的动作**（审计 #17）。降级 = 把这个动作换成
        # `PROBE_REANCHOR_EPOCH`，那是"新开采样段 + 新候选 f_k + 一个 +250k 块"的
        # **变异**动作。
        #   PROBE_REANCHOR_EPOCH —— 它就是降级目标，降级到自己是空操作。
        #   ANALYZE —— 分支 6a 明写「绝不能因为"不知道"就去换 Epoch，那是在毫无
        #     根据的窗口上烧 GPU」；UNKNOWN ≠ PROBLEM。
        #   PROBE_CANDIDATE_FK —— 按定义**非变异**（只算候选并报告），所以盘面
        #     必然不变、必然撞停滞门；把它升级成真开段，正是它自己那段注释拿
        #     真机 win4「2 分钟造出 vanishing_3/_4、烧光 955k 预算」举证禁止的事。
        #   NO_ACTION —— 控制器已经说了没有可行动作（现状都带终态 exit 会提前
        #     break，列在这里是护栏）。
        _NO_ESCALATION = frozenset({
            "PROBE_REANCHOR_EPOCH", "ANALYZE", "PROBE_CANDIDATE_FK", "NO_ACTION",
        })
        # key = (action, windows, unit_id) + path_version —— 见 `esc_key` 处的注释。
        escalated: Dict[Tuple[str, Tuple[int, ...], str, int], bool] = {}
        last_sig: Dict[Tuple[str, Tuple[int, ...]], Any] = {}

        def _disk_signature(v: Dict[str, Any]) -> Tuple:
            """盘上状态指纹。**动作推动了它 ⟹ 不算重复**。

            只取"执行一次就该变"的量：每窗生产步数、自检结论、证据来自哪个段，
            外加路径版本号（插 λ / 拆窗会推它）。
            """
            # warmup 预算也算"盘动了"：撞验证批次上限那条路由不产出生产帧，
            # 但**确实在烧该窗口的预算**。不把它算进来，停滞保护会在预算还剩
            # 一半时就判"推不动"退出。
            # 🔑🔑 [DECORR-01 / 2026-09-14] **求解器侧的证据也必须进签名。**
            # 先前签名只有生产步数 / 自检结论 / 段 / 路径版本 —— 全是**自检侧和
            # 执行侧**的量。于是"补了一块帧，求解器从跳窗变成不跳窗（或跳窗帧数
            # 从 7 涨到 9）"这种**真实推进**在签名上看不见，会被算成"推不动"；
            # 反过来，求解器跳窗数变了而自检没变时同样看不见。
            # 求解器对"能否进入求解"有操作权威，它的读数就是进展的直接证据。
            # 同理把 rescue/重窗的身份也钉进去：新建的子系综是**另一个**盘上状态。
            return (
                int(v.get("path_version") or 0),
                tuple(sorted(
                    (v.get("per_window_budget_remaining") or {}).items()
                )),
                # 🔑 未知 ≠ 0：`production_steps` 读不到时用哨兵 -1，别和"真的
                # 跑了 0 步"同签名 —— 否则「从未知变成已知」这种真实推进看不见。
                tuple(sorted(
                    (int(w["window_idx"]),
                     (-1 if w.get("production_steps") is None
                      else int(w["production_steps"])),
                     str(w.get("self_verdict")), str(w.get("segment")),
                     # 求解器侧：跳没跳、跳的时候实际有几帧
                     int(((w.get("solver_skip") or {}).get(
                         "n_frames_after_decorrelation")) or -1))
                    for w in (v.get("windows") or [])
                )),
                # 求解器跳窗集合本身（合并视图是跨段并集，与逐窗那项互补）
                tuple(sorted(int(x) for x in (v.get("skipped_windows") or []))),
                # 🔑🔑 `skipped_windows` 拆键之后它**只剩物理窗口**；子窗被跳 /
                # 不再被跳的变化不进签名，就会把真实推进记成 no-op，而 no-op 记账
                # 又会反过来把那条唯一对症的路封掉。两个键都要进。
                tuple(sorted(str(x) for x in (v.get("skipped_sampling_units") or []))),
                # 重窗/rescue 身份：建了新的子系综 ⟹ 盘上状态确实变了
                tuple(sorted(str(x) for x in (v.get("aggregated_segments") or []))),
                str((v.get("immutable_rewindow") or {}).get("identity") or ""),
                # 🔑 **子窗的进展也必须进签名。** 不含它，给子窗补的那一块帧在
                # 签名上看不见 ⟹ 真实推进被记成 no-op，而 no-op 记账会反过来
                # 把这条唯一对症的路也封掉。
                tuple(sorted(
                    (str(u.get("unit_id")), int(u.get("production_steps") or 0),
                     int((u.get("solver_n_frames_decorrelated") or -1)),
                     bool(u.get("complete")))
                    for u in (v.get("sampling_units") or [])
                )),
            )

        # 🔑🔑 [2026-09-14] **循环为什么停，必须落盘。**
        # 先前 history 只有 `{"iterations", "final_ranges"}`：撞迭代上限只剩一行日志，
        # 三个真终态也只在 `history[-1]["exit"]` 里 —— 而停滞保护还会**改写**那个
        # 字段，于是 `decide()` 给的出口和主循环给的出口混在同一个键上。
        # 结果是事后没法回答"这一跑到底是收敛了、没预算了、还是转够 40 轮了"，
        # 下游/下一个人只能去猜，或者让别的机制"代为补救"。
        outcome: Dict[str, Any] = {
            "status": "RUNNING",
            "exit": None,
            "exit_emitted_by": None,   # "controller" | "loop"
            "reason": None,
            "iterations_used": 0,
            "max_iterations": int(max_iterations),
        }

        def _finish(status, exit_, by, reason, it=None):
            outcome.update({
                "status": status, "exit": exit_, "exit_emitted_by": by,
                "reason": str(reason)[:400],
            })
            if it is not None:
                outcome["iterations_used"] = int(it)

        def _write_history() -> None:
            try:
                _atomic_write_json(
                    os.path.join(checkpoint_dir, "stage2_autonomous_history.json"),
                    {"iterations": history, "final_ranges": [list(r) for r in ranges],
                     "outcome": outcome},
                )
            except Exception:
                pass

        # 🔑 [CTL-04] **先核销上一跑留下的未完成 rewindow 意图，再开始决策。**
        # 进程在子系综采样里被打断时，台账里留的是 `SAMPLING_INTENT`；不核销的话
        # 它既不能被求解采信（会被跳过），控制器也不知道那一份 GPU 到底烧出东西没有。
        # 这一步零成本（只读盘上产物），但它决定了下一轮是"接着补帧"还是"重建一次"。
        self._reconcile_rewindow_intents(checkpoint_dir)

        def _make_ctl():
            """**按物理 stage 聚合**：段不是独立 stage（否则同一个 stage 出两个动作）。

            一个闭包而不是两处字面量：循环里和退出前的收尾各要造一次，
            两处参数一旦漂开就是"决策看的是一套配置、收尾看的是另一套"。
            """
            return Stage2RepairController.for_physical_stage(
                run_dir, "vanishing", "vdw",
                min_states_per_window=int(min_states_per_window),
                max_states_per_window=int(max_states_per_window),
                allow_untrusted_stage_results=bool(allow_untrusted_stage_results),
                # 🔑 [2026-09-15 审计 #1] **显式喂配置，别让控制器去 run_dir 底下
                # 碰运气。** 溶剂腿的 run_dir 是 `output_dir/solvent_leg`，那里
                # 没有 `run_provenance.json` ⟹ 分窗判据/预算/上限全退默认值，
                # 与复合物腿不是同一套。传 None 时行为逐字不变（仍读 provenance）。
                effective_config=effective_config,
            )

        for it in range(1, int(max_iterations) + 1):
            ctl = _make_ctl()
            view = ctl.read()

            # 🔑 **每轮先把布局弄合法，再决策。**
            # 末窗豁免只活在 path-version 层；stage 的权威 window_ranges 校验对
            # 所有窗口一律要求态数 ∈ [lo, hi]。上一跑要是崩在"插完还没拆"的中间
            # 状态（真机 15:59：末窗被顶到 K=6，越界且落在死区），那个非法布局会
            # 原样留在盘上 —— 而循环此前**启动时不校验布局**，于是谁先用权威
            # ranges 跑谁崩，和上一次一模一样。合法时这里零成本。
            # 判据是**执行层上限** `hi`，不是可拆上限 `2hi−1`：后者是 path-version
            # 层允许插 λ 溢出到的位置，不是"可以照跑的上限"（见 `_legalize_tail_window`）。
            _tk = ranges[-1][1] - ranges[-1][0]
            # [2026-09-18] 判据是**末窗上界**（溢出槽），不是非末窗的 `max_states`。
            _tail_hi_start = tail_window_max_states(
                min_states_per_window, max_states_per_window, last_window_max_states)
            if _tk > _tail_hi_start:
                # 插哪个窗口：**接着上次没做完的那次修复**。当前路径版本事件里
                # 记着 `failed_global_state_range`，那就是上次插 λ 的目标窗口。
                _ev = (_lpv.load_current(checkpoint_dir) or {}).get("event") or {}
                _fr = (_ev.get("detail") or {}).get("failed_global_state_range")
                self._log(
                    f"  [自治] 启动布局校验：末窗 K={_tk} > "
                    f"{_tail_hi_start} ⟹ 先合法化再决策"
                    f"（续上次针对窗口 {_fr} 的插 λ）。"
                )
                lam, ranges = self._legalize_tail_window(
                    lam, ranges,
                    failed_range=tuple(_fr) if _fr else None,
                    pilot=self._load_pilot_for_path_evolution(
                        os.path.join(checkpoint_dir, "preopt_dual_vanishing.json")),
                    checkpoint_dir=checkpoint_dir,
                    min_states_per_window=int(min_states_per_window),
                    max_states_per_window=int(max_states_per_window),
                    last_window_max_states=last_window_max_states,
                    first_untrusted=ctl.first_untrusted_window(view),
                    partition_criterion=ctl.partition_criterion,
                )
                # ⚠️ 合法化**改了布局**（拆末窗 ⟹ 窗口数都变了）。
                # `view` 是改之前读的，拿它去 decide 等于按一个
                # 已经不存在的布局路由。必须重读。
                view = ctl.read()

            plan = ctl.decide(view)
            act = plan["action"]
            wins = [int(x) for x in (plan.get("windows") or [])]
            # 🔑 [2026-09-14] **key 必须含 `unit_id`。** 同一个父窗下的两个子窗
            # 都报 `windows=[父窗]`，只有 `unit_id` 区分得开 —— 不含它，两个子窗
            # 会共用一个停滞计数，补第二个子窗时被误判成"第 3 次、推不动"。
            key = (act, tuple(wins), str(plan.get("unit_id") or ""))
            # 🔑🔑 [审计 #10] **降级台账的失效条件是「布局换了」，不是「盘面变了」。**
            # 先前 `escalated.pop(key)` 挂在「盘面变了」上 —— 而降级去跑的
            # `PROBE_REANCHOR_EPOCH` **必然新建采样段并真采样** ⟹ 必然改签名
            # ⟹ 每次都把"已经降过一次"这条记录抹掉 ⟹ 第 3/6/9… 轮各开一个新段，
            # 注释声称修掉的「无限开新段、烧 GPU」被这个重置整个抵消。
            # 用「盘面变了」当失效条件是自证循环：降级自己就是改盘面的那个动作。
            # 窗口真被修好时不需要它失效 —— 修好了 `decide()` 就不再发同一个 key。
            # 真正让旧记录失去意义的是**布局变了**（插 λ / 拆窗 ⟹ path_version
            # 推进 ⟹ 这是另一个窗口几何），与 `stale_layout_evidence` 同一条规矩。
            esc_key = key + (int(view.get("path_version") or 0),)
            sig = _disk_signature(view)
            if last_sig.get(key) != sig:
                # 盘动了 ⟹ 这个动作还在起作用，计数清零重来（`escalated` 不跟着清）。
                seen[key] = 1
            else:
                seen[key] = seen.get(key, 0) + 1
            last_sig[key] = sig
            history.append({
                "iteration": it, "action": act, "exit": plan.get("exit"),
                "windows": wins, "terminal": plan.get("terminal"),
                "evidence_status": plan.get("evidence_status"),
                "blocked_by_upstream": plan.get("blocked_by_upstream"),
                # [2026-09-16] 本轮被退役出路由顺序的窗口（对它们已无可行动作）。
                # 必须留痕：否则事后只看到"动作跳到了下游窗口"，看不出上游是被
                # 判定修不动了还是被漏掉了 —— 那正是这次要修的那种看不见。
                "retired_windows": plan.get("retired_windows"),
                "repeat_count": seen[key],
                # 🔑 **每一轮各个参数长什么样** —— 只记终态的话，A/B 对比时
                # 看不出差异是在哪一步产生的，也没法回答"这个动作到底把它
                # 推动了多少"。这里是**决策那一刻**的盘面快照（只读已有字段，
                # 不新算）。
                "path_version": view.get("path_version"),
                "window_ranges": [list(r) for r in ranges],
                "snapshot": [
                    {
                        "window_idx": int(x["window_idx"]),
                        "segment": x.get("segment"),
                        "min_n_eff_over_g": x.get("min_n_eff_over_g"),
                        "verdict": x.get("self_verdict"),
                        "n_decorrelated": x.get("self_n_frames_decorrelated"),
                        # 🔑 补帧准入看**求解器侧**的去相关帧数增长，不是自检那份
                        # （两者实测差 2–8 倍），更不是"又跑了多少步"。
                        "solver_n_decorrelated": x.get("solver_n_frames_decorrelated"),
                        "production_steps": x.get("production_steps"),
                        "warmup_steps_left": x.get("warmup_steps_left"),
                        "lambda_span": x.get("lambda_span"),
                        "derailment_status": x.get("derailment_status"),
                        # 🔑🔑 [2026-09-17，用户拍板 #3] **瓶颈态的 g / η 观测。**
                        # 射程判据 `R_now × H` 假定 η 与 g 恒定，两个假设实测都
                        # 朝不利方向走（g 实测 12.25→17.63）。要把实测增长纳进来，
                        # 前提是先逐块记下 g 与 η —— 而这份台账原来只有步数、
                        # 去相关帧数、ratio，**连 g 都没有**。
                        # ⚠️ **本轮只记录，不改任何门。**
                        # ⚠️ 三个量同 `k*`、同 frame set（见 `_bottleneck_observation`）。
                        # ⚠️ 老产物缺键 ⟹ None（= UNKNOWN），**不填 0**。
                        "bottleneck_state": x.get("bottleneck_state"),
                        "bottleneck_g": x.get("bottleneck_g"),
                        "bottleneck_n_eff": x.get("bottleneck_n_eff"),
                        "bottleneck_eta": x.get("bottleneck_eta"),
                        "bottleneck_ratio": x.get("bottleneck_ratio"),
                        "bottleneck_n_eff_input_n_frames":
                            x.get("bottleneck_n_eff_input_n_frames"),
                        "n_eff_frame_set": x.get("n_eff_frame_set"),
                        "n_eff_frame_set_n_frames_raw":
                            x.get("n_eff_frame_set_n_frames_raw"),
                        # 两个**不是** η 分母的量，一并落盘让人一眼看出差几倍
                        # （实测 2–8 倍）——省得下一个人拿它们当分母。
                        "self_n_frames_decorrelated":
                            x.get("self_n_frames_decorrelated"),
                    }
                    for x in (view.get("windows") or [])
                ],
                # 🔑🔑 [契约 B / 审计 #8] **块账必须看得见子窗。**
                # `snapshot` 只有物理窗口 ⟹ `_production_blocks_scan` 只遍历它，
                # 子窗一条都不进账；而 `_frames_admission` 问的是**父窗**的账，
                # 父窗被子系综取代之后 `production_steps` 冻结、去重后恒 1 行 ⟹
                # 「每窗 4 块硬上限」和「上一块必须有增益」两道刹车在结构上
                # 永远不会触发。这里只把 `view["sampling_units"]` 里**已有**的
                # 字段平行落一份，不新算任何量。
                # ⚠️ 键名全部实测核对过（本仓刚因「读一个没人写的键」连栽三次）：
                #   · `sampling_units` 里**没有** `segment` —— 子系综的命名空间
                #     等价物是 `identity`；
                #   · 去相关帧数真名是 `solver_n_frames_decorrelated`，
                #     **不是** `solver_n_decorrelated`（那是物理窗口 snapshot
                #     这一侧改名后的输出键）。
                # 对外输出的键名沿用块账消费侧现有的读法，省得再改一遍消费端。
                "sampling_units_snapshot": [
                    {
                        "unit_id": str(u.get("unit_id")),
                        "parent_window": u.get("parent_window"),
                        "local_index": u.get("local_index"),
                        # 段的等价物：同一条边际增益曲线只在同一个 identity 内成立
                        "identity": u.get("identity"),
                        "production_steps": u.get("production_steps"),
                        "solver_n_decorrelated": u.get("solver_n_frames_decorrelated"),
                        "min_n_eff_over_g": u.get("min_n_eff_over_g"),
                        "complete": u.get("complete"),
                    }
                    for u in (view.get("sampling_units") or [])
                ],
            })
            # 🔑🔑 [审计 #19] **每一轮决策定下来就落盘，不等循环结束。**
            # 补帧块账（`_production_blocks_ledger` / `_production_blocks_scan`）
            # 就是从 `stage2_autonomous_history.json` 算出来的；先前只有三条异常
            # 路径和函数收尾写盘 ⟹ 进程被 kill / 节点掉线 = 块数硬上限与边际增益
            # 刹车一起清零，下一跑可以重新发满 4 块。而读不到历史时的兜底是
            # 「第一块照常批」，失效方向正好是**放行**。
            # 写在**执行之前**：这一块已经批出去了，崩在采样中途也必须算数。
            outcome["iterations_used"] = int(it)
            _write_history()
            self._log(
                f"  [自治 {it}/{max_iterations}] 动作={act} 窗口={wins or '-'}"
                + (f" 出口={plan['exit']}" if plan.get("exit") else "")
                + f" evidence={plan.get('evidence_status')}"
                + (f" 阻塞下游={plan.get('blocked_by_upstream')}"
                   if plan.get("blocked_by_upstream") else "")
            )

            # ---- 真终态：只有 EXIT_SPECS 里 terminal=True 的允许退出 ----
            if plan.get("terminal"):
                self._log(f"  [自治] 终态 {plan.get('exit') or act}：{plan['reason'][:160]}")
                _finish("TERMINAL", plan.get("exit") or act, "controller",
                        plan["reason"], it)
                break

            # ---- 停滞保护 ----
            if seen[key] >= 3:
                self._log(
                    f"  [自治] 动作 {act}{wins} 连续第 {seen[key]} 次且盘上状态未变 ⟹ "
                    "它推不动了。"
                )
                # ⚠️ **降级只许一次**。先前每轮都重新降级一次，于是"推不动的动作"
                # 每轮都触发一次换 Epoch —— 无限开新段、烧 GPU 且永不退出。
                if escalated.get(esc_key):
                    # 🔑 [裁决 2] **停滞保护不负责推断预算。**
                    # "推不动"是执行事实，"预算耗尽"是账本结论 —— 两回事。
                    # `GLOBAL_BUDGET_EXHAUSTED` 只由 `decide()` 在**生产预算已知且
                    # 确实耗尽**时发出（见 `plan()` 里那道统一闸）。这里一律
                    # `NO_FEASIBLE_ACTION`：动作推不动，与还有没有钱无关。
                    self._log(
                        "  [自治] 已经为它降级过一次、仍然推不动 ⟹ "
                        "NO_FEASIBLE_ACTION，退出。"
                    )
                    history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                    _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                            f"动作 {act}{wins} 降级后仍推不动（盘上状态未变）", it)
                    break
                escalated[esc_key] = True
                # 🔑🔑 [2026-09-16 真机] **降级必须过可行性闸，它绕开了 `decide()`。**
                #
                # 下面这段直接改写 `act`，`decide()` 里的每一道可行性守卫
                # （1d-0 布局过期 / 1e 预热进不去 / TERMINAL …）都在它上游，
                # 一条也没走。真机 jnk1_ligand2/rep1：`RUN_PRODUCTION[3]` 被
                # `LOCAL_VALIDATION_CAP` 连弹 3 次 ⟹ 停滞保护降级成
                # `PROBE_REANCHOR_EPOCH[3]` ⟹ 而 win3 的产物正是插 λ 之后的过期
                # 布局，重解必然维度不符 ⟹ `ValueError` 炸穿主循环。
                #
                # 「布局过期的窗口只能重采」是 1d-0 已经定下的口径；而我们**正是
                # 因为重采推不动**才走到这里，所以对这种窗口根本没有可降级的动作。
                # 如实发 NO_FEASIBLE_ACTION，别拿一个构造上不可能成功的动作充数。
                _stale_for_escalation = sorted(
                    _pre.Stage2RepairController.stale_layout_windows(view)
                    & {int(x) for x in (wins or [])}
                )
                if _stale_for_escalation:
                    self._log(
                        f"  [自治] 窗口 {_stale_for_escalation} 的产物描述的是**另一套 "
                        "λ 布局**（插 λ / 拆窗之后旧帧的态数或 λ 内容与当前 "
                        "`window_ranges` 不符）⟹ 任何拿已有帧重解的降级动作在构造上"
                        "都会维度不符（真机实测直接 ValueError 炸出流水线）。"
                        "唯一能推动它的是按新布局重采，而重采刚刚被判定推不动 ⟹ "
                        "NO_FEASIBLE_ACTION，退出。"
                    )
                    history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                    history[-1]["escalation_blocked_by"] = "stale_layout_evidence"
                    _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                            f"动作 {act}{wins} 推不动，而窗口 "
                            f"{_stale_for_escalation} 的证据被布局变更作废 ⟹ "
                            "重解类降级动作在构造上不可能成功", it)
                    break
                # 🔑🔑 [2026-09-17] **带 `unit_id` 的动作不许降级。**
                #
                # 子窗动作报的 `windows` 是 `[父窗]`（分支 1c：
                # `windows=[_pw], unit_id=_u["unit_id"]`），而降级**只改 `act`、
                # 不改 `wins`、也不看 `unit_id`** ⟹ 一个卡住的**子窗补帧**会被
                # 改写成对**父窗**的 `PROBE_REANCHOR_EPOCH`：
                # `_recalibrate_f_k_and_resample_segment(only_windows=[父窗], …)`
                # 新开一个采样段、给父窗一整块 +250k。
                #
                # 而父窗已经被子系综取代、**整个不在求解覆盖里**（分支 1c 原话：
                # 「对父窗口本身做任何动作都推不动结果」；`_is_routable_candidate`
                # 对 `idx in replaced` 直接返回 False）⟹ 那一块帧一帧都进不了 ΔG，
                # 纯烧 GPU，而且还占掉父窗的块账。
                #
                # 子窗卡住本来就有自己的出口（分支 1c-2 的 `D3_REWINDOW_DEPTH_EXHAUSTED`
                # ——「有界重窗这条路到此为止」），不需要也不允许这条旁路替它决定。
                # 🔑🔑 [2026-09-17] **降级必须过 `plan()` 已有的两道预算闸。**
                #
                # 降级直接改写 `act` 然后执行，而 `PROBE_REANCHOR_EPOCH` 同时落在
                # `plan()` 的 `_EPOCH_ACTIONS`（换 Epoch 的最低验证额度）和
                # `_PRODUCTION_CHARGED`（按一块收生产预算）两张表里 —— 走正常路径时
                # 两道闸都要过，走这条旁路一道都不过。
                # 后果正是那两道闸各自存在的理由：
                #   · 验证额度闸：「不能启动动作之后才发现新 f_k 没预算验」——
                #     win2 **连续三次**死在这（账本 555000/555000、剩 0，循环一次都没
                #     进就被标成 f_k 不收敛）；
                #   · 生产预算闸：剩 100k 也照发一个 250k 块 = 允许超支一整块。
                # 两条都是「开一个跑不完的 Epoch，把预算烧光再半路死掉」——
                # **跑不完**，而不是跑出个坏答案。
                #
                # 判据不在这里重写：调**同一个** `_epoch_validation_unaffordable()`
                # 和**同一份** `view["production_budget"]`，与 `plan()` 逐字同源。
                # 付不起就不降级，如实 `NO_FEASIBLE_ACTION` —— 那正是事实：
                # 唯一的降级动作付不起，确实没有可行动作了。
                _esc_broke = None
                if act not in _NO_ESCALATION and wins and not plan.get("unit_id"):
                    _esc_broke = ctl._epoch_validation_unaffordable(
                        view, [int(x) for x in wins], new_epoch=False)
                    if _esc_broke is None:
                        _pb_esc = view.get("production_budget") or {}
                        _left_esc = _pb_esc.get("stage_remaining_steps")
                        _cost_esc = int(_pb_esc.get("production_block_steps") or 0)
                        if (_pb_esc.get("cap_known") and _left_esc is not None
                                and int(_left_esc) < _cost_esc):
                            _esc_broke = {
                                "reason": "production_budget_insufficient_for_one_block",
                                "stage_remaining_steps": int(_left_esc),
                                "production_block_steps": _cost_esc,
                            }
                    if _esc_broke is not None:
                        self._log(
                            f"  [自治] 想降级到 PROBE_REANCHOR_EPOCH，但窗口 {wins} "
                            f"**付不起**（{_esc_broke}）⟹ 不降级。"
                            "启动之后才发现没预算验，正是这两道闸要防的形状。"
                            "NO_FEASIBLE_ACTION，退出。"
                        )
                        history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                        history[-1]["escalation_blocked_by"] = "budget"
                        history[-1]["escalation_budget_detail"] = _esc_broke
                        _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                                f"动作 {act}{wins} 推不动，而唯一的降级动作 "
                                f"PROBE_REANCHOR_EPOCH 付不起预算：{_esc_broke}", it)
                        break
                if (act not in _NO_ESCALATION and wins
                        and not plan.get("unit_id") and _esc_broke is None):
                    # **有界探针**，不是全路径重来：只针对卡住的那个窗口、
                    # 只给一个 +250k 块。先前降级到 RECALIBRATE_FK ——
                    # 它无差别重标定全部窗口并整段重采，把已经
                    # ANALYSIS_ELIGIBLE 的窗口一起拖下水。
                    self._log(
                        f"  [自治] 降级到 PROBE_REANCHOR_EPOCH（只对窗口 {wins} "
                        "换 Epoch 拿独立证据，一个块）。"
                    )
                    # 🔑 [审计 #62a] **这一行 history 是在降级之前 append 的。**
                    # `action` 保持"控制器发的动作"不动 —— `_production_blocks_scan`
                    # 的 `action != "RUN_PRODUCTION"` 过滤和 `comparison_manifest`
                    # 的 actions 列表都按这个口径读，改写它会让一个**确实烧了一块
                    # 帧**的探针迭代从块账里消失（= 拆刹车）。实际执行的动作另立
                    # 一个键，别让"账上写 A、盘上跑 B"只活在日志里。
                    history[-1]["action_executed"] = "PROBE_REANCHOR_EPOCH"
                    history[-1]["degraded_from"] = history[-1].get("action")
                    act = "PROBE_REANCHOR_EPOCH"
                else:
                    self._log("  [自治] 没有可降级的动作 ⟹ NO_FEASIBLE_ACTION，退出。")
                    history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                    _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                            f"动作 {act}{wins} 推不动且没有可降级的动作", it)
                    break

            # ---- 执行 ----
            try:
                if act in ("RUN_PRODUCTION",) and plan.get("unit_id"):
                    # 🔑 [裁决 1] 带 `unit_id` ⟹ 目标是**子窗这个采样单元**，
                    # 不是物理窗口。执行器续跑它自己的 checkpoint。
                    _uid = str(plan["unit_id"])
                    _unit = next(
                        (u for u in (view.get("sampling_units") or [])
                         if str(u.get("unit_id")) == _uid), None)
                    if _unit is None:
                        raise RuntimeError(
                            f"控制器点名了采样单元 {_uid!r}，但视图里没有它 ⟹ "
                            "台账与视图不一致。fail-closed。"
                        )
                    _subset_only = self._topup_rewindow_child(
                        run_once, unit=_unit, view=view, lam=lam, ranges=ranges,
                        stage_dir=stage_dir, checkpoint_dir=checkpoint_dir,
                        base_unit=int(base_unit), kt=float(kt),
                    )
                elif act in ("RUN_PRODUCTION",):
                    # 补采口径按老板定的：**`+250k` 加法、每块复判**，不是 ×2 乘法
                    # （乘法会让检查间隔越来越粗，而信息率可能中途断崖）。
                    # ⚠️ 补采必须落在**证据所在的那个段**里。先前无条件写基准
                    # stage：既把 segment_N 的 cumulative 当成基准段的起点（跨
                    # 命名空间串号），又等于回头给旧 f_k 加帧 —— 两条都是错的。
                    # ⚠️ **按段分组、一段一次。** `segment_dirs_for_evidence` 对
                    # 跨段的窗口集合 fail-closed 抛错（回落基准段正是原来那个 bug），
                    # 而多窗补采**天然会跨段** —— 真机 win0-3 在 `vanishing_2`、
                    # win4 在基准段。先前直接把整批丢进去，一旦控制器发出跨段的
                    # 窗口集合（分支 9c 的"端点 σ 没归因 ⟹ 全窗各补一块"就是），
                    # ValueError 会穿过 `except Exception` 被 re-raise，整条流水线死。
                    _by_seg = _pre.windows_by_segment(
                        wins, view["windows"], base_unit)
                    for _seg, overrides in sorted(_by_seg.items()):
                        _out_override, _ckpt_override = _pre.segment_dirs_for_evidence(
                            {_seg}, stage_dir, checkpoint_dir
                        )
                        if _out_override:
                            self._log(
                                f"  [自治] 窗口 {sorted(overrides)} 的补采落在段目录 "
                                f"{os.path.basename(_out_override)}。"
                            )
                        # `overrides` 的值可能是 None（那个窗口盘上烧了多少步
                        # 读不到 ⟹ 不给目标、按原目标跑）。窗口本身仍要跑 ——
                        # 见 `windows_by_segment` 里那段「不给目标≠不给窗口」。
                        _targets = {k: v for k, v in overrides.items()
                                    if v is not None}
                        _subset_only = run_once(
                            len(lam), list(lam), ranges,
                            _only_window_indices=sorted(overrides) or None,
                            _production_step_overrides=_targets or None,
                            _output_dir_override=_out_override,
                            _checkpoint_dir_override=_ckpt_override,
                            _resume_override=True,
                        )
                elif act == "PROVISIONAL_PRODUCTION":
                    # 🔑🔑 [2026-09-15] 冻结验证撞 15 批上限、Δf−ΔF 从未被求出
                    # （无结论、**未被驳回**）⟹ 显式授权引擎用这份未验证的冻结
                    # f_k 采**一块**诊断生产，而不是再抛一次路由信号。
                    # ⚠️ 授权必须**显式逐窗**传下去：引擎默认仍然 fail-closed
                    # 抛 `IBSValidationBudgetIndeterminateError`。
                    # ⚠️ 块大小 = 该窗口已有步数 + 一个 `base_unit`；读不到已有
                    # 步数（这类窗口从未生产过，正是常态）就**不给目标**，按
                    # 配置的 `n_steps_per_window` 跑 —— 见 `windows_by_segment`。
                    # **别因为"差一点到 10"就在这里改成两块**（abfe_preoptimizer.py ~7144 那段明令）。
                    for _seg, overrides in sorted(_pre.windows_by_segment(
                        wins, view["windows"], base_unit).items()
                    ):
                        _out_override, _ckpt_override = _pre.segment_dirs_for_evidence(
                            {_seg}, stage_dir, checkpoint_dir
                        )
                        _targets = {k: v for k, v in overrides.items()
                                    if v is not None}
                        self._log(
                            f"  [自治] 窗口 {sorted(overrides)} 进**临时生产**"
                            f"（段目录 {os.path.basename(_out_override) if _out_override else '基准段'}）"
                            "：f_k 未经验证，**不是可信 PASS**，"
                            "采用与否交生产后的 min N_eff/g 支撑门与最终 MBAR。"
                        )
                        _subset_only = run_once(
                            len(lam), list(lam), ranges,
                            _only_window_indices=sorted(overrides) or None,
                            _production_step_overrides=_targets or None,
                            _provisional_production_windows=sorted(overrides),
                            _output_dir_override=_out_override,
                            _checkpoint_dir_override=_ckpt_override,
                            _resume_override=True,
                        )
                elif act == "CONTINUE_WARMUP":
                    # ⚠️ [审计 #16] 预热同样必须落在**证据所在的那个段**。先前无条件
                    # 写基准段：窗口的当前 Epoch 在 `vanishing_N` 时，预热预算烧在
                    # 基准段的旧 f_k 上、目标段一步不动 —— 与 RUN_PRODUCTION 修过
                    # 的是同一个错，这一处漏了。
                    # ⚠️ **按段分组、一段一次**：`CONTINUE_WARMUP` 的窗口集合是
                    # 列表（`with_budget` / `stuck` 都可能多窗），而
                    # `segment_dirs_for_evidence` 对跨段集合 fail-closed 抛
                    # ValueError，那个异常会穿过下面的 `except Exception` 被
                    # re-raise，整条流水线死。
                    # （`windows_by_segment` 第三个参数是"再补多少步"；预热不补生产
                    #   步 ⟹ 传 0，这里只用它的分组。）
                    for _seg, _ws in sorted(
                        _pre.windows_by_segment(wins, view["windows"], 0).items()
                    ):
                        _out_override, _ckpt_override = _pre.segment_dirs_for_evidence(
                            {_seg}, stage_dir, checkpoint_dir
                        )
                        if _out_override:
                            self._log(
                                f"  [自治] 窗口 {sorted(_ws)} 的预热落在段目录 "
                                f"{os.path.basename(_out_override)}。"
                            )
                        _subset_only = run_once(
                            len(lam), list(lam), ranges,
                            _only_window_indices=sorted(_ws) or None,
                            _output_dir_override=_out_override,
                            _checkpoint_dir_override=_ckpt_override,
                            _resume_override=True,
                        )
                elif act in ("RECALIBRATE_FK", "PROBE_CANDIDATE_FK"):
                    # ⚠️ [2026-09-12 真机修正] **这两个动作的落地不一样。**
                    # 控制器的 PROBE_CANDIDATE_FK 分支白纸黑字写着
                    # 「**不关闭 Epoch、不切换 f_k**……到『算候选 + 报告』为止」，
                    # 因为 held-out 反事实验收还没接通，单块疑似脱轨不得升级成
                    # 真重标定（win1 已经吃过"因一个震荡低块切到更差 f_k"的亏）。
                    #
                    # 先前这里让两者共用一条路并写了段自我说服的注释（"非变异语义
                    # 体现在它只在单块疑似脱轨时被选中"）—— 那是错的：非变异就是
                    # 非变异。真机后果：win4 SUSPECTED_DERAILMENT ⟹ PROBE ⟹
                    # 开新段 ⟹ 新自检 ⟹ 又 SUSPECTED ⟹ 再开段，
                    # 2 分钟造出 vanishing_3/_4，直到把该窗口 955k 预算烧光。
                    # 而 `_recalibrate_f_k_and_resample_segment` **本来就有**
                    # `probe_only=True`（"不采样、不新开段、不改预算、不碰放行判据"），
                    # 我只是没传。
                    _probe_only = (act == "PROBE_CANDIDATE_FK")
                    # 段号 = **盘上已有段目录的最大号 + 1**。
                    # 先前是 `1 + tail_repartitions + len(history)`，纯拍脑袋 ——
                    # 会跟已有段目录撞号（撞上就把别人的段覆盖掉）。
                    # 基准 stage 目录本身**隐含是段 1**（`_recalibrate_...` 的默认
                    # segment_index 就是 2），所以新段从 2 起，不是 1。
                    # 🔑 [审计 #2] 判据必须是**完整后缀**纯数字。
                    # `rsplit("_", 1)[-1]` 只看最后一段 ⟹ immutable rewindow 的
                    # `<stage>_rewindow_<sha256[:12]>` 目录有 (10/16)**12 ≈ 0.34%
                    # 的概率后缀全是数字，命中就会被当成采样段，`int()` 出来还是
                    # 一个天文数字的段号。⚠️ 种子 `1` 不能去掉：它编码「基准目录
                    # 隐含是段 1」这条约定，去掉的话盘上没有 `_N` 目录时新段会从
                    # 2 变 1，直接跟基准段撞名。
                    _existing = [1]
                    for _d in glob.glob(stage_dir.rstrip(os.sep) + "_*"):
                        _n = segment_index_of_dir(_d, stage_dir)
                        if _n is not None and os.path.isdir(_d):
                            _existing.append(int(_n))
                    seg_idx = max(_existing) + 1
                    # 🔑 源段 = **有这个窗口数据的最新段**，不是"全局最新段"。
                    # 真机 15:28:05 实证：全局最新段 vanishing_2 恰恰**没有 win4
                    # 的帧**（它是 win0-3 的部分段），拿它去重解 win4 的 f_k 既
                    # 炸 loader 又在逻辑上说不通。窗口的证据来自哪个段，
                    # 聚合视图里已经写着了。
                    _src_dir, _src_ckpt = _pre.segment_dirs_for_evidence(
                        {str((next((x for x in view["windows"]
                                    if int(x["window_idx"]) == w), {}) or {})
                              .get("segment") or "") for w in wins},
                        stage_dir, checkpoint_dir,
                    )
                    # ⚠️ `run_once` 是**位置参数**，不能用关键字传（会 TypeError）。
                    _subset_only, diag = self._recalibrate_f_k_and_resample_segment(
                        run_once,
                        segment_index=seg_idx,
                        stage_dir=stage_dir,
                        checkpoint_dir=checkpoint_dir,
                        source_stage_dir=_src_dir,
                        source_checkpoint_dir=_src_ckpt,
                        window_ranges=ranges,
                        lambdas_var=lam,
                        kt=float(kt),
                        # 只修 decide 指名的窗口，别把合格窗口拖进新段。
                        only_windows=sorted(wins) or None,
                        probe_only=_probe_only,
                        # 🔑🔑 [2026-09-15] **不传这个 = 把固定节奏重锚整个关掉。**
                        # `_cadence = int(reanchor_cadence_steps or 0)` ⟹ 不传就是 0
                        # ⟹ `_by_cadence` 恒 False ⟹ 探针**永远**判 NO_REANCHOR_DUE
                        # （日志特征："没有窗口到重锚节奏（**0 步**）"）。
                        # 先前只有循环外的 rescue 路径传了它，而自治控制器一旦启用
                        # 就把 rescue 关掉 ⟹ 设计里那条「1 ns 固定节奏重锚」在生产上
                        # **一次都没生效过**。真机后果（4W53 vanishing）：win0 连吃
                        # 4 块帧到 1.25M 步、min N_eff/g 纹丝不动（0.397→0.419），
                        # 而自检每一轮都在明写"加帧治不了偏斜、对症动作是换 f_k"。
                        reanchor_cadence_steps=int(f_k_reanchor_cadence_steps),
                    )
                    if _probe_only:
                        # 🔑 **探针的结论必须落盘。** 非变异探针按定义不改盘，
                        # 所以"盘上状态没变"对它永远成立 ⟹ 必然触发停滞保护 ⟹
                        # 连探三次然后 NO_FEASIBLE_ACTION 退出（真机 16:46 就是
                        # 这么把 win5 放弃的）。而它**已经给出结论了**
                        # （"没有窗口超过相邻位移阈值 ⟹ f_k 不是瓶颈"），只是
                        # `diag` 拿到就丢、下一轮 decide() 看不见。
                        # 控制器读的就是这个文件（`fk_probe`），写进去它才能消费。
                        self._log(
                            f"  [自治] PROBE_CANDIDATE_FK{wins} 是**非变异**探针："
                            "只算候选并报告，不新开段、不切换 f_k、不改预算。"
                        )
                        try:
                            _atomic_write_json(
                                os.path.join(
                                    checkpoint_dir,
                                    "stage2_fk_recalibration_probe.json"),
                                json.loads(json.dumps(diag, default=str)),
                            )
                            self._log(
                                "  [自治] 探针结论已落盘："
                                f"{diag.get('verdict')}；建议重标定的窗口="
                                f"{diag.get('recalibration_recommended_windows')}。"
                            )
                        except Exception as _pe:  # noqa: BLE001
                            self._log(f"  [自治] 探针结论落盘失败：{_pe!r}")
                    if _subset_only is None:
                        # 没有窗口值得重标定 ⟹ 这条路推不动，让下一轮 decide 换动作。
                        # 🔑 **必须记账**：只打日志的话控制器看不见，会原样再发一次
                        # （真机两次都是连发 4 次、盘面一字节未变）。
                        self._log("  [自治] 重标定未产生新段（无窗口超阈值）。")
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason="recalibration_produced_no_new_segment",
                        )
                elif act == "PROBE_REANCHOR_EPOCH":
                    # 有界探针：候选 f_k + 独立 burn-in + **一个** +250k 块。
                    # 落地仍走"新采样段"（它天然带独立 burn-in、旧段保留），
                    # 区别在于**只给一块**、且只针对 earliest 那一个窗口。
                    # 🔑 [审计 #2] 判据必须是**完整后缀**纯数字。
                    # `rsplit("_", 1)[-1]` 只看最后一段 ⟹ immutable rewindow 的
                    # `<stage>_rewindow_<sha256[:12]>` 目录有 (10/16)**12 ≈ 0.34%
                    # 的概率后缀全是数字，命中就会被当成采样段，`int()` 出来还是
                    # 一个天文数字的段号。⚠️ 种子 `1` 不能去掉：它编码「基准目录
                    # 隐含是段 1」这条约定，去掉的话盘上没有 `_N` 目录时新段会从
                    # 2 变 1，直接跟基准段撞名。
                    _existing = [1]
                    for _d in glob.glob(stage_dir.rstrip(os.sep) + "_*"):
                        _n = segment_index_of_dir(_d, stage_dir)
                        if _n is not None and os.path.isdir(_d):
                            _existing.append(int(_n))
                    # 源段 = **有这个窗口数据的最新段**（见 RECALIBRATE_FK 处注释）。
                    _src_dir, _src_ckpt = _pre.segment_dirs_for_evidence(
                        {str((next((x for x in view["windows"]
                                    if int(x["window_idx"]) == w), {}) or {})
                              .get("segment") or "") for w in wins},
                        stage_dir, checkpoint_dir,
                    )
                    _subset_only, diag = self._recalibrate_f_k_and_resample_segment(
                        run_once,
                        segment_index=max(_existing) + 1,
                        stage_dir=stage_dir,
                        checkpoint_dir=checkpoint_dir,
                        source_stage_dir=_src_dir,
                        source_checkpoint_dir=_src_ckpt,
                        window_ranges=ranges,
                        lambdas_var=lam,
                        kt=float(kt),
                        # **只给一块**：探针的全部意义是"用最小代价拿独立证据"，
                        # 不是把预算一次投进去。
                        production_step_overrides={w: base_unit for w in wins},
                        only_windows=sorted(wins) or None,
                    )
                    if _subset_only is None:
                        # 探针也是"拿已有帧重解"那一族 —— 它同样会什么都不做。
                        # 不记账的话控制器下一轮还会走回同一条路（真机实测）。
                        self._log("  [自治] 有界探针未产生新段（无窗口超阈值）。")
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason="probe_reanchor_produced_no_new_segment",
                        )
                elif act == "INSERT_LAMBDA":
                    # 候选救不了、拆窗又不可行 ⟹ 插 λ 缩这个窗口的跨度（model B）。
                    from abfe_preoptimizer import insert_lambda_in_failed_ibs_window
                    # `wins` 是**窗口下标**，不是全局态号 —— 直接索引 ranges。
                    _rng = (
                        ranges[int(wins[0])]
                        if wins and 0 <= int(wins[0]) < len(ranges) else None
                    )
                    _pilot = self._load_pilot_for_path_evolution(
                        os.path.join(checkpoint_dir, "preopt_dual_vanishing.json")
                    )
                    # 🔑🔑 [2026-09-16 真机] **先验能不能合法化，再落盘。**
                    #
                    # 下面那条 `append_version` 一落，新布局就是盘上的权威；而紧接着
                    # 的 `_legalize_tail_window` 在「末窗 K > hi 且取不到 tail anchor」
                    # 时 fail-closed 抛 RuntimeError。顺序反了的后果不是「这一轮崩掉」，
                    # 是**非法布局被永久留在版本链上** —— 真机 cyclod_ligand3/rep1 的
                    # v4 末窗 K=9 > hi=8 就躺在盘上，resume 读到它照样合法化不了，
                    # 这一跑再也走不出来。
                    #
                    # 末窗吸收溢出的规则是「插几个就涨几个」（见
                    # `insert_lambda_in_failed_ibs_window` 里 `_tail_k_after` 的算法），
                    # 这里 `n_insert=1` 是下面写死的常数 ⟹ 涨 1。放在插点**之前**算，
                    # 是为了不必为了判可行性先把布局造出来。
                    # 可行性判据（`Stage2RepairController.feasible`）现在也挡这一条；
                    # 两道都要留：判据回答"该不该发"，这里回答"发了能不能落"。
                    _tail_k_after_insert = (
                        int(ranges[-1][1]) - int(ranges[-1][0]) + 1 if ranges else 0
                    )
                    # 🔑 [2026-09-20] 判据是**末窗专用上限**（溢出槽），不是非末窗的
                    # `max_states_per_window` —— 同链路另外三处（启动布局校验 / 合法化 /
                    # stage 权威 ranges 校验）都按末窗上限判，只有这里按 5 判，于是
                    # 生产配置下「末窗 K=5 插 1 个态得 6 ≤ 8」这种**合法**布局在取不到
                    # anchor 时被误拒、记 no-op，修复路径静默死掉。
                    _tail_hi_insert = tail_window_max_states(
                        min_states_per_window, max_states_per_window,
                        last_window_max_states)
                    _tail_would_strand = (
                        _tail_k_after_insert > _tail_hi_insert
                        and ctl.tail_repartition_anchor(view) is None
                    )
                    if _rng is None or _pilot is None or _tail_would_strand:
                        # 与 SPLIT_TAIL_WINDOW 同一个坑：静默 skip ⟹ 盘面不变 ⟹
                        # 控制器下一轮读到同样的状态、发同样的动作，只能靠通用停滞
                        # 探测兜底。执行器做不了的事必须回到控制器的判断里。
                        if _tail_would_strand:
                            self._log(
                                f"  [自治] 插 λ **不提交**：插完末窗 K={_tail_k_after_insert}"
                                f" > 执行层上限 {_tail_hi_insert}，而合法化只能"
                                "靠拆末窗、拆末窗又取不到 tail anchor（没有 window_idx > 0 "
                                "的不可信窗口）⟹ 落盘就是一个拆不开的非法布局。"
                                "记账，**不改版本链**。"
                            )
                            _noop_reason = "insert_lambda_would_strand_tail_window"
                        else:
                            self._log(
                                "  [自治] 插 λ 缺失败窗口区间或 pilot ⟹ 本动作在盘面上是 no-op，记账。")
                            _noop_reason = "insert_lambda_without_range_or_pilot"
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason=_noop_reason,
                        )
                    else:
                        new_l, new_r, idiag = insert_lambda_in_failed_ibs_window(
                            list(lam), [tuple(r) for r in ranges], tuple(_rng),
                            _pilot[0], _pilot[1],
                            min_states_per_window=int(min_states_per_window),
                            max_states_per_window=int(max_states_per_window),
                            n_insert=1,
                        )
                        # ⚠️ 末窗溢出的可落性已在插点**之前**判过（见上面
                        # `_tail_would_strand`）—— 走到这里表示新布局一定合法化得了。
                        import lambda_path_versions as _lpv_ins
                        _ins_rec = _lpv_ins.append_version(
                            checkpoint_dir, [0.0] * len(new_l), new_l,
                            [list(r) for r in new_r],
                            kind="insert_lambda",
                            reason="autonomous_candidate_rejected_layout_action",
                            detail={"failed_global_state_range": list(_rng),
                                    "inserted_lambda_vdw": idiag["inserted_lambdas"],
                                    "n_inserted": idiag["n_inserted"],
                                    # 🔑 布局一变，旧段描述的是**另一个窗口几何**，
                                    # 它们的 min N_eff/g 轨迹不能再拿来判"加帧有没有
                                    # 用"。真机 15:59 就是这么连插两次的：第一次插完
                                    # 还没产出任何新证据，判据读着旧轨迹又插一次。
                                    },
                            # 🔑 [审计 #5] 盘面扫描结果走 `note`，**不进 event_id** ——
                            # 它是自产产物，进身份会让重试时同一次插点被插两次。
                            note={"segments_before_change":
                                  _pre.existing_segment_names(stage_dir)},
                        )
                        # 采样必须用**落盘后**的 λ（已量化），否则和路径版本错位 5e-9。
                        lam = _pre.lambdas_from_version_record(_ins_rec, new_l)
                        ranges = [tuple(int(i) for i in r) for r in new_r]
                        self._log(
                            f"  [自治] 插 λ：窗口 {_rng} 跨度 "
                            f"{idiag['failed_window_span_before']:.4f} → "
                            f"{idiag['failed_window_span_after']:.4f}；末窗吸收溢出。"
                        )
                        # 🔑 **末窗豁免只活在 path-version 层，执行层不认。**
                        # 插 λ 允许末窗涨到「可拆上限」2*hi−1（它是溢出槽），
                        # 但 stage 的权威 window_ranges 校验对**所有**窗口一律要求
                        # 态数 ∈ [lo, hi]。所以超了就必须**先拆末窗再跑** ——
                        # （2026-09-24 更正：09-18 第二轮起执行层对末窗用 `_tail_hi`
                        # 上限（`stage2_last_window_max_states`），非末窗才是 [lo, hi]。）
                        # 真机 15:59 连插两次把末窗顶到 (17,23)=6 > 5，
                        # 然后被下游验证器打死。
                        # ⚠️ [2026-09-18] **`_rng` 是插点**之前**捕获的区间，这里
                        # `ranges` 已经是插点之后的了。** 合法化的死区分支会拿它再调
                        # `insert_lambda_in_failed_ibs_window`，而那个函数要求区间
                        # **存在于当前窗口列表里**；失败窗口恰好是末窗时它刚吸收完
                        # 溢出、边界已变 ⟹ `RuntimeError: 失败窗口 … 不在当前窗口
                        # 列表 … 中`。窗口**下标**在 model B 下不变，按下标现取。
                        _rng_now = (tuple(ranges[int(wins[0])])
                                    if wins and 0 <= int(wins[0]) < len(ranges)
                                    else None)
                        lam, ranges = self._legalize_tail_window(
                            lam, ranges, failed_range=_rng_now, pilot=_pilot,
                            checkpoint_dir=checkpoint_dir,
                            min_states_per_window=int(min_states_per_window),
                            max_states_per_window=int(max_states_per_window),
                            last_window_max_states=last_window_max_states,
                            first_untrusted=ctl.first_untrusted_window(view),
                            # 🔑 [2026-09-17] 原来这一处**没传**，于是吃默认
                            # `arclength`，而另一个调用点传的是 `ctl.partition_criterion`
                            # ⟹ 同一个合法化在两条路径上按两套判据分窗。
                            partition_criterion=ctl.partition_criterion,
                        )
                        # 🔑🔑 [2026-09-15 审计 #3] **这里原来直接 `run_once(...)`
                        # 全路径重采，而 `plan()` 刚刚把这个动作判为"零生产成本"。**
                        #
                        # `plan()` 的 `_PRODUCTION_CHARGED` 白纸黑字把
                        # `INSERT_LAMBDA` / `SPLIT_TAIL_WINDOW` 排除在生产预算准入
                        # 之外，理由写的是「布局动作本身不直接花采样预算（它们引发的
                        # 重采由下一轮的 `RUN_PRODUCTION` 计费）」。但执行器改完布局
                        # 立刻 `run_once(...)`、**不带 `_only_window_indices`** ⟹
                        # 所有缓存失效/缺失的窗口当场全部重采。于是：
                        #   · 决策层说零成本、执行层直接烧一整段 GPU，预算超支要等
                        #     下一轮读盘才发现；
                        #   · 「每个动作之后重新判断」的调度边界被撑成一次整段采样。
                        #
                        # 修法取 `plan()` 已经声明的那一条（不是新设计，是让执行器
                        # 兑现契约）：**布局动作只提交新布局，不采样。**
                        # 下一轮 `decide()` 看到新布局 + 被作废的窗口，逐窗发
                        # `RUN_PRODUCTION`，每块都过生产准入。
                        #
                        # 循环不会因此停住：路径版本已经推进（`append_version` 落盘），
                        # 而 `_disk_signature` 把 `path_version` 算在内 ⟹ 盘面确实变了，
                        # 不会被记成 no-op。`result` 保持 None 也是**已支持**的状态
                        # （见本函数开头「一整跑只发过子集动作时 result 保持 None」）。
                        self._log(
                            "  [自治] 插 λ 已提交新布局（路径版本已推进）；"
                            "**本动作不采样** —— 受影响窗口的重采由下一轮逐块发 "
                            "`RUN_PRODUCTION`，每块都过生产预算准入。"
                        )
                elif act == "SPLIT_TAIL_WINDOW":
                    anchor_lam = ctl.tail_repartition_anchor(view)
                    if anchor_lam is None:
                        # 🔑🔑 [2026-09-14 真机] **静默 skip 就是无限循环。**
                        # 这条分支原来只打一行日志：不回路由信号、不记账本、不换
                        # 动作 ⟹ 控制器下一轮读到同样的盘面、发同样的动作，只能靠
                        # 通用停滞探测（连续 4 次盘面未变）兜底才停得下来。
                        # 真机 cyclod_ligand1/rep2 连发 4 次 SPLIT_TAIL_WINDOW、
                        # 版本链上一条 tail_repartition 都没有。
                        # 根因（anchor 读了一个没人写的键）已在控制器侧修掉；
                        # 这里仍然 fail-closed 记账，因为"执行器做不了"必须回到
                        # 控制器的判断里，不能只留在日志里。
                        self._log("  [自治] 取不到 tail anchor ⟹ 本动作在盘面上是 no-op，记账。")
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason="split_tail_window_without_anchor",
                        )
                    else:
                        # 🔑🔑 [2026-09-15] **与可行性判据共用同一次计算。**
                        # 先前这里自己调 `repartition_tail_from_anchor` 且不传
                        # `n_windows`/pilot ⟹ (a) 分窗器内部取**最少**窗口数，
                        # 与可行性要求的"更细"方向相反（三个 5 态窗会被并成两个
                        # 7 态窗）；(b) 生产按 ∫g 分窗、尾段却按等状态数切，
                        # 同一条路径两套判据。`ctl._dry_run_tail_repartition`
                        # 是可行性刚刚验过的**那一次**调用（纯函数、确定性），
                        # 目标窗口数、pilot、判据都在它里面定死。
                        new_ranges, tdiag = ctl._dry_run_tail_repartition(view)
                        new_ranges = [tuple(int(i) for i in r) for r in new_ranges]
                        # ⚠️ dry-run 用的是 `view["path"]` 里的 λ / 布局，而落版本链
                        # 用的是循环里的局部 `lam` —— 两者必须是同一份，否则记下去的
                        # 就是"用 A 的 λ 配 B 的 ranges"。本轮如果刚插过 λ 或合法化过
                        # 末窗，`view` 是重读过的；对不上说明有人漏了那次重读。
                        _view_lam = [float(x) for x in
                                     ((view.get("path") or {}).get("lambdas_vdw") or [])]
                        if [float(x) for x in lam] != _view_lam:
                            raise RuntimeError(
                                "SPLIT_TAIL_WINDOW：view 的 λ 表与循环局部 λ 不一致 "
                                f"（{len(_view_lam)} vs {len(lam)} 个态）⟹ 拒绝把两份"
                                "不同来源的 λ / ranges 配在一起落版本链。"
                            )
                        record_tail_repartition_version(
                            checkpoint_dir, lam, new_ranges, tdiag,
                            first_untrusted_window=ctl.first_untrusted_window(view),
                        )
                        ranges = [tuple(int(i) for i in r) for r in new_ranges]
                        self._log(
                            f"  [自治] 尾段重分：{tdiag['old_ranges']} → {tdiag['new_ranges']}"
                            f"（冻结前缀 {tdiag['frozen_prefix_windows']}，"
                            f"作废 {tdiag['invalidated_old_windows']}）"
                        )
                        # 审计 #3，与 `INSERT_LAMBDA` 同一条：布局动作只提交布局。
                        # 理由见那里的长注释（决策层判零成本、执行层却整段重采）。
                        self._log(
                            "  [自治] 尾段重分已提交新布局（路径版本已推进）；"
                            "**本动作不采样** —— 受影响窗口的重采由下一轮逐块发 "
                            "`RUN_PRODUCTION`，每块都过生产预算准入。"
                        )
                elif act == "RELEARN_FK_EPOCH":
                    # **与 RECALIBRATE_FK 不是一回事**：那个拿旧生产帧重解 f_k
                    # （信息来自已被驳回的那条轨迹）；这个是**从头 LEARN** ——
                    # 不给任何 f_k 种子，冷启动学一份全新候选。
                    _pv = int(((_lpv.load_current(checkpoint_dir) or {}).get("version")) or 0)
                    _wi = int(wins[0]) if wins else -1
                    if _pre.relearn_epoch_used(checkpoint_dir, _pv, _wi):
                        self._log(
                            f"  [自治] 窗口 {_wi} 的替代候选**已经用过一次** ⟹ "
                            "NO_FEASIBLE_ACTION（一个窗口只给一次，否则就是"
                            "反复试到偶然通过）。"
                        )
                        history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                        # 🔑 [CTL-14] **终止必须同时写 `outcome`。** 只改
                        # `history[-1]["exit"]` 的话，`outcome` 会停在
                        # `status=RUNNING / exit=None`，事后分不清这一跑是收敛了、
                        # 没预算了还是转够圈数了 —— 那正是 `outcome` 要解决的问题。
                        _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                                f"窗口 {_wi} 的替代候选已用过一次（一个窗口只给一次）",
                                it)
                        break
                    # **必须先预留完整的 LEARN + burn-in + 首档验证预算**才能启动。
                    # 预留量按这个窗口**自己**上一轮的实际消耗估（自校准，
                    # 不拍一个跨体系常量）。
                    _rec = next((x for x in view["windows"]
                                 if int(x["window_idx"]) == _wi), {}) or {}
                    _need = _pre.relearn_epoch_required_steps(_rec)
                    # 🔑🔑 [审计 #15] **未知不是零，两个方向都不是。**
                    # `warmup_steps_left` 是三态的（引擎没给、且 cap/spent 任一不可
                    # 得 ⟹ None）。`or 0` 把"账本读不到"压成"一步都不剩"，据此
                    # break 整个循环，还在日志里打一个**编造出来的**读数。
                    # 方向按 `_epoch_validation_unaffordable` 的既定裁决：**未知
                    # ⟹ 不许开新 Epoch**（fail-closed）。危险的一侧是批准一个
                    # 跑不完的 Epoch —— 把 LEARN+burn-in+首档验证的预算烧光再半路
                    # 死掉；fail-closed 只是带着完整诊断停下。
                    _left = _rec.get("warmup_steps_left")
                    _left_txt = ("未知（账本读不到 warmup_steps_left）"
                                 if _left is None else f"{int(_left)} 步")
                    if _left is None or int(_left) < _need:
                        self._log(
                            f"  [自治] 窗口 {_wi} 剩余 warmup 预算 {_left_txt}，"
                            f"新 Epoch 需 {_need} 步（LEARN+burn-in+首档验证）⟹ "
                            "不启动"
                            + ("（预算未知，fail-closed：不知道有没有钱就不开"
                               "新 Epoch）" if _left is None else "半截 Epoch")
                            + "，NO_FEASIBLE_ACTION。"
                        )
                        history[-1]["exit"] = "NO_FEASIBLE_ACTION"
                        # 🔑 [CTL-14] 同上：终止必须同时写 `outcome`。
                        _finish("TERMINAL", "NO_FEASIBLE_ACTION", "loop",
                                f"窗口 {_wi} 剩余 warmup 预算 {_left_txt} < "
                                f"新 Epoch 所需 {_need}", it)
                        break
                    # 🔑 [审计 #2] 判据必须是**完整后缀**纯数字。
                    # `rsplit("_", 1)[-1]` 只看最后一段 ⟹ immutable rewindow 的
                    # `<stage>_rewindow_<sha256[:12]>` 目录有 (10/16)**12 ≈ 0.34%
                    # 的概率后缀全是数字，命中就会被当成采样段，`int()` 出来还是
                    # 一个天文数字的段号。⚠️ 种子 `1` 不能去掉：它编码「基准目录
                    # 隐含是段 1」这条约定，去掉的话盘上没有 `_N` 目录时新段会从
                    # 2 变 1，直接跟基准段撞名。
                    _existing = [1]
                    for _d in glob.glob(stage_dir.rstrip(os.sep) + "_*"):
                        _n = segment_index_of_dir(_d, stage_dir)
                        if _n is not None and os.path.isdir(_d):
                            _existing.append(int(_n))
                    _seg = max(_existing) + 1
                    _pre.mark_relearn_epoch_consumed(
                        checkpoint_dir, _pv, _wi,
                        detail={"segment_index": _seg, "required_steps": _need},
                    )
                    self._log(
                        f"  [自治] 窗口 {_wi} 开**全新 Epoch**（段 {_seg}）："
                        f"冷启动 LEARN 一份新 f_k（不播种、不复用旧候选），"
                        f"预留 {_need} 步。当前候选的**验证进度清零**，"
                        "但窗口终身 warmup 账本**不清零**。"
                    )
                    _subset_only = run_once(
                        len(lam), list(lam), ranges,
                        _output_dir_override=(
                            f"{stage_dir.rstrip(os.sep)}_{_seg}"),
                        _checkpoint_dir_override=os.path.join(
                            checkpoint_dir, f"segment_{_seg}"),
                        # 🔑 **不传 _initial_f_k_by_window** —— 传了就成了热启动，
                        # 等于把被驳回的那份 f_k 带进新 Epoch，独立性就没了。
                        _only_window_indices=[_wi],
                        _resume_override=True,
                    )
                elif act == "IMMUTABLE_REWINDOW":
                    if not wins:
                        raise RuntimeError(
                            "IMMUTABLE_REWINDOW 必须点名一个窗口（控制器没给）"
                        )
                    result = self._immutable_rewindow_step(
                        run_once, view=view, window_idx=int(wins[0]),
                        lam=lam, ranges=ranges,
                        stage_dir=stage_dir, checkpoint_dir=checkpoint_dir,
                        base_unit=int(base_unit), kt=float(kt),
                    )
                elif act == "ANALYZE":
                    # ⚠️ ANALYZE 的目的是**产出证据**（逐窗自检 / 累计 f_k 残差 /
                    # 全路径 ΔG），所以必须走**全窗口**的求解，不能只 resume 某几个
                    # 窗口 —— 否则 stage 结果出不来、`DONE` 永远判不到。
                    result = run_once(
                        len(lam), list(lam), ranges,
                        _only_window_indices=None,
                        _resume_override=True,
                    )
                    # 🔑 **段不是"取代"，是"相加"。** 循环开出来的每个采样段都必须
                    # 进最终求解，否则它修好了窗口却报出没修过的那个答案。
                    #
                    # 🔑🔑🔑 [S2-K，2026-09-17 真机] **合并求解会撞上过期证据并炸穿流水线。**
                    #
                    #     [自治] 执行 ANALYZE 失败：ValueError('窗口 4 lambda 内容与当前路径不匹配')
                    #     _solve_merged_segments_if_any → _load_ibs_window_outputs_merged
                    #       → ibs_engine.load_ibs_window_outputs_from_dir → raise → 炸穿主循环
                    #
                    # 控制器对**补帧类**动作早就有这道闸（分支 1d-0：布局过期的窗口
                    # 只能重采；停滞降级另有 `_stale_for_escalation`），理由原文：
                    # 「拿已有帧重解的动作在构造上都会维度不符，真机实测是直接
                    # `ValueError` 炸出流水线」。**唯独 `ANALYZE` 没有** —— 而它恰恰
                    # 是**跨全部段、拿已有帧重解**的那一个。
                    #
                    # 而**判据侧完全知道**：`classify_layout_evidence()` 逐 (段, 窗口)
                    # 比 λ 身份，`read_aggregated()` 把过期的排除出 `merged`、记进
                    # `stale_layout_evidence`。执行器却从盘上**无过滤**加载所有段
                    # ⟹ 同一个不变量两份实现，形态是「判据侧过滤了、执行器侧没过滤」。
                    #
                    # 处置：合并求解失败**不是终态、也不该炸** —— 它只说明"这一轮
                    # 拿不到跨段的合并证据"。单段的 `result` 已经在上面算出来了，
                    # 保留它继续走；控制器下一轮会从 `stale_layout_evidence` 看到
                    # 过期窗口并按 1d-0 路由去重采。**记进 history 让它可见**，
                    # 不吞成静默。
                    try:
                        merged = self._solve_merged_segments_if_any(
                            stage_dir, checkpoint_dir, ranges, lam, float(kt)
                        )
                    except ValueError as _merge_err:
                        # ⚠️ 只接 `ValueError`：它是 loader 对"身份/形状不符"的
                        # fail-closed 出口。别扩成 `except Exception` —— 那会把真正的
                        # 求解错误（数值、IO）一起吞掉。
                        self._log(
                            f"  [自治] 跨段合并求解拿不到结果：{_merge_err!r}。"
                            "成因是有段的窗口 λ 身份与当前布局不符（布局演化之后的"
                            "遗留段）—— **这不是终态，也不该炸**：本轮的单段结果仍然"
                            "有效，控制器下一轮会从 `stale_layout_evidence` 看到过期"
                            "窗口并按「过期证据只能重采」路由过去。"
                        )
                        history[-1]["merged_solve_skipped"] = repr(_merge_err)[:300]
                        merged = None
                    if merged is not None:
                        result = merged
                    # 🔑🔑 **死锁修复。** ANALYZE 算出的 stage 结果原来只活在内存里，
                    # 旧路径要等整个 stage 跑完才落盘 —— 但循环正因为拿不到它而永远
                    # 跑不完：`decide()` 读不到 `cumulative_fk_residual_production`
                    # ⟹ 永远返回 ANALYZE ⟹ 盘面不变 ⟹ 只能靠停滞保护退出，
                    # `DONE` 在结构上不可达（真机 15:28 连跑 3 次 ANALYZE 实证）。
                    # 每轮 ANALYZE 之后立刻落盘，下一轮 decide() 才看得见新证据。
                    #
                    # 文件名刻意**不是** `stage2_vanishing.json`：那个是 stage 缓存
                    # **完成标记**，写了会让下次 resume 以为 stage 2 已经跑完。
                    # `.`(46) < `_`(95) ⟹ 真缓存一旦存在就排在前面、优先被采纳，
                    # 这份中间产物只在它不存在时兜底。
                    self._persist_inprogress_stage_result(checkpoint_dir, result)
                else:
                    self._log(f"  [自治] 动作 {act} 没有执行器，退出循环交人工。")
                    _finish("HALTED_NO_EXECUTOR", None, "loop",
                            f"动作 {act} 没有执行器", it)
                    break
                # 🔑🔑 [2026-09-14 真机] **通用 no-op 检测：动作跑完，盘面动了没有？**
                #
                # 今天三起事故同一个形状：控制器发一个动作、执行器什么也没做、
                # 控制器无从得知于是原样再发。前两起靠逐动作打补丁（重标定 /
                # 探针），第三起换成了 `CONTINUE_WARMUP`（窗口级 resume 缓存在
                # 走到预热之前就跳过整个窗口）—— 逐个补必然漏下一个。
                #
                # 这里改成**通用判据**：执行前后各取一次盘面指纹，一样就记账。
                # 指纹用的就是停滞保护那一份（生产步数 / 自检结论 / 段 / 路径版本 /
                # 求解器跳窗 / rewindow 身份 / 预热余额）。
                # ⚠️ 只记账、不改执行；换不换动作由 `decide()` 定。
                try:
                    if _disk_signature(ctl.read()) == sig:
                        self._log(
                            f"  [自治] 动作 {act}{wins} 执行完盘面**逐项未变** ⟹ "
                            "记为当前盘面上的 no-op，下一轮换对症动作。"
                        )
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason="action_changed_nothing_on_disk",
                            unit_id=plan.get("unit_id"),
                        )
                except Exception as _noop_err:  # noqa: BLE001 —— 记账失败不阻断
                    self._log(f"  [自治] no-op 检测失败：{_noop_err!r}（不致命）")
            except (
                _ie_exc.IBSValidationBudgetIndeterminateError,
                _ie_exc.IBSWarmupConvergenceError,
            ) as route_err:
                # 「没测出来」≠「f_k 错了」≠「该停」。落盘、记账、**回到顶层重判**：
                # 下一轮 decide() 会从 warmup_failure.json 读到证据并路由。
                #
                # `IBSWarmupConvergenceError`（一个 bias 压不平这个跨度）同理 ——
                # 它在 `_run_stage2_with_path_evolution` 里是被接住并演化路径的，
                # 但自治循环的 `run_once` **不走那个函数**，所以同一个洞在这里
                # 还开着。证据类型 → 动作集合的映射由 decide() 负责，不在这里发明。
                _sig = (
                    "LOCAL_VALIDATION_CAP"
                    if isinstance(route_err,
                                  _ie_exc.IBSValidationBudgetIndeterminateError)
                    else "WARMUP_F_K_NOT_CONVERGED"
                )
                self._log(
                    f"  [自治] {act}{wins} 收到路由信号 {_sig} ⟹ "
                    "**不是终态**，回到顶层重判。"
                )
                history[-1]["routing_signal"] = _sig
                history[-1]["detail"] = str(route_err)[:400]
                # 🔑 [2026-09-14] **路由这条 `continue` 也要过 no-op 记账。**
                # 先前它绕过了正常路径末尾那道检测，于是"这个动作被路由信号原样
                # 弹回来、盘面一字节没变"这件事**连账都留不下** —— 真机 win0
                # 就是这样连发 40 轮（预热预算耗尽 ⟹ 每次重新进入窗口都被弹回）。
                try:
                    if _disk_signature(ctl.read()) == sig:
                        self._log(
                            f"  [自治] 动作 {act}{wins} 被路由信号弹回且盘面未变 ⟹ "
                            "记为当前盘面上的 no-op。"
                        )
                        self._record_noop_action(
                            checkpoint_dir, act, wins, view,
                            reason=f"routed_back_without_progress:{_sig}",
                            unit_id=plan.get("unit_id"),
                        )
                except Exception:  # noqa: BLE001 —— 记账失败不阻断路由
                    pass
                _write_history()
                continue
            except _ie_exc.IBSFrozenCalibrationValidationError as fk_err:
                # 🔑 [2026-09-12 老板裁决 P3-A 已定]
                # **统计驳回只终止这份 f_k 候选，不立即终止整个 Stage-2。**
                #   候选被驳回 → 封存该候选与 fingerprint、**永不续验**
                #   → 若有完整新 Epoch 预算：自动 RELEARN_FK_EPOCH
                #      （fresh LEARN → 新 f_k → burn-in → 独立 held-out 验证）
                #   → 新候选也被驳回 / 实质上还是同一份 / 预算不足
                #      ⟹ NO_FEASIBLE_ACTION，留完整诊断终止。
                # ⚠️ **只允许一次替代候选**，否则就是反复试到偶然通过。
                # ⚠️ 统计驳回**不得**被解释成「λ 太稀」⟹ 不因此插 λ / 拆窗。
                _fkd = getattr(fk_err, "diagnostics", None) or {}
                _pv = int(((_lpv.load_current(checkpoint_dir) or {}).get("version")) or 0)
                _uid_fk = str(plan.get("unit_id") or "") or None
                _wi = int(wins[0]) if wins else -1
                # 🔑🔑 [审计 #61] **封存台账的身份只有 (path_version, window_idx)。**
                # 带 `unit_id` 的动作里 `wins[0]` 是**父窗**，而被驳回的是 immutable
                # rewindow 子系综**自己**冻结的那份 f_k。照父窗封存 = 把父窗那唯一
                # 一次替代候选配额（`relearn_epoch_used` 就按 (path_version,
                # window_idx) 匹配）记在一个根本没被驳回的系综头上，同时真正出问题
                # 的子窗**一条记录都没有**。`wins` 为空时写 `window_idx=-1` 同样是
                # 往台账里塞一个不存在的窗口。
                # 台账加 unit 维度要动 `abfe_preoptimizer` 侧三个函数（跨文件，且
                # `window_idx` 被 `int()` 强转 ⟹ 塞不进字符串身份）。在那之前
                # **宁可不封存**：封错身份比不封存更坏；而不封存就必须停下来 ——
                # 否则同一份被驳回的候选下一轮还会被原样发出来。
                # 🔑 [审计 A] 身份字段缺失时同样**不落记录** —— 但走的是下面那条
                # 终态出口，**不是 `raise`**：统计驳回按设计只终止这份候选、不得炸出
                # 循环（`test_routing_exceptions_do_not_escape_the_loop` 钉的就是它）。
                # fail-closed 的落点是「停下并留完整诊断」，不是「抛一个新异常」。
                _fp = _fkd.get("candidate_fingerprint")
                _fk_vec = _fkd.get("frozen_f_k_kJ_mol")
                _id_ok = bool(_fk_vec) and _fp is not None
                _sealed = _id_ok and not (_uid_fk or _wi < 0)
                if _sealed:
                    # 🔑🔑 [审计 A] **这两个键先前一个都不存在，封存记录恒为空身份。**
                    # 两个 raise 点写的 diagnostics 里没有 `candidate_fingerprint`
                    # 也没有 `frozen_f_k_kJ_mol`（写侧当时叫
                    # `frozen_f_k_at_last_freeze`）⟹ 每条封存记录都是
                    # `f_k_kJ_mol: []` + `fingerprint: None`，而
                    # `sealed_candidate_matches` 第一行就是
                    # `if not a or len(a) != len(b): return False`
                    # ⟹ **空身份永远匹配不上任何新候选**，「候选被驳回后永不续验」
                    # 这条在运行代码里等于不存在，且完全静默。
                    # 键名已由集成方统一（两个 raise 点都写齐这三个）。
                    # ⚠️ **不要**再加 `or _fkd.get("f_k")` 这类回退 —— 正是那种回退
                    # 让「读不到」看起来像「有个空的」，把这个 bug 藏了这么久。
                    _pre.seal_refuted_candidate(
                        checkpoint_dir,
                        path_version=_pv, window_idx=_wi, lambdas_vdw=lam,
                        fingerprint=_fp,
                        f_k=_fk_vec,
                        reason="statistically_rejected_by_frozen_validation",
                    )
                    self._log(
                        f"  [自治] 窗口 {_wi} 的 f_k 候选被验证**统计驳回** ⟹ "
                        "已封存、永不续验。"
                    )
                elif not _id_ok:
                    self._log(
                        "  [自治] f_k 候选被验证**统计驳回**，但诊断里缺少封存身份"
                        f"（candidate_fingerprint={_fp!r}、frozen_f_k_kJ_mol="
                        f"{'缺失' if _fk_vec is None else '空'}）⟹ "
                        "**拒绝落一条注定永远匹配不上的空身份记录**"
                        "（`sealed_candidate_matches` 第一行就是 `if not a: return False`）。"
                        "如实终止并留完整诊断。"
                    )
                else:
                    self._log(
                        "  [自治] f_k 候选被验证**统计驳回**，但它的身份是"
                        + (f"采样单元 {_uid_fk}（父窗 {_wi}）"
                           if _uid_fk else "未知窗口（动作没带窗口）")
                        + "，而封存台账只认 (path_version, window) ⟹ "
                        "**拒绝按父窗 / -1 封存**（那会误耗别人的替代候选配额）。"
                        "如实终止，等台账支持 unit 维度后再自动续跑。"
                    )
                history[-1]["routing_signal"] = "FK_CANDIDATE_REFUTED"
                history[-1]["detail"] = str(fk_err)[:400]
                history[-1]["fk_candidate_sealed"] = bool(_sealed)
                try:
                    _atomic_write_json(
                        os.path.join(checkpoint_dir, "stage2_fk_refuted.json"),
                        {
                            "verdict": "STATISTICALLY_REJECTED",
                            "f_k_evidence_status": "refuted",
                            "scope": "this_candidate_only_not_the_stage",
                            "path_version": _pv,
                            "window_idx": _wi,
                            "unit_id": _uid_fk,
                            "sealed": bool(_sealed),
                            "not_sealed_reason": (
                                None if _sealed else
                                "refuted-candidate identity missing from diagnostics "
                                "(candidate_fingerprint / frozen_f_k_kJ_mol); refusing "
                                "to write an empty identity that can never match"
                                if not _id_ok else
                                "ledger identity is (path_version, window_idx) only; "
                                "refuted f_k belongs to a sampling unit (or no window "
                                "was named) — sealing it under the parent window would "
                                "consume the parent's one-shot relearn quota"
                            ),
                            "raised_by": "autonomous_loop",
                            "diagnostics": _fkd,
                        },
                    )
                except Exception:
                    pass
                if not _sealed:
                    _finish("TERMINAL", "HALT_FK_REFUTED", "loop",
                            f"f_k 候选被统计驳回但无法按身份封存"
                            f"（unit_id={_uid_fk}, window={_wi}）⟹ fail-closed", it)
                    history[-1]["exit"] = "HALT_FK_REFUTED"
                    _write_history()
                    break
                _write_history()
                continue
            except _ie_exc.ExistingEnsembleRequiresRescueAudit as _ens_err:
                # 🔑🔑🔑 [2026-09-18] **`HALT` 档：这是控制器的一个结局，不是崩溃。**
                # 语义、为什么不走 `REDECIDE`、为什么配 `HALT_INVALID_INPUT`，
                # 全部在模块级 `ENGINE_SIGNAL_SPECS` 那一条里，这里不复述。
                # ⚠️ **必须排在下面那个 `except Exception` 之前**，否则被它吃掉。
                _spec_ens = ENGINE_SIGNAL_SPECS[
                    "ExistingEnsembleRequiresRescueAudit"]
                _ens_diag = getattr(_ens_err, "diagnostics", None) or {}
                self._log(
                    f"  [自治] {act}{wins} 撞上**ensemble 身份不成立**："
                    f"{str(_ens_err)[:200]} ⟹ 出口 {_spec_ens.exit_}（"
                    "盘上的结论属于另一个系综，绕过去采下游无意义）。"
                    "原文件全部保留，交 rescue/provenance audit。"
                )
                history[-1]["routing_signal"] = _spec_ens.signal
                history[-1]["detail"] = str(_ens_err)[:400]
                history[-1]["exit"] = _spec_ens.exit_
                # 🔑 诊断必须落盘：这条终态的全部价值是告诉人**去审哪个文件**。
                # 同 `stage2_fk_refuted.json` 的先例 —— 只报"身份不成立"而不给
                # `state_file` / `window_index`，人接手时还得自己去翻盘面。
                try:
                    _atomic_write_json(
                        os.path.join(checkpoint_dir,
                                     "stage2_engine_halt.json"),
                        {
                            "exit": _spec_ens.exit_,
                            "signal": _spec_ens.signal,
                            "exception": type(_ens_err).__name__,
                            "requires_rescue_audit": True,
                            "raised_by": "autonomous_loop",
                            "action": act,
                            "windows": wins,
                            "unit_id": plan.get("unit_id"),
                            "iteration": it,
                            "message": str(_ens_err)[:2000],
                            "diagnostics": json.loads(
                                json.dumps(_ens_diag, default=str)),
                        },
                    )
                except Exception:  # noqa: BLE001 —— 落盘失败不改变终态
                    pass
                _finish("TERMINAL", _spec_ens.exit_, "loop",
                        f"{type(_ens_err).__name__}: {str(_ens_err)[:300]}", it)
                _write_history()
                break
            except Exception as exec_err:  # noqa: BLE001
                # 执行失败**不静默吞掉**：记进历史、退出，让上层看到真实异常。
                # 历史必须**先落盘再 raise** —— 否则决策轨迹正好在最需要它的
                # 时候丢掉（`raise` 会越过函数末尾那次写）。
                self._log(f"  [自治] 执行 {act} 失败：{exec_err!r}")
                history[-1]["execute_error"] = repr(exec_err)
                _finish("FAILED", None, "loop", repr(exec_err), it)
                _write_history()
                raise
        else:
            self._log(
                f"  [自治] 达到迭代上限 {max_iterations} 仍未收敛；保留全部进度后退出。"
            )
            # **不是终态**：没收敛就是没收敛，别让下游把"转够圈数"读成"跑完了"。
            _finish("ITERATION_CAP_NOT_CONVERGED", None, "loop",
                    f"达到迭代上限 {max_iterations} 仍未收敛", int(max_iterations))

        _write_history()
        # 🔑 [2026-09-14] **终态不是 DONE 时，交回去的往往是最后一次窗口子集跑。**
        # 下游 `_assert_stage_result_sane` 会（正确地）拒绝把部分和当 ΔG，但那条
        # 报错只说"这是子集"，说不出**控制器为什么停在这里** —— 真机看到的就是一条
        # 与根因无关的 traceback。把控制器自己的结论盖上去，让那道门连同原因一起报。
        # 🔑 [审计 #62b] 判据是 `exit`，**不是** `status`。`status` 只写
        # TERMINAL/FAILED/HALTED_NO_EXECUTOR/ITERATION_CAP_NOT_CONVERGED/RUNNING，
        # 从来不写 "DONE"（那是 `decide()` 的 `exit` 值）⟹ 原条件恒真，
        # 连干净收敛的结果也被盖上"控制器非正常退出"的结论。
        # 🔑🔑 [2026-09-15 用户拍板：**诊断照算照落盘，但不许拦**] 退出前**必跑一次
        # 全路径 ANALYZE**，不管是以什么终态退出的。
        #
        # 两个理由，都不是"为了好看"：
        #   ① **循环依赖。** 补帧准入的判据量是 `solver_n_frames_decorrelated`，
        #      它只存在于 stage 求解结果的 `window_overlap_diagnostics` 里；而
        #      `ANALYZE` 只在所有窗口都解决之后才会被选中。窗口解决不了 ⟹ 没有
        #      ANALYZE ⟹ 没有 stage 结果 ⟹ 判据量恒 `None` ⟹
        #      `marginal_gain_stalled([None,...])` 返回 `NOT_ENOUGH_POINTS` ⟹
        #      边际刹车**从来没判过一次**，只剩硬计数 4 块。
        #      真机三个 run 同一个死法，那行 `逐块判据量=[(…, None) ×4]` 就是它。
        #   ② **性能分析要用。** 逐窗 N_eff/g / 逐段 σ / overlap 全在这份结果里；
        #      停在 NO_FEASIBLE_ACTION 就一份都拿不到，等于把整跑的 GPU 白烧。
        #
        # ⚠️ 这**不放宽任何判据**：ANALYZE 是只读求解，产出的 `analysis_status`
        # 由求解器自己判（缺窗照样 `ANALYSIS_INCOMPLETE`，部分和照样被钉死）。
        # 它只保证"证据被算出来并落了盘"，不保证证据合格。
        # 🔑🔑 [2026-09-15] **但 ANALYZE 只有在"不会采样"时才准跑。**
        # `run_once` 是全窗口 `run_all_windows`，`_resume_override=True` 只是
        # "有合法缓存就复用" —— 缓存**不存在**（窗口从没采过）或**对不上当前布局**
        # 时，它会老老实实去采样，每窗一整个 `n_steps_per_window`。
        # 那正是控制器刚刚决定不要做的事：GLOBAL_BUDGET_EXHAUSTED / INVALID_INPUT /
        # 补帧次数耗尽这三个终态下，收尾会绕过那个停止决定重新烧 GPU，而且不复查
        # 任何一道预算闸（这条路径上根本没有闸）。
        # 判据用控制器自己的视图，不另立一套：
        #   · `missing_windows`  —— 布局里有、所有段都没有产物 ⟹ 必然采样；
        #   · `stale_layout_evidence` —— 有产物但 λ 对不上当前布局 ⟹ 必然重采。
        # 两者都空 ⟹ 每个窗口都有当前布局下的产物，这次调用是**纯重解**，
        # 也正是它想要的那份诊断。不空就不跑，并把原因说出来（静默跳过等于
        # 又制造一个"判据量恒 None"的哑坑）。
        if outcome.get("exit") not in ("DONE", "DONE_UNTRUSTED"):
            try:
                _fresh = _make_ctl().read()
            except Exception as _rd_err:  # noqa: BLE001 —— 读不到就别赌
                _fresh, _blockers = None, [f"read_failed:{_rd_err!r}"]
            else:
                _blockers = (
                    [f"missing_window_{int(i)}"
                     for i in (_fresh.get("missing_windows") or [])]
                    + [f"stale_layout_window_{int(i)}"
                       for i in (_fresh.get("stale_layout_evidence") or {})]
                )
            # 🔑🔑🔑 [2026-09-18] **ensemble 身份不成立时，这次收尾调用只会再炸一次。**
            # 上面那两个判据（缺产物 / 产物对不上当前布局）都可能是空的 ——
            # `ExistingEnsembleRequiresRescueAudit` 判的是**另一维**：产物在、
            # 布局也对，但它属于另一个采样身份/协议。`run_once` 会重新加载同一个
            # ensemble、原样再抛一次。异常会被下面吞掉（终态已经定了），
            # 于是净结果是白跑一次加载 + 一条与根因无关的误导日志。
            if outcome.get("exit") == ENGINE_SIGNAL_SPECS[
                    "ExistingEnsembleRequiresRescueAudit"].exit_:
                _blockers = list(_blockers) + [
                    "existing_ensemble_requires_rescue_audit"]
        else:
            _blockers = []
        if outcome.get("exit") not in ("DONE", "DONE_UNTRUSTED") and _blockers:
            self._log(
                "  [自治] 退出前的全路径 ANALYZE **跳过**：这些窗口在当前布局下没有"
                f"可复用的产物 {_blockers} ⟹ 跑它就是重新采样，而控制器刚刚以 "
                f"{outcome.get('exit')} 决定停手。诊断缺失是预期结果，不是失败。"
            )
            outcome["final_analyze_skipped"] = _blockers
            # 🔑🔑🔑 [S2-O，2026-09-18 真机] **跳过收尾 ANALYZE 不等于什么都不留。**
            #
            # 真机五个 run（`cmet_ligand2/rep1`+`rep3`、`brd4_ligand1/rep1`、
            # `cmet_ligand1/rep2`、`cyclod_ligand3/rep3`）全部走到这一条，结果是
            # **整跑零产出**：没有任何 stage 级产物落盘，人工接手时连"哪个窗口坏在哪"
            # 都要重新去翻各窗口的散文件。`cyclod_ligand3/rep3` 更极端 —— 16 轮里
            # 一次 `ANALYZE` 都没发过，所以连中间结果都没有。
            #
            # 上面那个跳过的决定**本身是对的**（跑 `run_once` 就是重新采样，会绕过
            # 控制器刚做的停止决定），不推翻。缺的只是：**跳过之后要留下一份
            # 不花 GPU 的诊断**。
            #
            # 用已有的 `comparison_manifest()` —— 它的 docstring 写明「纯聚合，不新算
            # 任何东西」，逐窗验收量 / ΔF±σ / 块账 / 动作序列全在里面，一步采样都不花。
            # 文件名 `controller_comparison_manifest.json` **刻意不以 `stage2_` 开头**
            # （见 `write_comparison_manifest` 的 [审计 #63]），不会被
            # `_read_stage_result()` 的兜底 glob 误当成 stage 结果。
            #
            # ⚠️ 这**不解决** `S2-A`：`solver_n_frames_decorrelated` 只存在于 stage
            # 求解结果里，而这里按定义跑不了求解。那条仍然开着（`AUDIT-S2-02`）。
            # （2026-09-24 更正：S2-A / AUDIT-S2-02 已于 09-23 作为「已被取代」（未修）
            # 移入 docs/archive/TODO_closed.md。）
            # ⚠️ 也**不阻止** `_assert_stage_result_sane` 抛错 —— 路径确实不完整，
            # 那道 fail-closed 是对的（缺窗口的和不是 ΔG），不许在这里放宽。
            try:
                _mf_path = _make_ctl().write_comparison_manifest()
                outcome["final_diagnostic_manifest"] = _mf_path
                self._log(
                    f"  [自治] 已落一份**零采样**的诊断清单：{os.path.basename(_mf_path)}"
                    "（逐窗验收量 / 块账 / 动作序列；纯聚合，不跑求解）。"
                )
            except Exception as _mf_err:  # noqa: BLE001 —— 诊断落盘失败不改终态
                outcome["final_diagnostic_manifest_error"] = repr(_mf_err)[:300]
                self._log(f"  [自治] 诊断清单落盘失败：{_mf_err!r}（不改终态）")
            _write_history()   # 上一次写盘在这个决定之前，不补写就看不见它
        elif outcome.get("exit") not in ("DONE", "DONE_UNTRUSTED"):
            try:
                self._log(
                    "  [自治] 退出前跑一次**全路径 ANALYZE**：把逐窗支撑/σ/overlap "
                    "算出来落盘（补帧准入的判据量只在这份结果里；不跑它，"
                    "边际刹车永远拿不到数据，性能分析也无从做起）。"
                )
                _final = run_once(
                    len(lam), list(lam), ranges,
                    _only_window_indices=None, _resume_override=True,
                )
                _merged = self._solve_merged_segments_if_any(
                    stage_dir, checkpoint_dir, ranges, lam, float(kt)
                )
                if _merged is not None:
                    _final = _merged
                if isinstance(_final, dict):
                    self._persist_inprogress_stage_result(checkpoint_dir, _final)
                    result = _final
            except Exception as _fin_err:  # noqa: BLE001 —— 收尾求解失败不改终态
                self._log(f"  [自治] 退出前 ANALYZE 失败：{_fin_err!r}（不改终态）")

        if isinstance(result, dict) and outcome.get("exit") not in (
                "DONE", "DONE_UNTRUSTED"):
            result["autonomous_outcome"] = dict(outcome)
        # 🔑 [审计 #6] 循环自己的结论**不搭结果这趟车**：`result` 可能是 None
        # （整跑只发过子集动作），那时下游仍然必须看得见"控制器停在哪、为什么"。
        self._stage2_autonomous_outcome = dict(outcome)
        # 双保险：万一将来有人给某个子集动作重新接上 `result`，这里兜住。
        if isinstance(result, dict) and (
                result.get("subset_partial_sum_not_delta_G")
                or result.get("stage_scope") == "window_subset_no_stage_verdict"):
            self._log(
                f"  [自治] 最后一次执行是窗口子集跑"
                f"（{result.get('window_subset_indices')}）⟹ 它是部分和、不是 ΔG，"
                "不作为 stage 结果返回；保留上游的全路径结果。"
            )
            result = None
        return result, lam, ranges

    def _rewindow_ledger(self, checkpoint_dir):
        """读 rewindow 台账（身份 → 条目）。读不到返回空 dict。"""
        path = os.path.join(checkpoint_dir, "stage2_rewindow_ledger.json")
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh) or {}
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _rewindow_entry_status(entry):
        """台账条目的状态。**老台账没有这个字段 ⟹ 视为 `SAMPLED`。**

        [CTL-04] `status` 是 2026-09-14 才加的。此前写下的条目全都是"采样已经
        成功返回之后"才落的盘，语义上就是 SAMPLED；不给它们兜底会把所有既有 run
        的子系综一次性判废（它们会被当成未核销的意图而跳过，父窗又被算成"没被
        取代"⟹ 直接 fail-closed 抛错）。
        """
        return str((entry or {}).get("status") or "SAMPLED")

    def _reconcile_rewindow_intents(self, checkpoint_dir):
        """[CTL-04] 恢复时按**盘上产物**核销未完成的 `SAMPLING_INTENT` 条目。

        采样是 rewindow 这条链上唯一烧 GPU 的一步。进程若死在采样中途（或采完、
        还没来得及把状态推到 SAMPLED），台账里留下的就是一条 `SAMPLING_INTENT`。
        光看台账分不出这两种情况，只有盘上产物能作证：

          · 子窗目录里有 `dual_window_<local>_vdw_convergence.json`
            ⟹ 这次意图其实**采出来了**，只是状态没写完 ⟹ 推进到 `SAMPLED`；
          · 一个产物都没有 ⟹ 这次意图**没兑现** ⟹ `ABANDONED_NO_PRODUCT`，
            求解不得采信它（否则父窗被当成"已被取代"而其实没有 ⟹ 截断的 ΔG）。

        ⚠️ **不删目录。** 本仓库规矩：不原地删实验产物。半截产物留着人工看，
        也留着下次同 identity 重建时被 `_resume_override=True` 接上。
        """
        path = os.path.join(checkpoint_dir, "stage2_rewindow_ledger.json")
        ledger = self._rewindow_ledger(checkpoint_dir)
        changed = []
        for ident, entry in ledger.items():
            if not isinstance(entry, dict):
                continue
            if self._rewindow_entry_status(entry) != "SAMPLING_INTENT":
                continue
            out_dir = entry.get("output_dir") or ""
            n_children = len(entry.get("child_ranges") or [])
            produced = [
                li for li in range(n_children)
                if os.path.isfile(os.path.join(
                    out_dir, f"dual_window_{li}_vdw_convergence.json"))
            ]
            entry["status"] = "SAMPLED" if produced else "ABANDONED_NO_PRODUCT"
            changed.append((ident, entry["status"], produced, n_children, out_dir))
        for ident, st, produced, n_children, out_dir in changed:
            if st == "SAMPLED":
                self._log(
                    f"  [自治] rewindow 意图核销：{ident} 盘上有 "
                    f"{len(produced)}/{n_children} 个子窗产物 ⟹ 判为 SAMPLED"
                    f"（上一跑采完了，只是没来得及改状态）。"
                )
            else:
                self._log(
                    f"  [自治] rewindow 意图核销：{ident} 盘上**零产物** ⟹ 判为 "
                    f"ABANDONED_NO_PRODUCT，合并求解不采信它（父窗因此仍算未被"
                    f"取代）。目录保留不删：{out_dir}"
                )
        if changed:
            try:
                _atomic_write_json(path, ledger)
            except Exception as err:  # noqa: BLE001
                self._log(f"  [自治] rewindow 意图核销落盘失败：{err!r}（不致命）")
        return ledger

    def _solve_with_rewindow_children(
        self, *, stage_dir, checkpoint_dir, ranges, lam, kt,
    ):
        """**一次完整覆盖**的合并求解：所有采样段 + 所有有效 rewindow 子系综。

        ⚠️ [2026-09-14] 先前这里只加载基准段 `vanishing` 和**当前这一组**子窗，
        于是：
          · 已有的数字段（`vanishing_2` …）整段丢掉；
          · 给**第二个**父窗建 rewindow 时，**第一个**父窗的子窗也一起丢，
            而被它取代的原始父窗反而重新进了结果 —— 而台账仍然声称那个父窗
            "已被取代"。
        正解是**从台账整体重建覆盖**，不是拿"当前父窗"增量拼。

        求解器索引偏移取自台账里**建窗时就固定下来**的 `solver_index_base`
        （不同 identity 不同基数），所以两组子窗不会串号；调度身份仍是 `unit_id`。
        """

        _ranges = [tuple(int(i) for i in r) for r in ranges]
        ledger = self._rewindow_ledger(checkpoint_dir)
        # 🔑🔑 [CTL-04 / 2026-09-14] **只有 `SAMPLED` 的条目才算数。**
        # 台账里现在还会出现两种"不算数"的条目：还没核销的 `SAMPLING_INTENT`
        # （上一跑死在采样里）和核销为空的 `ABANDONED_NO_PRODUCT`。
        # 它们都**不能**进 `replaced`：`replaced` 的语义是"这个父窗已经被子系综
        # 取代、不必再从采样段里找它"。把一个其实没采出来的条目算进 `replaced`，
        # 下面那条覆盖完整性 fail-closed 就会被骗过去，直接产出**截断的 ΔG**
        # （父窗既没被子窗覆盖、也被从采样段里排除掉了）。
        entries = []
        for _e in ledger.values():
            if not isinstance(_e, dict):
                continue
            _st = self._rewindow_entry_status(_e)
            if _st == "SAMPLED":
                entries.append(_e)
            else:
                self._log(
                    f"  [自治] rewindow 条目 {_e.get('identity')!r} 状态 {_st} "
                    f"⟹ 不进合并求解，父窗 {_e.get('parent_window')} 仍按"
                    f"「未被取代」处理（覆盖完整性照常 fail-closed）。"
                )
        replaced = sorted({int(e["parent_window"]) for e in entries
                           if e.get("parent_window") is not None})

        # ---- 所有采样段（含基准段），逐段显式声明缺哪些窗口 ----
        dirs = [(stage_dir, checkpoint_dir)]
        _segs = []
        for d in glob.glob(stage_dir.rstrip(os.sep) + "_*"):
            n = segment_index_of_dir(d, stage_dir)
            # 空壳段（只有目录、没有任何 convergence 产物）不是采样段：
            # 空转循环每轮建一个，真机留下过 39 个。
            # 🔑 [审计 #2] 段号为 None ⟹ 根本不是采样段（例如 immutable rewindow
            # 的 `<stage>_rewindow_<12hex>` 子系综目录）。先前按
            # `rsplit("_", 1)[-1].isdigit()` 判，那个 12 位十六进制有 ≈0.34% 概率
            # 全是数字 ⟹ 子系综目录被当采样段合并，**子窗的局部下标 0/1 被当成
            # 物理窗口 0/1**，覆盖度检查照样通过 ⟹ 静默产出错误 ΔG。
            if (n is not None and n > 1 and os.path.isdir(d)
                    and glob.glob(os.path.join(d, "dual_window_*_vdw_convergence.json"))):
                _segs.append((n, d))
        # 🔑 [审计 #3] 按**段号数值**排序，不是字符串序 —— `sorted(glob(...))` 会
        # 把 `vanishing_10` 排在 `vanishing_2` 前面（真机见过 39 个段目录）。
        # ΔG 本身不会因此拼错（`solve_stage_integrated` 内部按 lambda_indices
        # 重排），但元数据捐赠段（`base = dict(parts[0])`）会选错，且枚举下标
        # `_segment_index` 写进 `sampling_source_id` ⟹ 归因表完全对不上号。
        # 基准段是 dirs[0]，天然最前。
        for n, d in sorted(_segs):
            dirs.append((d, os.path.join(checkpoint_dir, f"segment_{n}")))
        excl = {}
        present = set()
        for d, _ck in dirs:
            have = {
                i for i in range(len(_ranges))
                if os.path.isfile(os.path.join(
                    d, f"dual_window_{i}_vdw_convergence.json"))
            }
            present |= (have - set(replaced))
            miss = sorted((set(range(len(_ranges))) - have) | set(replaced))
            if miss:
                excl[d] = miss
        outputs = self._load_ibs_window_outputs_merged(
            dirs, _ranges, [0.0] * len(lam), list(lam),
            excluded_local_windows=excl or None,
            window_label_prefix="original_window",
        )

        # ---- 所有**有效** rewindow 身份的子系综 ----
        for e in sorted(entries, key=lambda x: int(x.get("solver_index_base") or 0)):
            _od, _ck = e.get("output_dir"), e.get("checkpoint_dir")
            _children = [list(c) for c in (e.get("child_ranges") or [])]
            if not _od or not _ck or not _children:
                raise RuntimeError(
                    f"rewindow 台账条目 {e.get('identity')!r} 不完整 ⟹ "
                    "无法重建完整覆盖。fail-closed。"
                )
            outputs += self._load_ibs_window_outputs_from_dir(
                _od, _children, [0.0] * len(lam), list(lam),
                checkpoint_dir=_ck,
                window_index_offset=int(e["solver_index_base"]),
                window_label_prefix=f"rewindow_{e.get('identity')}",
                current_sampling_score_sha256=self.sampling_score_sha256,
            )

        # ---- 覆盖完整性：每个物理窗口要么在某个段里，要么被子系综取代 ----
        _uncovered = sorted(set(range(len(_ranges))) - present - set(replaced))
        if _uncovered:
            raise RuntimeError(
                f"窗口 {_uncovered} 既不在任何采样段里、也没有被 rewindow 取代 ⟹ "
                "合并会产出截断的 ΔG。fail-closed。"
            )
        # 🔑 [2026-09-20] 走统一入口：判据阈值 / σ 口径 / 诊断填充。此前是
        # `from ibs_engine import solve_stage_integrated as _solve` 的裸调，
        # 三样全漏（换名导入还让按函数名做的契约检查搜不到它）。
        return self._solve_stage_with_config_gates(
            window_outputs=outputs, kt=float(kt), stage_name="vanishing",
        )

    def _topup_rewindow_child(
        self, run_once, *, unit, view, lam, ranges,
        stage_dir: str, checkpoint_dir: str, base_unit: int, kt: float,
    ):
        """给**一个**子窗续跑一个预算块，然后立刻重解并落盘。

        [裁决 1] 执行器按 `unit_id` 续跑**该子窗自己的 checkpoint**。子窗的局部
        下标 0/1 与父窗索引同名不同义，所以这里必须用单元自带的目录 + 局部下标，
        绝不回落到基准 stage 目录。
        """
        children = [tuple(int(x) for x in c) for c in (unit.get("all_child_ranges") or [])]
        li = int(unit["local_index"])
        out_dir, ck_dir = unit.get("output_dir"), unit.get("checkpoint_dir")
        if not children or not out_dir or not ck_dir:
            raise RuntimeError(
                f"采样单元 {unit.get('unit_id')!r} 的台账不完整"
                f"（child_ranges/目录缺失）⟹ 无法续跑。fail-closed。"
            )
        # 🔑 **未知不是零。** 先前 `or 0` 把"读不到已采步数"当成 0，目标就成了
        # 一个 base_unit —— 而这个子窗可能已经采了好几块，于是**少跑一整块**
        # （resume 侧按"已有 N 步、续到 M 步"算，M 偏小就直接不跑）。
        # 读不到就是账不完整，fail-closed：不猜一个目标出来。
        _u_done = unit.get("production_steps")
        if _u_done is None:
            # 🔑🔑 [2026-09-17] **「还没有产物」和「有产物却读不到步数」不是一回事，
            # 先前一律 fail-closed ⟹ 一个可恢复的中断被变成了不可恢复的死局。**
            #
            # 链条（全部有源码依据，不是推测）：
            #   1. rewindow 采样中途被 kill ⟹ 台账留 `SAMPLING_INTENT`；
            #   2. `_reconcile_rewindow_intents` 用 `"SAMPLED" if produced else ...`
            #      核销 —— `produced` 是**任一**子窗有 convergence 就非空 ⟹
            #      「2 个子窗只完成了 1 个」被整条判成 `SAMPLED`；
            #   3. 于是父窗进 `parents_done` ⟹ `_replaced_parents` 把它移出 earliest
            #      排序、`_is_routable_candidate` 对它返 False —— 父窗再也修不了；
            #   4. 没完成的那个子窗 `has_convergence=False` ⟹
            #      `needs_frames=True` ⟹ 分支 1c 路由 `RUN_PRODUCTION`，
            #      它的理由文本第一条就是「**还没有生产产物**」—— 决策层明确
            #      预期并处理这个状态；
            #   5. 而这里对同一个状态 `raise`，被循环末尾的
            #      `except Exception as exec_err: … raise` 原样抛出 ⟹ **炸穿流水线**。
            #   6. 盘面是确定性的 ⟹ 重跑逐字复现，人工不介入就出不来。
            #
            # 「未知不是零」这条规矩在这里仍然成立，只是**未知有两种**：
            #   · 有 convergence 产物、却读不到步数 ⟹ 账确实不完整，保持 fail-closed；
            #   · **一个产物都没有** ⟹ 这不是"读不到"，这是"它一步都还没跑过"，
            #     目标就是它的第一块。猜 0 在这里不是猜，是盘面的事实。
            if unit.get("has_convergence"):
                raise RuntimeError(
                    f"采样单元 {unit.get('unit_id')!r} 有生产产物却读不到已采步数 ⟹ "
                    "账不完整，无法算出续跑目标（未知不是零，猜 0 会少跑一整块）。"
                    "fail-closed。"
                )
            self._log(
                f"  [自治] 子窗 {unit.get('unit_id')!r} 还没有任何生产产物"
                "（上一跑的 rewindow 采样中途被打断）⟹ 这是它的**第一块**，"
                "目标 = 0 + 一个预算块。"
            )
            _u_done = 0
        target = int(_u_done) + int(base_unit)
        self._log(
            f"  [自治] 续跑子窗 {unit['unit_id']}（局部下标 {li}，λ 区间 "
            f"{unit.get('range')}）：生产步数 {unit.get('production_steps')} → {target}，"
            f"落在 {os.path.basename(out_dir)}。"
        )
        run_once(
            len(lam), list(lam), [list(c) for c in children],
            _authoritative_window_ranges=True,
            _only_window_indices=[li],
            _production_step_overrides={li: target},
            _output_dir_override=out_dir,
            _checkpoint_dir_override=ck_dir,
            _resume_override=True,
            _stage_name="vanishing_rescue",
            _allow_partial_rescue=True,
        )
        merged = self._solve_with_rewindow_children(
            stage_dir=stage_dir, checkpoint_dir=checkpoint_dir,
            ranges=ranges, lam=lam, kt=float(kt),
        )
        self._record_rewindow_block(
            checkpoint_dir, str(unit.get("identity")), int(base_unit), merged)
        self._persist_inprogress_stage_result(checkpoint_dir, merged)
        return merged

    def _record_noop_action(self, checkpoint_dir, action, windows, view, *, reason,
                            unit_id=None):
        """记下「这个动作在**当前盘面**对这些窗口什么也没做」。

        执行器**知道**自己没做事（日志里明写"重标定未产生新段"），控制器却无从
        得知 —— 真机两次都是同一个动作连发 4 次、盘面一字节没变，靠停滞保护退出，
        而退出前**没有**去试那个真正对症的动作。这条账就是把那个信息交回去。

        指纹由 `abfe_preoptimizer.action_noop_fingerprint()` 算（两侧同一份实现），
        只取加帧/换段就会变的量 ⟹ 补过一块帧之后记录自动失效、动作重新可选。
        """
        import abfe_preoptimizer as _pre_noop

        # 🔑 [审计 #62c] 没有记账对象就**不写盘**：原来空 `windows` + 无 `unit_id`
        # 时空循环照样落盘，写出一份零新条目的文件（文件不存在时还凭空造个 `{}`），
        # 而调用方只看得到"记账成功"。
        if not windows and not unit_id:
            self._log(
                f"  [自治] 动作 {action} 的 no-op 记账没有对象"
                f"（windows 与 unit_id 都为空，reason={reason}）⟹ 不记。"
            )
            return

        path = os.path.join(checkpoint_dir, "stage2_noop_actions.json")
        led = {}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    led = json.load(fh) or {}
            except Exception:  # noqa: BLE001
                led = {}
        by_idx = {int(w["window_idx"]): w for w in (view.get("windows") or [])}
        if unit_id:
            # 子窗的 no-op 只记在**它自己**头上：同父窗的另一个子窗照常可补。
            _fp_unit = _pre_noop.action_noop_fingerprint(
                next((u for u in (view.get("sampling_units") or [])
                      if str(u.get("unit_id")) == str(unit_id)), None),
                view.get("path_version"))
            if _fp_unit is not None:      # None = 没有可比身份，不落账（同下）
                led[f"{action}:unit:{unit_id}"] = {
                    "action": action, "unit_id": str(unit_id), "reason": reason,
                    "fingerprint": _fp_unit,
                }
            # 🔑🔑 [契约 A / 审计 #9] **不 return：父窗那条普通 key 也要写。**
            # 先前这里提前 return ⟹ 带 `unit_id` 的那一轮**连普通 key 都不写**，
            # 而控制器侧 `_is_noop` 只查 `f"{action}:{idx}"` ——
            # 一侧写的 unit key 全仓无人读，另一侧读的普通 key 无人写，
            # 子窗动作的 no-op 记账等于整条链断开。
            # 带 `unit_id` 的动作 `windows` 就是 `[parent_window]`，所以下面那个
            # 循环写的正是父窗那条。两条指纹各算各的，互不污染。
        for w in (windows or []):
            # 🔑 [2026-09-15] 指纹为 None = 这个盘面没有可比身份（生产步数读不到）
            # ⟹ **不落账**。落了也永远失效不了（`?` == `?`），等于给这个窗口
            # 判了无期 —— 真机 win4 就是被一条这样的记录锁死的。
            _fp = _pre_noop.action_noop_fingerprint(
                by_idx.get(int(w)), view.get("path_version"))
            if _fp is None:
                self._log(
                    f"  [自治] 动作 {action}[{int(w)}] 的盘面没有可比身份"
                    "（生产步数读不到）⟹ **不记** no-op："
                    "这样的记录无法失效，会把该窗口永久钉死。"
                )
                continue
            led[f"{action}:{int(w)}"] = {
                "action": action,
                "window_idx": int(w),
                "reason": reason,
                "fingerprint": _fp,
            }
        try:
            _atomic_write_json(path, led)
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] no-op 记账落盘失败：{err!r}（不致命）")

    def _record_rewindow_block(self, checkpoint_dir, identity, steps, merged):
        """往 rewindow 台账里追加一个采样块的记账（**按身份分开记**）。"""
        path = os.path.join(checkpoint_dir, "stage2_rewindow_ledger.json")
        ledger = {}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    ledger = json.load(fh) or {}
            except Exception:  # noqa: BLE001
                ledger = {}
        entry = ledger.get(identity)
        if not isinstance(entry, dict):
            return
        entry.setdefault("blocks", []).append({
            "steps_per_child": int(steps),
            "solver_error": (merged or {}).get("error"),
            "analysis_status": (merged or {}).get("analysis_status"),
            "skipped_windows": (merged or {}).get("skipped_windows"),
        })
        try:
            _atomic_write_json(path, ledger)
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] rewindow 台账落盘失败：{err!r}（不致命）")

    def _persist_inprogress_stage_result(self, checkpoint_dir, result):
        """把中间 stage 结果落盘，下一轮 `decide()` 才看得见新证据。

        文件名刻意**不是** `stage2_vanishing.json`（那是 stage 缓存完成标记）。

        🔑 [CTL-01] **必须盖上当前路径版本。** 控制器按 `path_version` 隔离
        "另一条布局的结论"；不盖版本号它就只能放行，隔离形同虚设。
        """
        if not isinstance(result, dict):
            return
        try:
            import lambda_path_versions as _lpv_pv
            payload = json.loads(json.dumps(result, default=str))
            _cur = _lpv_pv.load_current(checkpoint_dir) or {}
            if _cur.get("version") is not None:
                payload["path_version"] = int(_cur["version"])
            _atomic_write_json(
                os.path.join(
                    checkpoint_dir, "stage2_vanishing_autonomous_inprogress.json"),
                payload,
            )
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] 中间 stage 结果落盘失败：{err!r}")

    def _immutable_rewindow_step(
        self, run_once, *, view, window_idx: int, lam, ranges,
        stage_dir: str, checkpoint_dir: str, base_unit: int, kt: float,
    ):
        """**有界的** immutable rewindow：一次只修一个窗口、只采一个预算块。

        [2026-09-14 裁决] 9b 的插 λ / 拆末窗**不等同于** immutable rewindow ——
        它们修不了固定 λ 表下的中间窗。这个动作在**不动 λ 表**的前提下，为被归因的
        那一个窗口建立可完整覆盖其原区间的重叠子系综。

        与已退役的 bridge rescue 的区别（**不许把它搬回来**）：
          · bridge：一次性给**所有**失败窗口批量建系综 → 一次重解 → 直接撞门；
          · 本动作：**一个**窗口、**一个**块，采完立刻
            读盘 → 求解 → 读回求解器的帧数与跳窗 → 回到 `decide()`。
            子窗若只有 11/20，下一轮可以给**同一个系综**补帧；支撑仍恶化，
            再由 `decide()` 重新判跨度。

        原生产数据一个字节不改：子系综写在独立的 `<stage>_rewindow_<identity>/`。
        `identity` 锁住路径版本 + 父窗口 + 子区间，段名后缀不是纯数字 ⟹
        控制器的段发现（`_segment_stage_names`，要求 `suf.isdigit()`）与
        `_solve_merged_segments_if_any` 都不会把它误当成采样段。
        """
        import hashlib as _hl

        parent = tuple(int(x) for x in ranges[int(window_idx)])
        children = [
            tuple(int(x) for x in r)
            for r in self._build_vanishing_rescue_ranges([int(window_idx)], ranges)
        ]

        # ---- 覆盖完整性：fail-closed，绝不采一个覆盖不全的子系综 ----
        if len(children) < 2:
            raise RuntimeError(
                f"窗口 {window_idx} 区间 {parent} 只有 {parent[1] - parent[0]} 个态，"
                "拆不出两个各自 ≥2 态的重叠子系综 ⟹ rewindow 不适用。fail-closed。"
            )
        covered = set()
        for a, b in children:
            covered |= set(range(a, b))
        if covered != set(range(parent[0], parent[1])):
            raise RuntimeError(
                f"子系综 {children} 没有完整覆盖父窗口 {parent}（覆盖 {sorted(covered)}）"
                "⟹ 会产出截断的 ΔG。fail-closed。"
            )
        for (a1, b1), (a2, _b2) in zip(children, children[1:]):
            if a2 >= b1:
                raise RuntimeError(
                    f"相邻子系综 {(a1, b1)} / {(a2, _b2)} 没有共享 λ 节点 ⟹ "
                    "自由能链在接缝上断开。fail-closed。"
                )

        # ---- 身份锁定：路径版本 + 父窗口 + 子区间 + λ 表 ----
        import lambda_path_versions as _lpv_id
        _pv = int(((_lpv_id.load_current(checkpoint_dir) or {}).get("version")) or 0)
        identity = _hl.sha256(json.dumps({
            "path_version": _pv,
            "parent_window": int(window_idx),
            "parent_range": list(parent),
            "child_ranges": [list(c) for c in children],
            "lambdas_vdw": [round(float(x), 9) for x in lam],
        }, sort_keys=True).encode("utf-8")).hexdigest()[:12]

        out_dir = f"{stage_dir.rstrip(os.sep)}_rewindow_{identity}"
        ck_dir = os.path.join(checkpoint_dir, f"rewindow_{identity}")

        # ⚠️ 独立端点段那条 fail-closed 必须保留：用完整 IBS 窗口集重解会把
        # 「IBS 段 + 独立固定-λ 端点段」的结果静默替换成旧的纯 IBS 架构。
        _prev = {}
        for _f in sorted(glob.glob(os.path.join(checkpoint_dir, "stage2_*.json"))):
            try:
                with open(_f, encoding="utf-8") as _fh:
                    _cand = json.load(_fh)
                if isinstance(_cand, dict) and _cand.get("stage") == "vanishing":
                    _prev = _cand
                    break
            except Exception:  # noqa: BLE001
                continue
        if isinstance(_prev, dict) and _prev.get(
                "independent_endpoint_diagnostics") is not None:
            raise RuntimeError(
                "本次 vanishing 使用了独立端点段，而 rewindow 的合并求解会用完整 "
                "IBS 窗口集覆盖它 ⟹ 等于静默退回旧的纯 IBS 架构。拒绝继续。"
            )

        self._log(
            f"  [自治] IMMUTABLE_REWINDOW：窗口 {window_idx} 区间 {parent} ⟹ "
            f"重叠子系综 {children}（λ 表不变），身份 {identity}，"
            f"本轮只采 {base_unit} 步/子系综，采完立刻重解并回到 decide()。"
        )
        # ---- 台账：不同 f_k 的采样段分开记账 ----
        ledger_path = os.path.join(checkpoint_dir, "stage2_rewindow_ledger.json")  # noqa: E501
        ledger = {}
        if os.path.isfile(ledger_path):
            try:
                with open(ledger_path, encoding="utf-8") as fh:
                    ledger = json.load(fh) or {}
            except Exception:  # noqa: BLE001
                ledger = {}
        # 🔑 [2026-09-14] **求解器索引基数建窗时就钉死、写进台账。**
        # 先前所有 identity 的子窗都复用 `10000/10001` ⟹ 两组子窗串号，
        # solver 的跳窗记录会被误分配给另一组。基数按台账里已有条目数递增，
        # 一旦写入就不再变（条目顺序变化也不影响）。
        _base = 10_000 + 100 * len([v for v in ledger.values() if isinstance(v, dict)])
        entry = ledger.setdefault(identity, {
            "identity": identity,
            "path_version": _pv,
            "solver_index_base": int(_base),
            "parent_window": int(window_idx),
            "parent_range": list(parent),
            "child_ranges": [list(c) for c in children],
            "output_dir": out_dir,
            "checkpoint_dir": ck_dir,
            # 子系综各自预热、各自锁一份 f_k ⟹ 与基准段**不是同一份**，
            # 残差/支撑度证据必须分开记，不能混进基准段的账。
            "f_k_scope": "own_frozen_f_k_per_child_ensemble",
            "blocks": [],
        })
        # 🔑🔑 [CTL-04 / 2026-09-14] **意图必须先于采样落盘。**
        # 先前顺序是「采样 → 写台账 → 求解」。采样是这条链上**唯一**烧 GPU 的一步，
        # 而它一旦被打断（崩溃 / 被 kill / 节点掉线），台账里连这个 identity 都不
        # 存在 ⟹ 控制器只读台账，看不见盘上那个已经烧过 GPU 的子系综目录，
        # 下一跑会用**同一个 identity** 重新建、重新采一遍，白烧一次。
        # 现在先写 `SAMPLING_INTENT`：进程死在哪一步，盘上都留着"我打算采这个"的
        # 凭据，恢复时由 `_reconcile_rewindow_intents()` 按**盘上产物**核销。
        # ⚠️ 无条件覆盖 status（哪怕条目已存在）：这一次确实又要进采样，
        # 中途死掉就该按这一次的产物重新核销，不能顶着上一次的 SAMPLED 过去。
        # ⚠️ 台账也仍然**必须在求解之前**落盘：`_solve_with_rewindow_children`
        # 从台账整体重建覆盖，写晚了这一次求解就看不到新子窗，而被取代的父窗
        # 反而会混进结果。block 的记账在求解之后补。
        entry["status"] = "SAMPLING_INTENT"
        ledger[identity] = entry
        try:
            _atomic_write_json(ledger_path, ledger)
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] rewindow 台账落盘失败：{err!r}（不致命）")

        result = run_once(
            len(lam), list(lam), [list(c) for c in children],
            _authoritative_window_ranges=True,
            _production_step_overrides={i: int(base_unit) for i in range(len(children))},
            _output_dir_override=out_dir,
            _checkpoint_dir_override=ck_dir,
            _resume_override=True,
            _stage_name="vanishing_rescue",     # 已有的"部分覆盖"采样标签
            _allow_partial_rescue=True,
        )

        # 采样正常返回 ⟹ 意图兑现，推进到 SAMPLED。**只有 SAMPLED 的条目**才会被
        # `_solve_with_rewindow_children` 采信（也才算"取代了父窗"），所以这一步
        # 必须在合并求解之前完成，否则这次求解会把刚采的子窗漏掉、还把父窗当成
        # 未取代 —— 那是另一种截断。
        entry["status"] = "SAMPLED"
        try:
            _atomic_write_json(ledger_path, ledger)
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] rewindow 台账落盘失败：{err!r}（不致命）")

        merged = self._solve_with_rewindow_children(
            stage_dir=stage_dir, checkpoint_dir=checkpoint_dir,
            ranges=ranges, lam=lam, kt=float(kt),
        )
        entry["blocks"].append({
            "steps_per_child": int(base_unit),
            "solver_error": merged.get("error"),
            "analysis_status": merged.get("analysis_status"),
            "skipped_windows": merged.get("skipped_windows"),
        })
        try:
            _atomic_write_json(ledger_path, ledger)
        except Exception as err:  # noqa: BLE001
            self._log(f"  [自治] rewindow 台账落盘失败：{err!r}（不致命）")

        # 🔑🔑 [审计 #27] **走统一入口，别自己写。** 这里少盖一个 `path_version`，
        # 控制器的 `stage_result_path_version_verified` 就恒为 False ⟹ 分支 0a 的
        # `DONE` 与 `_evidence_status` 的 `CONVERGED` 结构上不可达 —— 而 rewindow
        # 产出的 merged 恰恰是最可能够格判 DONE 的那一份。
        # 对照组 `_topup_rewindow_child` 走的就是这个入口，只有这一处漏了。
        self._persist_inprogress_stage_result(checkpoint_dir, merged)
        return merged if isinstance(merged, dict) else result

    def _solve_merged_segments_if_any(
        self, stage_dir: str, checkpoint_dir: str, window_ranges, lambdas_vdw, kt: float
    ):
        """盘上有多个采样段就**按窗口合并**求解；只有基准段则返回 None 走原路径。

        合并语义与旧 rescue 路径一致：段是"相加"不是"取代" —— 采纳新段等于把旧段
        的帧全扔掉（实测 w1/w2/w3 里 2/3 到 4/5 的 ESS）。交叉能量在最终帧集上由
        `multi_segment_analysis` 自洽塌缩。

        **数值**失败降级回单段并明确标记，绝不伪装成合并成功；输入错误
        （能量错位 / 身份不一致 / 账本损坏）是 `MultiSegmentInputError`，
        不在这里捕获，继续 fail-closed。
        """
        dirs = [(stage_dir, checkpoint_dir)]
        _segs = []
        for d in glob.glob(stage_dir.rstrip(os.sep) + "_*"):
            n = segment_index_of_dir(d, stage_dir)
            # 空壳段（只有目录、没有任何 convergence 产物）不是采样段：
            # 空转循环每轮建一个，真机留下过 39 个。
            # 🔑 [审计 #2] 段号为 None ⟹ 根本不是采样段（例如 immutable rewindow
            # 的 `<stage>_rewindow_<12hex>` 子系综目录）。先前按
            # `rsplit("_", 1)[-1].isdigit()` 判，那个 12 位十六进制有 ≈0.34% 概率
            # 全是数字 ⟹ 子系综目录被当采样段合并，**子窗的局部下标 0/1 被当成
            # 物理窗口 0/1**，覆盖度检查照样通过 ⟹ 静默产出错误 ΔG。
            if (n is not None and n > 1 and os.path.isdir(d)
                    and glob.glob(os.path.join(d, "dual_window_*_vdw_convergence.json"))):
                _segs.append((n, d))
        # 🔑 [审计 #3] 按**段号数值**排序，不是字符串序 —— `sorted(glob(...))` 会
        # 把 `vanishing_10` 排在 `vanishing_2` 前面（真机见过 39 个段目录）。
        # ΔG 本身不会因此拼错（`solve_stage_integrated` 内部按 lambda_indices
        # 重排），但元数据捐赠段（`base = dict(parts[0])`）会选错，且枚举下标
        # `_segment_index` 写进 `sampling_source_id` ⟹ 归因表完全对不上号。
        # 基准段是 dirs[0]，天然最前。
        for n, d in sorted(_segs):
            dirs.append((d, os.path.join(checkpoint_dir, f"segment_{n}")))
        if len(dirs) < 2:
            return None

        import multi_segment_analysis as _msa

        ranges = [(int(a), int(b)) for a, b in window_ranges]
        # 🔑 **部分段是常态。** 修复动作限定窗口（`only_windows`）之后，段 N 里
        # 只有被修的那几个窗口。所以按段**显式**声明缺哪些窗口 —— loader 明确要求
        # 「必须显式传入 excluded_local_windows，而不是让文件缺失来隐式决定覆盖
        # 范围」。不这么做，第一个部分段就会把整个 ANALYZE 炸掉
        # （IBSIncompleteStageCoverageError）。
        excl, present = {}, set()
        for d, _ck in dirs:
            have = {
                i for i in range(len(ranges))
                if os.path.isfile(os.path.join(
                    d, f"dual_window_{i}_vdw_convergence.json"))
            }
            present |= have
            miss = set(range(len(ranges))) - have
            if miss:
                excl[d] = sorted(miss)
        # ⚠️ 按段放宽了，**全体的覆盖度不许放宽**：缺首/末窗只会让链在更窄的 λ
        # 区间上闭合、产出截断的 ΔG 却仍报 converged=True。所以这里必须自己把
        # 那个不变量补回来 —— 每个期望窗口至少被**某一个**段覆盖。
        missing_everywhere = sorted(set(range(len(ranges))) - present)
        if missing_everywhere:
            self._log(
                f"  [自治] 窗口 {missing_everywhere} 在**所有**采样段里都缺 ⟹ "
                "合并会产出截断的 ΔG，拒绝合并，走单段路径。"
            )
            return None
        if excl:
            self._log(
                f"  [自治] 多段合并：逐段缺窗 "
                + "; ".join(f"{os.path.basename(d)}缺{w}" for d, w in excl.items())
                + "（已显式声明，非文件缺失隐式决定）。"
            )
        try:
            outputs = self._load_ibs_window_outputs_merged(
                dirs, ranges, [0.0] * len(lambdas_vdw), list(lambdas_vdw),
                excluded_local_windows=excl or None,
                window_label_prefix="merged_window",
            )
            # 🔑🔑 [2026-09-20] **09-19 cyclod 那三条 `merged_segments` 腿的出处。**
            # 此前是裸调：六个判据阈值没传（吃函数默认）、`inflate_sigma_from_split_half`
            # 吃函数默认 False（σ 下界照算照落盘、就是不采用）、后面也没人填
            # `diagnostics`（于是落盘的 stage 结果里逐窗 σ/g/overlap/split-half 全空，
            # 质量门拿不到证据只能空过）。统一入口把三样一起补上。
            merged = self._solve_stage_with_config_gates(
                window_outputs=outputs, kt=float(kt), stage_name="vanishing",
            )
            if merged.get("error"):
                raise _msa.MultiSegmentSolveError(
                    f"合并求解返回 error={merged['error']}"
                )
        except _msa.MultiSegmentSolveError as err:
            self._log(
                f"  [自治] 多段合并求解失败（{err}）⟹ 降级回**单段**结果，"
                "明确标记，不按最小 σ 挑段、不把各段 ΔG 相加。"
            )
            return None
        merged["analysis_mode"] = "merged_segments"
        merged["segment_dirs"] = [d for d, _ in dirs]
        self._log(
            f"  [自治] {len(dirs)} 段**合并**求解："
            f"ΔG={merged.get('total_delta_G', float('nan')):.4f} ± "
            f"{merged.get('total_error', float('nan')):.4f} kJ/mol，"
            f"analysis_status={merged.get('analysis_status')}，"
            f"完整路径={merged.get('path_is_complete')}。"
        )
        return merged

    # ⚠️ [2026-09-12] `_latest_segment_dirs`（"源段 = 段号最大的段"）**已删除**。
    # 不是"没人调所以清理掉"，是它被 `abfe_preoptimizer.segment_dirs_for_evidence`
    # **取代**了：真机实证「段号最大的段」可能根本没有目标窗口的帧
    # （`vanishing_2` 是 win0-3 的部分段，拿它去重解 win4 的 f_k 既炸 loader
    # 又逻辑不通），正确语义是「**有这个窗口数据的**最新段」。
    # 留着它等于把一个已修的崩溃摆在下一个人手边。要历史见 git HEAD~。

    def _legalize_tail_window(
        self, lam, ranges, *, failed_range, pilot, checkpoint_dir,
        min_states_per_window, max_states_per_window,
        first_untrusted, partition_criterion: str = "arclength",
        last_window_max_states: Optional[int] = None,
    ):
        """把末窗弄回**执行层**合法（每个窗口态数 ∈ [lo, hi]）。返回 (lam, ranges)。

        末窗豁免只活在 path-version 层：插 λ 允许它涨到「可拆上限」2*hi−1，因为它是
        溢出槽。但 stage 的权威 window_ranges 校验对**所有**窗口一律要求 [lo, hi]，
        所以跑之前必须合法化。

        🔑🔑🔑 [2026-09-18] **上面这句话在 2026-09-18 之前是假的，别照着旧代码读。**
        权威校验（`_run_dual_lambda_stage` 里 `authoritative_window_ranges` 那段）
        当时对末窗放宽到 `2*hi−1`，也就是说它**不要求**末窗 ≤ hi ——「跑之前必须
        合法化」只是本函数自己的约定，执行层从没兑现。于是 K ∈ (hi, 2hi−1] 的末窗
        被放跑（真机 hi=6、末窗 K=7 无声跑完预热+生产）。
        这句话现在成立了，落点有两处，改动时**两处一起看**：
          · 执行层硬门：`_run_dual_lambda_stage`，搜 `_split_cap = 2 * _hi - 1`
            那段（现在非末窗 `[lo, hi]`、末窗 `[lo, _tail_hi]`，`2*hi−1` 只用来写迁移提示）；
          · path evolution 插完就地合法化：`_run_stage2_with_path_evolution` 的
            `while True` 里，`current_r = new_r` 之后、`continue` 之前。
        本函数的另外两个调用点仍在 `_run_stage2_autonomous`（启动布局校验 / 自治插 λ
        执行器）。**全仓共三个生产调用点**，加第四个之前先想清楚是不是又一份实现。

        死区：K ∈ (hi, 2*lo−1) 既不能当单窗（超 hi）又拆不开（可拆区间
        [2*lo−1, 2*hi−1]）。4/5 配置下死区只有 K=6 ⟹ 补 1 到 K=7 ⟹ 唯一拆法 4+4
        （`[17,18,19,X] + [X,20,21,22]`，共享新插的 X）。
        想要「俩 4」就只能补 1：补 2 到 K=8 只能拆 4+5 / 5+4，而「补 2 且俩 4」
        意味着接缝上没有共享节点 —— 相邻 ensemble 没有公共态对齐自由能参考，
        自由能链在那里断开。
        """
        # ⚠️ S2-D 收拢时这行 import 被连同 `_lambdas_from_version_record` 等一起删掉，
        # 但函数体里这三个名字**没有**跟着改成 `_pre.` —— 于是拆末窗那条路一走到就
        # NameError（早退那条路不碰它们，所以离线测试全绿）。
        # 由 tests/test_no_undefined_globals.py 的全仓 symtable 扫描钉住。
        from abfe_preoptimizer import (
            insert_lambda_in_failed_ibs_window,
            repartition_tail_from_anchor,
            record_tail_repartition_version,
        )
        import abfe_preoptimizer as _pre

        # 🔑🔑 [2026-09-14 真机] **早退判据与本函数自己的 docstring 矛盾。**
        #
        # 上面写着「stage 的权威 window_ranges 校验对**所有**窗口一律要求 [lo, hi]，
        # 所以跑之前必须合法化」，而代码却是 `if tail_k <= 2*hi-1: return` ——
        # 于是 K=7/8/9 的末窗**原样放行**，带着一个超上限的窗口去跑。
        # `2*hi−1` 是**可拆上限**（path-version 层允许插 λ 溢出到这里），
        # **不是**"可以照跑的上限"。两个概念被写成了同一个数。
        #
        # 真机实测（2026-09-14）五个 run 的末窗与各自的配置：
        #   brd4_ligand2/rep1    lo/hi=4/8  K=10   可拆区间 [7,15]
        #   cyclod_ligand1/rep2  lo/hi=4/8  K=12   可拆区间 [7,15]
        #   cyclod_ligand1/rep3  lo/hi=4/8  K=11   可拆区间 [7,15]
        #   cyclod_ligand2/rep1  lo/hi=4/5  K=7    可拆区间 [7,9]
        #   cyclod_ligand2/rep2  lo/hi=4/5  K=4    合法
        # **每一个超标的末窗都还在自己配置的可拆区间内** —— 插点侧的溢出守卫
        # （`insert_lambda_in_failed_ibs_window` 里 `> 2*hi−1` 那道 fail-closed）
        # 从头到尾都守住了，没有一个 run 冲出过可拆上限。唯一放跑非法布局的
        # 就是这道早退：K ∈ (hi, 2*hi−1] 被它原样放行，然后死在下游权威校验上。
        # 实测 `repartition_tail_from_anchor` 对 K=7 和 K=12 都能拆成全部 ∈[lo,hi]
        # （7 → 4+4，12 → 4+5+5），机器本来就够用，卡的只是这道门。
        lo, hi = int(min_states_per_window), int(max_states_per_window)
        # 🔑🔑🔑 [2026-09-18 第二轮] **触发点是末窗上界 `tail_hi`，不是非末窗的 `hi`。**
        # 末窗是溢出槽：它被允许长到 `tail_hi`（配置 8）才拆，拆出来的两个子窗
        # 必须都 ≤ `hi`（配置 5）—— 下面 `_illegal` 那道断言钉的就是后者。
        # `tail_hi ≤ 2*hi − 2` 保证 `tail_hi + 1 ≤ 2*hi − 1`，即**触发拆窗的那个 K
        # 永远落在可拆区间里**，所以下面那个死区循环（`hi < K < 2lo−1`）在给了
        # `last_window_max_states` 时**进不去** —— 留着是 fail-closed，不是死码：
        # 不给这个键时它照旧是唯一能把 K=hi+1 喂到可拆的路。
        tail_hi = hi if last_window_max_states is None else int(last_window_max_states)
        tail_hi = max(lo, min(tail_hi, 2 * hi - 2)) if hi >= 2 else hi
        split_lo = 2 * lo - 1
        ranges = [tuple(int(i) for i in r) for r in ranges]
        tail_k = ranges[-1][1] - ranges[-1][0]
        if tail_k <= tail_hi:
            return [float(x) for x in lam], ranges

        while hi < tail_k < split_lo:
            if failed_range is None or pilot is None:
                # ⚠️ **不能原样返回。** 那是个执行层非法的布局，下游权威校验必然
                # 拒；带着它往下跑只会换个地方炸。
                raise RuntimeError(
                    f"末窗 K={tail_k} 落在死区（{hi} < K < {split_lo}），但取不到"
                    "失败窗口区间或 pilot ⟹ 无法合法化。fail-closed。"
                )
            lam, ranges, _d = insert_lambda_in_failed_ibs_window(
                list(lam), list(ranges), tuple(failed_range), pilot[0], pilot[1],
                min_states_per_window=lo, max_states_per_window=hi, n_insert=1,
            )
            ranges = [tuple(int(i) for i in r) for r in ranges]
            # 🔑 **每一次插点都要进版本链。** 先前这里只改内存不落盘：版本链上
            # 只看得到后面那条 `tail_repartition`，λ 表却悄悄多了一个态；而且一旦
            # 下面 anchor 取不到就原样返回，内存与盘上永久不一致。
            import lambda_path_versions as _lpv_dz
            _dz_rec = _lpv_dz.append_version(
                checkpoint_dir, [0.0] * len(lam), list(lam),
                [list(r) for r in ranges],
                kind="insert_lambda",
                reason="tail_dead_zone_legalization",
                detail={
                    "failed_global_state_range": list(failed_range),
                    "inserted_lambda_vdw": _d["inserted_lambdas"],
                    "n_inserted": _d["n_inserted"],
                    "tail_k_after": ranges[-1][1] - ranges[-1][0],
                },
            )
            lam = _pre.lambdas_from_version_record(_dz_rec, lam)
            tail_k = ranges[-1][1] - ranges[-1][0]
            self._log(
                f"  [自治] 末窗落在死区（{hi} < K < {split_lo}）⟹ 补 1 个："
                f"K={tail_k}，可拆区间 [{split_lo}, {2 * hi - 1}]。"
            )

        # 🔑🔑 [审计 #12] **anchor 必须用「插完之后」的布局现解，不能由调用方在插
        # 之前捕获。** 两个调用点传的 `anchor_getter` 都是
        # `lambda: ctl.tail_repartition_anchor(view)`，而那个 `view` 是插 λ **之前**
        # 读的；`tail_repartition_anchor()` 返回的是 λ **数值**。model B 插点会把
        # 插入下标之后每个 λ 的下标 +1 ⟹ 那个数值落到 `j+1`，那里不再是窗口起点
        # ⟹ `repartition_tail_from_anchor` 抛
        # `ValueError("anchor λ=… 不是现有共享态")`，穿过 `except Exception` 被
        # re-raise、整跑炸穿。默认 4/5 配置 + `K_tail == 6`（死区循环自己先插了一个）
        # 时可达；`first_untrusted > 失败窗口` 时必炸。
        # 窗口**下标**在 model B 下不变（非末窗 ranges 逐字冻结，有后置断言），
        # 所以这里用**当前** lam/ranges 现解数值。
        # ⚠️ 原来的 `anchor_getter` 参数已于 2026-09-14 连同两个调用点一起摘除：
        # 留一个「还在签名里但永远不被调用」的钩子，正是审计 #29 那条死参数的形状。
        #
        # 🔑🔑 [2026-09-17，用户拍板] **合法化不再借用 `first_untrusted`。**
        #
        # 先前这里按 `first_untrusted` 的下标取 anchor，语义抄自
        # `Stage2RepairController.tail_repartition_anchor`（含 `idx <= 0 ⟹ None`）。
        # 那是**概念串线**：
        #   · 「**修复**」要知道哪个窗口不可信 —— 从它起重分尾段，作用范围是诊断给的；
        #   · 「**合法化**」只要把超出执行上限的末窗重新切合法 —— 与谁不可信**无关**，
        #     只要末窗超了 hi 就**必须**做。
        # 后果：`first_untrusted == 0`（本方法的必然坏窗口是解耦端点）或根本没有不可信
        # 窗口时 anchor 恒为 None ⟹ 抛 RuntimeError，而那个**非法布局已经落盘**。
        # 真机 cyclod_ligand3/rep1、rep3 就死在这里：lo=4/hi=8、末窗 K=9 ——
        # 注意 K=9 **不在死区**（死区 `hi < K < 2lo−1` 即 `8 < K < 7` 是空集），
        # 它落在可拆区间 `[2lo−1, 2hi−1] = [7, 15]` 里，**数学上完全拆得开**
        # （9 → 5+5，两个都在 [4,8]），卡的只有"没人告诉它从哪下刀"。
        #
        # 正解：合法化用**自己的**切点 —— 末窗首态。它天然是前一窗末态与末窗首态的
        # **共享节点**（相邻窗口共享边界态是布局的构造不变量），于是：
        #   · 重分范围 = 恰好末窗那一段 ⟹ **前缀逐字不变**（下面有断言）；
        #   · 不需要任何诊断输入 ⟹ 对 window 0、对"没有不可信窗口"一样成立。
        # ⚠️ **不**去放宽 `tail_repartition_anchor()` 让 window 0 可用 —— 那会扩大
        # `SPLIT_TAIL_WINDOW` 这个**修复**动作的语义，可能重分整条路径。两件事分开。
        # `first_untrusted` 只作为事件元数据留给审计（`record_tail_repartition_version`）。
        if len(ranges) < 2:
            raise RuntimeError(
                f"末窗 K={tail_k} 超末窗上限 {tail_hi}，而整条路径只有 {len(ranges)} 个窗口 ⟹ "
                "没有「末窗首态」这个共享节点可用（重分它等于重分整条路径，那是布点的事"
                "不是合法化的事）。fail-closed：不带着非法布局继续。"
            )
        _a_idx = int(ranges[-1][0])
        if not (0 < _a_idx < len(lam)):
            raise RuntimeError(
                f"末窗首态下标 {_a_idx} 不在 λ 表范围（len={len(lam)}）⟹ 布局与 λ 表"
                "对不上，合法化无从下刀。fail-closed。"
            )
        # 共享节点自检：末窗首态必须同时是前一窗的末态。布局构造上如此，
        # 但它是这条修法的**前提**，所以显式验一次而不是假定。
        if int(ranges[-2][1]) - 1 != _a_idx:
            raise RuntimeError(
                f"末窗首态 {_a_idx} 不是前一窗 {tuple(ranges[-2])} 的末态 ⟹ "
                "相邻系综没有共享 λ 节点，自由能链在接缝上断开。fail-closed。"
            )
        anchor = float(lam[_a_idx])
        _prefix_before = [tuple(int(i) for i in r) for r in ranges[:-1]]
        # 🔑 [2026-09-15] 分窗判据必须与生产一致（D）。这里**不传 `n_windows`**：
        # 合法化的目标是「每个窗口回到 [lo,hi]」，不是「更细」—— 传了就会把
        # `repartition_tail_from_anchor` 里那两条"必须更细"的硬断言也套上来，
        # 而 [9,4] → [7,6] 这种窗口数不变的合法化是完全正确的。
        new_ranges, tdiag = repartition_tail_from_anchor(
            lam, ranges, anchor,
            min_states_per_window=lo, max_states_per_window=hi,
            pilot_lambdas=(pilot[0] if pilot else None),
            metric_g=(pilot[2] if pilot else None),
            partition_criterion=str(partition_criterion).lower(),
        )
        # 前缀逐字不变：anchor 就是末窗首态 ⟹ 重分范围恰好是末窗那一段。
        # 这条断言是上面那句「合法化不动前缀」的执行侧对账，别删。
        _prefix_after = [tuple(int(i) for i in r) for r in new_ranges[:len(_prefix_before)]]
        if _prefix_after != _prefix_before:
            raise RuntimeError(
                f"合法化动了前缀：{_prefix_before} → {_prefix_after}。"
                "anchor 是末窗首态时重分范围只该是末窗那一段。fail-closed。"
            )
        _illegal = [tuple(r) for r in new_ranges if not (lo <= r[1] - r[0] <= hi)]
        if _illegal:
            raise RuntimeError(
                f"合法化之后仍有窗口不在 [{lo}, {hi}]：{_illegal}。fail-closed。"
            )
        record_tail_repartition_version(
            checkpoint_dir, lam, new_ranges, tdiag,
            # `first_untrusted` 不再参与合法化（见上面那段），只作为审计元数据。
            first_untrusted_window=first_untrusted,
        )
        self._log(
            f"  [自治] 末窗 K={tail_k} 超末窗上限 {tail_hi} ⟹ 拆："
            f"{tdiag['old_ranges']} → {tdiag['new_ranges']}。"
        )
        return ([float(x) for x in lam],
                [tuple(int(i) for i in r) for r in new_ranges])

    @staticmethod
    def _window_ranges_for_lambdas(
        lambdas, kwargs, path_diagnostics, vanishing_range_kwargs,
    ):
        """这条 λ 表在**当前配置**下的权威分窗。

        🔑🔑 [2026-09-15] **λ 布点与分窗是两个阶段，分窗只许有一个入口。**
        先前算 ranges 的地方有三处、判据各不相同：
          · fresh preopt 缓存写入 —— 等边数贪心
          · resume 时的缓存校验 —— 等边数贪心（对不上就**整份拒掉并重跑 pilot**，
            不是只打个 WARN）
          · 派生层离线重算 —— 等边数贪心（`redistribute_vanishing_lambda_subdomains`
            把布点与分窗耦在一个返回值里，顺手带回旧判据的 ranges）
        而生产实际用的是 `stage2_window_partition=metric_integral`。三处都不是它。
        只要有一处改成 metric 而别处没改，缓存校验立刻失配 ⟹ 每次 resume 重跑 pilot。

        所以这三处现在共用本函数。它**不做**显式分窗那套越界校验与日志 —— 那些留在
        生产分支里（`_run_dual_lambda_stage` 之前那段），本函数只回答"ranges 是什么"。
        """
        explicit = kwargs.get("stage2_window_ranges")
        if explicit:
            return [(int(a), int(b)) for a, b in explicit]
        criterion = str(
            kwargs.get("stage2_window_partition", "arclength")
        ).lower()
        if criterion in ("metric_integral", "state_count"):
            diag = path_diagnostics or {}
            if not diag.get("pilot_lambdas") or not diag.get("metric_g"):
                raise RuntimeError(
                    "stage2_window_partition=metric_integral 需要 pilot_lambdas/"
                    "metric_g，但传进来的 path_diagnostics 里读不到。"
                    "拒绝退回等弧长分窗——那会静默改变布局。"
                )
            from abfe_preoptimizer import (
                partition_windows_by_metric_integral,
                _pilot_mean_gradients_or_none,
            )
            ranges, _ = partition_windows_by_metric_integral(
                [float(x) for x in lambdas],
                diag["pilot_lambdas"],
                diag["metric_g"],
                # 默认值从分窗器签名读，别再抄一个数（见 partitioner_default_state_bounds）。
                min_states_per_window=int(
                    vanishing_range_kwargs.get(
                        "min_states_per_window",
                        partitioner_default_state_bounds()[0])
                ),
                max_states_per_window=int(
                    vanishing_range_kwargs.get(
                        "max_states_per_window",
                        partitioner_default_state_bounds()[1])
                ),
                objective=criterion,
                n_windows=kwargs.get("stage2_n_windows"),
                first_window_max_states=kwargs.get(
                    "stage2_first_window_max_states"
                ),
                # 🔑 [2026-09-19] 末窗上界与上面两把一样从 kwargs 直读。此前读
                # `vanishing_range_kwargs`，但那个字典在 ~:16123 只装 min/max
                # （见 ~:3222：本键**决定布局**，必须进派生路径身份）——09-19
                # TypeError 事故把键从 range_kwargs 字典摘除时漏了把读取端
                # 改回 kwargs，留下恒 None 的死读。契约测试
                # test_stage_range_kwargs_signature_2026_09_19.py 已把「走字典
                # 搭车」钉死为非法，kwargs 直读是唯一通道。
                last_window_max_states=kwargs.get(
                    "stage2_last_window_max_states"
                ),
                pilot_mean_dU_dlambda=_pilot_mean_gradients_or_none(
                    diag.get("pilot_points") or []
                ),
            )
            return [(int(a), int(b)) for a, b in ranges]
        return vanishing_subdomain_ranges_from_lambdas(
            lambdas,
            first_ensemble_target_intervals=VANISHING_FIRST_ENSEMBLE_TARGET_INTERVALS,
            **vanishing_range_kwargs,
        )

    @staticmethod
    def _load_pilot_for_path_evolution(preopt_file: str):
        """从预优化缓存里取 (pilot_lambdas, pilot_cumulative_length, metric_g)。读不到返回 None。

        metric_g 老缓存里可能没有，那一项返回 None；只有 partition_criterion=
        metric_integral 时才必需，缺了由调用方 fail-closed，不静默换判据。

        插点位置取的是 pilot **实测热力学坐标**的中点，不是 λ 的算术中点——这两者
        在真实路径上差别很大，而热力学中点才是"把这条难边对半分"的那个点。
        """
        try:
            with open(preopt_file, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return None
        diag = (payload or {}).get("path_diagnostics") or {}
        pilot_lambdas = diag.get("pilot_lambdas")
        cumulative = diag.get("pilot_cumulative_thermodynamic_length")
        if not pilot_lambdas or not cumulative:
            return None
        metric_g = diag.get("metric_g")
        return (
            list(pilot_lambdas),
            list(cumulative),
            list(metric_g) if metric_g else None,
        )

    # ------------------------------------------------------------------
    # 🔑 [2026-09-25] stage 2 轮次控制器（第一轮左/中/右、之后缺啥补啥）
    # 设计：docs/design/PROPOSAL_stage2_lcr_rounds_2026-09-24.md；计划：
    # docs/design/PLAN_stage2_controller_rewrite_2026-09-24.md。
    # 决策在 `stage2_rounds`（纯函数、只读），这里只做执行与落盘：
    #   · 先落账、再采样：一轮的 specs 一旦写进账本就冻结，resume 照账执行、不重新计划；
    #   · 每轮完整落账（证据 + 标签），任一轮之后中断都能恢复到同一状态；
    #   · 第一轮按窗口顺序跑（w 的三段 → 下一个窗口），每 (段, 窗口) 一次引擎调用，
    #     某窗崩溃只标 FAILED、不连累其它窗。
    # 开关 `stage2_lcr_rounds`（默认关，老路径逐字不变），且要求冻结布局。
    # ------------------------------------------------------------------
    _STAGE2_ROUNDS_LEDGER = "stage2_rounds_ledger.json"
    _STAGE2_ROUNDS_LEDGER_VERSION = 1

    @staticmethod
    def _stage2_segment_dirs(stage_dir: str, checkpoint_dir: str, segment_index: int):
        """段号 → (输出目录, checkpoint 目录)。段 1 是基准目录（与既有约定一致）。"""
        n = int(segment_index)
        if n == 1:
            return stage_dir, checkpoint_dir
        return (f"{stage_dir.rstrip(os.sep)}_{n}",
                os.path.join(checkpoint_dir, f"segment_{n}"))

    def _stage2_rounds_ledger_load(self, checkpoint_dir, lambdas_var, window_ranges):
        path = os.path.join(checkpoint_dir, self._STAGE2_ROUNDS_LEDGER)
        layout = {
            "lambdas_var": [float(x) for x in lambdas_var],
            "window_ranges": [[int(a), int(b)] for a, b in window_ranges],
        }
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                ledger = json.load(fh)
            if int(ledger.get("protocol_version", -1)) != self._STAGE2_ROUNDS_LEDGER_VERSION:
                raise RuntimeError(
                    f"stage2 轮次账本版本 {ledger.get('protocol_version')!r} 与本代码 "
                    f"{self._STAGE2_ROUNDS_LEDGER_VERSION} 不符：{path}")
            if ledger.get("layout") != layout:
                raise RuntimeError(
                    "stage2 轮次账本记录的布局（λ 表 / 分窗）与当前不同 ⟹ 旧段不能续用。"
                    f"要重来请先移走 {path} 及对应段目录。")
            # [2026-12-06 #146] 账本绑定的采样协议 + 已提交生产盒。不同 ⟹ 与布局不同同一处理；
            # 旧账本没记 ⟹ 标未验证，**不**把当前身份补写进去（不给旧段重贴指纹）。
            if "sampling_identity" in ledger:
                if _stage2_rounds_identity_status(
                        ledger["sampling_identity"], _stage2_rounds_identity(self)) == "mismatch":
                    raise RuntimeError(
                        "stage2 轮次账本记录的采样协议 / 生产盒与当前不同（温度、Boresch、softcore、接力、"
                        f"盒等）⟹ 旧段不能续用。要重来请新开输出目录，或先移走 {path} 及对应段目录。")
            else:
                ledger["sampling_identity_status"] = "unverified_legacy"
            return path, ledger
        return path, {
            "protocol_version": self._STAGE2_ROUNDS_LEDGER_VERSION,
            "layout": layout,
            "sampling_identity": _stage2_rounds_identity(self),
            "rounds": [],
        }

    def _stage2_rounds_check_segment_identity(self, stage_dir, checkpoint_dir, window_idx, segment_index):
        """[2026-12-06 #146] 段产物自己记的采样协议 / 盒（convergence json）与当前比；不同 ⟹ 拒绝混用。

        证据重算与 finalize 合并加载前都调用。段产物没记（旧产物 / 合成测试）⟹ 不判（未验证）。
        """
        out_dir, _ = self._stage2_segment_dirs(stage_dir, checkpoint_dir, segment_index)
        path = os.path.join(out_dir, f"dual_window_{int(window_idx)}_vdw_convergence.json")
        if not os.path.isfile(path):
            return "unverified"
        with open(path, "r", encoding="utf-8") as fh:
            conv = json.load(fh)
        recorded = {
            "stage_sampling_identity_sha256": _stage_sampling_identity_sha256(conv.get("stage_protocol_key")),
            "production_box_volume_nm3": conv.get("lj_tail_lrc_box_volume_nm3"),
        }
        status = _stage2_rounds_identity_status(recorded, _stage2_rounds_identity(self))
        if status == "mismatch":
            raise RuntimeError(
                f"[stage2 轮次] 段 {segment_index} 窗口 {window_idx} 的采样协议 / 生产盒与当前不同 ⟹ "
                f"拒绝混进当前结果（{path}）。要重来请新开输出目录。")
        return status

    @staticmethod
    def _stage2_rounds_ledger_save(path, ledger):
        _atomic_write_json(path, ledger)

    @staticmethod
    def _stage2_spec_to_dict(spec, segment_index: int, kt: float) -> Dict[str, Any]:
        return {
            "window": int(spec.window),
            "segment": int(segment_index),
            "center_f_k_kJ": [float(x) for x in spec.center_f_k_kJ],
            "center_source": str(spec.center_source),
            "tilt_sign": int(spec.tilt_sign),
            "tilt_kT": float(spec.tilt_kT),
            "seed_id": int(spec.seed_id),
            "round": int(spec.round_index),
            "reason": str(spec.reason),
            "sampling_f_k_kJ": [float(x) for x in spec.sampling_f_k(kt)],
        }

    def _stage2_rounds_load_window(self, stage_dir, checkpoint_dir, window_idx, segment_index):
        """读一个 (段, 窗口) 的产物：采样规范能量 (K,N)、目标能量 (K,N)、生产用 f_k。"""
        out_dir, ckpt = self._stage2_segment_dirs(stage_dir, checkpoint_dir, segment_index)
        sampling = np.load(os.path.join(
            out_dir, f"dual_window_{int(window_idx)}_vdw_sampling_states.npy")).T
        target = np.load(os.path.join(
            out_dir, f"dual_window_{int(window_idx)}_vdw_energies.npy"))
        with open(os.path.join(ckpt, f"ibs_state_vdw_window_{int(window_idx)}.json"),
                  "r", encoding="utf-8") as fh:
            st = json.load(fh)
        f_k = st.get("production_entry_f_k") or st.get("f_k")
        return np.asarray(sampling, dtype=np.float64), np.asarray(target, dtype=np.float64), \
            [float(x) for x in f_k]

    def _run_stage2_rounds(
        self,
        run_once,
        *,
        lambdas_var,
        window_ranges,
        kt: float,
        pilot_lambdas,
        pilot_mean_dU_dlambda,
        pilot_std_dU_dlambda,
        pilot_n_dU_dlambda_samples,
        n_steps_per_window: int,
        run_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        import stage2_rounds as _sr
        import stage2_rounds_evidence as _sre
        from abfe_preoptimizer import estimate_f_k_from_pilot_ti

        kw = run_kwargs or {}
        lam = [float(x) for x in lambdas_var]
        ranges = [(int(a), int(b)) for a, b in window_ranges]
        stage_dir = os.path.join(self.output_dir, "vanishing")
        ckpt = self.checkpoint_dir
        is_complex = (self.leg_name or "complex") != "solvent"
        tilt_kT = float(kw.get("stage2_lcr_tilt_kT", _sr.TILT_KT))
        trust_floor_kT = float(kw.get("stage2_lcr_trust_floor_kT", _sr.TRUST_FLOOR_KT))
        trust_min_ess = float(kw.get("stage2_lcr_trust_min_ess", _sr.TRUST_MIN_ESS))
        sigma_tol = float(kw.get("stage2_lcr_sigma_tol_kJ", _sr.SIGMA_TOL_KJ))
        max_rounds = int(kw.get("stage2_lcr_max_rounds", _sr.MAX_ROUNDS))
        zero_shift = float(kw.get("stage2_lcr_zero_window_end_shift_kT",
                                  _sr.ZERO_WINDOW_END_SHIFT_KT_COMPLEX)) if is_complex else 0.0
        budget = kw.get("stage2_production_budget_steps")
        n_steps = int(n_steps_per_window)
        # 🔑 [2026-10-02] 接力：同一窗口的下一段从上一段（该窗口最近一次采完的段）的生产末态起跑，
        # 不再每段都回到预平衡末帧。HSP90 ligand-3：每段 0.5 ns 从耦合态独立重起 ⟹ 盖子螺旋相对
        # Asp93 的两个构象每段随机落一个、段内不换（stage 2 rep 间 SD 11–13 kJ）。开关默认关。
        # ⚠️ 接力后段与段不再独立，段间 jackknife σ 偏乐观。
        relay = bool(kw.get("stage2_lcr_relay", False))
        # 09-25：溶剂腿第一轮每窗只跑中段、收敛标签只要 1 个种子（设计 §3.1.2 / §11.5）。
        min_seeds = (_sr.MIN_INDEPENDENT_SEEDS_COMPLEX if is_complex
                     else _sr.MIN_INDEPENDENT_SEEDS_SOLVENT)

        # 锚点与信赖域半径（设计 §3.1 / §3.5）。没有 pilot ⟹ fail-closed（§12.10 B7）：
        # 不退回 ⟨u_k⟩ 冷启动 —— 零重叠时那正是动力学不动点，解不出正确尺度。
        anchors, radii = {}, {}
        for w, (a, b) in enumerate(ranges):
            lv = lam[a:b]
            anc = estimate_f_k_from_pilot_ti(pilot_lambdas, pilot_mean_dU_dlambda, target_lambdas=lv)
            if anc is None or len(anc) != len(lv):
                raise RuntimeError(
                    f"[stage2 轮次] 窗口 {w} 拿不到 pilot 锚点（pilot 梯度缺失或无效）⟹ fail-closed。"
                    "主线 pilot 总是会跑：缺了说明 preopt 缓存或输入坏了（设计 §12.10 B7）。")
            anchors[w] = [float(x) for x in anc]
            radii[w] = float(_sr.pilot_trust_radius_kJ(
                pilot_lambdas, pilot_std_dU_dlambda, pilot_n_dU_dlambda_samples, lv, kt,
                floor_kT=trust_floor_kT))

        ledger_path, ledger = self._stage2_rounds_ledger_load(ckpt, lam, ranges)
        if not ledger["rounds"]:
            first = _sr.first_round_specs(
                [(w, lam[a:b], anchors[w]) for w, (a, b) in enumerate(ranges)], kt,
                is_complex_leg=is_complex, tilt_kT=tilt_kT, zero_window_end_shift_kT=zero_shift)
            ledger["rounds"].append({
                "round": 1,
                "thresholds": {"tilt_kT": tilt_kT, "trust_floor_kT": trust_floor_kT,
                               "trust_min_ess": trust_min_ess, "sigma_tol_kJ": sigma_tol,
                               "max_rounds": max_rounds, "zero_window_end_shift_kT": zero_shift,
                               "min_independent_seeds": min_seeds,
                               "first_round_segments": (_sr.FIRST_ROUND_SEGMENTS_COMPLEX if is_complex
                                                        else _sr.FIRST_ROUND_SEGMENTS_SOLVENT)},
                "specs": [self._stage2_spec_to_dict(s, s.seed_id + 1, kt) for s in first],
                "status": {},
            })
            self._stage2_rounds_ledger_save(ledger_path, ledger)
            self._log(f"  [stage2 轮次] 第 1 轮已落账：{len(first)} 段（"
                      + ("每窗 中/左/右" if is_complex else "溶剂腿每窗只中段") + "）。")

        while True:
            rnd = ledger["rounds"][-1]
            # ---- 执行本轮 PLANNED 的 (段, 窗口)：按窗口顺序 ----
            for spec in sorted(rnd["specs"], key=lambda d: (d["window"], d["segment"])):
                key = f"{spec['segment']}:{spec['window']}"
                if rnd["status"].get(key, {}).get("state") in ("SAMPLED", "FAILED"):
                    continue
                seg = int(spec["segment"])
                w = int(spec["window"])
                out_dir, seg_ckpt = self._stage2_segment_dirs(stage_dir, ckpt, seg)
                os.makedirs(out_dir, exist_ok=True)
                os.makedirs(seg_ckpt, exist_ok=True)
                spec_path = os.path.join(out_dir, "segment_spec.json")
                seg_spec = {}
                if os.path.isfile(spec_path):
                    with open(spec_path, "r", encoding="utf-8") as fh:
                        seg_spec = json.load(fh)
                relay_start = None
                if relay:
                    prev = [(int(r["round"]), int(s2["segment"]))
                            for r in ledger["rounds"] for s2 in r["specs"]
                            if int(s2["window"]) == w and int(s2["segment"]) != seg
                            and r["status"].get(f"{s2['segment']}:{w}", {}).get("state") == "SAMPLED"]
                    spec["start_from"] = "pre_equilibration"
                    if prev:
                        _, pseg = max(prev)
                        p_out, _ = self._stage2_segment_dirs(stage_dir, ckpt, pseg)
                        fs = os.path.join(p_out, f"dual_window_{w}_vdw_final_state.npz")
                        if os.path.isfile(fs):
                            arr = np.load(fs)["positions_nm"]
                            relay_start = [openmm.Vec3(*map(float, x)) for x in arr] * unit.nanometer
                            spec["start_from"] = f"segment_{pseg}"
                        else:
                            spec["start_from"] = f"pre_equilibration (segment_{pseg} has no final_state)"
                            self._log(f"  [stage2 接力] 段 {pseg} 窗口 {w} 没有末态文件 ⟹ 段 {seg} 退回预平衡末帧起跑。")
                    self._log(f"  [stage2 接力] 段 {seg} 窗口 {w} 起点：{spec['start_from']}")
                seg_spec.setdefault("segment", seg)
                seg_spec.setdefault("windows", {})[str(w)] = spec
                _atomic_write_json(spec_path, seg_spec)
                try:
                    run_once(
                        len(lam), lam, ranges,
                        _output_dir_override=None if seg == 1 else out_dir,
                        _checkpoint_dir_override=None if seg == 1 else seg_ckpt,
                        _only_window_indices=[w],
                        _authoritative_window_ranges=True,
                        _resume_override=True,
                        _fixed_f_k_by_window={w: spec["sampling_f_k_kJ"]},
                        _segment_seed_tag=f"seg{seg}",
                        # 接力关着时不传这两个参数 ⟹ 调用与老路径逐字相同。
                        **({"_window_start_positions": ({w: relay_start} if relay_start is not None else None),
                            "_save_window_final_state": True} if relay else {}),
                    )
                    rnd["status"][key] = {"state": "SAMPLED"}
                except (RuntimeError, ArithmeticError, openmm.OpenMMException) as err:
                    # 某窗崩了只标 FAILED（设计 §12.10 A9）；输入 / 身份类错误不是
                    # RuntimeError 子类的照旧炸穿。
                    if isinstance(err, (IBSFrozenCalibrationValidationError,)):
                        raise
                    self._log(f"  [stage2 轮次] 段 {seg} 窗口 {w} 失败：{err!r} ⟹ 标 FAILED，其余照常。")
                    rnd["status"][key] = {"state": "FAILED", "error": repr(err)[:500]}
                self._stage2_rounds_ledger_save(ledger_path, ledger)

            # ---- 逐窗证据（全部轮、全部 SAMPLED 段）----
            # 已落账的证据直接用，不重算（设计 §12.10 B3：都有了就按有了算）。
            # [2026-12-06 #148] 例外：证据缺 `merged_sampling_f_k_kJ`（evidence v1 写的）⟹ 从同一批
            # 段产物重算一次（只用 CPU）。旧字段数值不变，补段中心才有实际采样态的 F_k 可用。
            all_specs = [(r["round"], s, r["status"].get(f"{s['segment']}:{s['window']}", {}).get("state"))
                         for r in ledger["rounds"] for s in r["specs"]]
            _old_ev = rnd.get("evidence")
            if _old_ev is not None and any(
                    isinstance(v, dict) and "merged_sampling_f_k_kJ" not in v for v in _old_ev.values()):
                self._log(f"  [stage2 轮次] 第 {rnd['round']} 轮证据缺采样态 F_k（旧版证据）⟹ 从段产物重算。")
                rnd["evidence"] = None
            if rnd.get("evidence") is None:
                evidence = {}
                for w, (a, b) in enumerate(ranges):
                    mine = [(rn, s) for rn, s, st in all_specs if s["window"] == w and st == "SAMPLED"]
                    if not mine:
                        evidence[str(w)] = None
                        continue
                    for _, s in mine:
                        self._stage2_rounds_check_segment_identity(stage_dir, ckpt, w, s["segment"])  # #146
                    arrays = [self._stage2_rounds_load_window(stage_dir, ckpt, w, s["segment"])
                              for _, s in mine]
                    for (_, s), (_, _, f_used) in zip(mine, arrays):
                        if not np.allclose(f_used, s["sampling_f_k_kJ"], atol=1e-6):
                            raise RuntimeError(
                                f"[stage2 轮次] 段 {s['segment']} 窗口 {w} 生产用的 f_k 与账本记录的不一致 ⟹ "
                                "段产物不是按账本采的，拒绝进合并。")
                    first_idx = [i for i, (rn, _) in enumerate(mine) if rn == 1]
                    nums = _sre.window_evidence_numbers(
                        [x[0] for x in arrays], [x[1] for x in arrays], [x[2] for x in arrays], kt,
                        first_round_segments=first_idx if len(first_idx) == 3 else None)
                    nums["segments"] = [int(s["segment"]) for _, s in mine]
                    nums["sigma_jk_kJ"] = _sr.jackknife_sigma(nums["loo_delta_f_kJ"])
                    evidence[str(w)] = nums
                rnd["evidence"] = evidence
            evidence = rnd["evidence"]
            labels, evs = {}, []
            for w, (a, b) in enumerate(ranges):
                nums = evidence.get(str(w))
                if nums is None:
                    labels[str(w)] = [_sr.LABEL_INDETERMINATE, ["no_sampled_segment"]]
                    continue
                ev = _sr.WindowEvidence(
                    window=w, lambdas_vdw=lam[a:b], state_ess=nums["state_ess"],
                    top1pct_weight=nums["top1pct_weight"],
                    sigma_mbar_kJ=nums["sigma_mbar_all_frames_kJ"],
                    loo_delta_f_kJ=[float(x) if x is not None else float("nan")
                                    for x in nums["loo_delta_f_kJ"]],
                    n_independent_seeds=len(nums["segments"]),
                    merged_f_k_kJ=nums["merged_f_k_kJ"],
                    merged_sampling_f_k_kJ=nums["merged_sampling_f_k_kJ"],
                    anchor_f_k_kJ=anchors[w], trust_radius_kJ=radii[w],
                    delta_f_finite=bool(nums["delta_f_finite"]),
                    loo_min_state_ess=nums["loo_min_state_ess"],
                    first_round_segment_state_ess=nums["first_round_segment_state_ess"],
                )
                evs.append(ev)
                lab, why = _sr.classify_window(ev, sigma_tol_kJ=sigma_tol,
                                               min_independent_seeds=min_seeds)
                labels[str(w)] = [lab, why]
            rnd["labels"] = labels
            self._stage2_rounds_ledger_save(ledger_path, ledger)
            self._log(f"  [stage2 轮次] 第 {rnd['round']} 轮标签："
                      + "，".join(f"w{w}={v[0]}" for w, v in labels.items()))

            # ---- 计划下一轮（先落账）----
            used = sorted({int(s["seed_id"]) for _, s, _ in all_specs})
            nxt = _sr.plan_next_round(
                evs, completed_round=int(rnd["round"]), used_seed_ids=used, max_rounds=max_rounds,
                sigma_tol_kJ=sigma_tol, trust_min_ess=trust_min_ess,
                min_independent_seeds=min_seeds)
            if not nxt:
                break
            if budget is not None and n_steps > 0:
                spent = n_steps * sum(1 for _, _, st in all_specs if st == "SAMPLED")
                if spent + n_steps * len(nxt) > int(budget):
                    # B6 过渡行为（设计 §12.10）：裁剪规则等真机再定；不够就不开这一轮。
                    ledger["stop_reason"] = "GLOBAL_BUDGET_EXHAUSTED"
                    self._stage2_rounds_ledger_save(ledger_path, ledger)
                    self._log("  [stage2 轮次] 全局步数预算不够下一轮 ⟹ 停（GLOBAL_BUDGET_EXHAUSTED）。")
                    break
            seg_next = max(int(s["segment"]) for _, s, _ in all_specs) + 1
            ledger["rounds"].append({
                "round": int(rnd["round"]) + 1,
                "thresholds": dict(rnd.get("thresholds") or {}),
                # [2026-12-06 #148] 本轮补段中心的定义。旧账本里没有这个键的轮 = 目标态 F_k（含尾项）。
                "center_f_k_definition": "sampling_states_merged_f_k",
                "specs": [self._stage2_spec_to_dict(s, seg_next, kt) for s in nxt],
                "status": {},
            })
            self._stage2_rounds_ledger_save(ledger_path, ledger)
            self._log(f"  [stage2 轮次] 第 {rnd['round'] + 1} 轮已落账：补 "
                      + "，".join(f"w{s.window}（{s.reason}）" for s in nxt) + f" → 段 {seg_next}。")

        return self._stage2_rounds_finalize(ledger, ledger_path, lam, ranges, stage_dir, ckpt, kt, kw)

    def _stage2_rounds_finalize(self, ledger, ledger_path, lam, ranges, stage_dir, ckpt, kt, kw):
        """最后一轮之后的全路径合并求解 + σ_window + 标签（设计 §12.6）。"""
        import stage2_rounds as _sr

        last = ledger["rounds"][-1]
        labels = last.get("labels") or {}
        evidence = last.get("evidence") or {}
        all_specs = [(s, r["status"].get(f"{s['segment']}:{s['window']}", {}).get("state"))
                     for r in ledger["rounds"] for s in r["specs"]]
        segs = sorted({int(s["segment"]) for s, _ in all_specs})
        no_data = [w for w in range(len(ranges)) if evidence.get(str(w)) is None]
        summary = {
            "protocol": "stage2_lcr_rounds_v1",
            "ledger": ledger_path,
            "n_rounds": len(ledger["rounds"]),
            "labels": labels,
            "stop_reason": ledger.get("stop_reason"),
        }
        if no_data:
            # 有窗口一段可用产物都没有（设计 §12.10 A10）：不做全路径求解，不产出 ΔG。
            result = {
                "stage": "vanishing",
                "analysis_mode": "stage2_lcr_rounds_v1",
                "stage2_rounds": summary,
                "results_untrusted": True,
            }
            return _finalize_stage_with_indeterminate(
                result, [{"window_idx": w, "incomplete_reason": "no_sampled_segment"} for w in no_data])
        # [2026-12-06 #146] 合并加载前逐个核对 SAMPLED 段的采样协议 / 盒。
        for s, st in all_specs:
            if st == "SAMPLED":
                self._stage2_rounds_check_segment_identity(stage_dir, ckpt, int(s["window"]), int(s["segment"]))
        dirs = [self._stage2_segment_dirs(stage_dir, ckpt, n) for n in segs]
        excluded = {}
        for n, (d, _) in zip(segs, dirs):
            have = {int(s["window"]) for s, st in all_specs if int(s["segment"]) == n and st == "SAMPLED"}
            miss = set(range(len(ranges))) - have
            if miss:
                excluded[d] = miss
        merged = self._solve_stage_with_config_gates(
            window_outputs=self._load_ibs_window_outputs_merged(
                dirs, ranges, [0.0] * len(lam), lam,
                excluded_local_windows=excluded or None,
                window_label_prefix="merged_window",
            ),
            kt=kt, stage_name="vanishing", run_kwargs=kw,
        )
        if merged.get("error"):
            raise RuntimeError(f"[stage2 轮次] 全路径合并求解失败：error={merged['error']}")
        self._populate_stage_diagnostics(merged)
        diag = merged.get("diagnostics") or {}
        # [2026-12-06 #150] 按**物理**窗口号建表：`window_index` 是 local_results 的位置下标，
        # 有窗口被跳过时与下面按物理窗口号 w 取值错位（σ 移到下一窗、后面的窗漏加 jackknife 增量）。
        from ibs_engine import _segment_physical_window
        chain = {_segment_physical_window(c): c for c in (diag.get("covariance_chain_segments") or [])}
        extra_var = 0.0
        per_window = {}
        for w in range(len(ranges)):
            nums = evidence.get(str(w)) or {}
            s_jk = nums.get("sigma_jk_kJ")
            s_old = float(chain.get(w, {}).get("uncertainty_kJ_mol", float("nan")))
            s_new = s_old if s_jk is None or not np.isfinite(s_old) else max(s_old, float(s_jk))
            if np.isfinite(s_old):
                extra_var += s_new ** 2 - s_old ** 2
            per_window[str(w)] = {"sigma_chain_kJ": s_old, "sigma_jk_kJ": s_jk, "sigma_window_kJ": s_new}
        if merged.get("total_error") is not None:
            merged["total_error_before_jackknife"] = merged["total_error"]
            merged["total_error"] = float(np.sqrt(float(merged["total_error"]) ** 2 + max(0.0, extra_var)))
        summary["sigma_window"] = per_window
        merged["analysis_mode"] = "stage2_lcr_rounds_v1"
        merged["segment_dirs"] = [d for d, _ in dirs]
        merged["stage2_rounds"] = summary
        if any(v[0] != _sr.LABEL_CONVERGED for v in labels.values()):
            merged["results_untrusted"] = True
        indet = [w for w, v in labels.items() if v[0] == _sr.LABEL_INDETERMINATE]
        if indet:
            merged = _finalize_stage_with_indeterminate(
                merged, [{"window_idx": int(w), "incomplete_reason": "state_without_usable_frames"} for w in indet])
        self._log(
            f"  [stage2 轮次] 完成：{len(ledger['rounds'])} 轮、{len(segs)} 段；"
            f"ΔG={merged.get('total_delta_G', float('nan'))} ± {merged.get('total_error', float('nan'))} kJ/mol；"
            f"标签 " + "，".join(f"w{w}={v[0]}" for w, v in labels.items()))
        return merged

    # ------------------------------------------------------------------
    # 🔑 [2026-10-21] 在线 IBS 对照臂（配置键 `stage2_online_ibs`，只在 `stage2_lcr_rounds` 开着时生效，
    # 只接管复合物腿；不设 ⟹ 老路径逐字不变）。每个窗口一段、一条链：初始 f 用配置给的值（= 配对
    # LCR run 第一轮中段），burn-in 之后每帧按原文 TA 估计量更新 f_k，步数按窗口给。全帧 + 逐帧
    # 生成器的 TMBAR 由 stage2_online_ibs.solve_per_frame_generators 给出；截断分析在离线工具
    # tools/audit/online_ibs_truncation_analysis.py 里做。流水线**不**为这条腿产出 ΔG（逐窗 ΔF 只作
    # 记录），免得把在线数据当固定 f 的单生成器去合并。
    # 设计：docs/design/DESIGN_online_ibs_vs_lcr_2026-10-21.md。
    _STAGE2_ONLINE_IBS_LEDGER = "stage2_online_ibs_ledger.json"

    def _run_stage2_online_ibs(self, run_once, *, lambdas_var, window_ranges, kt: float, run_kwargs):
        import stage2_online_ibs as _soi

        kw = run_kwargs or {}
        cfg = _soi.parse_online_ibs_config(kw.get("stage2_online_ibs"))
        lam = [float(x) for x in lambdas_var]
        ranges = [(int(a), int(b)) for a, b in window_ranges]
        stage_dir = os.path.join(self.output_dir, "vanishing")
        ckpt = self.checkpoint_dir
        windows = sorted(cfg["init_f_k_kJ"])
        bad = [w for w in windows if not (0 <= w < len(ranges))
               or len(cfg["init_f_k_kJ"][w]) != ranges[w][1] - ranges[w][0]]
        if bad:
            raise ValueError(f"[在线 IBS] 窗口 {bad} 不在布局里或初始 f 长度与窗口态数不符；布局={ranges}")
        ledger_path = os.path.join(ckpt, self._STAGE2_ONLINE_IBS_LEDGER)
        ledger = {}
        if os.path.isfile(ledger_path):
            with open(ledger_path, "r", encoding="utf-8") as fh:
                ledger = json.load(fh)
        ledger.update({
            "protocol_version": _soi.STAGE2_ONLINE_IBS_PROTOCOL_VERSION,
            "layout": {"lambdas_var": lam, "window_ranges": [list(r) for r in ranges]},
            "config": {"init_f_k_kJ": {str(w): cfg["init_f_k_kJ"][w] for w in windows},
                       "n_steps": {str(w): cfg["n_steps"][w] for w in windows},
                       "update_every_frames": cfg["update_every_frames"],
                       "seed_tag": cfg["seed_tag"]},
        })
        status = ledger.setdefault("status", {})
        _atomic_write_json(ledger_path, ledger)
        self._log(f"  [在线 IBS] 窗口 {windows}，每窗步数 "
                  + "，".join(f"w{w}={cfg['n_steps'][w]}" for w in windows)
                  + f"；每 {cfg['update_every_frames']} 帧更新一次。")
        for w in windows:
            if status.get(str(w), {}).get("state") == "SAMPLED":
                continue
            try:
                run_once(
                    len(lam), lam, ranges,
                    _output_dir_override=None,
                    _checkpoint_dir_override=None,
                    _only_window_indices=[w],
                    _authoritative_window_ranges=True,
                    _resume_override=True,
                    _fixed_f_k_by_window={w: cfg["init_f_k_kJ"][w]},
                    _segment_seed_tag=cfg["seed_tag"],
                    _production_step_overrides={w: int(cfg["n_steps"][w])},
                    _online_ibs_by_window={w: {"update_every_frames": cfg["update_every_frames"]}},
                )
                status[str(w)] = {"state": "SAMPLED"}
            except (RuntimeError, ArithmeticError, openmm.OpenMMException) as err:
                self._log(f"  [在线 IBS] 窗口 {w} 失败：{err!r} ⟹ 标 FAILED，其余照常。")
                status[str(w)] = {"state": "FAILED", "error": repr(err)[:500]}
            _atomic_write_json(ledger_path, ledger)

        per_window = {}
        for w in windows:
            if status.get(str(w), {}).get("state") != "SAMPLED":
                per_window[str(w)] = None
                continue
            s_nk = np.load(os.path.join(stage_dir, f"dual_window_{w}_vdw_sampling_states.npy"))
            u_kn = np.load(os.path.join(stage_dir, f"dual_window_{w}_vdw_energies.npy"))
            fk = np.load(os.path.join(stage_dir, f"dual_window_{w}_vdw_sampling_fk.npy"))
            r = _soi.solve_per_frame_generators(s_nk.T, u_kn, fk, kt)
            per_window[str(w)] = {"delta_f_kJ": r["delta_f_kJ"], "n_frames": r["n_frames"],
                                  "min_state_ess": float(min(r["state_ess"])),
                                  "solver_converged": r["converged"]}
        ledger["per_window_full_length"] = per_window
        _atomic_write_json(ledger_path, ledger)
        done = [v for v in per_window.values() if v is not None]
        self._log("  [在线 IBS] 全长逐窗 ΔF（只作记录）："
                  + "，".join(f"w{w}={v['delta_f_kJ']:.3f}" if v else f"w{w}=FAILED"
                              for w, v in per_window.items())
                  + (f"；和 = {sum(v['delta_f_kJ'] for v in done):.3f} kJ/mol" if len(done) == len(windows) else ""))
        failed = [w for w in windows if status.get(str(w), {}).get("state") != "SAMPLED"]
        if failed:
            raise RuntimeError(f"[在线 IBS] 窗口 {failed} 采样失败（见 {ledger_path}）；修好后 --resume 只补这些窗口。")
        # 采样完成即止：流水线后面的阶段检查 / 合并求解 / ΔG_bind 都按「固定 f 的生成器」设计，
        # 不适用于在线数据。由 runabfe 接住、正常结束（不写 final_*，不跑溶剂腿）。
        raise Stage2OnlineIBSSamplingComplete(ledger_path, per_window)

    def _recalibrate_f_k_and_resample_segment(
        self,
        run_once,
        *,
        stage_dir: str,
        checkpoint_dir: str,
        window_ranges: List[Tuple[int, int]],
        lambdas_var: List[float],
        kt: float,
        segment_index: int = 2,
        source_stage_dir: Optional[str] = None,
        source_checkpoint_dir: Optional[str] = None,
        min_adjacent_shift_kJ_mol: float = 0.5,
        probe_only: bool = False,
        reanchor_cadence_steps: Optional[int] = None,
        production_step_overrides: Optional[Dict[int, int]] = None,
        only_windows: Optional[List[int]] = None,
        point_estimate_all_frames: bool = False,
        repro_fk_tilt_sign: Optional[int] = None,
    ):
        """拿**上一段的生产帧**重解 f_k，然后在独立目录里采下一段。

        为什么不是"沿用锁定 f_k 继续加帧"：warmup 判 f_k 的 loose gate 只用 200 帧、
        只要求 max|Δf−ΔF^MBAR| < 10 kJ/mol ≈ 4 kT。留下的偏置差几 kJ/mol 完全合法，
        却足以让混合系综塌向少数态（实测 window 3 的 top1%_raw_weight 到 0.38–0.49，
        单帧扛掉四成权重）。在这种 f_k 下加帧只是往同一个偏斜分布里加更多帧 ——
        绝对样本数涨、ESS **比值**不动，正是两轮 rescue 实测到的形状
        （window_2 样本翻倍后六项里五项反而变差）。

        生产帧比那 200 帧多几个数量级，重解出来的 f_k 准得多。合成对照（12 seed）：
        同样预算全花在重解后的 f_k 上，RMSE 0.060 vs 沿用旧 f_k 的 0.114。

        段2 写在 ``<stage_dir>_{segment_index}``，**不追加进原数组**：换了 f_k 之后
        两段不是同一个采样分布，混在一个数组里就分不开了。两段各自独立分析即可；
        若日后要合并，必须用 u_kn 对两个 f_k 各算一次 mixture 能量把交叉项补齐 ——
        直接把两段记录的 bias_energies 摞起来当一个采样态是错的（实测偏差 +0.12
        kJ/mol、RMSE 2.6 倍，见 tests/test_fk_recalibration_from_production.py）。

        Returns ``(stage_result, diagnostics)``；重解不出任何窗口时返回
        ``(None, diagnostics)``，调用方保持原状。
        """
        import ibs_engine as _ie

        segment_dir = f"{stage_dir.rstrip(os.sep)}_{int(segment_index)}"
        segment_ckpt = os.path.join(
            checkpoint_dir, f"segment_{int(segment_index)}"
        )
        # 🔑 **源目录 ≠ 输出目录。** 新 f_k 要从**上一段**的帧重解，不是永远从
        # 段 1 重解 —— 否则连换两次 Epoch 时，第 2 段的证据被整段丢掉，
        # 第 3 段等于把第 2 段白跑了一遍。默认仍是基准段（首次换 Epoch 的正确行为）。
        src_dir = source_stage_dir or stage_dir
        src_ckpt = source_checkpoint_dir or checkpoint_dir
        ranges = [(int(a), int(b)) for a, b in window_ranges]
        full_lambdas_coul = [0.0] * len(lambdas_var)

        # 🔑 源段可能是**部分段**：修复动作限定窗口（`only_windows`）之后，
        # 段 N 里只有被修的那几个窗口。loader 对单段要求全窗口齐全，所以必须
        # **显式**声明缺窗 —— 否则 `PROBE_REANCHOR_EPOCH` / `RECALIBRATE_FK`
        # 一取最新段就炸 IBSIncompleteStageCoverageError（真机 15:28:05 实证）。
        # 这里读的是"拿哪些窗口的帧去重解 f_k"，本来就是逐窗口独立的事，
        # 缺窗不影响其余窗口的重解 —— 与"合并求解不许截断 λ 链"是两回事。
        _src_missing = sorted(
            i for i in range(len(ranges))
            if not os.path.isfile(os.path.join(
                src_dir, f"dual_window_{i}_vdw_convergence.json"))
        )
        if _src_missing:
            self._log(
                f"  [f_k 重标定] 源段 {os.path.basename(src_dir)} 缺窗口 "
                f"{_src_missing}（部分段，已显式声明）；只用它有的窗口重解。"
            )
        restrict = None if only_windows is None else {int(x) for x in only_windows}
        # 🔑🔑 [2026-09-16 真机] **不载的窗口就别载 —— 局部动作不许吃全路径。**
        #
        # 下面那个循环本来就把 `only_windows` 之外的窗口原样 skip 掉，但它是在
        # **载完之后**才 skip 的，而 loader 对每个载入的窗口都做 fail-closed 的
        # 布局校验（态数 / λ 内容必须与当前 `ranges` 逐字相符）。于是一个只针对
        # 窗口 3 的动作会崩在窗口 4 上：
        #     [自治 5/40] 动作=PROBE_CANDIDATE_FK 窗口=[3]
        #     [自治] 执行 PROBE_CANDIDATE_FK 失败：ValueError('窗口 4 状态数与 window_ranges 不符')
        # 真机 7 个 run 同一签名（brd4_ligand1/rep1、jnk1_ligand1/rep2、
        # jnk1_ligand2/rep1-3、cyclod_ligand3/rep2、p38_ligand1/rep3）。
        #
        # 那些下游窗口过期是**设计内的合法中间态**：`INSERT_LAMBDA` 明写"本动作
        # 不采样，受影响窗口的重采由下一轮逐块发 RUN_PRODUCTION"，所以从插 λ 到
        # 下游重采完成之间，下游产物必然描述的是上一套布局。loader 的 fail-closed
        # 是对的（全路径求解绝不许吃错布局的帧），错的是**局部动作去载全路径**。
        #
        # ⚠️ `records` 的内容与语义保持逐字不变（被探针的重锚节奏逻辑消费），
        # 只是改成在载入前生成 —— 那几条记录本来也只有 `window`/`skipped` 两个键，
        # 后面的节奏逻辑是按窗口号**从盘上**读 convergence/self_support，不依赖
        # 这个窗口有没有被 loader 载进来。顺序无人消费（`_due` 恒 `sorted()`）。
        _load_excluded = set(_src_missing)
        records = []
        if restrict is not None:
            for _i in range(len(ranges)):
                if _i in restrict or _i in _load_excluded:
                    continue
                _load_excluded.add(_i)
                records.append({"window": _i, "skipped": "not_in_only_windows"})
        previous = self._load_ibs_window_outputs_from_dir(
            src_dir, ranges, full_lambdas_coul, list(lambdas_var),
            checkpoint_dir=src_ckpt,
            excluded_local_windows=sorted(_load_excluded) or None,
            window_label_prefix=f"{os.path.basename(src_dir)}_window",
            current_sampling_score_sha256=self.sampling_score_sha256,
        )

        seeds: Dict[int, Any] = {}
        for local_idx, entry in enumerate(previous):
            w_idx = int(entry.get("window_index", local_idx))
            if restrict is not None and w_idx not in restrict:
                # 🔑 **换 Epoch 是局部修复，不是全路径重来。** 已经
                # ANALYSIS_ELIGIBLE 的窗口不该被拖进新段：既白烧 GPU，又因为
                # 段聚合取「段号最大的那份」而让新的短证据顶掉旧的合格证据。
                # （正常路径下 loader 已经排除掉它们了，这里是兜底。）
                records.append({"window": w_idx, "skipped": "not_in_only_windows"})
                continue
            f_current = entry.get("f_k")
            if f_current is None:
                records.append({"window": w_idx, "skipped": "no_frozen_f_k"})
                continue
            # 🔑 必须用**采样规范**的能量。`energies.npy` 比 `sampling_states.npy`
            # 多一个逐 λ 态常数（LJ 长程尾项：在分析侧的目标能量里，不在采样
            # 哈密顿量里），逐态常数不是共模、会改变 logsumexp 的形状。而
            # `_load_ibs_window_outputs_from_dir` 只在 residual 臂返回
            # sampling_state_energies —— baseline 臂必须自己从盘上取。
            # 真实产物实测：用 sampling_states 对账 sd=0.0000，用 energies 得
            # 0.735/0.373/0.182/0.094（随解耦单调变小，就是尾项本身）。
            sampling_kj = entry.get("sampling_state_energies")
            if sampling_kj is None:
                _sp = os.path.join(
                    src_dir, f"dual_window_{w_idx}_vdw_sampling_states.npy"
                )
                if not os.path.isfile(_sp):
                    records.append({"window": w_idx, "skipped": "missing_sampling_states"})
                    continue
                _sarr = np.load(_sp, allow_pickle=False)
                # 落盘是 (frames, states)，分析侧用 (states, frames)。
                sampling_kj = (
                    _sarr.T if _sarr.shape[0] != len(entry.get("lambda_indices", []))
                    else _sarr
                )
            out = _ie.recalibrate_f_k_from_production(
                entry["u_kn"], entry["bias_energies"], entry["base_energies"],
                list(entry.get("lambda_indices", [])), float(kt),
                np.asarray(f_current, dtype=float),
                w_idx=w_idx,
                sampling_kj=sampling_kj,
                point_estimate_all_frames=bool(point_estimate_all_frames),
            )
            if out.get("error") or out.get("f_k") is None:
                records.append({"window": w_idx, "skipped": out.get("error")})
                continue
            shift = float(out["max_adjacent_shift_kJ_mol"])
            records.append({
                "window": w_idx,
                "max_adjacent_shift_kJ_mol": shift,
                "max_abs_shift_kJ_mol": out["max_abs_shift_kJ_mol"],
                # 规范对账值必须落盘：它是判断"这次重标定锚在正确的能量规范上"的
                # 唯一凭据（正确 ~1e-5/float32；~0.1-0.7 说明拿成了含 LJ 尾项的
                # energies）。第一次真机跑时它没被记下来，只能事后从数组重算。
                "f_k_consistency_sd_kJ_mol": out.get("f_k_consistency_sd_kJ_mol"),
                "n_frames_used": out["n_frames_used"],
                "statistical_inefficiency": out["statistical_inefficiency"],
                "f_k_before": [float(x) for x in out["f_k_previous_centered"]],
                "f_k_after": [float(x) for x in out["f_k"]],
            })
            # f_k 已经够准就别扰动它 —— 否则每段都白白重学一次好偏置。
            if shift >= float(min_adjacent_shift_kJ_mol):
                seeds[w_idx] = [float(x) for x in out["f_k"]]

        diagnostics = {
            "segment_index": int(segment_index),
            "segment_output_dir": segment_dir,
            "only_windows": (None if only_windows is None
                             else sorted(int(x) for x in only_windows)),
            # 落盘"这次的 f_k 是从哪一段的帧学来的"：多 Epoch 链的唯一可审计凭据。
            "source_stage_dir": src_dir,
            "min_adjacent_shift_kJ_mol": float(min_adjacent_shift_kJ_mol),
            "point_estimate_all_frames": bool(point_estimate_all_frames),
            "repro_fk_tilt_sign": repro_fk_tilt_sign,
            "windows": records,
            "reseeded_windows": sorted(seeds),
        }
        if probe_only:
            # 🔑 [2026-09-11 / PLAN P2-9h] **只判不动手的探针。**
            # 老板："判出偏斜就该更早触发重标定，少算几轮。"
            #
            # 现在的顺序是写死的（配置项名字本身就说明结构：
            # `stage2_recalibrate_f_k_on_rescue` —— 重标定挂在 rescue **之后**）::
            #
            #   5窗×250k → 解 → rescue 加帧 → 再解 → rescue 再加帧 → 再解
            #                                                → **最后才** f_k 重标定
            #
            # 而计划 §4 明写禁止这个形状：「I 与 II 之间**不排序**：按判别结果直接
            # 选类型，不做『先便宜后贵』的阶梯（证据表明 f_k 明显不符时先加帧是
            # 浪费）」。§3 判别表也早写了「Δf_k−ΔF_MBAR 带精度地明确不符 ⟹
            # 只 recalibrate f_k」。所以这不是新设计，是**已写明的规则没有执行者**。
            #
            # 加帧对偏斜无效是仓库自己的结论（`recalibrate_f_k_from_production`
            # 的 docstring：「在这种 f_k 下加帧只是往同一个偏斜分布里加更多帧 ——
            # 绝对样本数涨、ESS **比值**不动」），本轮实测复现（win0 250k→1M）::
            #
            #   N_decorrelated  40 → 182    变好
            #   absolute_ESS  1.50 → 4.80   变好
            #   ESS_ratio    0.037 → 0.0264 **变差**
            #   top1%        0.545 → 0.604  **变差**
            #
            # ⟹ 两轮 rescue 加出 1.75M 步，其中 win0 那 750k 是**已知无效**的。
            #
            # **判据不新发明**：用既有的 `stage2_f_k_recalibration_min_shift`
            # （0.5 kJ/mol）比 `max_adjacent_shift_kJ_mol`。偏斜（top1%）只是症状，
            # **位移才是直接证据**，而且它 gauge 无关（两边都减过均值）。
            #
            # **只判不动手**：不采样、不新开段、不改 `production_step_overrides`、
            # 不碰任何放行判据。改执行顺序是 `decide()` 接线时的事。
            # ⚠️⚠️ [2026-09-11 更正] **位移阈值不再是重标定的判据。**
            #
            # 先前这里用 `max_adjacent_shift_kJ_mol >= 0.5` 触发，那是**错的**，
            # 两个实测反例：
            #   · win1：段1 支撑健康（N_eff=165/1000、top1%=0.123），只因位移超 0.5
            #     被拖去重标定 ⟹ 段2 同帧同步数变成 N_eff=17.6、top1%=0.662。**纯亏**，
            #     而且管线采纳段2 之后进最终结果的是更差那份。
            #   · win2：段1 是全场最健康的（N_eff=853/2000、top1%=0.032、逐态 rawESS
            #     [1051,1370,1230,853] 全平），f_k 根本没问题；位移超阈值把它拖进段2，
            #     新 f_k 要过 200 帧 warmup 门、g=67 凑不出去相关样本，烧光最后
            #     180k（0.36 ns）**一次都没测出来** → 崩。
            #
            # 根因是两个错叠在一起：
            #   (a) **误报的触发器**：0.5 kJ/mol 对着 50~80 kJ/mol 的 f_k 量程等于"谁都超"；
            #   (b) **优化错目标的动作**：`recalibrate_f_k_from_production` 的目标函数是
            #       **占据平坦**（它自己 docstring 写的），而占据平坦不是 `p_k`
            #       可恢复性的判据 —— 对 win0（占据与支撑一起坏）它两个一起修好，
            #       对 win1（占据判塌但支撑好）它**用支撑换占据**。
            #
            # **判据换成固定节奏重锚**（老板定的 1 ns = 500k 步 @2fs）。依据：冻结的
            # f_k 会随轨迹越采越偏（"乒乓球效应"：f_k 从旧 f_k 下采到的样本里解出来
            # ⟹ 带着旧偏置的倾向 ⟹ 冻结后轨迹沿这个倾向继续走 ⟹ 样本堆到偏置偏爱
            # 的地方而不是目标态需要支撑的地方）。实测段2 win0 的脱轨点在 1.25~1.5 ns
            # （最后 25% 轨迹只把 N_eff 从 523 推到 530，权重占比 1.1%），所以 1 ns
            # 有余量。**没有哪个冻结 f_k 是"对"的，只有"还没漂太远"。**
            # 每窗口"距上次重锚已采多少步"与"是否已脱轨"，都从盘上读：
            #   · 步数 ← convergence.json 的 cumulative_production_steps
            #   · 脱轨 ← P2-9c 自检产物 dual_window_{i}_vdw_self_support.json
            #            （窗口跑完那一刻就算好了，这里直接消费）
            _steps_by_window: Dict[int, int] = {}
            _derail_by_window: Dict[int, Optional[float]] = {}
            for _r in records:
                _wi = int(_r.get("window", -1))
                _cv = None
                try:
                    with open(os.path.join(
                        src_dir, f"dual_window_{_wi}_vdw_convergence.json"
                    ), "r", encoding="utf-8") as _fh:
                        _cv = json.load(_fh)
                except (OSError, ValueError):
                    _cv = None
                _steps_by_window[_wi] = int(
                    (_cv or {}).get("cumulative_production_steps")
                    or (_cv or {}).get("actual_production_steps") or 0
                )
                _sf = None
                try:
                    with open(os.path.join(
                        src_dir, f"dual_window_{_wi}_vdw_self_support.json"
                    ), "r", encoding="utf-8") as _fh:
                        _sf = json.load(_fh)
                except (OSError, ValueError):
                    _sf = None
                _derail_by_window[_wi] = (_sf or {}).get("derail_at_trajectory_fraction")

            _cadence = int(reanchor_cadence_steps or 0)
            _due: List[int] = []
            for _r in records:
                _wi = int(_r.get("window", -1))
                _steps = int(_steps_by_window.get(_wi, 0) or 0)
                _r["steps_since_last_reanchor"] = _steps
                _r["reanchor_cadence_steps"] = _cadence or None
                _frac = _derail_by_window.get(_wi)
                _r["derail_at_trajectory_fraction"] = _frac
                _by_cadence = bool(_cadence and _steps >= _cadence)
                _by_derail = _frac is not None
                # 🔑 **谁先到用谁**：固定节奏是**上限兜底**，边际断崖是**提前触发**。
                # 实测脱轨点跨 0.40~1.80 ns（4.5 倍），固定值单独用一定是"对一半窗口
                # 太晚、对另一半偏早"。
                _r["reanchor_due"] = bool(_by_cadence or _by_derail)
                _r["reanchor_reason"] = (
                    "derail+cadence" if (_by_cadence and _by_derail)
                    else "derail_early_trigger" if _by_derail
                    else "cadence_ceiling" if _by_cadence
                    else None
                )
                if _r["reanchor_due"]:
                    _due.append(_wi)
            diagnostics["probe_only"] = True
            diagnostics["criterion"] = (
                "derail_early_trigger_or_fixed_cadence_ceiling"
            )
            diagnostics["reanchor_cadence_steps"] = _cadence or None
            diagnostics["recalibration_recommended_windows"] = sorted(_due)
            # 位移**仅报告**，不再作为判据 —— 保留是因为它仍是"f_k 漂了多远"的
            # 一个可观测量，但它既误报（量程问题）又指向优化错目标的动作。
            diagnostics["displacement_over_threshold_windows_REPORT_ONLY"] = sorted(seeds)
            diagnostics["displacement_is_not_the_trigger"] = (
                "位移超阈值不再触发重标定：0.5 对 50~80 kJ/mol 量程等于谁都超（误报），"
                "而重标定的目标函数是占据平坦、不是 p_k 可恢复性 —— win1/win2 两个"
                "实测反例见本函数注释。验收量是 N_eff,k / g_k，不是 occupancy。"
            )
            diagnostics["verdict"] = (
                "REANCHOR_DUE" if _due else "NO_REANCHOR_DUE"
            )
            diagnostics["note"] = (
                "只判不动手：本探针不采样、不新开段、不改预算、不碰放行判据。"
                "位移超阈值 = 该重标定（既有判据，非新阈值）；加帧治不了偏斜。"
            )
            if _due:
                self._log(
                    f"  [f_k 探针] **窗口 {sorted(_due)} 到重锚节奏了**"
                    f"（已采 {[_steps_by_window.get(w) for w in sorted(_due)]} 步 ≥ "
                    f"{_cadence} 步 = {_cadence * 2e-6:.2f} ns）。冻结的 f_k 会随轨迹"
                    "越采越偏，加采样有天花板 —— 实测段2 win0 最后 25% 轨迹只把 "
                    "N_eff 从 523 推到 530（权重占比 1.1%）。"
                    "位移仅供参考、**不是判据**（win1/win2 两个反例见代码注释）："
                    f"而不是先加帧：相邻位移超过 {min_adjacent_shift_kJ_mol} kJ/mol"
                    f"（逐窗口 "
                    + ", ".join(
                        f"w{r['window']}={r.get('max_adjacent_shift_kJ_mol'):.2f}"
                        for r in records if r.get("max_adjacent_shift_kJ_mol") is not None
                    )
                    + "。这一刀只报告，不改执行顺序。"
                )
            else:
                self._log(
                    f"  [f_k 探针] 没有窗口到重锚节奏（{_cadence} 步）。"
                    f"位移超阈值的窗口（仅报告，非判据）：{sorted(seeds)}。只报告。"
                )
            return None, diagnostics

        # 🔑🔑 [2026-09-15] **调用方点名了窗口时，位移不再当第二道放行闸。**
        # 探针按**固定节奏/脱轨**推荐重锚，执行器却按**相邻位移 0.5 kJ/mol** 放行
        # —— 同一个决定两套判据，而且两者读的还不是同一份数据（执行器从"有这个
        # 窗口数据的最新段"重解，探针读全量）⟹ 控制器发 RECALIBRATE_FK、执行器
        # 静默不做事、记 no-op、控制器再也不发（`_is_noop`），这条修复路径就此消失。
        # 位移那条早已被降级为**仅报告**（0.5 对 50~80 kJ/mol 的量程等于谁都超，
        # win1/win2 两个实测反例见上面探针分支的注释），留着当放行闸等于让一条
        # 已作废的判据否决控制器的决定。设计文档 §1：**唯一决策点是 `decide()`**。
        # ⚠️ `seeds` 上面那层保持"位移超阈值"的原义不动 —— 探针分支的
        # `displacement_over_threshold_windows_REPORT_ONLY` 依赖它，改了那个字段就说谎了。
        # `only_windows is None` 的旧调用方逐字保持原行为。
        if only_windows is not None:
            seeds = {
                int(r["window"]): [float(x) for x in r["f_k_after"]]
                for r in records if r.get("f_k_after")
            }
            diagnostics["release_criterion"] = "caller_named_windows"

        if not seeds:
            self._log(
                "  [f_k 重标定] 没有窗口的重解结果超过 "
                f"{min_adjacent_shift_kJ_mol} kJ/mol 相邻位移阈值 —— f_k 不是当前"
                "瓶颈，不新开采样段。逐窗口位移见诊断。"
            )
            return None, diagnostics

        self._log(
            f"  [f_k 重标定] 用 {os.path.basename(src_dir)} 的生产帧重解，"
            f"窗口 {sorted(seeds)} 的 f_k 位移超过阈值；"
            f"以新 f_k 为热启动种子在 {os.path.basename(segment_dir)} 采第 "
            f"{segment_index} 段（原目录只读，不追加）。"
        )
        # 🔑 段 2 必须**继承段 1 已经攒到的生产目标**，不能退回基础预算。
        # 第一次真机跑就是退回了：段 1 经过两轮 rescue 是 500/2000/2000/1000 帧，
        # 段 2 却重开成 500/500/500/500。两个后果，第二个更隐蔽：
        #   · 直接扔掉段 1 攒的采样；
        #   · **更短的序列会让新段在所有 g / ESS 类诊断上系统性显得更好** ——
        #     实测段 1 的 w3 全长 1000 帧 g=202.9，把它自己截到 500 帧就变成
        #     13.9/31.0，跟段 2 的 27.8 同一档。等于给这个机制内建了一个自我恭维
        #     的偏差：换了 f_k 之后"看起来"混得更快，其实只是看不见慢模态了。
        diagnostics["production_step_overrides"] = (
            dict(production_step_overrides) if production_step_overrides else None
        )
        result = run_once(
            len(lambdas_var), list(lambdas_var), ranges,
            _output_dir_override=segment_dir,
            _checkpoint_dir_override=segment_ckpt,
            _initial_f_k_by_window=seeds,
            # 判定完就已经知道是哪几个窗口，没被重播种的不重采。
            _only_window_indices=sorted(seeds),
            _production_step_overrides=(
                dict(production_step_overrides) if production_step_overrides else None
            ),
            # 只在显式给了才传：别的 run_once（测试替身）不认这个键。
            **({"_repro_fk_tilt_sign": int(repro_fk_tilt_sign)}
               if repro_fk_tilt_sign is not None else {}),
        )
        return result, diagnostics

    def _load_ibs_window_outputs_merged(
        self,
        segment_dirs: List[Tuple[str, str]],
        window_ranges,
        lambdas_coul,
        lambdas_vdw,
        *,
        excluded_local_windows=None,
        window_label_prefix: str = "window",
    ) -> List[Dict[str, Any]]:
        """按**窗口**收集全部采样段，合成多段 window entry。

        这是"相加而非替换"的入口。每个段目录各自用现有 loader 读（账本/sha256/
        f_k 与 production_entry_f_k 的一致性校验一个都不放过），再按 window_index
        归并：拼帧、拼来源标签、收齐各段冻结的 f_k。交叉能量不在这里算 —— 它必须
        等帧集在去相关之后定下来才做（见 multi_segment_analysis 的说明）。

        单段时返回的 entry 不带任何多段字段，下游走原路径，逐字不变。

        🔑 `excluded_local_windows` 可以是**每段一份**（`{段目录: 窗口集合}`），
        因为修复动作限定窗口之后，**部分段是常态不是异常**：段 N 里只有被修的那
        几个窗口。loader 对单个段要求全窗口齐全是对的（缺首/末窗会产出截断的 ΔG
        却仍报 converged=True），但那个不变量属于**合并之后的全体**，不属于单个段。
        所以这里按段显式声明缺窗，再在合并后断言"每个期望窗口至少被一个段覆盖"。
        """
        def _excl_for(out_dir):
            if isinstance(excluded_local_windows, dict):
                return excluded_local_windows.get(out_dir)
            return excluded_local_windows

        per_window: Dict[int, List[Dict[str, Any]]] = {}
        order: List[int] = []
        for seg_i, (out_dir, ckpt_dir) in enumerate(segment_dirs):
            if not os.path.isdir(out_dir):
                continue
            loaded = self._load_ibs_window_outputs_from_dir(
                out_dir, window_ranges, lambdas_coul, lambdas_vdw,
                checkpoint_dir=ckpt_dir,
                excluded_local_windows=_excl_for(out_dir),
                window_label_prefix=window_label_prefix,
                current_sampling_score_sha256=self.sampling_score_sha256,
            )
            for local_idx, entry in enumerate(loaded):
                w_idx = int(entry.get("window_index", local_idx))
                # 🔑 **采样规范能量：baseline 臂必须自己从盘上取。**
                # `_load_ibs_window_outputs_from_dir` 只在 residual 臂返回
                # `sampling_state_energies`；不补这一步，多段合并在任何 baseline
                # 跑上都会被下面那道 fail-closed 挡死（它挡得对 —— `energies.npy`
                # 比 `sampling_states.npy` 多一个逐 λ 态常数（LJ 长程尾项），
                # 逐态常数不是共模、会改变 logsumexp 的形状）。
                # 落盘是 (frames, states)，分析侧要 (states, frames)。
                if entry.get("sampling_state_energies") is None:
                    _sp = os.path.join(
                        out_dir, f"dual_window_{w_idx}_vdw_sampling_states.npy")
                    if os.path.isfile(_sp):
                        _sarr = np.load(_sp, allow_pickle=False)
                        _nstates = len(entry.get("lambda_indices") or [])
                        entry["sampling_state_energies"] = (
                            _sarr.T if (_nstates and _sarr.shape[0] != _nstates)
                            else _sarr
                        )
                entry["_segment_index"] = seg_i
                entry["_segment_dir"] = out_dir
                if w_idx not in per_window:
                    per_window[w_idx] = []
                    order.append(w_idx)
                per_window[w_idx].append(entry)

        merged: List[Dict[str, Any]] = []
        for w_idx in order:
            parts = per_window[w_idx]
            if len(parts) == 1:
                parts[0].pop("_segment_index", None)
                parts[0].pop("_segment_dir", None)
                merged.append(parts[0])
                continue
            if any(p.get("sampling_state_energies") is None for p in parts):
                raise RuntimeError(
                    f"窗口 {w_idx} 有 {len(parts)} 段采样，但某段缺 "
                    "sampling_state_energies；多段合并的交叉能量必须从采样规范重建，"
                    "不能用含逐 λ 态 LJ 尾项的 energies 代替。拒绝合并。"
                )
            base = dict(parts[0])
            base["u_kn"] = np.hstack([np.asarray(p["u_kn"]) for p in parts])
            base["bias_energies"] = np.concatenate(
                [np.asarray(p["bias_energies"]).ravel() for p in parts]
            )
            base["base_energies"] = np.concatenate(
                [np.asarray(p["base_energies"]).ravel() for p in parts]
            )
            base["sampling_state_energies"] = np.hstack(
                [np.asarray(p["sampling_state_energies"]) for p in parts]
            )
            base["sampling_source_id"] = np.concatenate([
                np.full(np.asarray(p["bias_energies"]).size, i, dtype=np.int64)
                for i, p in enumerate(parts)
            ])
            base["sampling_segment_f_k"] = [
                np.asarray(p["f_k"], dtype=float) for p in parts
            ]
            base["sampling_segment_provenance"] = [
                {
                    "segment_index": int(p["_segment_index"]),
                    "source_dir": p["_segment_dir"],
                    "n_frames": int(np.asarray(p["bias_energies"]).size),
                }
                for p in parts
            ]
            # 多段窗口没有单一 f_k；留着会被下游当成"这批帧的偏置"误用。
            base.pop("f_k", None)
            base.pop("production_segments", None)
            base.pop("_segment_index", None)
            base.pop("_segment_dir", None)
            merged.append(base)
        return merged

    def _ligand_conformer_diagnostics(self) -> Optional[Dict[str, Any]]:
        """[P0-12a] 从**去电荷 replica 轨迹**算这条腿的配体构象系综。

        为什么取 decharging 而不是 vanishing：只有去电荷阶段落了 replica 轨迹
        （`decharging/decharging_rep*.dcd`），而且那正是配体全强度 vdW、构象自由
        演化的阶段 —— 塌缩就是在这里被发现的。vanishing 阶段配体的 vdW 在逐步关掉，
        构象本身已不再有物理意义。

        只读、失败不阻断：算不出来就返回 `None` 并让跨腿门记 `not_evaluated`
        ——"判不了门"必须与"门过了"区分开（与 §9 质量门同一条纪律）。
        """
        try:
            import glob

            import mdtraj as md

            pattern = os.path.join(self.output_dir, "decharging", "decharging_rep*.dcd")
            files = sorted(glob.glob(pattern))
            if not files:
                return None
            ligand = sorted(int(i) for i in (self.ligand_indices or []))
            if len(ligand) < 2:
                return None
            mdtop = md.Topology.from_openmm(self.topology)
            # 只读配体那几十个原子：整条轨迹搬进内存对膜体系是几百 MB。
            local = {g: i for i, g in enumerate(ligand)}
            heavy_local = [
                local[g]
                for g in ligand
                if (mdtop.atom(g).element is not None
                    and mdtop.atom(g).element.mass >= CO_ALCHEMICAL_ION_ANCHOR_MIN_MASS_AMU)
            ]
            if len(heavy_local) < 2:
                return None
            masses = [
                float(mdtop.atom(g).element.mass) if mdtop.atom(g).element else 0.0
                for g in ligand
            ]
            # §3.0 的"内部氢键"代理量：N/O 重原子对，键路径隔 ≥ 4 键。
            polar_pairs = self._ligand_internal_polar_pairs(mdtop, ligand, local)

            chunks = []
            per_replica = []
            for path in files:
                traj = md.load(path, top=mdtop, atom_indices=ligand)
                arr = np.asarray(traj.xyz, dtype=np.float64)
                chunks.append(arr)
                # 逐 replica 均值单独记：整体分布看不出"12 个 replica 全挤在同一个
                # 窄basin 里"这件事，而那正是 2026-08-04 那次一眼就能认出塌缩的证据
                # （实测 0.657–0.672 nm，σ=0.005）。诊断量，不进门。
                rep = ligand_conformer_metrics(
                    arr, heavy_local, masses_amu=masses, polar_pairs=polar_pairs
                )
                per_replica.append(
                    float(np.mean(rep["max_internal_heavy_distance_nm"]))
                )
            xyz = np.concatenate(chunks, axis=0)
            metrics = ligand_conformer_metrics(
                xyz, heavy_local, masses_amu=masses, polar_pairs=polar_pairs
            )
            summary = ligand_conformer_summary(
                metrics,
                leg=str(getattr(self, "environment_type", "") or "unknown"),
                source=f"decharging_replicas:{len(files)}_files:{xyz.shape[0]}_frames",
            )
            summary["n_replica_files"] = len(files)
            summary["per_replica_mean_max_internal_heavy_distance_nm"] = per_replica
            summary["per_replica_spread_nm"] = (
                float(max(per_replica) - min(per_replica)) if per_replica else None
            )
            return summary
        except Exception as exc:  # noqa: BLE001
            self._log(
                f"  [WARN] [P0-12a] 配体构象诊断未能计算（{type(exc).__name__}: {exc}）；"
                "跨腿构象门将记为 not_evaluated（不会伪装成通过）。"
            )
            return None

    @staticmethod
    def _ligand_internal_polar_pairs(mdtop, ligand, local) -> List[Tuple[int, int]]:
        """配体内 N/O 重原子对（局部索引），且键路径隔 ≥ 4 键。

        用键图算隔离度而不是"隔 3 个原子"：环状体系里序号相邻不等于键路径相邻。
        """
        import collections

        ligand_set = set(ligand)
        adj = collections.defaultdict(set)
        for a, b in mdtop.bonds:
            if a.index in ligand_set and b.index in ligand_set:
                adj[a.index].add(b.index)
                adj[b.index].add(a.index)
        polar = [
            g
            for g in ligand
            if mdtop.atom(g).element is not None
            and mdtop.atom(g).element.symbol in ("N", "O")
        ]
        pairs: List[Tuple[int, int]] = []
        for i, gi in enumerate(polar):
            # BFS 求键路径距离（只在配体内部走）
            dist = {gi: 0}
            queue = collections.deque([gi])
            while queue:
                cur = queue.popleft()
                if dist[cur] >= LIGAND_INTERNAL_POLAR_MIN_BOND_SEPARATION:
                    continue
                for nxt in adj[cur]:
                    if nxt not in dist:
                        dist[nxt] = dist[cur] + 1
                        queue.append(nxt)
            for gj in polar[i + 1:]:
                if dist.get(gj, 99) >= LIGAND_INTERNAL_POLAR_MIN_BOND_SEPARATION:
                    pairs.append((local[gi], local[gj]))
        return pairs

    def _stage_protocol_key(
        self,
        stage_name: str,
        potential_type: str,
        boresch_params: Optional[Dict],
        decharge_method: str = "pme",
        n_states: Optional[int] = None,
        dexp_params: Optional[Dict] = None,
        final_gate_thresholds: Optional[Dict] = None,
    ) -> Dict:
        """
        双λ阶段结果缓存的"协议指纹"。

        之前 stage1/stage2 的 resume 判定只比较 n_states，同一个 output 目录里
        换了 decharge_method（比如从默认 pme 切到实验性 shadow_ibs）、potential_type
        或 Boresch 开关之后再 --resume，n_states 不变的话会直接复用旧协议算出来的
        stage 结果，而不会报错或重算——这是一个真实的静默串协议 bug，不是假设的
        边界情况。这里把决定"这个 stage 结果是用什么协议算出来的"的关键字段收敛
        成一个可比较的 dict，连同 n_states 一起写进 stage 缓存文件，resume 时逐字
        段比较，任何一项不一致都视为缓存失效、强制重新采样。
        """
        run_config = dict(getattr(self, "_last_run_config", {}) or {})
        run_config.pop("resume", None)
        # 🔑 [2026-09-11] 残差只改 vanishing 的 Hamiltonian（判据见
        # `RESIDUAL_SAMPLING_STAGES`）。它有**两条**进指纹的路径：这里的
        # run_config（`run_full_pipeline` 会往 `_last_run_config` 里塞
        # `residual_sampling`）和下面显式插入的 `_residual_payload`。两条都得收窄，
        # 否则打开开关会让 decharging 的 stage 缓存无谓失配、整段约 28 分钟白重跑。
        # 关着的时候 `residual_sampling_protocol_payload()` 返回 None、run_config 里
        # 也没这个键，两条路径都是 no-op ⟹ 既有指纹逐位不变。
        if stage_name not in RESIDUAL_SAMPLING_STAGES:
            run_config.pop("residual_sampling", None)
        run_config.pop("run_equilibration", None)
        # 🔑 [2026-09-01] `allow_untrusted_stage_results` 是**执行策略**，不是身份。
        #
        # 整个 run_config 是逐字段进指纹的，所以任何新加的顶层键/kwargs 键都会让
        # 全部 stage 缓存失配、重跑 GPU（实测代价：Stage 1 约 28 分钟 + 6 个
        # vanishing 窗口全部重采样）。这个开关只决定"质量门没过时是中止还是标记
        # 为 results_untrusted 继续"——它不改变任何被计算出来的数、不动 Hamiltonian、
        # 不动采样协议。同一份轨迹在开关两种取值下算出的 ΔG 逐位相同。
        # 因此它必须和 resume/run_equilibration 一样被剔除。
        # （这是仓库里反复出现过的同一类 bug：把执行历史/策略混进身份键。）
        run_config.pop("allow_untrusted_stage_results", None)
        _rc_kwargs = run_config.get("kwargs")
        if isinstance(_rc_kwargs, dict) and "allow_untrusted_stage_results" in _rc_kwargs:
            _rc_kwargs = dict(_rc_kwargs)
            _rc_kwargs.pop("allow_untrusted_stage_results", None)
            run_config["kwargs"] = _rc_kwargs
        run_config = _strip_non_identity_kwargs(run_config)
        run_config = _scope_stage2_lcr_switch(run_config, stage_name)
        payload = {
            "kind": "dual_lambda_stage",
            "stage_name": stage_name,
            "potential_type": str(potential_type),
            "dexp_params": dexp_params,
            # 🔑 [2026-09-01] 必须用收窄口径，不能放整个 boresch_params。
            # 仓库里另外四处（含 stage0，2026-08-27 就修过同一问题）都走
            # `_preopt_boresch_protocol_payload`，只有这里落下了。
            # 后果：`boresch_params` 里带 `last_frame_geometry_diagnostic` 这类**诊断**
            # 字段，而首次提交路径 `_commit_ensemble_boresch_equilibrium` 会塞进去、
            # resume 复用已提交值的分支不会再补 —— 两条路径产出的字典形状永远对不上。
            # 实测（4W53 resume_v3.log）：Stage 1 结果缓存因
            # `boresch_params.last_frame_geometry_diagnostic: 缓存={...} -> 当前='<missing>'`
            # 判失配，整段 Stage 1（约 28 分钟）白重跑，而真正决定 Hamiltonian 的
            # 锚点原子/平衡值/力常数逐位相同。
            # 收窄函数只保留 receptor_indices / ligand_indices / equilibrium_values /
            # force_constants —— 正是它 docstring 说的"改变对同一个限制力的**说明**，
            # 不该导致重跑"。
            "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
            "decharge_method": str(decharge_method) if stage_name == "decharging" else "n/a",
            "requested_n_states": None if n_states is None else int(n_states),
            # 🔑🔑 [2026-09-16] **冻结验证的预算必须进指纹。**
            # `IBS_LOCAL_MBAR_GATE_MAX_BATCHES`（单个冻结周期的批数硬上限）决定一个
            # 窗口是"通过"还是"无法判定"，因此决定 stage 结果里有没有那个窗口。
            # 它先前是个**纯模块级常量、不在任何指纹里** ⟹ 把它从 15 改成 40 之后，
            # 旧的 15-协议 stage 结果会被**静默复用**，两份不同协议的产物并排躺着
            # 而缓存系统一声不吭。做「固定预算」对照实验时这会直接毁掉可比性。
            # ⚠️ 只进**stage 结果**这一层：窗口**轨迹**与它无关（冻结验证的样本
            # 与生产严格隔离、不计入生产帧），所以 `_stage_window_sampling_identity`
            # 里把它一并摘掉 —— 与 `final_*` 那批门槛同一条原则，代价见那段注释。
            "ibs_local_mbar_gate_max_batches": int(
                _ie_gate_budget_for_protocol_key()),
            "run_config": run_config,
            "temperature_K": self.temperature.value_in_unit(unit.kelvin),
            "pressure_bar": self.pressure.value_in_unit(unit.bar),
            "ligand_indices": [int(i) for i in self.ligand_indices],
            # Constraint/Jacobian protocol: the present target is the same
            # constrained Hamiltonian at both endpoints.  Record the ligand
            # constraint + mass identity so HMR or a changed constrained bond
            # cannot silently reuse a completed stage cache.
            "constraint_identity": constraint_identity_fingerprint(
                self.system, self.ligand_indices
            ),
            "charge_transfer_reservoir_correction": getattr(
                self, "charge_transfer_reservoir_correction", None
            ),
            "system_xml_sha256": _system_xml_hash(self.system),
            "topology_sha256": _topology_hash(self.topology),
            # 🔑 [2026-08-05 修] 曾经这里还有 `coordinates_nm_sha256`。删掉理由与
            # `stage0_protocol_key`（同文件，稍后定义）完全一样：`self.positions`
            # 在"本次调用刚做完预平衡/Boresch 再平衡"与"resume 时读 DCD/rebalance
            # 轨迹末帧"两条路径下，即使描述同一段已完成的物理轨迹也会产生不同的
            # 坐标数组（前者在 run_full_pipeline 第 1 节额外叠了 2000 步最小化，
            # 后者没有），导致这份"stage 是否已完成"的聚合缓存在每次跨进程 resume
            # 都被判失效——实测曾让本该复用的 decharging 预优化缓存在 resume 时
            # 被无谓地整段重算。坐标/构型是否还对得上，已经由
            # `boresch_equilibrium_committed.json` 的 σ 偏差核对和预平衡自己的
            # completed 门守住，不需要在这里再叠一份对实现细节（有没有跑那额外
            # 2000 步）比坐标数组的强判据。
            #
            # 🔑 [2026-08-24 修] 这里曾经还有 `"code_sha256": _code_hash()`。删掉
            # 理由与 stage0 attachment/`_is_pme_u_kn_cache_compatible`（同文件）完全一样：
            # 这是对 4 个整份 `.py` 文件内容取的哈希，任何一行不相关的改动（哪怕只是
            # 修一处吞异常的 bug、加一行注释）都会让它变化，导致 stage1/stage2 的
            # "completed" 缓存在 resume 时被判失效、整段重新采样——这正是前两处
            # 已经踩过并修掉的同一个问题，只是这里当时漏改了。比较逻辑那一侧改用
            # `_protocol_fingerprint_ignoring_code_hash` 兼容还带着旧字段的历史缓存。
            "aces_softcore_params": ACESoftcorePotential.optimize_alpha(
                len(self.ligand_indices)
            ),
            # 🔑 stage1/stage2 的"completed"缓存是聚合过的最终 ΔG/误差，命中时完全
            # 不会碰每窗口的 base/bias 文件，也就绕过了 run_all_windows 里的
            # wca_accounting_version 校验。必须把这个版本号也编进协议指纹，否则
            # WCA base/bias 记账口径变了之后，旧的"completed"缓存还会被当成有效
            # 结果直接复用，静默沿用旧口径算出来的 ΔG。
            "wca_accounting_version": WCA_ACCOUNTING_VERSION,
            # 🔑 同理：IBS 偏置预热/冻结协议（是否满足严格收敛判据才放行进生产、
            # 生产阶段是否冻结 f_k）变了之后，旧协议下产出的 stage 结果同样不能
            # 被当成有效缓存直接复用。
            "ibs_bias_protocol_version": IBS_BIAS_PROTOCOL_VERSION,
            # 🔑 [non_mutating_v1] 采样修复策略必须进入协议指纹：旧的变异策略
            # （fixed-H 探针 + 就地重校准 f_k + 拆窗/插 λ）产出的 stage 结果，其
            # f_k/λ 网格来源与非变异策略不同一个参考系，绝不能被非变异策略的
            # run 静默复用；也防止旧策略下写好的 "completed" 缓存在进入非变异
            # early-return 之前就把 stage 跳过。
            "sampling_repair_policy": "non_mutating_v1",
            "thermodynamic_path_protocol_version": (
                THERMODYNAMIC_PATH_PROTOCOL_VERSION
                if stage_name == "vanishing"
                else "n/a"
            ),
            # 🔑 [P1 修复] 最终收敛门（GlobalMBARAnalyzer.solve_stage_integrated
            # 的 final_min_ess_ratio/final_min_absolute_ess/
            # final_min_decorrelated_samples/final_max_uncertainty_kJ_mol）的
            # 实际生效阈值必须编进协议指纹——这些是决定"这个 stage 结果算不算
            # 收敛"的关键参数，改了阈值（无论是用户显式传参还是代码默认值本身
            # 变化）而不让旧的"completed"缓存失效，等于允许一个用旧的、更宽松
            # 门槛判定过关的结果继续被当成通过了新门槛。传入调用方实际解析出的
            # 阈值字典（而不是只看用户是否显式传参），这样即使只是代码默认值本身
            # 变了，缓存也会正确失效。
            "final_gate_thresholds": final_gate_thresholds,
            # 🔑 [LIGAND_COM_RESTRAINT_PROTOCOL_VERSION] Group 5 配体 COM 限制力的
            # 有无直接改变**采样 Hamiltonian**，且它对 stage1/stage2 同时生效（该力
            # 只在没有 Boresch 锚定时添加，即溶剂腿两个 stage 都有）。所以这一项必须
            # 无条件进指纹，不能只挂在 vanishing 上——否则 v1 下采的溶剂腿 stage1
            # "completed" 缓存会在 v2 下被静默复用。`_system_xml_hash(self.system)`
            # 哈希的是**输入**体系，抓不到窗口组装阶段的这个差异。
            "ligand_com_restraint_protocol_version": (
                LIGAND_COM_RESTRAINT_PROTOCOL_VERSION
            ),
            # 🔑 [P0-01, 2026-08-30] PME decharging 的 Hamiltonian 协议身份。
            # `_system_xml_hash(self.system)` 哈希的是**输入**体系，抓不到
            # decharging 腿在窗口组装阶段对 System 副本做的改写（粒子 charge
            # offset + L–L exception 口径）。v2 会把普通 L–L 对补成 exception
            # 来冻结内部库仑，但 OpenMM 的 exception 不走普通非键的 cutoff/PME
            # 处理，λ=1 物理端点因此被改写（tests/test_pme_decharge_endpoint_
            # equivalence.py 实测复现）；v4 撤销补对、普通对内部库仑随 λ 湮灭，
            # 并将同一端点口径传递到 Stage 2 Group 2 以闭合 seam。
            # [v5，2026-09-14] 湮灭那一半是缺陷（两腿 ⟨U_intra⟩ 差 −88.7 kJ/mol
            # = 某体系 ΔG_bind 的全部误差），改为 couple-intramol=no：(1-λ²) 的
            # CustomBondForce 把普通 ≥1-5 L–L 库仑补回全强度，Stage 2 用同一份
            # 对表、前缀取 1。**stage1 与 stage2 的哈密顿量都变了**，所以本键
            # 无条件进指纹这件事在 v5 下同样是必需的。
            # 这改变 decharging 腿的逐腿 ΔG（以及 charge-transfer handoff 下
            # vanishing 的烘焙端点），所以无条件进指纹，让旧 stage 缓存整体失效。
            "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
        }
        # 🔑 [2026-08-31 P1] 换 repeat_seed 必须让这层缓存失配。
        # 内层 `_remd_sampling_fingerprint` 早就带 seed_contract，但**外层早退发生
        # 在内层指纹执行之前**：single/2D 的 resume 分支只比 `protocol_key`
        # 就直接 `sample_result = cached_sample`，stage/顶层 completed 缓存与
        # `final_results.json` 顶层早退同理。于是同一 output 目录改 repeat_seed
        # 后 --resume，会把旧 repeat 的聚合 ΔG 当本次结果返回，内层 DCD 指纹
        # 根本没机会生效（P1-18 修复说明里明确的威胁模型）。
        # 沿用本文件既有的 `_residual_payload` 条件插入惯用法：ledger 为 None
        # 时不插入该键，未启用 repeat-seed 的运行指纹逐位不变。
        _seed_contract = self.seed_contract_identity()
        if _seed_contract is not None:
            payload["seed_contract"] = _seed_contract
        if stage_name in RESIDUAL_SAMPLING_STAGES:
            _residual_payload = self.residual_sampling_protocol_payload()
            if _residual_payload is not None:
                payload["residual_sampling"] = _residual_payload
        # 🔑 [MEM-00h] This is deliberately a Stage 2-only cache gate.  The
        # softcore cutoff/switching change does not alter the Stage 1
        # charging Hamiltonian, Boresch attachment, pre-equilibration, or the
        # C1 Na-charging trajectory, so do not put this field in their cache
        # identities.
        if stage_name == "vanishing":
            payload["vdw_nonbonded_protocol_version"] = (
                VDW_NONBONDED_PROTOCOL_VERSION
            )
            # 🔑 [INDEPENDENT_ENDPOINT_PROTOCOL_VERSION] 端点段的采样协议版本。
            # 开关和步数等配置项已经通过 run_config["kwargs"] 进了指纹，但**代码
            # 侧**的协议变化（例如空腔水判据、去相关序列选择、湿/干门的判据）不会
            # 体现在配置里；没有这一项的话，改了采样协议而 stage 缓存照常复用，
            # 等于让旧协议算出来的数继续冒充新协议的结果。
            payload["independent_endpoint_protocol_version"] = (
                INDEPENDENT_ENDPOINT_PROTOCOL_VERSION
            )
        # 🔑 [Stage2 charge-transfer handoff，2026-08-11] 只在这条路线真的
        # 会被触发时才写入——中性配体（当前唯一生产路径）的指纹不受影响，
        # 旧缓存不会被误判失效。判据与 `_run_dual_lambda_stage` 里实际执行
        # baking 的判据是同一个函数（`_charge_transfer_vanishing_handoff_active`），
        # 不是两处各写一份。
        if stage_name == "vanishing" and self._charge_transfer_vanishing_handoff_active():
            payload["charge_transfer_vanishing_handoff_protocol_version"] = (
                CHARGE_TRANSFER_VANISHING_HANDOFF_PROTOCOL_VERSION
            )
        # 🔑 [B6 / memtodolist §6.4] 新 LJ 色散协议必须进 resume gate：换了
        # dispersion_protocol 之后，炼金 ligand–environment 的均匀密度 LRC 从"加"
        # 变成"不加"，u_kn 口径就变了，旧的 "completed" stage 缓存不能再复用。
        #
        # 只在**非 legacy**时写入这个键：`legacy_uniform_density_lrc` 是本改动前
        # 唯一存在的协议，对它保持沉默才能让已有生产 stage 缓存继续有效（§7.7）。
        _dispersion = getattr(self, "dispersion_protocol", None)
        if _dispersion and _dispersion != DISPERSION_PROTOCOL_LEGACY_UNIFORM_LRC:
            payload["dispersion_protocol"] = str(_dispersion)
            # 🔑 [B6-FIX 2026-08-04] 光有协议名不够：同一个 `ff_native_isotropic_lrc`
            # 在**溶剂腿**（均匀体相水，加解析尾项）与**膜复合物腿**（口袋不均匀，
            # 不加）下是两个不同的 u_kn 口径。所以把**实际生效的决定**也写进指纹。
            #
            # 只在决定为 True 时写：本改动之前，任何非 legacy 协议的实际行为都是
            # "不加"，所以对 False 保持沉默 ⟹ 那些已产出的 stage 缓存（行为未变）
            # 继续有效；而行为**真的变了**的那一类（膜运行的溶剂腿，从"不加"变成
            # "加"）指纹必然改变、旧缓存被正确拒绝。legacy 路径一个键都不写，
            # 可溶生产基线的缓存不受影响（§7.7）。
            _leg_lrc = ibs_lj_tail_lrc_is_applicable(
                potential_type,
                _dispersion,
                getattr(self, "environment_type", None),
            )
            if _leg_lrc:
                payload["alchemical_uniform_density_lrc"] = True
        if getattr(self, "_coion_runtime_identity", None) is not None:
            payload["co_alchemical_ion_runtime_identity"] = (
                self._coion_runtime_identity
            )
        payload.update(_stage_analysis_protocol_versions(stage_name))
        return _protocol_fingerprint(payload)

    def _preopt_protocol_key(
        self,
        stage_name: str,
        potential_type: str,
        boresch_params: Optional[Dict],
        decharge_method: str = "pme",
        dexp_params: Optional[Dict] = None,
        requested_n_states: Optional[int] = None,
        pilot_n_steps_per_state: Optional[int] = None,
        pilot_finite_difference_delta: Optional[float] = None,
        derived_path_params: Optional[Dict] = None,
    ) -> Dict:
        """λ 路径预优化（optimize_stage1_decharging/optimize_stage2_vanishing）
        专用的、范围更窄的协议指纹——只保留真正影响"这次预优化测到的 dU/dλ
        路径还有效吗"的字段，故意不包含 `_stage_protocol_key` 里那些只跟
        *实际生产采样*相关、预优化根本不会碰到的字段：
          - `wca_accounting_version`：管 base/bias 力组切分记账口径，预优化
            没有这个概念（探针系统只有一个 group1 力 + 有限差分，没有
            base/bias 拆分）。
          - `ibs_bias_protocol_version`：管 IBS SGD 学习/冻结验证协议，预优化
            完全不涉及 IBS bias/f_k。
          - `final_gate_thresholds`：管最终聚合 ΔG 是否通过收敛门，是 stage
            完成之后才有意义的判据，预优化阶段还没有任何 ΔG 可言。
          - 完整版 `code_sha256` / 任意源文件 hash：预优化 Hamiltonian 的变化
            通过显式 `PREOPT_HAMILTONIAN_PROTOCOL_VERSION` 管理；在
            abfe_core.py 增加无关的 provenance/cache helper 不会触发重算。
        `thermodynamic_path_protocol_version` 仍然保留：它是预优化算法本身
        的版本号，理应让这份指纹随之变化。
        """
        stage_name = str(stage_name)
        last_config = dict(getattr(self, "_last_run_config", {}) or {})
        if requested_n_states is None:
            requested_n_states = last_config.get("n_states_per_stage")
        if pilot_n_steps_per_state is None:
            pilot_n_steps_per_state = 10000
        if pilot_finite_difference_delta is None:
            pilot_finite_difference_delta = (
                0.01 if stage_name == "vanishing" else "n/a"
            )
        payload = {
            "kind": "dual_lambda_preopt",
            "stage_name": stage_name,
            "preopt_hamiltonian_protocol_version": PREOPT_HAMILTONIAN_PROTOCOL_VERSION,
            "potential_type": str(potential_type),
            "dexp_params": dexp_params,
            "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
            "requested_n_states": (
                None if requested_n_states is None else int(requested_n_states)
            ),
            "pilot_n_steps_per_state": int(pilot_n_steps_per_state),
            "pilot_finite_difference_delta": pilot_finite_difference_delta,
            "temperature_K": self.temperature.value_in_unit(unit.kelvin),
            "ligand_indices": [int(i) for i in self.ligand_indices],
            "system_xml_sha256": _system_xml_hash(self.system),
            "topology_sha256": _topology_hash(self.topology),
            "charge_transfer_reservoir_correction": getattr(
                self, "charge_transfer_reservoir_correction", None
            ),
            # 🔑 [2026-08-05 修] 同 `_stage_protocol_key`/`stage0_protocol_key`：
            # 不放 `coordinates_nm_sha256`。这份指纹本来就是刻意收窄过的
            # （见上面的 docstring："这样修 ibs_engine.py/abfe_pipeline.py 里跟
            # 预优化无关的 bug 不会连带让这份要跑好几个小时的预优化缓存失效"）——
            # 但收窄时漏看了这一项：`self.positions` 在"刚做完预平衡/Boresch 再
            # 平衡"与"resume 时读轨迹末帧"两条路径下产生不同坐标数组（前者多叠了
            # 一次 2000 步最小化），恰恰是 docstring 想避免的那种"跟预优化本身无关
            # 的实现细节波动却让这份小时级缓存失效"。
            "aces_softcore_params": ACESoftcorePotential.optimize_alpha(
                len(self.ligand_indices)
            ),
            "thermodynamic_path_protocol_version": (
                THERMODYNAMIC_PATH_PROTOCOL_VERSION
                if stage_name == "vanishing"
                else "n/a"
            ),
            # 🔑 [2026-09-10 缓存两层拆分 · 第 1 层：原始 pilot 测量] 采样语义。
            #
            # 2026-09-10 起加密点从**相邻高 λ 端点**恢复状态后续接采样，而不是
            # 从主 pilot 结束时的 λ=0（配体完全解耦）构型跳回 λ≈0.99
            # （见 abfe_preoptimizer._refine_pilot_grid_in_steep_segments）。
            # 这改变了 pilot 测到的分布本身 ⟹ 旧缓存的 metric_g / mean_dU_dlambda
            # 不能冒充新语义的结果。
            #
            # 用**语义字段**而不是升协议版本号来失效：它只失效"采样语义真的变了"
            # 的那些缓存，比升号精确；旧缓存没有这个键，下面
            # `_split_preopt_protocol_key()` 会把它读成 legacy 值。
            "pilot_traversal": PILOT_TRAVERSAL_SEMANTICS,
        }
        # 🔑 [缓存两层拆分 · 第 2 层：派生路径] 这几个键**只影响布点与分窗**，
        # 不影响 pilot 测到的任何东西。它们原来根本不在指纹里 —— 改了
        # `stage2_final_n_states` 再 resume，`protocol_match` 仍然成立，整段
        # Stage 2 会用**旧 λ 路径**重采，而落盘的 protocol_key 记的是新配置。
        # 现在纳入指纹，但归到第 2 层：只有它们变时，可以从旧 pilot **离线重算**
        # （`abfe_preoptimizer.recompute_vanishing_path_from_cached_pilot`），
        # 不必重烧 GPU。
        if stage_name == "vanishing":
            derived = dict(derived_path_params or {})
            for name in _PREOPT_DERIVED_PATH_KEYS:
                payload[name] = derived.get(name)
            # 可选派生键：没设就**一个字段都不加**，既有指纹逐位不变。
            for name in _PREOPT_DERIVED_PATH_KEYS_OPTIONAL:
                if derived.get(name) is not None:
                    payload[name] = derived[name]
        if getattr(self, "_coion_runtime_identity", None) is not None:
            payload["co_alchemical_ion_runtime_identity"] = (
                self._coion_runtime_identity
            )
            payload["coion_probe_hamiltonian_protocol_version"] = (
                COION_PREOPT_HAMILTONIAN_PROTOCOL_VERSION
            )
        return _protocol_fingerprint(payload)

    @staticmethod
    def _preopt_cache_matches_ignoring_code_hash(
        cached_protocol: Optional[Dict], fresh_preopt_key: Dict
    ) -> bool:
        """Accept a legacy broad preopt cache only after a physical projection.

        Old caches contain a whole-file ``preopt_code_sha256``, a full
        ``run_config`` and a diagnostic-rich Boresch dict.  Those fields cannot
        be compared to the new narrow schema directly.  This migration path
        deliberately ignores the old code hash and compares only the fields that
        can be reconstructed as actual pilot inputs; it then rewrites the cache
        with the new explicit protocol key.
        """
        if not isinstance(cached_protocol, dict) or not isinstance(fresh_preopt_key, dict):
            return False
        cached_payload = cached_protocol.get("payload")
        fresh_payload = fresh_preopt_key.get("payload")
        if not isinstance(cached_payload, dict) or not isinstance(fresh_payload, dict):
            return False
        # Backward-compatible behavior for callers still comparing two old
        # broad-schema keys.  Production now emits the explicit version schema
        # below, but keeping this branch avoids surprising library callers.
        if "preopt_code_sha256" in fresh_payload:
            for key, fresh_value in fresh_payload.items():
                if key in {"kind", "preopt_code_sha256"}:
                    continue
                if key in ("pilot_traversal",) + tuple(_PREOPT_DERIVED_PATH_KEYS):
                    continue
                if key not in cached_payload or cached_payload[key] != fresh_value:
                    return False
            return "preopt_code_sha256" in cached_payload
        # Missing optional fields mean the feature did not exist. They may
        # migrate only to an explicitly inactive value, never to a Hamiltonian
        # that enables the feature. Do not wildcard version or physical fields.
        inactive_defaults = {"charge_transfer_reservoir_correction": None, "co_alchemical_ion_runtime_identity": None}
        # 🔑 [2026-09-10] 这个比较器只看得到指纹、看不到缓存正文，所以它**不判**
        # 两件需要正文才能判的事，交给调用点：
        #   * `pilot_traversal`（采样语义）——旧缓存没有这个键，但它是否真的"不同"
        #     取决于那份 pilot 里到底有没有加密点（没有的话语义没起过作用）。
        #     判定在 run_full_pipeline 的接受块里，它能读 path_diagnostics。
        #   * 第 2 层派生键——它们不影响 pilot 测量，只影响布点分窗，
        #     不匹配时走离线重算而不是重跑。
        # 把两者都从比较里摘掉，这个函数就回到它本来的职责：
        # "除了 code hash，物理/协议输入是不是同一套"。
        _layered_out = ("pilot_traversal",) + tuple(_PREOPT_DERIVED_PATH_KEYS)
        if "preopt_code_sha256" not in cached_payload:
            projected = dict(cached_payload)
            expected = dict(fresh_payload)
            projected.pop("code_sha256", None)
            expected.pop("code_sha256", None)
            for _name in _layered_out:
                projected.pop(_name, None)
                expected.pop(_name, None)
            for key, default in inactive_defaults.items():
                projected.setdefault(key, default)
                expected.setdefault(key, default)
            return projected == expected
        # Old broad caches must prove all inputs through their recorded config.

        stage_name = str(fresh_payload.get("stage_name", ""))
        legacy_run_config = cached_payload.get("run_config")
        if not isinstance(legacy_run_config, dict):
            return False
        legacy_kwargs = legacy_run_config.get("kwargs")
        if not isinstance(legacy_kwargs, dict):
            legacy_kwargs = {}

        def _legacy_requested_n_states():
            stage_key = "stage1_n_states" if stage_name == "decharging" else "stage2_n_states"
            return legacy_run_config.get(stage_key) or legacy_run_config.get(
                "n_states_per_stage"
            )

        def _legacy_pilot_steps():
            return 10000 if stage_name == "decharging" else legacy_kwargs.get("pilot_n_steps_per_state", 10000)

        def _legacy_pilot_delta():
            if stage_name == "decharging":
                return "n/a"
            return legacy_kwargs.get(
                "pilot_finite_difference_delta",
                0.01 if stage_name == "vanishing" else "n/a",
            )

        legacy_values = {
            "kind": cached_payload.get("kind"),
            "stage_name": cached_payload.get("stage_name"),
            "potential_type": cached_payload.get("potential_type"),
            "dexp_params": cached_payload.get("dexp_params"),
            "boresch_params": _preopt_boresch_protocol_payload(
                cached_payload.get("boresch_params")
            ),
            "requested_n_states": _legacy_requested_n_states(),
            "pilot_n_steps_per_state": _legacy_pilot_steps(),
            "pilot_finite_difference_delta": _legacy_pilot_delta(),
            "temperature_K": cached_payload.get("temperature_K"),
            "ligand_indices": cached_payload.get("ligand_indices"),
            "system_xml_sha256": cached_payload.get("system_xml_sha256"),
            "topology_sha256": cached_payload.get("topology_sha256"),
            "aces_softcore_params": cached_payload.get("aces_softcore_params"),
            # Old broad preopt keys were written while the first explicit
            # Hamiltonian protocol was v1.  Keep this in the migration
            # projection: a future v2 must not be accepted merely because the
            # unrelated legacy code hash happened to match.
            "preopt_hamiltonian_protocol_version": cached_payload.get("preopt_hamiltonian_protocol_version", 1),
            "charge_transfer_reservoir_correction": cached_payload.get("charge_transfer_reservoir_correction"),
            "thermodynamic_path_protocol_version": cached_payload.get(
                "thermodynamic_path_protocol_version", "n/a" if stage_name == "decharging" else None
            ),
        }
        if "coion_probe_hamiltonian_protocol_version" in cached_payload:
            legacy_values["coion_probe_hamiltonian_protocol_version"] = cached_payload["coion_probe_hamiltonian_protocol_version"]
        for key, fresh_value in fresh_payload.items():
            if key == "co_alchemical_ion_runtime_identity":
                continue
            # 见上面 `_layered_out` 的说明：采样语义与派生路径两层都不在这个
            # 比较器的职责范围内（它看不到缓存正文），由调用点分别判定。
            if key in ("pilot_traversal",) + tuple(_PREOPT_DERIVED_PATH_KEYS):
                continue
            if key not in legacy_values or legacy_values[key] != fresh_value:
                return False

        # A charged current run must have an exact old runtime identity.  Neutral
        # legacy caches have no such field and remain migratable.
        fresh_coion = fresh_payload.get("co_alchemical_ion_runtime_identity")
        if fresh_coion is not None:
            if cached_payload.get("co_alchemical_ion_runtime_identity") != fresh_coion:
                return False
        elif cached_payload.get("co_alchemical_ion_runtime_identity") is not None:
            return False
        return True

    @staticmethod
    def _lambda_path_fingerprint(lambdas_var, window_ranges) -> Dict:
        lambda_values = [] if lambdas_var is None else list(lambdas_var)
        ranges = [] if window_ranges is None else list(window_ranges)
        return _protocol_fingerprint({
            "lambdas_var": _lambda_signature(lambda_values),
            "window_ranges": [list(map(int, r)) for r in ranges],
        })

    @staticmethod
    def _build_stage_cache_payload(
        stage_name: str,
        result: Dict,
        n_states: int,
        protocol_key: Dict,
        lambdas_var,
        window_ranges,
        charge_transfer_handoff_active: bool = False,
    ) -> Dict:
        """
        构造 stage1/stage2 缓存文件的完整落盘内容。

        之前这里只存 stage/total_delta_G/total_error/n_states 四个字段，resume
        命中时 method/diagnostics/lambda_endpoint_diagnostics 全部丢失，导致
        compute_final_results 里的 stage_diagnostics 在 resumed run 上被静默
        清空（overlap 诊断、PME self-correction 诊断、Shadow-IBS 的 experimental
        标记等全部看不到）。这里把 _run_dual_lambda_stage 返回的完整结果落盘，
        resume 命中时可以原样当作 stage1/stage2 使用，不用再退化成一个裸数字。

        🔑 [P1-15] 顶层的 `converged` / `coverage_diagnostics` 也一并落盘。
        它们此前只在内存里存在，归档结果无法复核"为什么放行"。

        ⚠️ 写入方 `_atomic_write_json` 用的是 `json.dump(payload, handle, indent=2)`，
        **没有 `cls=NumpyEncoder`**。而 `window_overlap_diagnostics` / `f_k` /
        `coverage_diagnostics` 里混着 numpy 标量与数组，直接塞进去会 `TypeError`
        并让整个 checkpoint 写失败。所以这里统一过一遍 `_json_safe`。
        """
        payload = {
            "stage": stage_name,
            "total_delta_G": float(result["total_delta_G"]),
            "total_error": float(result["total_error"]),
            "n_states": n_states,
            # ⚠️ protocol_key / lambda_path_fingerprint 刻意**不过** _json_safe：
            # 它们参与缓存身份比对，任何形状变换（tuple→list、int key→str key）
            # 都可能让 resume 误判。它们本来也不含 numpy。
            "protocol_key": protocol_key,
            "lambda_path_fingerprint": ABFEPipeline._lambda_path_fingerprint(
                lambdas_var, window_ranges
            ),
            "method": result.get("method"),
            # 只有这几项是新纳入落盘、且确实含 numpy 的，逐个过 _json_safe。
            "diagnostics": _json_safe(result.get("diagnostics", {})),
            "lambda_endpoint_diagnostics": _json_safe(
                result.get("lambda_endpoint_diagnostics", {})
            ),
            # 顶层收敛与覆盖证据：resume 命中时 _assert_stage_result_sane 需要它们，
            # 事后审计也需要。
            # [2026-09-15] `converged` 已删除，落盘两个正交状态（缺席 ⟹ resume 时
            # 由 `_stage_analysis_rejection_reason` fail-closed 拒绝复用）。
            "analysis_status": _json_safe(result.get("analysis_status")),
            "analysis_incomplete_reasons": _json_safe(
                result.get("analysis_incomplete_reasons")
            ),
            "precision_status": _json_safe(result.get("precision_status")),
            "precision_evidence": _json_safe(result.get("precision_evidence")),
            "coverage_diagnostics": _json_safe(result.get("coverage_diagnostics")),
        }
        # 估计量 provenance/一致性证据必须随 stage checkpoint 往返；否则首次运行
        # 有证据而 --resume 后只剩一个裸数。条件式保存避免给未采用该协议的
        # vdW/stage2 人为添一组看似适用的空字段。
        for field in (
            "primary_estimator",
            "estimator_analysis_protocol_version",
            "estimator_policy_fingerprint",
            "crosschecks",
            "ti_gate",
            "charging_frame_selection",
            "sigma_policy",
            "sigma_suspect_underestimated",
            "sigma_suspect_underestimated_reason",
            # 🔑 [2026-09-09] 下面这三个原来**不在白名单里**，于是只活在内存的
            # stage dict 上、既不落盘也没有任何消费者：
            #
            # * `results_untrusted` / `stage_quality_failures` —— 用
            #   `--allow-untrusted-stage-results` 放行时，物理目标支撑度硬门是
            #   失败的、日志也喊了"不得作为可发布结果"，但 `final_results.json`、
            #   ΔG_bind、两腿汇总里**没有任何字段**能把它和一次干净通过的运行
            #   区分开。这正是本仓反复出现的"字段说谎"。
            # * `immutable_bridge_rescue` / `production_rescue_targets` ——
            #   bridge rescue 会用"原始窗口 + rescue 新系综"的组合重解 stage2 并
            #   覆盖，落盘却既没有"哪些原始窗口被替换"也没有 rescue 目录指向，
            #   `lambda_path_fingerprint` 记的还是 base ranges；resume 命中后
            #   读起来就是一次普通的纯 IBS Stage 2。
            #
            # 仍然是条件式保存：没触发就不写，不给未走该路径的 stage 添空字段。
            "results_untrusted",
            "stage_quality_failures",
            "immutable_bridge_rescue",
            "production_rescue_targets",
            # [2026-09-26] 多段 / stage2 轮次控制器的结果字段。之前不在白名单里 ⟹
            # 落盘的 stage2_vanishing.json 看不出是哪条路径算的、逐窗标签和 σ_window 全丢
            # （LCR 真机 cmet_ligand1 rep1 实测）。复现固定节奏的 analysis_mode 同样一直没落盘。
            "analysis_mode",
            "segment_dirs",
            "repro_fk_cycles",
            "stage2_rounds",
            "total_error_before_jackknife",
            "indeterminate_windows",
        ):
            if field in result:
                payload[field] = _json_safe(result[field])
        # Keep this explicit field alongside the stage result as an auditable
        # cache gate.  It is intentionally absent from Stage 1 payloads.
        if stage_name == "vanishing":
            payload["vdw_nonbonded_protocol_version"] = (
                VDW_NONBONDED_PROTOCOL_VERSION
            )
        # [Stage2 charge-transfer handoff] 同上，只在真的触发时写入；调用方
        # 用 `_charge_transfer_vanishing_handoff_active()` 算出这个布尔值，
        # 这个 staticmethod 本身没有 `self`，不能自己判定。
        if stage_name == "vanishing" and charge_transfer_handoff_active:
            payload["charge_transfer_vanishing_handoff_protocol_version"] = (
                CHARGE_TRANSFER_VANISHING_HANDOFF_PROTOCOL_VERSION
            )
        return payload

    # =========================================================================
    # 6. 主流程控制器
    # =========================================================================
    def run_full_pipeline(
        self,
        decoupling_scheme: str = "dual_lambda",
        potential_type: str = "softcore",
        dexp_params: Optional[Dict] = None,
        n_states_per_stage: int = 12,
        stage1_n_states: Optional[int] = None,
        stage2_n_states: Optional[int] = None,
        n_equil_steps: int = 5_000_000,
        n_steps_per_window: int = 50000,
        steps_per_update: int = 500,
        system_type: str = "complex",
        boresch_params: Optional[Dict] = None,
        torsion_params: Optional[Dict] = None,
        resume: bool = False,
        run_equilibration: bool = True,
        enable_early_stop: bool = False,
        **kwargs,
    ) -> Dict:
        """完整 ABFE 计算入口 (已集成全局断点续传、势能路由、二面角修正)"""
        # ------------------------------------------------------------------
        # 🔑 [ATT-27，2026-08-31 再次前移] 只看 kwargs、零依赖的"已移除参数"拒绝
        # 必须是函数体的**第一件事**。
        #
        # 它们原来排在净电荷路线 / DEXP / charge-transfer / residual-sampling
        # 这几道门之后，`enable_lambda_refine` 的守卫离函数起点 79 行；
        # tests/test_att27_dead_code_removed.py 钉的契约是 < 60 行，理由就是
        # "配置手滑不能等到烧掉几小时才报错"。那几道门本身也都很廉价，但没有理由
        # 让纯 kwargs 判据排在它们后面——越早越好，且顺序变化不影响任何一道门的
        # 语义（互相独立，都在建 Context / 采样之前）。
        # ------------------------------------------------------------------
        # 🔑 [ATT-27] 这道拒绝原来埋在函数体第 ~795 行，也就是**预平衡、Boresch
        # 锚定、Stage 1 全跑完之后**才炸——配置里手滑设了 true，要烧掉几小时才知道。
        # 它守的实现（_refine_lambda_path_with_medium_probe）已经移除
        # （docs/archive/removed_refine_lambda_path_with_medium_probe.md），
        # 守卫本身保留并提到入口，几秒内失败。
        if kwargs.get("parallel_stages", False):
            raise RuntimeError(
                "--parallel-stages 已于 2026-07-27 整体移除。它此前被无条件禁用"
                "（跨进程 warmup 失败反馈尚未序列化），并行分支与 spawn worker 都不可达；"
                "归档见 docs/archive/removed_parallel_stages.md。请去掉该参数，直接串行运行。"
            )

        # 🔑 [性能审查清理] n_workers 从 CLI（--n-workers）/ abfe_config.json 一路
        # 传到这里，但 `_run_dual_lambda_stage` 从未真正消费它（窗口管理器不
        # 接受任何 worker/device 参数）——用户设置了它会以为在起多进程/多GPU
        # 并行，实际上完全没有效果，且不会有任何报错提示。这里只做"如实告知
        # 当前无效"，不是新实现并行（窗口级多 GPU 并行是一个独立的、明确
        # 未在本次范围内的功能）。
        if kwargs.get("n_workers") is not None:
            print(
                f"  [WARN] n_workers={kwargs.get('n_workers')!r} 已设置，但当前实现里这个"
                "参数没有被任何地方消费——run_full_pipeline/_run_dual_lambda_stage 都"
                "只串行运行，不会因为设置它而并行。忽略此设置，按串行执行。"
            )

        if kwargs.get("enable_lambda_refine", False):
            raise RuntimeError(
                "enable_lambda_refine 的旧实现按 |Δf| 重排 λ 路径，会覆盖当前 "
                "beta^2 Var[dU/dlambda] 的 Fisher-度规混合布点（协议 v21），"
                "并重新引入已被否决的 refine_overlap=2；明确禁止启用。\n"
                "  实现已于 2026-07-27 移除（ATT-27），归档见 "
                "docs/archive/removed_refine_lambda_path_with_medium_probe.md。\n"
                "  需要重做 λ 路径精修请基于 abfe_preoptimizer 当前实现重写，"
                "评估项见 docs/archive/TODO_2026-08-06_unreconciled.md 的 R-03。"
            )

        # Direct API callers must still pass the already-resolved charge
        # protocol.  Main/CLI does this before construction; without this
        # guard a charged system could fall through to the legacy co-annihilation
        # selector simply because ``charge_treatment`` was omitted.
        if not str(getattr(self, "charge_treatment", None) or "").strip():
            raw_charge = float(_compute_ligand_net_charge(self.system, self.ligand_indices))
            if not np.isfinite(raw_charge):
                raise RuntimeError("配体净电荷不是有限数，无法解析 charge_treatment")
            if abs(raw_charge) > LIGAND_NET_CHARGE_INTEGER_TOLERANCE_E:
                raise RuntimeError(
                    "charged ABFEPipeline 必须显式传入已解析的 charge_treatment；"
                    "拒绝在未解析时退回旧 co-annihilation 默认路径"
                )
        if str(potential_type or "").strip().lower() == "dexp":
            raise RuntimeError(
                "DEXP 当前只是独立的 surrogate Hamiltonian：lambda=1 不等于原始 "
                "Lennard-Jones，且没有已验证的 DEXP↔原始 LJ 桥接腿。为避免把 "
                "模型替代误报成标准 ABFE，生产 run_full_pipeline 已 fail closed；"
                "如需单独研究 surrogate，请使用 SurrogateSystemBuilder/专用验证流程。"
            )
        if (
            str(getattr(self, "charge_treatment", "") or "").strip().lower()
            == CHARGE_TREATMENT_CO_ALCHEMICAL_CHARGE_TRANSFER
            and getattr(self, "charge_transfer_reservoir_correction", None) is None
        ):
            # 🔑🔑 [2026-09-18] 这是「未闭合 charge-transfer」的**第二道**闸
            # （第一道在 runabfe 建 Context 之前、第三道在汇总时）。诊断模式
            # `--run-unclosed-charge-transfer-diagnostics` 三道要一起解，否则
            # 只是把同一条路的死点往后挪一格、白烧一条腿的 GPU。
            # 解除的只是"不许跑"，产物照旧带 must_not_report_delta_g_bind=true。
            if not getattr(self, "unclosed_charge_transfer_diagnostics", False):
                raise RuntimeError(
                    "charge-transfer pipeline 缺少已验证的双腿 carrier reservoir correction；"
                    "不得把 tethered-carrier 的 restrained endpoint 当作闭合 ABFE。"
                    "（只要诊断数值 ⟹ `--run-unclosed-charge-transfer-diagnostics`；"
                    "产物仍标记不得发布。）"
                )
            self._log(
                "  [诊断模式] 未闭合 charge-transfer 放行开跑（缺 carrier reservoir "
                "correction）：本腿结果**不得**作为 ΔG_bind 发布，产物已带 "
                "must_not_report_delta_g_bind=true。"
            )
        if getattr(self, "residual_sampling_enabled", False) and decoupling_scheme != "dual_lambda":
            raise RuntimeError(
                "residual sampling 当前只接入 dual_lambda Stage 2 VDW；"
                f"不支持 decoupling_scheme={decoupling_scheme!r}，已 fail closed"
            )

        n_equil_steps = int(n_equil_steps)
        if n_equil_steps < 0:
            raise ValueError("n_equil_steps 必须为非负整数")

        # [§9 / MEM-14][P1-10] 消费预平衡之前必须判过膜质量门 —— 但仅当预平衡
        # 轨迹**已经存在**（复用场景）。fresh 首跑在这里无条件判门只会撞上
        # "轨迹还没生成"，膜体系根本进不了第一次预平衡（旧轨迹门一旦失败、
        # 被清掉的输出目录也永远无法重跑）。首跑的判门由 pre_equilibrate()
        # 末尾的 fail-fast 判门 + 下面预平衡块之后的最终硬门兜底。
        if os.path.exists(os.path.join(self.output_dir, "pre_equilibration.dcd")):
            self.ensure_membrane_quality_gate_passed()

        # 🔑 [2026-09-22] 复现模式必须在这一行**之前**求值：它会改写 kwargs 里的
        # 三个开关，而 `_last_run_config["kwargs"]` 是逐字段进 stage 协议指纹的
        # ⟹ 在这之后改就等于「跑的是 A、指纹记的是 B」。
        _repro_uniform_states = _freeze_stage2_path_for_repro(kwargs, self._log)
        # 🔑 [2026-09-23 / debug 路线] 复现节奏逐轮的 f_k 倾斜（+1 左 / 0 中 / -1 右），
        # 第 i 项给第 i+1 轮。不设 ⟹ None ⟹ 行为逐字不变。
        _repro_tilt_signs = kwargs.get("stage2_repro_fk_tilt_signs")
        if (
            _repro_tilt_signs is None
            and _repro_uniform_states
            and int(kwargs.get("stage2_repro_fk_cycles", REPRO_FK_CYCLES_DEFAULT))
            == len(REPRO_FK_TILT_SIGNS_DEFAULT)
        ):
            _repro_tilt_signs = list(REPRO_FK_TILT_SIGNS_DEFAULT)
            self._log(
                f"  [复现模式] f_k 固定节奏默认倾斜 {_repro_tilt_signs}（左/中/右）；"
                "要关掉就显式给 stage2_repro_fk_tilt_signs=[0, 0, 0]。"
            )
        if _repro_tilt_signs is not None:
            _repro_tilt_signs = [int(s) for s in _repro_tilt_signs]
            _n_cycles_cfg = int(kwargs.get("stage2_repro_fk_cycles", REPRO_FK_CYCLES_DEFAULT))
            if not _repro_uniform_states:
                raise RuntimeError(
                    "stage2_repro_fk_tilt_signs 只在复现模式（stage2_uniform_lambda_states）"
                    "下有意义；生产路线不接受倾斜。"
                )
            if len(_repro_tilt_signs) != _n_cycles_cfg:
                raise RuntimeError(
                    f"stage2_repro_fk_tilt_signs 有 {len(_repro_tilt_signs)} 项，"
                    f"stage2_repro_fk_cycles={_n_cycles_cfg}：必须一轮一项。"
                )

        # 🔑 [2026-09-22] 软核指数口径：不传就是生产默认 [1, 1]（2026-09-24 起，
        # = openfe/openmmtools 的 (a=1, b=1)；此前默认是 [2, 2]）。必须在建任何力之前设，
        # 而且它自动进 `aces_softcore_params` ⟹ 进 stage 指纹 ⟹ 旧缓存作废。
        _softcore_power_lj = kwargs.get("softcore_power_lj")
        import abfe_core as _abfe_core  # 本文件用的是 from-import，模块名没绑
        _abfe_core.SOFTCORE_POWER_LJ_OVERRIDE = (
            None if _softcore_power_lj is None else [int(x) for x in _softcore_power_lj]
        )
        if _softcore_power_lj is not None:
            self._log(
                f"  [软核] LJ 指数改用 (a, b)={list(_softcore_power_lj)}"
                "（默认 (1, 1)）。两端不变（λ=1 精确 LJ、λ=0 恒 0），只改路径。"
                "⚠️ 这换的是哈密顿量，旧窗口缓存全部作废。"
            )

        self._last_run_config = {
            "decoupling_scheme": decoupling_scheme,
            "potential_type": potential_type,
            "n_states_per_stage": n_states_per_stage,
            "stage1_n_states": stage1_n_states,
            "stage2_n_states": stage2_n_states,
            "n_equil_steps": n_equil_steps,
            "n_steps_per_window": n_steps_per_window,
            "steps_per_update": steps_per_update,
            "system_type": system_type,
            "resume": resume,
            "run_equilibration": run_equilibration,
            "enable_early_stop": enable_early_stop,
            "temperature_K": self.temperature.value_in_unit(unit.kelvin),
            "platform_name": self.platform_name,
            # 🔑 [2026-09-01] 质量门放行开关必须提到**顶层**。
            # _assert_stage_result_sane 读的是 _last_run_config 的顶层键，而所有
            # **kwargs 都被塞进下面的 "kwargs" 子字典 —— 只放在子字典里等于这个
            # 开关永远打不开（默认 fail-closed 生效，复合物腿永远走不完）。
            "allow_untrusted_stage_results": bool(
                kwargs.get("allow_untrusted_stage_results", False)
            ),
            "kwargs": {
                str(k): v for k, v in kwargs.items()
                if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict))
            },
        }
        # Keep the baseline protocol payload unchanged for cache compatibility;
        # enabled residual sampling gets an explicit, immutable identity.
        if getattr(self, "residual_sampling_enabled", False):
            self._last_run_config["residual_sampling"] = (
                self.residual_sampling_protocol_payload()
            )
        self._command_line = sys.argv
        # 🔑 [2026-08-28] vanishing 分窗的 min/max（态数）。下面每一处
        # "重算 window_ranges 再跟缓存/生成结果比对" 都必须用同一组值，
        # 否则配置成非默认 4/6 时（比如 min=3）比对方拿默认值重算，会把
        # 一份完全正确的分窗判成非法、丢弃 Stage 2 缓存并重跑整个 pilot。
        # 🔑 [path_evolution_v1] 采样修复策略。**不传时值与行为跟以前逐字相同**，
        # 且因为它只在显式传入时才出现在 kwargs 里，也就不会平白改动任何现有指纹。
        _sampling_repair_policy = str(
            kwargs.get("sampling_repair_policy", "non_mutating_v1")
        )
        import ibs_engine as _ie_policy_check
        _ie_policy_check.repair_policy_cache_class(_sampling_repair_policy)  # fail-closed 校验

        # 🔑🔑 [2026-09-14] **单控制器：path_evolution 必须在这里就被真的关掉。**
        #
        # 先前下面那段 `_autonomous_on` 的"静音"日志里写着「已关闭 path_evolution 的
        # 插 λ 修复分支」，但那句是**假的**：`_sampling_repair_policy` 在那里只被读来
        # 拼字符串、从没被赋值；而且那段代码跑在 `_run_stage2_with_path_evolution`
        # **之后** 150 行 —— 路径早就被改过了。另外两样（production rescue /
        # rescue 后重标定）都有真赋值 + 硬断言，只有这一样两者都没有。
        #
        # 降级到 `non_mutating_v1` 是**指纹中性**的：两者同属
        # `_NON_MUTATING_POLICY_CLASS`（`repair_policy_cache_class` 判的就是它），
        # 所以既有窗口缓存不失配。行为上 `_run_stage2_with_path_evolution` 退化成
        # 一次普通的 `run_once`，布局动作全部交给 `decide()` 的 9b / INSERT_LAMBDA。
        #
        # 🔑🔑 [2026-09-17] **那个 `and` 条件是有意的，别删。** 有人提过
        # 「控制器关着时更该降级，所以条件多余」—— 论证看着成立，但前提是假的：
        # **确实存在**「显式关控制器 + 显式用 path_evolution」的调用方，就在本文件
        # `_finalize_with_indeterminate` 上面那段 [2026-09-17 真机] 注释里写着
        # （固定预算实验，`stage2_autonomous_controller=false`，真机 sweep2
        # A_20260916）。去掉条件会**静默改掉正在跑的实验**，而且会让
        # `sampling_repair_policy="path_evolution_v1"` 变成一个**永远无法生效**的配置值。
        #
        # 真正的问题不是语义，是**不响**。而它值得响，是因为一个核实过的事实：
        # **`abfe-benchmark/openmm_IBS/configs/*.json` 14/14 全都显式写着
        # `"sampling_repair_policy": "path_evolution_v1"`**（2026-09-17 逐个核过）。
        # ⟹ 「默认是 non_mutating_v1，普通用户碰不到」只对**主线默认**成立，
        # 对**整个 benchmark 不成立**：任何人在 benchmark 上做 A/B 时想「关掉控制器
        # 求稳」，就正好落进这个组合，而没有任何东西告诉他布局仍然会变。
        # ⟹ 不改行为，改成**大声说出来**。
        # ⚠️ 这里原本还引了一组「三条臂 λ 表漂成 21→24/21→23」的实测数字，
        # **已删**：报数者事后核实那几次跑的控制器是**开着**的（⟹ 降级正常触发、
        # 插 λ 的是控制器本身），那批数字不是这条耦合的证据。宁可只留核得住的事实。
        _path_evolution_silenced_for_autonomous = False
        _autonomous_for_policy = bool(kwargs.get("stage2_autonomous_controller", True))
        if (_autonomous_for_policy
                and _sampling_repair_policy == "path_evolution_v1"):
            _sampling_repair_policy = "non_mutating_v1"
            _path_evolution_silenced_for_autonomous = True
        elif (not _autonomous_for_policy
                and _sampling_repair_policy == "path_evolution_v1"):
            self._log(
                "  [WARN] ⚠️ `stage2_autonomous_controller=False` **且** "
                "`sampling_repair_policy='path_evolution_v1'` —— 这**不是**"
                "「冻结 λ 表」。自治控制器关掉只关掉了它自己；path_evolution "
                "仍然会在跑中插 λ、改 window_ranges。"
                "\n         关掉控制器**不会**连带关掉它（那个降级只在控制器**开着**"
                "时发生，是为了「一个 stage 只许有一个控制器」，不是为了冻结布局）。"
                "\n         要真正冻结布局：显式传 "
                "`sampling_repair_policy='non_mutating_v1'`。"
                "\n         ⚠️ 做 A/B 对照时尤其要注意：benchmark 的 configs "
                "**全部**预置了 `path_evolution_v1`，所以「关掉控制器求稳」在那里"
                "一定落进这个组合，各臂 λ 表会各自演化 ⟹ ΔG 的差分不出来自处理"
                "还是来自布局。"
            )

        _vanishing_range_kwargs = {}
        if kwargs.get("stage2_window_min_states") is not None:
            _vanishing_range_kwargs["min_states_per_window"] = int(
                kwargs["stage2_window_min_states"]
            )
        if kwargs.get("stage2_window_max_states") is not None:
            _vanishing_range_kwargs["max_states_per_window"] = int(
                kwargs["stage2_window_max_states"]
            )
        self._log(f"\n{'#' * 60}")
        self._log(
            f"# 启动完整 ABFE 流程 | 方案: {decoupling_scheme} | 势能: {potential_type} | Resume: {resume}"
        )
        self._log(f"{'#' * 60}")

        # 自动 GPU 设备策略检测
        n_windows_for_strategy = kwargs.get("n_windows_for_strategy", 2)
        gpu_strategy = self.get_device_strategy(
            n_windows=n_windows_for_strategy,
            platform_name=self.platform_name  # ✅ 透传平台名
        )
        device_indices = gpu_strategy["devices"]
        self._log(
            f"GPU 策略: {gpu_strategy['strategy']} | 分配设备: {device_indices}"
        )

        # 加载全局状态
        state = self._load_pipeline_state() if resume else {}
        stages = state.get("stages", {})
        stage1_states = int(stage1_n_states or n_states_per_stage)
        # 🔑 [2026-09-10] 探针是探针，λ 是 λ。Stage 2 有两个互相独立的态数：
        #   stage2_probe_states  = `stage2_n_states`，pilot 有限差分探针网格密度
        #   stage2_states        = 最终生产 λ 节点数（由 stage2_final_n_states
        #                          + free_energy_densify 决定，路径定下来才知道）
        # 这两个量以前共用一个变量名，`stage2_states` 在函数中途被重新赋值成后者
        # ——由此反复长出同一形状的 bug（拿 17 校验 18 点缓存、fresh pilot 用缓存
        # 态数当探针密度）。现在拆成两个名字：探针那个**永不重新赋值**。
        stage2_probe_states = int(stage2_n_states or n_states_per_stage)

        # ✅ 在预平衡前应用二面角修正
        if torsion_params:
            self.apply_torsion_corrections(torsion_params)

        # =========================================================================
        # 1. 物理预平衡 (支持智能跳过)
        # =========================================================================
        # =========================================================================
        # 1. 物理预平衡 (支持智能跳过)
        # =========================================================================
        # 🔑 双重预平衡防护：run_equilibration 是调用方（runabfe.py）根据磁盘上
        # equilibrium_is_done()/config.reset 算出来的，它并不知道这个 pipeline
        # 实例在*本次调用*里是否已经在别处（resolve_boresch_restraint() 里的
        # pre_equilibrate()、或 _rebalance_with_boresch()）做过预平衡/Boresch
        # 再平衡。真实 bug 场景：--reset 时 run_equilibration 会被强制置 True；
        # 外部 Boresch 参数来源（traditional/orb_ml）从不写
        # pre_equilibration.dcd，所以 equilibrium_is_done() 恒为 False、
        # run_equilibration 恒为 True。两种情况下，如果本进程已经做过 Boresch
        # 再平衡，这里再跑一次无约束预平衡会直接覆盖 self.positions，把刚做完
        # 的、带限制力的平衡坐标扔掉——不是"重复浪费"而是"结果被静默改写"。
        # 这两个标记只反映本进程真实发生过什么，比 run_equilibration 这个
        # 磁盘/config 推导值更可信，因此在这里短路，而不是依赖调用方把
        # run_equilibration 算对。
        if self._boresch_rebalance_done_this_process:
            self._log(
                "  本进程已完成 Boresch 限制力再平衡，跳过 run_full_pipeline 内部的"
                "预平衡块（避免用无约束预平衡覆盖刚完成的 Boresch 平衡坐标）。"
            )
        elif self._pre_equilibration_done_this_process:
            self._log(
                "  本进程已完成一次预平衡（未带 Boresch），跳过 run_full_pipeline "
                "内部重复的预平衡块。"
            )
        elif run_equilibration:
            # Always use the fingerprint + real checkpoint loader in pre_equilibrate.
            # === 正常执行预平衡 ===
            self._log("  ⏳ 预平衡状态未完成或首次运行，开始执行...")
            equil_data = self.pre_equilibrate(
                n_steps=n_equil_steps,
                resume=resume,  # ✅ 透传 resume
                # 收敛早停开关默认开；调用方可在构造 pipeline 后设
                # `pipeline.enable_equilibration_convergence_stop = False`
                # 显式关掉（不设就是旧行为：跑满 n_steps）。
                enable_convergence_stop=getattr(
                    self, "enable_equilibration_convergence_stop", True
                ),
            )
            self.positions = equil_data["positions"]
            self.box_vectors = equil_data["box_vectors"]
            self._log("  [OK] 预平衡轨迹已保存，坐标已更新至稳态。")
            
            # === 2. 快速最小化消除残余应力（仅在新跑或续跑后执行） ===
            self._log("  执行快速最小化 (2000 步) 以消除加载坐标的残余应力...")
            # 🔑 [2026-09-09] 释放挪进 `finally`。原来 `del sim.context; del sim;
            # del temp_sys` 在 try 体内、只在成功路径执行，而 `except` 只打一行
            # WARN 就继续 —— 于是任何一次"快速最小化失败"都会把**一个活的
            # Context + 一份 XmlSerializer 往返出来的完整 System 副本**留在
            # run_full_pipeline 的栈帧里，一直活到函数返回。中间还要跑
            # Stage 0 attachment、两次 pilot、然后建 Stage 1 的全部 replica。
            sim = None
            temp_sys = None
            try:
                temp_sys = XmlSerializer.clone(self.system)
                integrator = openmm.LangevinMiddleIntegrator(
                    self.temperature, 2.0/unit.picosecond, 0.002*unit.picosecond
                )
                fast_min_integrator_seed = self._seed_for(
                    "equilibration", "post_equilibration_minimize", "global", "integrator"
                )
                if fast_min_integrator_seed is not None:
                    integrator.setRandomNumberSeed(fast_min_integrator_seed)
                resolved_platform, props = _build_platform_props(self.platform_name)
                platform = openmm.Platform.getPlatformByName(resolved_platform)
                sim = app.Simulation(self.topology, temp_sys, integrator, platform, props)
                sim.context.setPositions(self.positions)
                if self.box_vectors is not None:
                    sim.context.setPeriodicBoxVectors(*self.box_vectors)
                sim.minimizeEnergy(maxIterations=2000)
                state = sim.context.getState(getPositions=True, getEnergy=True)
                self.positions = state.getPositions()
                final_e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                self._log(f"  [OK] 快速最小化完成，势能: {final_e:.2f} kJ/mol")
            except Exception as e:
                self._log(f"  [WARN] 快速最小化失败: {e}，使用当前坐标继续")
            finally:
                sim = None
                temp_sys = None
                gc.collect()

        elif self.adopt_pre_equilibrated_state():
            # 溶剂腿 resume 走这里：预平衡在盘上已完成，读回末态而不是退回输入坐标/盒。
            pass
        else:
            self._log("[WARN] 跳过预平衡 (使用传入初始坐标)。")

        # [P1-10] 进入 λ 窗口之前的最终膜质量硬门。无论预平衡是刚跑完
        # （pre_equilibrate 内部已判，这里幂等复用）、断点续传、还是调用方
        # run_equilibration=False 直接带坐标进来，只要本进程还没判过 §9 门，
        # 这里必须判；门失败（enforce 模式）在此抛出，不会进入任何 Stage 0/λ 窗口。
        self.ensure_membrane_quality_gate_passed()

        # =========================================================================
        # 2. PBC 居中处理（防止配体跨越周期性边界）
        # =========================================================================
        # ✅ 无论是否跳过预平衡，只要坐标/盒子有效就执行居中
        # 注：曾计划由 runabfe.py 的 center_and_wrap_molecules 完成此步，但该函数从未实现，
        # 之前用 `if False` 彻底禁用了这段逻辑，导致跨盒断裂的构型无法被修复而悄悄放行。
        self.repair_pbc_molecule_integrity(context="run_full_pipeline 第 2 节")
        # 🔒 PBC 修复到此为止：image_molecules 只按分子整体做周期平移，
        # center_coordinates/_wrap_ligand_to_box 只做整体质心平移；两者都不改变
        # 任何原子间的相对位置。此前这里还有一段"L-E 界面安全弛豫"
        # (sim.minimizeEnergy(maxIterations=500))，会真实改变原子间相对坐标——
        # 不是平移，明确不允许，已删除。若 PBC 重新成像后确实出现瞬时穿模，应在
        # 下游窗口构建时各自做能量极小化（已有此步骤），而不是在这里预先"抹平"，
        # 否则每次 resume 都会用一份被悄悄弛豫过的构型重新推导 Boresch 平衡值，
        # 导致同一条腿前后窗口的限制力基准不一致。

        # =========================================================================
        # 3. 提交预平衡轨迹系综均值；末帧只作 deviation diagnostic
        # =========================================================================
        # 🔑 关键修复：此前每次调用 run_full_pipeline（包括每一次 --resume 重启）都会
        # 无条件重新从当前坐标推导 Boresch 平衡几何量。但 IBS 窗口/REMD 副本是按窗口
        # 粒度做断点续传的——一条腿（decharging/vanishing）完全可能跨越多次进程重启；
        # 如果"重启前已完成的窗口"和"重启后继续采样的窗口"被喂进两套不同的 Boresch
        # 平衡值，就是在用两个不同的哈密顿量拼接同一条自由能曲线，会在拼接处产生
        # 不属于任何真实物理过程的能量跳变（实测曾导致 vdw 腿拼接曲线单步跳变
        # ~200 kJ/mol）。因此：平衡几何量只在该条腿第一次开始采样时推导一次并落盘；
        # 之后同一条腿的任何 resume 都必须原样复用，不再重算。
        if _has_valid_boresch_restraint(boresch_params):
            committed_path = os.path.join(self.checkpoint_dir, "boresch_equilibrium_committed.json")
            if resume and os.path.exists(committed_path):
                with open(committed_path, "r", encoding="utf-8") as f:
                    committed_doc = json.load(f)
                committed_eq = committed_doc["equilibrium_values"]

                # 🔑 [BORESCH-COMMIT] 复用之前必须验证它还描述当前构象。
                # 这条保护此前**只检查文件是否存在**，于是一份 2026-07-10 写下的
                # 平衡值（thetaA0/thetaB0 对调、二面角错乱）在体系于 07-26 被整体
                # 重新平衡之后，仍被沿用了 17 天：限制力把配体从自己的 pose 上拽走
                # 3.4 Å（无约束预平衡只漂 0.60 Å），复合物腿去电荷因此偏低约
                # 25 kJ/mol，解析释放修正同样是错的。详见
                # boresch_committed_deviation_sigma 的 docstring。
                self._assert_committed_boresch_still_matches_pose(
                    committed_doc=committed_doc,
                    committed_eq=committed_eq,
                    boresch_params=boresch_params,
                    committed_path=committed_path,
                )

                boresch_params = dict(boresch_params)
                boresch_params["equilibrium_values"] = committed_eq
                r0 = committed_eq.get("r0", 0) * 10  # nm → Å
                self._log(
                    f"  本腿此前已提交过 Boresch 平衡值 (resume)，复用缓存值 "
                    f"(r0={r0:.2f} Å)，不再从当前坐标重新锚定。"
                    "（已校验其与当前坐标的几何一致性）"
                )
            else:
                self._log("  提交 boresch_simple.json 的预平衡轨迹系综均值（禁止末帧 re-anchor）...")
                boresch_params = self._commit_ensemble_boresch_equilibrium(
                    boresch_params, committed_path
                )
                r0 = boresch_params["equilibrium_values"].get("r0", 0) * 10  # nm → Å
                self._log(f"  [OK] Boresch 系综均值已提交: r0={r0:.2f} Å")

        # =========================================================================
        # 2. 路由采样 (支持阶段级 Resume)
        # =========================================================================
        # [B5] Freeze/read the leg identity once before any top-level, stage, or
        # pre-optimization protocol key is built.  Downstream consumers use this
        # payload; none of them is allowed to select an ion again.
        if system_type in {"complex", "solvent"}:
            self._coion_runtime_identity = self.co_alchemical_ion_runtime_identity(
                system_type
            )

        # 🔑 [P0] 这是整条 resume 链路里最先被检查的一环——status=="completed" 就
        # 直接把整份 final_results.json 读回来当最终结果 return，连下面 stage1/2
        # 的 protocol_key 校验都不会走到。之前只判断 status，不比对协议指纹，导致
        # 任何"记账口径变了但状态还标着 completed"的旧 output_dir（比如 WCA
        # e_base/e_bias 切分方式改变之前跑完的结果）会被无条件当成最终答案直接
        # 返回。这里必须先算出本次运行的协议指纹，任何环节缺失/不匹配都不能走这条
        # 早退路径。
        # ------------------------------------------------------------------
        # 🔑 [P0] stage 协议指纹必须在**顶层早退之前**构造。
        #
        # 顶层 `final_results.json` 的 early-return 发生在 stage1/stage2 的
        # protocol_key 校验**之前**，所以顶层指纹如果不含 stage 身份，任何
        # "stage 级口径变了但顶层 status 还标着 completed" 的旧 output_dir 都会被
        # 无条件当成最终答案直接返回，把已经写好的两级失效逻辑整个绕过去。
        # 实测会被绕过的至少有：
        #   ligand_com_restraint_protocol_version（Group5 移除）
        #   final_gate_thresholds（TARGET_SUPPORT_GATE 的两项硬门）
        #   vdw_nonbonded_protocol_version（Stage2 softcore cutoff/switching）
        #   independent_endpoint_protocol_version（逐态独立固定-λ 采样）
        # 修法不是把这些逐项抄进顶层 payload（那样每加一个 stage 级字段都要记得
        # 同步两处），而是**把两份 stage protocol key 整体嵌进顶层指纹**——
        # stage key 覆盖什么，顶层就自动覆盖什么。
        # ------------------------------------------------------------------
        if decoupling_scheme == "dual_lambda":
            _decharge_method = kwargs.get("decharge_method", "pme")
            # 🔑 实际生效的最终收敛门阈值（不是只看用户是否显式传参）——
            # 跟下面 _run_dual_lambda_stage/solve_stage_integrated 调用时解析
            # 出来的默认值必须完全一致，否则协议指纹和真正生效的判据会对不上。
            _final_gate_thresholds = {
                "final_min_ess_ratio": kwargs.get("final_min_ess_ratio", 0.05),
                "final_min_absolute_ess": kwargs.get("final_min_absolute_ess", 50.0),
                "final_min_decorrelated_samples": kwargs.get("final_min_decorrelated_samples", 20),
                "final_max_uncertainty_kJ_mol": kwargs.get("final_max_uncertainty_kJ_mol", 1.0),
                # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 新增的两项硬门也必须
                # 进 stage 协议指纹：阈值改了而结果没重跑，对照 provenance 才看得出来。
                "final_min_target_absolute_ess": kwargs.get(
                    "final_min_target_absolute_ess", TARGET_SUPPORT_MIN_ABSOLUTE_ESS
                ),
                "final_max_top1pct_raw_weight": kwargs.get(
                    "final_max_top1pct_raw_weight", TARGET_SUPPORT_MAX_TOP1PCT_WEIGHT
                ),
                "target_support_gate_protocol_version": int(
                    TARGET_SUPPORT_GATE_PROTOCOL_VERSION
                ),
                # 🔑 [2026-09-18] split-half σ 下界是否**采用**（不只是算出来）。
                # 它改的是报出的 `total_error` 与逐段 σ，所以必须进 stage 协议指纹：
                # 不进指纹 ⟹ 开关翻了而旧 stage 结果被静默复用、带着未放大的 σ，
                # 那正是本仓库反复栽过的形状。
                # 进的是 final_gate_thresholds ⟹ `_stage_window_sampling_identity`
                # 会把它 pop 掉 ⟹ **stage 结果重算、窗口轨迹照常复用**（不重跑 MD）。
                "inflate_sigma_from_split_half": bool(
                    kwargs.get("inflate_sigma_from_split_half", True)
                ),
            }
            # 🔑🔑 [2026-09-20] split-half 漂移门的阈值旋钮。
            #
            # 判据、逐窗与总量 z、落盘字段本来就都在（`split_half_max_window_z` /
            # `split_half_total_z` / `split_half_total_drift_kJ_mol`），缺的只是
            # **一条从 config 进去的路** —— `split_half_max_z` 全仓没有任何生产
            # 调用方传过，于是 `ibs_engine` 里那道门结构上永不进。那个 None 默认
            # 是**有意**的（见 ibs_engine 里的说明：直接设成阻断会让现有大量运行
            # 当场失败，那是采样预算问题，不该由一次代码改动替使用者决定），
            # 所以这里**只接线、不改默认**。
            #
            # 只在显式设了才进指纹：不设 ⟹ 指纹逐位不变、零代价；设了 ⟹ stage
            # 结果重算而窗口轨迹照常复用（`_stage_window_sampling_identity` 会把
            # 整个 final_gate_thresholds pop 掉），不重跑 MD。
            if kwargs.get("split_half_max_z") is not None:
                _final_gate_thresholds["split_half_max_z"] = float(
                    kwargs["split_half_max_z"]
                )
            _stage1_protocol_key = self._stage_protocol_key(
                "decharging", potential_type, boresch_params, _decharge_method,
                n_states=stage1_states, dexp_params=dexp_params,
                final_gate_thresholds=_final_gate_thresholds,
            )
            _stage2_protocol_key = self._stage_protocol_key(
                "vanishing", potential_type, boresch_params, _decharge_method,
                n_states=stage2_probe_states, dexp_params=dexp_params,
                final_gate_thresholds=_final_gate_thresholds,
            )
        else:
            _decharge_method = kwargs.get("decharge_method", "pme")
            _final_gate_thresholds = None
            _stage1_protocol_key = None
            _stage2_protocol_key = None

        def _preopt_lambda_identity(filename: str) -> Optional[Dict]:
            """预优化 λ 路径的**语义**身份 —— 读内容，不哈希文件字节。

            读不到（首次运行、被清理、损坏）返回 None：这一项只用于"λ 路径变了
            就别复用最终结果"，缺了不该把整条缓存判死。
            """
            path = os.path.join(self.checkpoint_dir, filename)
            try:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError):
                return None
            if not isinstance(payload, dict):
                return None
            return ABFEPipeline._lambda_path_fingerprint(
                payload.get("lambdas_var"), payload.get("window_ranges")
            )

        def _build_top_level_protocol_key() -> Dict:
            config = dict(self._last_run_config)
            config.pop("resume", None)
            config.pop("run_equilibration", None)
            config = _strip_non_identity_kwargs(config)
            payload = {
                "kind": "abfe_final_result",
                "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
                "boresch_attachment_cycle_version": 2,
                "run_config": config,
                "potential_type": potential_type,
                "dexp_params": dexp_params,
                # 🔑 [2026-09-01] 同 `_stage_protocol_key`，见那里的说明。
                "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
                "torsion_params": torsion_params,
                "decharge_method": kwargs.get("decharge_method", "pme"),
                "system_xml_sha256": _system_xml_hash(self.system),
                "topology_sha256": _topology_hash(self.topology),
                # 🔑 [2026-08-05 修] 同 `_stage_protocol_key` 等三处：不放
                # `coordinates_nm_sha256`。这是这条 resume 短路里**实测真的触发过**
                # 的那一处——用户的运行日志里出现过
                # "⚠️ 已有 final_results.json 协议指纹不匹配"，根因就是
                # `self.positions` 在"本次调用刚完成预平衡/Boresch 再平衡"
                # （多叠了一次 2000 步最小化）与"resume 时读轨迹末帧"（没有）之间
                # 天然不同，跟这条腿的物理内容是否真的变了完全无关。
                #
                # 🔑 [2026-08-24 修] 这里曾经还有 `"code_sha256": _code_hash()`。
                # 删掉理由跟上面一模一样，只是换了个字段：对 4 个整份 `.py` 文件
                # 内容取哈希，任何不相关的改动（这次是修 `ibs_engine.py` 里一处
                # 吞异常的 bug）都会让它变，导致 `final_results.json` 的顶层
                # early-return 在 resume 时被判失效，逼着整段重新校验/运行——
                # 跟上面这段注释描述的坐标哈希问题是同一类"强判据绑错了不该绑的
                # 东西"，只是这次是 code_sha256。比较逻辑那一侧改用
                # `_protocol_fingerprint_ignoring_code_hash` 兼容还带着旧字段的
                # 历史缓存。
                "ligand_indices": [int(i) for i in self.ligand_indices],
                "constraint_identity": constraint_identity_fingerprint(
                    self.system, self.ligand_indices
                ),
                "charge_transfer_reservoir_correction": getattr(
                    self, "charge_transfer_reservoir_correction", None
                ),
                # 🔑 [P0] 整体嵌入两份 stage 协议指纹。见上面那段说明：顶层早退
                # 发生在 stage 校验之前，不嵌进来就等于给旧结果开了一条绕过所有
                # stage 级失效逻辑的后门。嵌整份而不是逐项抄，是为了让 stage key
                # 将来新增任何字段时顶层自动跟上，不需要记得同步两处。
                "stage1_protocol_key": _stage1_protocol_key,
                "stage2_protocol_key": _stage2_protocol_key,
                "temperature_K": self.temperature.value_in_unit(unit.kelvin),
                "pressure_bar": self.pressure.value_in_unit(unit.bar),
                "aces_softcore_params": ACESoftcorePotential.optimize_alpha(
                    len(self.ligand_indices)
                ),
                "wca_accounting_version": WCA_ACCOUNTING_VERSION,
                "ibs_bias_protocol_version": IBS_BIAS_PROTOCOL_VERSION,
                "thermodynamic_path_protocol_version": (
                    THERMODYNAMIC_PATH_PROTOCOL_VERSION
                ),
                "traditional_lj_lrc_protocol_version": (
                    TRADITIONAL_LJ_LRC_PROTOCOL_VERSION
                ),
                # 实际用到的 λ 路径由预优化器在**运行期**算出，只落在这两个 JSON 里；
                # `stage1/stage2_protocol_key` 只记 `requested_n_states`、**不含 λ 值**。
                # 所以这一项不能删 —— 删了，改过的 λ 路径会命中旧的最终结果缓存。
                #
                # 但也不能哈希**文件字节**（2026-09-10 改）：那两个 JSON 里还有
                # `path_diagnostics` / `provenance` 这类与物理无关的内容，键序、多一个
                # 诊断字段、浮点 repr 变化都会作废用户**已经算完**的最终结果。这与
                # `code_sha256`(08-24)、`system_xml_hash` + `positions_sha256`(09-09)
                # 完全同型 —— 本仓库已经为这个形状付过三次代价。
                #
                # 改用**语义身份**：只取 `lambdas_var` + `window_ranges`，走既有的
                # `_lambda_path_fingerprint()`（内部 `_lambda_signature` 四舍五入到 8 位）。
                # λ 真变了才失效，字节抖动不失效。
                "preopt_lambda_path": {
                    "decharging": _preopt_lambda_identity("preopt_dual_decharging.json"),
                    "vanishing": _preopt_lambda_identity("preopt_dual_vanishing.json"),
                },
            }
            # 🔑 [2026-08-31 P1] 同 _stage_protocol_key 里的说明：顶层
            # final_results.json 早退先于内层指纹，换 repeat_seed 必须失配。
            _seed_contract = self.seed_contract_identity()
            if _seed_contract is not None:
                payload["seed_contract"] = _seed_contract
            _residual_payload = self.residual_sampling_protocol_payload()
            if _residual_payload is not None:
                payload["residual_sampling"] = _residual_payload
            if getattr(self, "_coion_runtime_identity", None) is not None:
                payload["co_alchemical_ion_runtime_identity"] = (
                    self._coion_runtime_identity
                )
            return _protocol_fingerprint(payload)

        def _build_sampling_protocol_key(path, scheme: Optional[str] = None) -> Dict:
            """Build the identity for a completed single/2D sampling result.

            The outer ``sampling_*.json`` files are aggregate results.  A cache hit
            here must therefore be at least as strict as the REMD/u_kn gates below;
            otherwise a changed co-ion identity can be hidden by an old aggregate
            result and ``_run_2d_lambda_stage`` (where the detailed gates live) is
            never reached.
            """
            selected_scheme = str(scheme or decoupling_scheme)
            normalized_path = [
                [float(point[0]), float(point[1])] for point in (path or [])
            ]
            payload = {
                "kind": "abfe_sampling_result",
                "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
                "scheme": selected_scheme,
                "path": normalized_path,
                "n_steps_per_window": int(n_steps_per_window),
                "steps_per_update": int(steps_per_update),
                "potential_type": str(potential_type),
                "system_type": str(system_type),
                "enable_early_stop": bool(enable_early_stop),
                "enable_gradual_warmup": bool(
                    kwargs.get("enable_gradual_warmup", True)
                ),
                "warmup_steps": int(kwargs.get("warmup_steps", 500000)),
                "dexp_params": dexp_params,
                "system_xml_sha256": _system_xml_hash(self.system),
                "topology_sha256": _topology_hash(self.topology),
                "ligand_indices": [int(i) for i in self.ligand_indices],
                "temperature_K": self.temperature.value_in_unit(unit.kelvin),
                # Diagnostics/source/timestamps are provenance, not sampling
                # Hamiltonian inputs. Keep this payload narrow so re-derived
                # diagnostics do not invalidate an identical result.
                "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
                "coion_identity": getattr(self, "_coion_runtime_identity", None),
                "charge_transfer_reservoir_correction": getattr(
                    self, "charge_transfer_reservoir_correction", None
                ),
            }
            # 🔑 [2026-08-31 P1] single/2D 的 resume 分支只比这个 key 就直接复用
            # cached_sample，内层 REMD/u_kn 指纹根本到不了。换 repeat_seed 必须失配。
            _seed_contract = self.seed_contract_identity()
            if _seed_contract is not None:
                payload["seed_contract"] = _seed_contract
            return _protocol_fingerprint(payload)

        def _build_geodesic_path_protocol_key() -> Dict:
            """Build the pre-optimization identity for the 2D geodesic path."""
            payload = {
                "kind": "abfe_2d_geodesic_path",
                "preopt_hamiltonian_protocol_version": PREOPT_HAMILTONIAN_PROTOCOL_VERSION,
                "scheme": "2d_geodesic",
                "system_xml_sha256": _system_xml_hash(self.system),
                "topology_sha256": _topology_hash(self.topology),
                "ligand_indices": [int(i) for i in self.ligand_indices],
                "potential_type": str(potential_type),
                "n_grid": int(n_states_per_stage),
                "n_steps_per_point": 3000,
                "temperature_K": self.temperature.value_in_unit(unit.kelvin),
                "platform_name": str(self.platform_name),
                "optimizer_protocol_version": GEODESIC_PATH_PROTOCOL_VERSION,
                "coion_identity": getattr(self, "_coion_runtime_identity", None),
                "charge_transfer_reservoir_correction": getattr(
                    self, "charge_transfer_reservoir_correction", None
                ),
            }
            if getattr(self, "_coion_runtime_identity", None) is not None:
                payload["coion_probe_hamiltonian_protocol_version"] = (
                    COION_PREOPT_HAMILTONIAN_PROTOCOL_VERSION
                )
            return _protocol_fingerprint(payload)

        def _path_content_fingerprint(path) -> str:
            """Hash the actual ordered lambda points stored in a path cache."""
            normalized = [
                [float(point[0]), float(point[1])] for point in (path or [])
            ]
            return _sha256_text(json.dumps(normalized, separators=(",", ":")))

        def _load_validated_simple_path(path_file: str, scheme: str):
            """Load a deterministic 1D/diagonal path only with a full identity.

            A path cache is part of the Hamiltonian: accepting a same-name file
            with a different state count or edited lambda values silently changes
            the sampled states.  Require the path protocol fingerprint written
            by the producer and validate shape/endpoints before use.
            """
            with open(path_file, "r", encoding="utf-8") as handle:
                cached = json.load(handle)
            if cached.get("scheme") != scheme:
                raise ValueError("路径缓存 scheme 不匹配")
            raw_path = cached.get("path")
            if not isinstance(raw_path, list) or len(raw_path) != int(n_states_per_stage):
                raise ValueError("路径缓存状态数与当前请求不匹配")
            points = []
            for point in raw_path:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError("路径缓存点必须是二维 (lambda_coul, lambda_vdw)")
                values = [float(point[0]), float(point[1])]
                if not np.all(np.isfinite(values)) or any(v < 0.0 or v > 1.0 for v in values):
                    raise ValueError("路径缓存包含非法 lambda")
                points.append(tuple(values))
            if points[0] != (1.0, 1.0) or points[-1] != (0.0, 0.0):
                raise ValueError("路径缓存端点必须为 (1,1) -> (0,0)")
            point_array = np.asarray(points, dtype=float)
            if np.any(np.diff(point_array, axis=0) > 1.0e-12):
                raise ValueError("路径缓存 lambda 必须逐步单调不增")
            if scheme in {"single_lambda", "2d_diagonal"} and np.any(
                np.abs(point_array[:, 0] - point_array[:, 1]) > 1.0e-12
            ):
                raise ValueError("single/diagonal 路径必须满足 lambda_coul=lambda_vdw")
            expected_key = _build_sampling_protocol_key(points, scheme)
            if cached.get("protocol_key") != expected_key:
                raise ValueError("路径缓存协议指纹缺失或不匹配")
            return points

        if decoupling_scheme == "dual_lambda":
            self._analysis_stage_protocols = {"decharging": _stage1_protocol_key, "vanishing": _stage2_protocol_key}
            analysis_context = {
                "stage_protocol_keys": self._analysis_stage_protocols,
                "ligand_conformer_diagnostics": self._ligand_conformer_diagnostics(),
                "constraint_identity": constraint_identity_fingerprint(self.system, self.ligand_indices),
                "charge_treatment": self.charge_treatment,
                "co_alchemical_ion_runtime_identity": getattr(self, "_coion_runtime_identity", None),
                "charge_transfer_reservoir_correction": getattr(self, "charge_transfer_reservoir_correction", None),
                # [2026-12-06 #149] 离线分析回退据此校验窗口盒体积（不进任何协议指纹）。
                "production_box_volume_nm3": self._production_box_volume_nm3(),
            }
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            _atomic_write_json(os.path.join(self.checkpoint_dir, "analysis_context.json"),
                               _protocol_fingerprint(analysis_context))

        _top_level_protocol_key = _build_top_level_protocol_key()

        sampling_key = f"sampling_{decoupling_scheme}"
        samp_status = stages.get(sampling_key, {}).get("status")

        if resume and samp_status == "completed":
            results_file = os.path.join(self.output_dir, "final_results.json")
            if os.path.exists(results_file):
                with open(results_file, "r", encoding="utf-8") as f:
                    final = json.load(f)
                cached_top_key = final.get("protocol_key")
                if cached_top_key is None:
                    self._log(
                        "  [WARN] 已有 final_results.json 缺少协议指纹（旧版本产物，可能产生于本次"
                        "WCA 记账口径修复之前），拒绝直接复用，将重新校验/运行各阶段"
                    )
                elif _protocol_fingerprint_ignoring_code_hash(
                    cached_top_key
                ) != _protocol_fingerprint_ignoring_code_hash(_top_level_protocol_key):
                    self._log(
                        f"  [WARN] 已有 final_results.json 协议指纹不匹配（"
                        f"{_summarize_protocol_mismatch(cached_top_key, _top_level_protocol_key)}"
                        "），拒绝直接复用，将重新校验/运行各阶段"
                    )
                else:
                    # 🔑 [P1-12] 协议指纹一致还不够：一份被截断/损坏的
                    # final_results.json（缺必需热力学字段、ΔG/误差 NaN/Inf、
                    # 误差为负、或自带 converged=False）同样不得被当成最终答案
                    # 早退返回。统一走 abfe_core.validate_final_leg_result，
                    # 与 runabfe 的两腿汇总/回退分析、combine_binding_free_energy
                    # 共用同一份判据；校验失败按"指纹不匹配"同一口径处理——
                    # 记录、拒绝复用、落到下面的重新校验/运行路径。
                    try:
                        validate_final_leg_result(
                            final,
                            context=f"{system_type} final_results cache",
                            source=results_file,
                        )
                    except FinalResultValidationError as gate_exc:
                        self._log(
                            f"  [WARN] 已有 final_results.json 未通过统一 sanity gate（{gate_exc}），"
                            "拒绝直接复用，将重新校验/运行各阶段"
                        )
                    else:
                        # [2026-12-06 #149] 已提交生产盒：记过且不同 ⟹ 不早退（落到下面逐阶段校验）；
                        # 没记（旧产物）⟹ 照常复用，标未验证。
                        _final_box_status = _production_box_volume_status(
                            final.get("production_box_volume_nm3"), self._production_box_volume_nm3())
                        if _final_box_status == "mismatch":
                            self._log(
                                f"  [WARN] 已有 final_results.json 的生产盒体积 "
                                f"{final.get('production_box_volume_nm3')!r} nm³ 与当前 "
                                f"{self._production_box_volume_nm3()!r} nm³ 不同，拒绝直接复用，将重新校验/运行各阶段"
                            )
                        else:
                            final["production_box_volume_verified"] = _final_box_status == "match"
                            self._log(f"  {decoupling_scheme} 采样已完成，协议指纹一致，跳过")
                            self.results["final"] = final
                            self._log("  [OK] 已加载已有最终结果")
                            return final
            else:
                self._log("  [WARN] 状态标记为完成但未找到结果文件，重新运行采样")
        # Stage 0: 在完整复合物主线中显式计算 Boresch attachment A′→A。
        # 它必须与随后 stage1/stage2 使用同一个 committed Boresch Hamiltonian；
        # 溶剂腿没有 Boresch，因此不运行 stage0。
        stage0 = None
        if system_type == "complex" and _has_valid_boresch_restraint(boresch_params):
            attachment_lambdas = [
                float(x)
                for x in (
                    kwargs.get("attachment_lambdas")
                    or DEFAULT_BORESCH_ATTACHMENT_LAMBDAS
                )
            ]
            attachment_config = {
                "lambdas": attachment_lambdas,
                "n_steps_per_state": int(
                    kwargs.get("attachment_n_steps_per_state", 250_000)
                ),
                "equil_steps_per_state": int(
                    kwargs.get("attachment_equil_steps_per_state", 50_000)
                ),
                "steps_per_sample": int(
                    kwargs.get("attachment_steps_per_sample", 1_000)
                ),
                # 🔑 [2026-08-31 P1] attachment 腿接入 repeat-seed contract。
                # 这里原来是写死的 `kwargs.get("attachment_seed", 20260728)`：
                # 无论 repeat_seed 取什么，stage0 都用同一个种子，于是所有
                # "独立重复"的 ΔG_attach **逐位相同**，重复间经验 σ 被系统性低估
                # （P1-18 只修了 _remd_sampling_fingerprint 那条路径，attachment
                # 在修复面之外）。这个标量同时喂给 run_boresch_attachment_leg
                # （逐窗再派生 seed + 7919*k + 1）和下面的 stage0_protocol_key，
                # 所以改成 ledger 派生，一处就同时修好数值独立性与缓存失效。
                # 没有 ledger 时（未启用 repeat-seed 的调用方）保持旧常量，逐位不变。
                # getattr 兜底的理由同 seed_contract_snapshot()：生产路径上
                # `seed_ledger` 在 __init__ 里一定被赋值，但 object.__new__ 造的
                # 测试 stub 没有它。
                "seed": int(
                    self._seed_for("attachment", "stage0", "global", "integrator")
                    if getattr(self, "seed_ledger", None) is not None
                    else kwargs.get("attachment_seed", 20260728)
                ),
                "n_seeds": int(kwargs.get("attachment_n_seeds", 1)),
            }
            # 🔑 [2026-08-05 修] 这里**故意不放** `coordinates_nm_sha256`。
            # `self.positions` 在"本次调用刚跑完预平衡"（额外叠了 2000 步最小化，
            # 见 run_full_pipeline 第 1 节）与"resume 时直接读 DCD 末帧"
            # （不叠最小化）这两条路径下，即便描述的是同一段已完成、内容完全
            # 相同的物理轨迹，也会产生不同的坐标数组、从而不同的哈希——
            # 实测这会让 Stage 0 attachment 缓存在**每一次**跨进程 resume 都
            # 判"不匹配"而整段重跑（~7 min），即使协议、System、Boresch 参数
            # 全部没变。真正该守护的"坐标/构型是否还对得上"已经由
            # `boresch_equilibrium_committed.json` +
            # `_assert_committed_boresch_still_matches_pose()`（σ 偏差核对）
            # 与预平衡自己的 `pre_equilibration_fingerprint.json` +
            # `status=completed` 门分别把住了，不需要在这里再叠一份对实现细节
            # （有没有跑那额外 2000 步）比坐标数组的强判据。
            # 🔑 [2026-08-27 修] 这里原来直接放整个 `boresch_params`（未收窄），
            # 是"Boresch attachment stage0 缓存缺失、非法或协议指纹不匹配"
            # 每次 resume 都触发的根因：
            #   - 首次提交路径 `_commit_ensemble_boresch_equilibrium` 会往
            #     `boresch_params` 里多塞一个 `last_frame_geometry_diagnostic`
            #     诊断字段（其自身注释就写明"末帧仅作 diagnostic"，不是
            #     Hamiltonian 的一部分）；
            #   - 之后每次 resume 复用已提交值的分支（上面 r0=3.64 Å 那条
            #     日志所在处）只覆盖 `equilibrium_values`，不会再补上这个
            #     诊断字段。
            #   两条路径产出的 `boresch_params` 字典形状因此永远对不上，即使
            #   真正决定 attachment Hamiltonian 的锚点原子/平衡值/力常数逐位
            #   相同、且已经过 `_assert_committed_boresch_still_matches_pose`
            #   核对。改用同一个既有的收窄函数
            #   `_preopt_boresch_protocol_payload`（`_build_sampling_
            #   protocol_key` 等三处已经在用，专门就是为了排除 diagnostics/
            #   scores/provenance），只保留 receptor_indices/ligand_indices/
            #   equilibrium_values/force_constants 四项。
            stage0_protocol_key = _protocol_fingerprint({
                "kind": "boresch_attachment_stage0",
                "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
                "attachment_config": attachment_config,
                "system_xml_sha256": _system_xml_hash(self.system),
                "topology_sha256": _topology_hash(self.topology),
                "box_vectors_sha256": _box_vectors_hash(self.box_vectors),
                "ligand_indices": [int(i) for i in self.ligand_indices],
                "constraint_identity": constraint_identity_fingerprint(
                    self.system, self.ligand_indices
                ),
                "temperature_K": self.temperature.value_in_unit(unit.kelvin),
                "platform_name": self.platform_name,
                # 🔑 [2026-08-31 P1] 换 repeat_seed 必须让 stage0 缓存失配。
                # 上面的 `seed` 已是 ledger 派生（会随 repeat_seed 变），这里再
                # 显式带上整份 contract 快照，与 _remd_sampling_fingerprint /
                # _build_sampling_protocol_key 的口径一致；ledger 为 None 时
                # snapshot() 返回 None，旧指纹逐位不变。
                "seed_contract": self.seed_contract_identity(),
            })
            if decoupling_scheme == "dual_lambda":
                analysis_context["attachment_protocol_key"] = stage0_protocol_key
                _atomic_write_json(os.path.join(self.checkpoint_dir, "analysis_context.json"),
                                   _protocol_fingerprint(analysis_context))
            # 🔑 [2026-09-24 CODE_REVIEW #1] 收敛门开关按**本次**运行取，缓存校验和
            # 新跑共用这一份。原来缓存校验读的是缓存自带的 `convergence_gates_enforced`：
            # 复现模式（门关）落盘的未收敛结果，被生产模式 resume 时会原样放行。
            # 故意不进 stage0_protocol_key（进了会作废全部现存 attachment 缓存）——
            # 本次要求收敛而缓存未收敛时，下面的校验抛错 ⟹ 走 except 重跑。
            _attach_enforce_gates = bool(kwargs.get(
                "attachment_enforce_convergence_gates",
                not _repro_uniform_states,
            ))
            stage0_file = os.path.join(
                self.checkpoint_dir, "stage0_attachment.json"
            )
            if resume and os.path.isfile(stage0_file):
                try:
                    with open(stage0_file, encoding="utf-8") as handle:
                        stage0_doc = json.load(handle)
                    cached_stage0 = stage0_doc.get("result") or {}
                    cached_values = validate_boresch_attachment_result(
                        cached_stage0,
                        require_converged=_attach_enforce_gates,
                    )
                    cached_protocol_key = stage0_doc.get("protocol_key")
                    # Legacy Stage 0 caches included the global four-file
                    # code hash.  It is deliberately excluded from the
                    # attachment contract now: unrelated pipeline edits
                    # must not force another attachment simulation.
                    if isinstance(cached_protocol_key, dict):
                        cached_protocol_key = dict(cached_protocol_key)
                        cached_payload = cached_protocol_key.get("payload")
                        if isinstance(cached_payload, dict):
                            cached_protocol_key["payload"] = dict(cached_payload)
                            cached_protocol_key["payload"].pop("code_sha256", None)
                            cached_protocol_key["sha256"] = _sha256_text(
                                json.dumps(
                                    _canonical_protocol_value(
                                        cached_protocol_key["payload"]
                                    ),
                                    sort_keys=True,
                                    separators=(",", ":"),
                                    ensure_ascii=False,
                                    allow_nan=False,
                                )
                            )
                    if cached_protocol_key == stage0_protocol_key:
                        stage0 = cached_stage0
                        self._log(
                            "  Boresch attachment stage0 协议指纹一致，复用缓存: "
                            f"ΔG={float(cached_values[0]):.4f} ± "
                            f"{float(cached_values[1]):.4f} kJ/mol"
                        )
                    else:
                        self._log(
                            "  [WARN] Boresch attachment stage0 缓存缺失、非法或协议指纹不匹配，"
                            "重新运行"
                        )
                except Exception as exc:
                    self._log(
                        f"  [WARN] Boresch attachment stage0 缓存读取失败: {exc}；重新运行"
                    )

            if stage0 is None:
                self._log("\nStage 0: Boresch attachment (A′→A)")
                stage0 = run_boresch_attachment_leg(
                    self.system,
                    self.topology,
                    self.positions,
                    self.box_vectors,
                    boresch_params,
                    temperature_k=float(
                        self.temperature.value_in_unit(unit.kelvin)
                    ),
                    lambdas=attachment_lambdas,
                    n_steps_per_state=attachment_config["n_steps_per_state"],
                    equil_steps_per_state=attachment_config["equil_steps_per_state"],
                    steps_per_sample=attachment_config["steps_per_sample"],
                    platform_name=self.platform_name,
                    seed=attachment_config["seed"],
                    n_seeds=attachment_config["n_seeds"],
                    output_dir=os.path.join(self.output_dir, "attachment"),
                    # 🔑 [2026-09-22] attachment 腿的**收敛**门（BAR/TI 一致性 +
                    # split-half）在复现模式下默认只记录不阻断。
                    #
                    # 理由：复现模式的目的是让每条腿都跑完、把数摆出来对比，
                    # 而这两道门的阈值（0.5 kJ/mol 地板、3σ 系数）是在别的体系上
                    # 定的，套到小片段体系上会以「超线 3.7%」这种幅度把整个 run
                    # 打死（真机 cyclod_ligand1/rep2：drift 0.5599 vs 容差 0.5400）。
                    # ⚠️ 关掉的只有这两道**收敛**门。`ΔG ≥ 0`、力组占用、几何奇点、
                    # λ 阶梯方向这些**正确性**门任何时候都不关（见
                    # `run_boresch_attachment_leg` 的 docstring），而且结果里的
                    # `converged` / `convergence_gates_enforced` 会如实记下这次
                    # 是拦了还是只记录了。
                    enforce_convergence_gates=_attach_enforce_gates,
                    log=self._log,
                )
                if not stage0.get("convergence_gates_enforced", True):
                    self._log(
                        "  [复现模式] attachment 腿的收敛门**只记录不阻断**"
                        f"（converged={stage0.get('converged')}）。"
                        "超容差的诊断照样写进 stage0_attachment.json，"
                        "这条腿的数只能作对比用，不得直接当可发布结果。"
                    )
                # 门是这一跑自己关掉的（复现模式）⟹ 这里就不能再拿 converged=False
                # 把它拦死。放宽的只有 converged 一项，ΔG/σ 的有限性照常硬判。
                _gates_off = not bool(stage0.get("convergence_gates_enforced", True))
                if _gates_off:
                    self._log(
                        "  [复现模式] attachment 腿 converged="
                        f"{stage0.get('converged')}，但本跑已显式关掉它的收敛门 ⟹ "
                        "不阻断，如实带着这个标记继续。"
                        "[WARN] 这条腿的 ΔG 只能作对比用，不得作为可发布结果。"
                    )
                attachment_dg, attachment_err = validate_boresch_attachment_result(
                    stage0, require_converged=not _gates_off)
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                _atomic_write_json(stage0_file, _json_safe({
                    "protocol_key": stage0_protocol_key,
                    "result": stage0,
                }))
                self._update_stage_status(
                    "sampling_dual_attachment",
                    "completed",
                    {"total_delta_G": attachment_dg},
                )
        # [P0-REMD-CUDA] attachment 腿建过 len(attachment_lambdas) 个 Context；
        # 若它们没释放，这里就会比"预平衡结束"高出若干个 317 MiB。
        self._log_vram("Stage 0 attachment 结束")
        if decoupling_scheme == "dual_lambda":
            # _decharge_method / _final_gate_thresholds / _stage{1,2}_protocol_key
            # 已在**顶层早退之前**构造（见上面 `_build_top_level_protocol_key` 前的
            # 那一段）——它们必须先于早退存在，否则顶层指纹无法把 stage 身份包进去。
            # 🔑 [预优化缓存范围收窄] λ 路径预优化（跑一次要几个小时）用这份
            # 单独的、更窄的指纹判定缓存有效性，不用上面完整的
            # _stage1_protocol_key/_stage2_protocol_key——否则任何跟预优化无关
            # 的代码修复（窗口修复循环、production checkpoint 续采等）都会
            # 通过完整 code_sha256 连带让预优化缓存失效，见 _preopt_protocol_key
            # 的完整说明。
            _stage1_preopt_key = self._preopt_protocol_key(
                "decharging", potential_type, boresch_params, _decharge_method,
                dexp_params=dexp_params,
                requested_n_states=stage1_states,
                pilot_n_steps_per_state=10000,
                pilot_finite_difference_delta="n/a",
            )
            _stage2_preopt_key = self._preopt_protocol_key(
                "vanishing", potential_type, boresch_params, _decharge_method,
                dexp_params=dexp_params,
                requested_n_states=stage2_probe_states,
                pilot_n_steps_per_state=int(
                    kwargs.get("pilot_n_steps_per_state", 10000)
                ),
                pilot_finite_difference_delta=float(
                    kwargs.get("pilot_finite_difference_delta", 0.01)
                ),
                # 第 2 层「派生路径」：只影响布点分窗，变了可从旧 pilot 离线重算。
                # 🔑🔑 [2026-09-20] 键表**只留一份**：`_PREOPT_DERIVED_PATH_KEYS`。
                # 这里原来手抄了一份，两份之间漏掉了 `stage2_last_window_max_states`
                # —— 而 `_preopt_protocol_key` 是按常量表铺键的（见该函数里的
                # `for name in _PREOPT_DERIVED_PATH_KEYS`），漏抄的那个键于是恒为
                # None：改这个数**不作废任何派生层缓存**，resume 直接拿到一份按
                # 另一个末窗上界分出来的布局。手抄一份就会漏一次，所以不抄。
                derived_path_params={
                    k: kwargs.get(k) for k in _PREOPT_DERIVED_PATH_KEYS_ALL
                },
            )
            stage1_key = "sampling_dual_decharging"
            stage2_key = "sampling_dual_vanishing"
            stage1_status = stages.get(stage1_key, {}).get("status")
            stage2_status = stages.get(stage2_key, {}).get("status")
            stage1_file = os.path.join(self.checkpoint_dir, "stage1_decharging.json")
            stage2_file = os.path.join(self.checkpoint_dir, "stage2_vanishing.json")
            preopt1_file = os.path.join(
                self.checkpoint_dir, "preopt_dual_decharging.json"
            )
            preopt2_file = os.path.join(
                self.checkpoint_dir, "preopt_dual_vanishing.json"
            )
            window_ranges_1 = None
            window_ranges_2 = None
            # [IBS_BIAS_PROTOCOL_VERSION=20] Stage 2 pilot's real measured mean
            # gradient (mean_dU_dlambda_kJ_mol per pilot lambda point) -- set
            # below whichever path optimized_lambdas_2 comes from (cache hit or
            # fresh generation), consumed by _run_stage2_once further down to
            # let run_all_windows TI-warm-start f_k instead of cold-starting at
            # 0.0. Stays None (no warm-start, today's behavior) for stale
            # caches predating this field, or for decharging (unused there).
            stage2_pilot_lambdas = None
            stage2_pilot_mean_dU_dlambda = None
            # 🔑 [窗口预热状态机重构 Stage 0] 精度字段，跟 mean_dU_dlambda 一样
            # 从同一份 pilot_points 里提取；同样对 stale cache/decharging 保持
            # None（没有精度数据 = 不可信，见 pilot_ti_seed_trust_diagnostics）。
            stage2_pilot_std_dU_dlambda = None
            stage2_pilot_n_dU_dlambda_samples = None

            # === Stage 1: pre-opt + resume check ===
            optimized_lambdas_1 = None
            if resume and os.path.exists(preopt1_file):
                try:
                    with open(preopt1_file, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    cached_lambdas = cached["lambdas_var"]
                    # 🔑 [P0] n_states 相等只是"缓存态数没变"的一种情况；另一种合法情况
                    # 是本协议下的自动加密（refine_stage_lambda_path_by_overlap）已经把
                    # 态数从最初的猜测值（stage1_states）真实地涨到了更高的值——那是
                    # 花了真实 GPU production 才验证出来的更好起点，不能因为进程重启后
                    # n_states 对不上就当成"不匹配"整个丢弃、逼着从最初的猜测值重来。
                    # 只有当 provenance.source=="auto_repair_by_overlap" 且协议指纹
                    # （potential_type/Boresch/decharge_method/WCA/IBS 偏置协议版本）
                    # 跟当前完全一致时，才信任这份态数已变的缓存并采用它的态数。
                    cached_protocol = cached.get("protocol_key")
                    cached_source = cached.get("provenance", {}).get("source")
                    # 🔑 [P1 修复] 之前只有 is_verified_auto_repair（态数变了的分支）
                    # 才会检查协议指纹，态数恰好没变的分支完全不检查
                    # cached_protocol == _stage1_protocol_key——切换势函数/Boresch/
                    # 体系坐标/softcore 变体/代码版本后，只要凑巧态数相同，就会静默
                    # 复用旧协议优化出的 λ 路径和窗口划分（stage 结果缓存本身仍会
                    # 因指纹不匹配正确重跑，所以不会导致 ΔG 静默算错，但会在错误的
                    # 路径上浪费 GPU、提高 overlap 失败概率）。现在两个分支都先要求
                    # 协议指纹严格一致，态数是否变化只决定"指纹一致后还要不要额外
                    # 检查态数变化本身是否来自已验证的自动加密"。
                    # 🔑 [预优化缓存范围收窄] 这里比对的是 _stage1_preopt_key（窄
                    # 指纹），不是 _stage1_protocol_key（宽指纹，含完整四文件
                    # code_sha256）——预优化缓存的有效性不应该被 stage 采样/
                    # 窗口修复循环相关的代码修复连带作废，见 _preopt_protocol_key。
                    protocol_match = cached_protocol is not None and cached_protocol == _stage1_preopt_key
                    if not protocol_match and self._preopt_cache_matches_ignoring_code_hash(
                        cached_protocol, _stage1_preopt_key
                    ):
                        # 🔑 [预优化缓存 schema 迁移] 缓存是 _preopt_protocol_key 上线
                        # 之前写的旧宽指纹，跟新窄指纹逐字节比较必然不相等——但物理
                        # 输入逐项核对完全一致，判定为纯 schema 迁移，不重新优化，
                        # 原地把 protocol_key 重新盖成新窄指纹（自愈一次即可）。
                        self._log(
                            "  Stage 1 预优化缓存是旧 schema（_preopt_protocol_key 上线之前写入的"
                            "宽指纹），但预优化实际输入逐项核对完全一致——判定为 schema 迁移，"
                            "不重新优化，原地重盖 protocol_key。"
                        )
                        cached["protocol_key"] = _stage1_preopt_key
                        with open(preopt1_file, "w", encoding="utf-8") as f:
                            json.dump(cached, f, indent=2)
                        protocol_match = True
                    is_verified_auto_repair = (
                        cached_source == "auto_repair_by_overlap"
                        and protocol_match
                    )
                    if protocol_match and (len(cached_lambdas) == stage1_states or is_verified_auto_repair):
                        optimized_lambdas_1 = cached_lambdas
                        if len(cached_lambdas) != stage1_states:
                            self._log(
                                f"  Stage 1 缓存态数 ({len(cached_lambdas)}) 与初始请求 "
                                f"({stage1_states}) 不同，但协议指纹一致且来自本协议下已验证的"
                                "自动加密结果——采用缓存态数，而不是丢弃重新优化。"
                            )
                            stage1_states = len(cached_lambdas)
                        # 🔑 之前这里只读 lambdas_var，缓存里同时存着的 window_ranges
                        # 从未被读回来用——导致手动往缓存文件里塞自定义窗口边界（比如
                        # 只放大某一个窗口去加密局部 λ）完全不会生效，_run_dual_lambda_stage
                        # 还是会用 generate_overlapping_windows 重新自动划分。这里补上，
                        # 并校验覆盖范围与 lambdas_var 长度一致才采用，否则保留 None
                        # 让下游按默认自动划分处理。
                        cached_ranges = cached.get("window_ranges")
                        if cached_ranges:
                            covered = sorted({i for s, e in cached_ranges for i in range(s, e)})
                            if covered == list(range(len(cached_lambdas))):
                                window_ranges_1 = [tuple(r) for r in cached_ranges]
                            else:
                                self._log("  [WARN] Stage 1 缓存里的 window_ranges 覆盖范围与 lambdas_var 不匹配，忽略并回退自动划分")
                        self._log(
                            f"  已加载 Stage 1 优化路径缓存 ({len(optimized_lambdas_1)} 个状态)"
                            + ("，含手动窗口边界" if window_ranges_1 else "")
                        )
                    elif not protocol_match:
                        differences = _protocol_key_differences(
                            cached_protocol, _stage1_preopt_key
                        )
                        self._log(
                            "  [WARN] Stage 1 preopt cache mismatch:\n"
                            + "\n".join(f"    - {item}" for item in differences[:12])
                            + "\n    将重新优化完整 λ 路径。"
                        )
                    else:
                        self._log(
                            f"  [WARN] Stage 1 优化路径缓存状态数不匹配 "
                            f"({len(cached_lambdas)} != {stage1_states})，且非本协议下已验证的自动加密结果，重新优化"
                        )
                except Exception as e:
                    self._log(f"  [WARN] 加载 Stage 1 优化缓存失败: {e}，将重新优化")

            if optimized_lambdas_1 is None:
                try:
                    opt_res = self._run_dual_lambda_optimization(
                        "decharging",
                        n_states=stage1_states,
                        n_steps_per_state=10000,
                        potential_type=potential_type,
                    )
                    optimized_lambdas_1 = opt_res["lambdas_var"]
                    window_ranges_1 = opt_res.get("window_ranges")
                    os.makedirs(self.checkpoint_dir, exist_ok=True)
                    with open(preopt1_file, "w", encoding="utf-8") as f:
                        json.dump({
                            "lambdas_var": optimized_lambdas_1,
                            "window_ranges": window_ranges_1,
                            # 🔑 [预优化缓存范围收窄] 存窄指纹 _stage1_preopt_key，
                            # 不是宽指纹 _stage1_protocol_key——否则下次加载时会跟
                            # 上面改成比对窄指纹的读取逻辑对不上，写完立刻判定
                            # "不匹配"。
                            "protocol_key": _stage1_preopt_key,
                            "n_states": len(optimized_lambdas_1),
                        }, f, indent=2)
                    self._log(f"  [OK] Stage 1 优化路径已缓存")
                except Exception as e:
                    raise RuntimeError(f"Stage 1 自适应优化失败，拒绝静默回退线性路径: {e}") from e

            should_run_stage1 = True
            if resume and stage1_status == "completed" and os.path.exists(stage1_file):
                try:
                    with open(stage1_file, "r", encoding="utf-8") as f:
                        stage1 = json.load(f)
                    cached_protocol_1 = stage1.get("protocol_key")
                    if stage1.get("n_states") != stage1_states:
                        self._log("  [WARN] Stage 1 结果缓存状态数不匹配，重新运行")
                    elif cached_protocol_1 is None:
                        # 🔑 [P0] 之前这里是"信任并跳过"——旧格式缓存(在 protocol_key
                        # 字段存在之前生成，包括 WCA e_base/e_bias 记账口径修复之前的
                        # 所有历史结果)会被直接当成有效结果复用。缺指纹就是没法校验，
                        # 必须 fail closed 视为缓存失效，而不是"大概率没变"。
                        self._log("  [WARN] Stage 1 结果缓存无协议指纹（旧版本产物），视为缓存失效，重新运行")
                    elif _protocol_fingerprint_ignoring_code_hash(
                        cached_protocol_1
                    ) != _protocol_fingerprint_ignoring_code_hash(_stage1_protocol_key):
                        self._log(
                            "  [WARN] Stage 1 结果缓存协议指纹不匹配（"
                            f"{_summarize_protocol_mismatch(cached_protocol_1, _stage1_protocol_key)}"
                            "），拒绝静默复用，重新运行"
                        )
                    elif stage1.get("lambda_path_fingerprint") != self._lambda_path_fingerprint(
                        optimized_lambdas_1, window_ranges_1
                    ):
                        self._log("  [WARN] Stage 1 的 λ 内容/窗口边界指纹不匹配，重新运行")
                    else:
                        stage1 = self._validate_stage_checkpoint(
                            stage1, "decharging", _stage1_protocol_key,
                            optimized_lambdas_1, window_ranges_1,
                        )
                        self._log("  双λ Stage 1 (去电荷) 已完成，跳过")
                        should_run_stage1 = False
                except Exception as e:
                    self._log(f"  [WARN] Stage 1 缓存读取失败: {e}，重新运行")

            # === Stage 2: pre-opt + resume check ===
            optimized_lambdas_2 = None
            # 最终生产 λ 节点数：缓存命中或重新优化之后才有值（下面两条分支各赋一次）。
            stage2_states = None
            if resume and os.path.exists(preopt2_file):
                try:
                    with open(preopt2_file, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    cached_lambdas = cached["lambdas_var"]
                    # 🔑 [P0] 同 Stage 1：n_states 不等于最初请求值，不代表缓存无效——
                    # 可能是本协议下的自动加密已经把它真实地涨到了更高的、花了真实
                    # GPU production 验证过的值。只有 provenance.source 属于下方受信
                    # 白名单且协议指纹一致时才信任并采用其态数。白名单曾经只认
                    # "auto_repair_by_overlap"（旧的按 ESS-per-lambda 算术二分插点），
                    # 但 warmup 失败分支现在写出 "fixed_hamiltonian_bidirectional_overlap"、
                    # production ESS 修复分支现在写出
                    # "production_overlap_repair_split_then_probe"——态数变化时这两种
                    # 缓存会被错误当成"未验证"丢弃，逼着已经用真实 GPU production 验证
                    # 过 fixed-H overlap 的插点重新跑一遍。fixed-H 全通过但检测到局部
                    # 热力学瓶颈的分支写出 "fixed_hamiltonian_passed_but_asymmetric_
                    # bottleneck"——同样是真实 GPU production 验证过的插点，遗漏这一条
                    # 会让态数增长后的缓存被判定为"未验证"整体丢弃，逼着从头重新优化。
                    # 🔑 [2026-09-10] 这个集合原来装的是三个 **lambda_placement_method**
                    # 取值，不是 auto-repair 的 provenance.source：
                    #   * "fisher_metric_blended_with_geometric_floor_v21"
                    #     —— 一次**普通**预优化成功后写进 provenance.source 的值
                    #     （abfe_preoptimizer.py ~12912 → 本文件 _placement_source）；
                    #   * "quadratic_geometric_fallback_v21" —— 同类（本文件 ~5996）；
                    #   * "human_anchors_no_probe_fallback" —— 全仓无任何写入方。
                    # 也就是说 `is_verified_auto_repair` 对**每一份正常缓存**都为真，
                    # 等于把下面的态数校验整条豁免掉：缓存 18 态、配置要 24 态也照收，
                    # 跑的是旧梯子而磁盘上记的是新配置。
                    #
                    # preopt_dual_vanishing.json 的 provenance.source 只有三个写入方
                    # （本文件 ~17314 schema 迁移 / ~17442 离线重算 / ~17665 正常预优化），
                    # 前两个都原样保留旧 provenance，第三个写的是 placement_method
                    # ⟹ 这个文件里**根本不存在**"GPU 验证过的自动修复"这种 source。
                    # 所以正确的集合是空的：态数不符就得重跑，别豁免。
                    # 将来真加了会改态数的修复写入方，把它的 source 加进来。
                    _VERIFIED_STAGE2_REPAIR_SOURCES: set = set()
                    cached_protocol = cached.get("protocol_key")
                    cached_source = cached.get("provenance", {}).get("source")
                    # 🔑 [P1 修复] path_protocol_version 只是 _stage2_protocol_key
                    # 完整指纹里的一个子字段（thermodynamic_path_protocol_version
                    # 已经折叠进 _stage_protocol_key），之前把它单独当顶层门槛，
                    # 态数恰好没变时完整的 cached_protocol == _stage2_protocol_key
                    # 从未被检查——跟 Stage 1 是同一个漏洞。现在顶层门槛改为完整
                    # 协议指纹匹配；path_protocol_version 的检查保留在
                    # is_verified_auto_repair 内部作为额外防御，不再单独作为
                    # 顶层旁路条件（否则相当于重新开一个可以绕过完整指纹检查的
                    # 后门）。
                    path_protocol_match = (
                        cached.get("path_protocol_version")
                        == THERMODYNAMIC_PATH_PROTOCOL_VERSION
                    )
                    anchor_contract_match = False
                    try:
                        # 🔑 [2026-08-28] 缺 n_states 会默认用 VANISHING_FINAL_STATE_COUNT
                        # (23) 校验，final_state_count 配置成非 23 时缓存路径恢复的
                        # cached_lambdas 长度不等于 23 就会被误判违反不变量。
                        validate_vanishing_lambda_path_invariants(
                            cached_lambdas, n_states=len(cached_lambdas)
                        )
                        anchor_contract_match = True
                    except Exception as anchor_exc:
                        self._log(
                            "  [WARN] Stage 2 缓存违反 v21 vanishing 路径不变量："
                            f"{anchor_exc}"
                        )
                    # 🔑 [预优化缓存范围收窄] 同 Stage 1：比对 _stage2_preopt_key
                    # （窄指纹），不是 _stage2_protocol_key（宽指纹，含完整四文件
                    # code_sha256）——理由同上，见 _preopt_protocol_key。
                    protocol_match = cached_protocol is not None and cached_protocol == _stage2_preopt_key
                    # 🔑 [2026-09-10 缓存两层拆分] 把"哪一层不匹配"分开看。
                    #
                    #   第 1 层（采样）不匹配 ⟹ pilot 测量本身不可复用，必须重跑 GPU。
                    #   第 1 层匹配、第 2 层（派生路径）不匹配 ⟹ 只是布点/分窗参数变了，
                    #     从缓存里那份 pilot 测量**离线重算**即可，不必重烧 GPU。
                    #
                    # 旧缓存（2026-09-10 之前）没有 `pilot_traversal`，会被读成
                    # legacy 值并因此在第 1 层失配 —— 那是**对的**：加密点的采样
                    # 语义确实变了（见 abfe_preoptimizer 里那段说明）。
                    _cached_sampling, _cached_derived = _split_preopt_protocol_key(
                        cached_protocol
                    )
                    # 旧缓存没记 `pilot_traversal`。只有当那份 pilot **真的含加密点**
                    # 时它才与新语义不同；加密从未触发的话两者等价，别白烧 GPU。
                    if _cached_sampling:
                        _cached_sampling["pilot_traversal"] = _cached_pilot_traversal(
                            cached
                        )
                    _fresh_sampling, _fresh_derived = _split_preopt_protocol_key(
                        _stage2_preopt_key
                    )
                    _sampling_match = bool(_cached_sampling) and (
                        _cached_sampling == _fresh_sampling
                    )
                    _derived_match = _cached_derived == _fresh_derived
                    # 🔑 [P1-20, 2026-07-28] 这里曾有一条 fail-open 旁路：
                    # 环境变量 `ABFE_DEBUG_SKIP_STAGE2_FINGERPRINT=1` 会在指纹不匹配时
                    # 强制 `protocol_match = True`，直接复用磁盘上的 lambdas_var/window_ranges。
                    # 它是 2026-07-19 为省一次 ~20 min pilot 加的临时口子。
                    #
                    # **已删除，且不再提供任何等价开关。** 理由：作业环境里残留一个
                    # 环境变量，就足以让一次完全重跑静默复用另一套代码/Hamiltonian/
                    # 坐标/Boresch 下算出来的 λ 路径 —— 那正是 P0-10 那类「错值活了 17 天」
                    # 的成因，而且这次连一行日志都不会留在结果 JSON 里。
                    # 指纹不匹配就必须重跑 pilot；确实需要一次性迁移旧缓存的，
                    # 走独立离线工具并逐字段核验，不要在生产入口开旁路。
                    if os.environ.get("ABFE_DEBUG_SKIP_STAGE2_FINGERPRINT") is not None:
                        raise RuntimeError(
                            "检测到已废弃的环境变量 ABFE_DEBUG_SKIP_STAGE2_FINGERPRINT。"
                            "该 fail-open 旁路已于 2026-07-28 (P1-20) 删除：它能让完全重跑"
                            "静默复用另一套协议下的 λ 路径。请 unset 后重跑；"
                            "若确需迁移旧预优化缓存，使用独立离线工具并逐字段核验。"
                        )
                    # 🔑 [2026-09-10] 两层拆分的判定必须**优先于** schema 迁移。
                    #
                    # `_preopt_cache_matches_ignoring_code_hash` 会把 `pilot_traversal`
                    # 和五个派生键从两侧一起 pop 掉再比 ⟹ "只有派生层变了"对它来说
                    # 就是"完全一致"，于是它抢先放行、无条件 `protocol_match = True`
                    # 并把新指纹**原地重盖到磁盘上**。后果有两层：离线重算分支永远
                    # 轮不到（它的第一个条件是 `not protocol_match`）；而且改了
                    # densify / window_min|max_states 这类**不改变总态数**的参数时，
                    # 长度门也拦不住 ⟹ 跑的是旧 λ 梯子，磁盘上记的却是新配置，
                    # 下次 resume 连"不匹配"都看不出来了。
                    # 迁移的前提是"**只有** schema/code_sha256 变了、物理输入逐项一致"。
                    # 所以两层都必须先判为一致，它才有资格放行：
                    #   * 采样层不一致 ⟹ pilot 测量本身不可复用，必须重烧 GPU；
                    #   * 派生层不一致 ⟹ 交给下面的离线重算（同样不烧 GPU），
                    #     而不是让迁移原地重盖指纹把差异抹掉。
                    # 少任何一个条件，`_preopt_cache_matches_ignoring_code_hash` 都会
                    # 因为它把这两层从两侧一起 pop 掉而误判成"完全一致"。
                    if (
                        not protocol_match
                        and _sampling_match
                        and _derived_match
                        and self._preopt_cache_matches_ignoring_code_hash(
                            cached_protocol, _stage2_preopt_key
                        )
                    ):
                        # 🔑 [预优化缓存 schema 迁移] 同 Stage 1：缓存是旧宽指纹，物理
                        # 输入逐项核对完全一致时判定为纯 schema 迁移，不重新优化，原地
                        # 重盖 protocol_key。
                        self._log(
                            "  Stage 2 预优化缓存是旧 schema（_preopt_protocol_key 上线之前写入的"
                            "宽指纹），但预优化实际输入逐项核对完全一致——判定为 schema 迁移，"
                            "不重新优化，原地重盖 protocol_key。"
                        )
                        cached["protocol_key"] = _stage2_preopt_key
                        with open(preopt2_file, "w", encoding="utf-8") as f:
                            json.dump(cached, f, indent=2)
                        protocol_match = True
                    # 🔑 [2026-09-10 缓存两层拆分] 第 1 层匹配、只有第 2 层变了：
                    # 从缓存里那份 pilot 测量**离线重算**布点与分窗，不重烧 GPU。
                    #
                    # 这正是拆分的意义所在：改 `stage2_final_n_states` /
                    # `free_energy_densify_points` / `window_min|max_states` 时，
                    # pilot 测到的 dU/dλ 一个字都没变，没有任何理由重跑几十分钟探针。
                    # 重算走的是与主路径**同一个纯函数**
                    # （`redistribute_vanishing_lambda_subdomains`），不是另写一套。
                    # None 一律按 optimize_stage2_vanishing 自己的默认值解析，
                    # 直接读它的签名而不是在这里再抄一份常量——抄的那份迟早漂。
                    import inspect as _inspect

                    _defaults = {
                        name: param.default
                        for name, param in _inspect.signature(
                            DualLambdaPreOptimizer.optimize_stage2_vanishing
                        ).parameters.items()
                    }

                    def _resolve(config_key, signature_key):
                        value = kwargs.get(config_key)
                        if value is None:
                            value = _defaults[signature_key]
                        return int(value)

                    if (not protocol_match) and _sampling_match and not _derived_match:
                        try:
                            _recomputed = recompute_vanishing_path_from_cached_pilot(
                                cached.get("path_diagnostics") or {},
                                n_states=int(stage2_probe_states),
                                final_state_count=_resolve(
                                    "stage2_final_n_states", "final_state_count"
                                ),
                                min_states_per_window=_resolve(
                                    "stage2_window_min_states", "min_states_per_window"
                                ),
                                max_states_per_window=_resolve(
                                    "stage2_window_max_states", "max_states_per_window"
                                ),
                                free_energy_densify_points=_resolve(
                                    "stage2_free_energy_densify_points",
                                    "free_energy_densify_points",
                                ),
                                # 🔑🔑 [2026-09-15] **分窗判据必须透传。**
                                # 不传 ⟹ 离线重算退回等边数贪心的 ranges，而生产是
                                # metric_integral ⟹ 重算出来的布局与 fresh preopt 不一致，
                                # 写回缓存的 `window_ranges`/`subdomain_*` 描述的是另一套布局。
                                # ⚠️ 这三个键都在 `_PREOPT_DERIVED_PATH_KEYS` 里 ——
                                # 它们是**触发**这条离线重算分支的东西，不透传等于
                                # 「因为它变了才重算，重算时却不用它」。
                                partition_criterion=str(
                                    kwargs.get("stage2_window_partition", "arclength")
                                ).lower(),
                                n_windows=kwargs.get("stage2_n_windows"),
                                first_window_max_states=kwargs.get(
                                    "stage2_first_window_max_states"
                                ),
                                # 🔑 [2026-09-20] 同上：末窗上界也在
                                # `_PREOPT_DERIVED_PATH_KEYS` 里，是**触发**这条
                                # 离线重算的键之一。不透传 ⟹ 重算出的 ranges 末窗
                                # 按 `hi` 切，而下面 ~:17473 的权威校验走
                                # `_window_ranges_for_lambdas`、**带 cap** ⟹ 逐字
                                # 比对必然失配 ⟹ 整份缓存被拒、重烧 pilot。
                                # 「只改派生键不重烧 GPU」恰好在该用的场景自毁。
                                last_window_max_states=kwargs.get(
                                    "stage2_last_window_max_states"
                                ),
                            )
                        except Exception as _recompute_exc:  # noqa: BLE001
                            self._log(
                                "  [WARN] Stage 2 派生路径离线重算失败："
                                f"{_recompute_exc}；回退为重跑 pilot。"
                            )
                        else:
                            _new_lambdas = [
                                float(x) for x in _recomputed["lambdas_vdw"]
                            ]
                            if _repro_uniform_states:
                                # 同上：离线重算出来的那张表只是副产物。ranges 也
                                # 必须走权威（显式分窗），否则下面那道「逐字比对」
                                # 必然失配 ⟹ 整份缓存被拒、白烧一轮 pilot。
                                _new_lambdas = uniform_vanishing_lambda_path(
                                    _repro_uniform_states
                                )
                                _recomputed["window_ranges"] = (
                                    self._window_ranges_for_lambdas(
                                        _new_lambdas, kwargs,
                                        cached.get("path_diagnostics") or {},
                                        _vanishing_range_kwargs,
                                    )
                                )
                            self._log(
                                "  Stage 2 preopt 缓存：**采样层一致、派生层不同** —— "
                                "从缓存的 pilot 测量离线重算布点与分窗，不重跑 pilot。\n"
                                f"    态数 {len(cached_lambdas)} → {len(_new_lambdas)}；"
                                f"变化的派生键: "
                                + ", ".join(
                                    f"{k}: {_cached_derived.get(k)!r}→{_fresh_derived.get(k)!r}"
                                    for k in _PREOPT_DERIVED_PATH_KEYS
                                    if _cached_derived.get(k) != _fresh_derived.get(k)
                                )
                            )
                            cached["lambdas_var"] = _new_lambdas
                            cached["window_ranges"] = [
                                [int(a), int(b)] for a, b in _recomputed["window_ranges"]
                            ]
                            cached["n_states"] = len(_new_lambdas)
                            cached.setdefault("provenance", {})[
                                "derived_path_recomputed_offline"
                            ] = True
                            _diag = cached.setdefault("path_diagnostics", {})
                            _diag["subdomain_allocation"] = _recomputed[
                                "subdomain_allocation"
                            ]
                            _diag["actual_state_count"] = len(_new_lambdas)
                            # "这份 ranges 是按什么判据切的"必须留痕 —— 缺了它，
                            # 离线重算带回旧判据布局这件事事后无从对账。
                            _diag["window_partition_criterion"] = _recomputed.get(
                                "partition_criterion"
                            )
                            if _recomputed.get("partition_diagnostics") is not None:
                                _diag["window_partition_diagnostics"] = _recomputed[
                                    "partition_diagnostics"
                                ]
                            cached["protocol_key"] = _stage2_preopt_key
                            with open(preopt2_file, "w", encoding="utf-8") as f:
                                json.dump(_json_safe(cached), f, indent=2)
                            cached_lambdas = _new_lambdas
                            protocol_match = True
                            _derived_match = True
                    is_verified_auto_repair = (
                        cached_source in _VERIFIED_STAGE2_REPAIR_SOURCES
                        and path_protocol_match
                        and protocol_match
                        and anchor_contract_match
                    )
                    # 🔑 [2026-09-10] 缓存里存的是最终生产 λ 节点数，所以校验也只能
                    # 拿最终生产态数比。原来拿探针密度（17）去校验一份完全正确的
                    # 18 点缓存，每次 resume 都判「状态数不匹配」→ 白烧一整轮
                    # pilot（17×30000 步），而重跑写回的仍是 18，下次再判不匹配。
                    _expected_final_states = _resolve(
                        "stage2_final_n_states", "final_state_count"
                    )
                    if protocol_match and anchor_contract_match and (
                        len(cached_lambdas) == _expected_final_states
                        or is_verified_auto_repair
                    ):
                        optimized_lambdas_2 = cached_lambdas
                        # 候选值——布局校验通过之后才提交给 stage2_states。
                        # 见 tests/test_stage2_states_not_contaminated_by_rejected_cache.py
                        _cached_state_count = len(cached_lambdas)
                        cached_ranges = cached.get("window_ranges")
                        # 🔑🔑 [2026-09-15] **校验必须用生产的分窗判据。**
                        # 这里先前写死等边数贪心：metric_integral 下缓存里的 ranges
                        # 与它必然不等 ⟹ 走下面那条「拒绝整份缓存」的分支 ⟹
                        # **每次 resume 重跑一整轮 pilot**。不是打个 WARN 而已。
                        expected_subdomain_ranges = self._window_ranges_for_lambdas(
                            cached_lambdas, kwargs,
                            cached.get("path_diagnostics") or {},
                            _vanishing_range_kwargs,
                        )
                        normalized_cached_ranges = (
                            [tuple(int(x) for x in r) for r in cached_ranges]
                            if cached_ranges else []
                        )
                        if normalized_cached_ranges != expected_subdomain_ranges:
                            self._log(
                                "  [WARN] Stage 2 缓存不是 vanishing v12 的热力学 few-state 子区间布局；"
                                "拒绝单一 [0:K]、overlap=2 或滑动窗口缓存并重新优化。"
                            )
                            optimized_lambdas_2 = None
                            window_ranges_2 = None
                            # 这条缓存整份被拒；stage2_states 仍是 None，下面的
                            # fresh pilot 用的是 stage2_probe_states，不受影响。
                        else:
                            window_ranges_2 = expected_subdomain_ranges
                            stage2_states = _cached_state_count
                            self._log(
                                f"  已加载 Stage 2 热力学 few-state IBS 子区间 "
                                f"({len(optimized_lambdas_2)} 个状态, ranges={window_ranges_2})"
                            )
                            # [IBS_BIAS_PROTOCOL_VERSION=20] Old caches
                            # predating pilot_points won't have this -- stays
                            # None, estimate_f_k_from_pilot_ti() itself also
                            # treats missing/short data as "no seed".
                            _cached_diag = cached.get("path_diagnostics") or {}
                            stage2_pilot_lambdas = _cached_diag.get("pilot_lambdas")
                            _cached_pilot_points = _cached_diag.get("pilot_points")
                            if _cached_pilot_points:
                                stage2_pilot_mean_dU_dlambda = [
                                    p.get("mean_dU_dlambda_kJ_mol") for p in _cached_pilot_points
                                ]
                                # [窗口预热状态机重构 Stage 0] 精度字段——旧
                                # cache（本次改动之前生成）里每个 point 没有
                                # 这两个 key，p.get(...) 返回 None，转成数组
                                # 后是 NaN，pilot_ti_seed_trust_diagnostics()
                                # 会正确地把它判定为不可信，不会报错。
                                stage2_pilot_std_dU_dlambda = [
                                    p.get("std_dU_dlambda_kJ_mol") for p in _cached_pilot_points
                                ]
                                stage2_pilot_n_dU_dlambda_samples = [
                                    p.get("n_derivative_samples") for p in _cached_pilot_points
                                ]
                    elif not protocol_match:
                        differences = _protocol_key_differences(
                            cached_protocol, _stage2_preopt_key
                        )
                        self._log(
                            "  [WARN] Stage 2 preopt cache mismatch:\n"
                            + "\n".join(f"    - {item}" for item in differences[:12])
                            + "\n    将重新优化完整 λ 路径。"
                        )
                    else:
                        self._log(
                            f"  [WARN] Stage 2 优化路径缓存状态数不匹配 "
                            f"({len(cached_lambdas)} != 最终生产态数 "
                            f"{_expected_final_states})，"
                            "且非本协议下已验证的自动加密结果，重新优化"
                        )
                except Exception as e:
                    self._log(f"  [WARN] 加载 Stage 2 优化缓存失败: {e}，将重新优化")

            if optimized_lambdas_2 is None:
                try:
                    opt_res = self._run_dual_lambda_optimization(
                        "vanishing",
                        n_states=stage2_probe_states,
                        # 🔑 2026-07-19: window 0 (lambda_vdw->1 端点) 反复
                        # IBSWarmupConvergenceError，诊断发现 pilot 用 10000 步的
                        # 有限差分探针系统性低估了该区域由稀有/发作性事件主导的
                        # beta^2*Var[dU/dlambda]，导致这段真实热力学长度极大的
                        # 区域分不到足够密度。改为可配置并默认拉长，而不是保持
                        # 硬编码的短探针窗口。
                        n_steps_per_state=int(kwargs.get("pilot_n_steps_per_state", 10000)),
                        potential_type=potential_type,
                        finite_difference_delta=kwargs.get("pilot_finite_difference_delta", 0.01),
                        # 🔑 [shadow early-stop 插桩，Phase A，2026-08-26] 默认 None
                        # ——不显式打开就不产生任何 shadow 诊断，也不改变上面
                        # n_steps_per_state 控制的真实采样长度。见
                        # abfe_preoptimizer.classify_pilot_point_risk_zone /
                        # pilot_block_running_diagnostics 顶部注释。
                        pilot_shadow_checkpoint_interval=kwargs.get(
                            "pilot_shadow_checkpoint_interval"
                        ),
                        # 🔑 [2026-08-27] 跟上面的 n_states（探针网格密度）是两个
                        # 独立的量——这个是最终生产窗口数。默认 None 时不传，
                        # 行为不变（仍是 optimize_stage2_vanishing 自己的默认
                        # 23，走原来那张手工表）。传别的值现在真的生效：
                        # vanishing_subdomain_ranges_from_lambdas 改走
                        # _greedy_vanishing_window_ranges 分组——这条路径还没
                        # 在真机上跑过，第一次用别的态数时请专门看一眼 window 0
                        # 的 ESS。
                        final_state_count=kwargs.get("stage2_final_n_states"),
                        refine_extra_points_per_segment=kwargs.get(
                            "stage2_refine_extra_points_per_segment"
                        ),
                        min_states_per_window=kwargs.get("stage2_window_min_states"),
                        max_states_per_window=kwargs.get("stage2_window_max_states"),
                        # 🔑 [v22] 自由能定向加密；None/0 = 布点与 v21 逐字节相同。
                        free_energy_densify_points=kwargs.get(
                            "stage2_free_energy_densify_points"
                        ),
                    )
                    if _repro_uniform_states:
                        # 复现模式：pilot 照测（f_k 的 TI 热启动、metric_g 诊断
                        # 都还要它），但**布点不由它决定**。
                        optimized_lambdas_2 = uniform_vanishing_lambda_path(
                            _repro_uniform_states
                        )
                        opt_res["lambdas_var"] = optimized_lambdas_2
                        opt_res.setdefault("path_diagnostics", {})[
                            "lambda_placement_method"
                        ] = STAGE2_UNIFORM_LAMBDA_PLACEMENT
                        # 🔑 [2026-09-22] 这条日志是**必须**的：上面
                        # `abfe_preoptimizer` 刚打过一行「Stage 2 热力学长度路径
                        # 完成…λ_vdw: [...]」，那张表在这里已经被丢弃。不说一声的话，
                        # 读日志的人看到的最后一张 λ 表是被替换掉的那张 ——
                        # 09-22 真机上就是这么报了一次「等分没生效」的假警报
                        # （盘上的 preopt/ibs_state 一直是等分的）。
                        self._log(
                            "  [复现模式] ⚠️ 上面那张热力学长度 λ 表**已被丢弃**，"
                            f"改用等分表（{_repro_uniform_states} 态，"
                            f"Δλ={1.0 / (_repro_uniform_states - 1):.10g}）：\n"
                            f"    λ_vdw: {[round(x, 8) for x in optimized_lambdas_2]}"
                        )
                    else:
                        optimized_lambdas_2 = opt_res["lambdas_var"]
                    # 🔑 [2026-08-28] 同上：final_state_count 配置成非 23(比如 12)时，
                    # optimized_lambdas_2 长度正确地是 12，缺 n_states 会拿 23 校验，
                    # 白白拒绝一个完全正确的结果。见 4W53 实跑事故 + 同事排查记录。
                    validate_vanishing_lambda_path_invariants(
                        optimized_lambdas_2, n_states=len(optimized_lambdas_2)
                    )
                    # [IBS_BIAS_PROTOCOL_VERSION=20] Capture the pilot's real
                    # measured mean gradient alongside its lambda placement,
                    # for run_all_windows to TI-warm-start f_k with later.
                    _fresh_diag = opt_res.get("path_diagnostics") or {}
                    stage2_pilot_lambdas = _fresh_diag.get("pilot_lambdas")
                    _fresh_pilot_points = _fresh_diag.get("pilot_points")
                    if _fresh_pilot_points:
                        stage2_pilot_mean_dU_dlambda = [
                            p.get("mean_dU_dlambda_kJ_mol") for p in _fresh_pilot_points
                        ]
                        # [窗口预热状态机重构 Stage 0] 精度字段，见上面 cache
                        # 命中分支的同款注释。
                        stage2_pilot_std_dU_dlambda = [
                            p.get("std_dU_dlambda_kJ_mol") for p in _fresh_pilot_points
                        ]
                        stage2_pilot_n_dU_dlambda_samples = [
                            p.get("n_derivative_samples") for p in _fresh_pilot_points
                        ]
                    # Lambda density is set by measured thermodynamic length;
                    # consecutive thermodynamic intervals are then grouped into
                    # few-state ensembles.  No fixed 0.5 or overlap=2 cut.
                    # 🔑🔑 [2026-09-15] 与 resume 校验、派生层离线重算**共用同一入口**。
                    # 先前这里写死等边数贪心，于是缓存里存的永远是旧判据的 ranges；
                    # 三处只要有一处改判据，缓存校验立刻失配 ⟹ 重跑 pilot。
                    window_ranges_2 = self._window_ranges_for_lambdas(
                        optimized_lambdas_2, kwargs, _fresh_diag,
                        _vanishing_range_kwargs,
                    )
                    opt_res["window_ranges"] = window_ranges_2
                    opt_res.setdefault("path_diagnostics", {})[
                        "window_partition_criterion"
                    ] = str(
                        kwargs.get("stage2_window_partition", "arclength")
                    ).lower()
                    opt_res.setdefault("path_diagnostics", {})[
                        "ibs_ensemble_layout"
                    ] = "few_state_thermodynamic_subdomains"
                    opt_res["path_diagnostics"][
                        "schedule_design_probes_used"
                    ] = bool(
                        _fresh_diag.get("probe_controls_base_lambda_placement", False)
                    )
                    opt_res["n_states"] = len(optimized_lambdas_2)
                    _placement_source = _fresh_diag.get(
                        "lambda_placement_method",
                        "unknown_vanishing_lambda_placement",
                    )
                    opt_res["provenance"] = {
                        "source": _placement_source,
                        "fixed_h_overlap_used": False,
                        "overlap_two_windowing_used": False,
                        "shared_endpoint_states_per_neighbor": 1,
                    }
                    stage2_states = len(optimized_lambdas_2)
                    os.makedirs(self.checkpoint_dir, exist_ok=True)
                    with open(preopt2_file, "w", encoding="utf-8") as f:
                        json.dump({
                            "lambdas_var": optimized_lambdas_2,
                            "window_ranges": window_ranges_2,
                            "n_states": len(optimized_lambdas_2),
                            # 🔑 [预优化缓存范围收窄] 同 Stage 1：存窄指纹
                            # _stage2_preopt_key，不是宽指纹 _stage2_protocol_key。
                            "protocol_key": _stage2_preopt_key,
                            "path_protocol_version": opt_res.get("path_protocol_version"),
                            "path_diagnostics": opt_res.get("path_diagnostics", {}),
                            "provenance": opt_res.get("provenance", {}),
                        }, f, indent=2)
                    self._log(f"  [OK] Stage 2 优化路径已缓存")
                except Exception as e:
                    raise RuntimeError(f"Stage 2 自适应优化失败，拒绝静默回退线性路径: {e}") from e

            # 🔑 [2026-09-11] 分窗权威 + 当前有效 λ 路径的解析**上移到 Stage 2
            # 结果缓存检查之前**。原来整块长在 `if should_run_stage2:` 里面，于是
            # resume 命中时根本不执行，缓存检查拿的是 preopt 的等弧长 window_ranges_2
            # 和尚未演化的 λ 表，而 checkpoint 是用权威 ranges/演化后路径落盘的——
            # `_lambda_path_fingerprint` 把 window_ranges 一起哈希，两边永远对不上：
            # 显式分窗 / metric_integral / 插过点的路径，stage 2 都**永远 resume 不上**，
            # 每次重跑整个 stage。fail-closed 不出错数，但烧的是最贵的那一段。
            #
            # 搬家是安全的：这块只依赖 optimized_lambdas_2 + config + preopt 的
            # path_diagnostics，中间那段（stage 1 执行、精修注释）不改 optimized_lambdas_2。
            # 🔑 [2026-09-11] `stage2_window_ranges`：显式指定分窗的口子。
            #
            # 动机：等**弧长**分窗均衡的是相邻态重叠，而 IBS 是一条轨迹重加权到
            # 窗口内全部 K 个态，难度更接近窗口内的 ∫g dλ。实测（4W53 cyclod，
            # 21 态）五个窗弧长大致相等（2.28~3.29），∫g 却是 19/37/67/97/54 差
            # 5 倍，失败的正是 ∫g 最大那个。而卡住均衡的是 max 不是 min ——
            # 它逼着便宜的地方也只能用小窗：放开到 8 就能得到 [8,5,4,4,4]，
            # 峰值 ∫g 97.0→74.2、不均衡 5.08→2.36，一个态都不用多采。
            #
            # 生产分窗器目前只会给等弧长布局，拿不到这些。所以先开一个显式口子，
            # 让这类布局可以直接上机对照，暂不改默认分窗算法。
            # （`abfe_preoptimizer.partition_windows_by_metric_integral` 已实现
            # 按 ∫g 均衡的划分，同样尚未接入，可用它先离线算出要填的值。）
            # （2026-09-24 更正：已接入，见下面 `stage2_window_partition` 分支；默认仍是 arclength。）
            _partition_criterion = str(
                kwargs.get("stage2_window_partition", "arclength")
            ).lower()
            _explicit_ranges = kwargs.get("stage2_window_ranges")
            if _explicit_ranges:
                expected_vanishing_ranges = [
                    (int(a), int(b)) for a, b in _explicit_ranges
                ]
                # 显式不等于免检：结构与 [min,max] 一条都不放过。
                validate_single_shared_boundary_ranges(
                    expected_vanishing_ranges, len(optimized_lambdas_2)
                )
                # 同上：显式分窗也可能是 metric 形状（每窗最多 8），按 6 拒是自产自拒。
                _dlo, _dhi = partitioner_default_state_bounds()
                _lo = int(_vanishing_range_kwargs.get("min_states_per_window", _dlo))
                _hi = int(_vanishing_range_kwargs.get("max_states_per_window", _dhi))
                _bad = [
                    (a, b) for a, b in expected_vanishing_ranges
                    if not (_lo <= b - a <= _hi)
                ]
                if _bad:
                    raise RuntimeError(
                        f"stage2_window_ranges 含越界窗口 {_bad}；每窗态数必须在 "
                        f"[{_lo}, {_hi}]（两端各一个与邻窗共享的边界态，内部只剩 "
                        f"K-2 个自由态，K<{_lo} 压不平占据）。要用大窗请同时调高 "
                        "stage2_window_max_states。"
                    )
                self._log(
                    f"  [显式分窗] 采用 config 指定的 {len(expected_vanishing_ranges)} "
                    f"个窗口，尺寸={[b - a for a, b in expected_vanishing_ranges]}；"
                    "不使用等弧长自动分窗。"
                )
            elif _partition_criterion in ("metric_integral", "state_count"):
                # 🔑 [2026-09-11] 按 ∫g dλ 均衡分窗（默认仍是等弧长）。
                #
                # 等**弧长**均衡的是相邻态之间的重叠；而 IBS 是一条轨迹重加权到
                # 窗口内全部 K 个态，难度更接近窗口内的总方差 ∫g dλ。柯西–施瓦茨
                # 给出 ∫g dλ >= L²/Δλ，所以同样弧长的窗口，落在度规尖峰上的那个
                # ∫g 大得多。实测（4W53 cyclod，21 态）五窗弧长 2.28~3.29 大致
                # 相等，∫g 却是 19/37/67/97/54 差 5 倍，而失败的正是 ∫g 最大那个。
                # 放开 max 之后可得 [8,5,4,4,4]：峰值 97.0→74.2、不均衡 5.08→2.36，
                # 一个态都不用多采。贪心等弧长分窗给不出这种形状。
                from abfe_preoptimizer import (
                    partition_windows_by_metric_integral,
                    _pilot_mean_gradients_or_none,
                )
                _pd = {}
                try:
                    with open(preopt2_file, encoding="utf-8") as _fh:
                        _pd = (json.load(_fh) or {}).get("path_diagnostics") or {}
                except (OSError, ValueError):
                    _pd = {}
                if not _pd.get("pilot_lambdas") or not _pd.get("metric_g"):
                    raise RuntimeError(
                        "stage2_window_partition=metric_integral 需要 preopt 的 "
                        f"pilot_lambdas/metric_g，但 {os.path.basename(preopt2_file)} "
                        "里读不到。拒绝退回等弧长分窗——那会静默改变布局。"
                    )
                expected_vanishing_ranges, _mi_diag = (
                    partition_windows_by_metric_integral(
                        optimized_lambdas_2,
                        _pd["pilot_lambdas"],
                        _pd["metric_g"],
                        # 默认值从分窗器签名读，别再抄一个数（见 partitioner_default_state_bounds）。
                        min_states_per_window=int(
                            _vanishing_range_kwargs.get(
                                "min_states_per_window",
                                partitioner_default_state_bounds()[0])
                        ),
                        max_states_per_window=int(
                            _vanishing_range_kwargs.get(
                                "max_states_per_window",
                                partitioner_default_state_bounds()[1])
                        ),
                        n_windows=kwargs.get("stage2_n_windows"),
                        # 🔑 [2026-09-15] 耦合端专用上限，见该参数的注释：
                        # ∫g 均衡没有 K 这一维，而 win0 事后没有任何修复路径。
                        first_window_max_states=kwargs.get(
                            "stage2_first_window_max_states"
                        ),
                        # 🔑🔑 [2026-09-20] **末窗上界必须和首窗上界一起传。**
                        # 这里此前只传了首窗，而本块的结果在下面直接覆盖
                        # `window_ranges_2`（fresh/resume 两条路径都走这里）⟹
                        # shipped 的 `stage2_last_window_max_states=8` 在**生产
                        # 布局**上完全无效（末窗恒 ≤ `max_states_per_window`=5），
                        # 同时 preopt 缓存里存的是 `_window_ranges_for_lambdas`
                        # 算的、**带 cap** 的那份 ⟹ 缓存记的布局与实际跑的布局
                        # 不是同一个。09-19 那次修的是校验通道（~:14565），生产
                        # 通道漏在这里。三个上界的语义见 partitioner 里的推导。
                        last_window_max_states=kwargs.get(
                            "stage2_last_window_max_states"
                        ),
                        # 仅报告：每窗预测 |ΔF| 跨度（f_k 跨度的保守代理）。
                        # ⚠️ `path_diagnostics` **没有** `pilot_mean_dU_dlambda`
                        # 这个键 —— 梯度在 `pilot_points[i]["mean_dU_dlambda_kJ_mol"]`
                        # 里。用既有的收集器：任一 pilot 点缺这个键就返回 None
                        # （而不是找个替代值），跨度就如实不报。
                        pilot_mean_dU_dlambda=_pilot_mean_gradients_or_none(
                            _pd.get("pilot_points") or []
                        ),
                        objective=_partition_criterion,
                    )
                )
                self._log(
                    f"  [∫g 均衡分窗] {_mi_diag['n_windows']} 个窗口，"
                    f"尺寸={_mi_diag['sizes']}，峰值 ∫g dλ="
                    f"{_mi_diag['peak_metric_integral']:.1f}，不均衡度="
                    f"{_mi_diag['imbalance_max_over_min']:.2f}，"
                    f"首窗上限={_mi_diag['first_window_max_states']}"
                    + (f"，预测 ΔF 跨度(仅报告)="
                       + "/".join(
                           f"{x:.0f}" for x in
                           _mi_diag["predicted_delta_f_span_kJ_mol_REPORT_ONLY"])
                       if _mi_diag.get("predicted_delta_f_span_kJ_mol_REPORT_ONLY")
                       else "")
                    + "。"
                    "（峰值有地板：等于尖峰处一个最小窗的 ∫g；再低只能在尖峰段加 λ 态。）"
                )
            else:
                expected_vanishing_ranges = (
                    vanishing_subdomain_ranges_from_lambdas(
                        optimized_lambdas_2,
                        first_ensemble_target_intervals=VANISHING_FIRST_ENSEMBLE_TARGET_INTERVALS,
                        **_vanishing_range_kwargs,
                    )
                )
            # 🔑 [2026-08-28] 同一处遗漏，第二个调用点：见上面 optimize_stage2_vanishing
            # 结果处的注释。
            validate_vanishing_lambda_path_invariants(
                optimized_lambdas_2, n_states=len(optimized_lambdas_2)
            )
            validate_single_shared_boundary_ranges(
                expected_vanishing_ranges, len(optimized_lambdas_2)
            )
            normalized_vanishing_ranges = [
                tuple(int(x) for x in r) for r in (window_ranges_2 or [])
            ]
            if _explicit_ranges or _partition_criterion != "arclength":
                # 🔑 [2026-09-11] 只有当 got 和 expected 出自**同一个**分窗器时，
                # 下面那道"要求逐字相等"才有意义。window_ranges_2 永远是 preopt
                # 写的等弧长分窗；显式分窗和 ∫g 均衡分窗与它不同正是它们存在的
                # 意义（metric_integral 上 8/8 作业死在这里）。结构保证不丢：
                # validate_vanishing_lambda_path_invariants 和
                # validate_single_shared_boundary_ranges 就在上面几行，单一共享
                # 边界、无 legacy overlap=2、每窗 [min,max] 都已经查过了。
                # 下次再加分窗权威时不必再加一个布尔——它默认落进这个分支。
                normalized_vanishing_ranges = list(expected_vanishing_ranges)
            if normalized_vanishing_ranges != expected_vanishing_ranges:
                raise RuntimeError(
                    "vanishing v12 要求热力学 few-state IBS 子区间: "
                    f"expected={expected_vanishing_ranges}, got={normalized_vanishing_ranges}. "
                    "拒绝共享两个节点（从而重复一条 λ interval）的 legacy overlap=2、"
                    "滑动窗口或单一 [0:K] ensemble。"
                )

            # 🔑 当前有效路径优先于刚预优化出来的那份：已经插过点就不能被打回 v1。
            # 这一步也必须在缓存检查之前——否则拿基础路径去跟演化后的产物比指纹，
            # 制造一次本不必要的失配。（`_run_stage2_with_path_evolution` 里还会再
            # 调一次 resolve_path，`init_version` 幂等，返回同一条记录。）
            import lambda_path_versions as _lpv_resolve
            _path_record, _lc_unused, optimized_lambdas_2, _resolved_ranges = (
                _lpv_resolve.resolve_path(
                    self.checkpoint_dir,
                    [0.0] * len(optimized_lambdas_2),
                    optimized_lambdas_2,
                    expected_vanishing_ranges,
                )
            )
            expected_vanishing_ranges = [tuple(int(x) for x in r) for r in _resolved_ranges]
            if int(_path_record["version"]) > 1:
                self._log(
                    f"  [路径演化] 采用已演化的路径 v{_path_record['version']}"
                    f"（{len(optimized_lambdas_2)} 态、{len(expected_vanishing_ranges)} 窗口），"
                    "不重新预优化回 v1。"
                )
                stage2_states = len(optimized_lambdas_2)
            # 从这里往后，window_ranges_2 就是**权威**窗口划分（preopt 写的等弧长
            # 那份已经在上面比对/放行过了）。下面的结果缓存指纹必须用它。
            window_ranges_2 = [tuple(int(x) for x in r) for r in expected_vanishing_ranges]

            should_run_stage2 = True
            if resume and stage2_status == "completed" and os.path.exists(stage2_file):
                try:
                    with open(stage2_file, "r", encoding="utf-8") as f:
                        stage2 = json.load(f)
                    cached_protocol_2 = stage2.get("protocol_key")
                    if stage2.get("n_states") != stage2_states:
                        self._log("  [WARN] Stage 2 结果缓存状态数不匹配，重新运行")
                    elif cached_protocol_2 is None:
                        # 🔑 [P0] 同 Stage 1：缺协议指纹一律 fail closed，不再"信任并跳过"。
                        self._log("  [WARN] Stage 2 结果缓存无协议指纹（旧版本产物），视为缓存失效，重新运行")
                    elif _protocol_fingerprint_ignoring_code_hash(
                        cached_protocol_2
                    ) != _protocol_fingerprint_ignoring_code_hash(_stage2_protocol_key):
                        self._log(
                            "  [WARN] Stage 2 结果缓存协议指纹不匹配（"
                            f"{_summarize_protocol_mismatch(cached_protocol_2, _stage2_protocol_key)}"
                            "），拒绝静默复用，重新运行"
                        )
                    elif stage2.get("lambda_path_fingerprint") != self._lambda_path_fingerprint(
                        optimized_lambdas_2, window_ranges_2
                    ):
                        self._log("  [WARN] Stage 2 的 λ 内容/窗口边界指纹不匹配，重新运行")
                    else:
                        stage2 = self._validate_stage_checkpoint(
                            stage2, "vanishing", _stage2_protocol_key,
                            optimized_lambdas_2, window_ranges_2,
                        )
                        self._log("  双λ Stage 2 (去VDW) 已完成，跳过")
                        should_run_stage2 = False
                except Exception as e:
                    self._log(f"  [WARN] Stage 2 缓存读取失败: {e}，重新运行")

            # === Stage 2: 精修阶段（中等步数探针，基于实测 |Δf| 精修 λ 路径/窗口边界）===
            # 只对 Stage 2 (去VDW/vanishing) 生效：Stage 1 (去电荷) 走的是
            # PME-REMD-MBAR 路径（见 _run_dual_lambda_stage 里 decharging 分支），
            # 不产出 dual_window_*_coul_energies.npy，refine_stage_lambda_path_from_data
            # 无从下手。粗扫(几千步/态) → 精修(中等步数/窗口，本节) → 生产(满步数)，
            # 精修用独立 scratch 目录采样，绝不写入生产目录，避免被生产阶段的 resume
            # 形状校验误判为"已采样完成"而跳过真正的生产步数。
            # enable_lambda_refine 的拒绝已提前到 run_full_pipeline 入口（ATT-27），
            # 走到这里时它必然为 False，不再重复判断。

            # 🔑 [2026-07-27] `--parallel-stages` 已整体移除（上古代码）。
            # 它此前被无条件禁用（"跨进程异常反馈尚未序列化"），所以那 149 行并行分支
            # 与 87 行 spawn worker 都不可达；归档见
            #   docs/archive/removed_parallel_stages.md
            # 现在只有这一条顺序执行路径。若传了 parallel_stages 会在入口被拒绝。

            # === Sequential execution ===
            if should_run_stage1:
                self._log("\n[双λ] Stage 1: 去电荷 (λ_coul: 1→0, λ_vdw=1)")
                self._log_vram("Stage 1 建 replica 之前")

                def _run_stage1_once(_n_states, _lambdas, _ranges, _production_step_overrides=None,
                                      _frozen_validation_step_overrides=None,
                                      _frozen_validation_is_final_rung=None,
                                      _provisional_production_windows=None):
                    # decharging has no probe_window_overlap_fn / sampling-repair /
                    # IBS-bias-calibration branch, so _production_step_overrides and
                    # _frozen_validation_step_overrides/_frozen_validation_is_final_rung
                    # are always None here; accepted (and ignored) only so run_once()
                    # can be called with a uniform signature regardless of stage.
                    return self._run_dual_lambda_stage(
                        "decharging",
                        # 🔑 完整 dual_lambda 链路此前**没有**透传这个参数，
                        # REMDManager 于是拿默认值、预防性回退 CPU（慢 ~100×）。
                        remd_max_resident_contexts=kwargs.get(
                            "charging_max_resident_contexts"
                        ),
                        fixed_lam_coul=1.0,
                        fixed_lam_vdw=1.0,
                        potential_type=potential_type,
                        dexp_params=dexp_params,
                        n_states=_n_states,
                        n_steps_per_window=_stage1_n_steps_per_window(kwargs, n_steps_per_window),
                        steps_per_update=steps_per_update,
                        system_type=system_type,
                        resume=resume,
                        optimized_lambdas=_lambdas,
                        window_ranges=_ranges,
                        enable_early_stop=enable_early_stop,
                        boresch_params=boresch_params,
                        enable_gradual_warmup=kwargs.get("enable_gradual_warmup", True),
                        warmup_steps=kwargs.get("warmup_steps", 500000),
                                min_bias_updates=kwargs.get("min_bias_updates", 12),
                        max_bias_updates=kwargs.get("max_bias_updates", 50),
                        required_consecutive_bias_updates=kwargs.get(
                            "required_consecutive_bias_updates", 3
                        ),
                        max_bias_warmup_steps=kwargs.get("max_bias_warmup_steps", 500000),
                        decharge_method=_decharge_method,
                        shadow_bridge_lambdas=kwargs.get("shadow_bridge_lambdas"),
                        shadow_bridge_n_steps=kwargs.get("shadow_bridge_n_steps", 200000),
                        shadow_bridge_exchange_interval=kwargs.get("shadow_bridge_exchange_interval", 1000),
                        stage1_remd_equilibration_steps=kwargs.get("stage1_remd_equilibration_steps", 0),
                    )

                stage1, stage1_states, optimized_lambdas_1, window_ranges_1 = (
                    self._run_stage_with_overlap_autorepair(
                        "Stage 1 (decharging)",
                        "decharging",
                        preopt1_file,
                        stage1_states,
                        optimized_lambdas_1,
                        window_ranges_1,
                        _run_stage1_once,
                        protocol_key=_stage1_protocol_key,
                        # 🔑 [defense-in-depth] 5->8：批量插边(§4)/消除
                        # already_good 饥饿(§5) 修好之后，理论上不该再需要
                        # 靠加大轮次上限硬扛——但一条严重碎片化的 λ 路径仍
                        # 可能需要超过 5 轮才能彻底稳定，这里只是留个安全
                        # 余量，不是替代上面两处真正的修复（用户明确否决了
                        # 直接调到 10-15：那只会在真正的 bug 上继续烧 GPU）。
                        max_repair_rounds=kwargs.get("max_overlap_repair_rounds", 8),
                        preopt_protocol_key=_stage1_preopt_key,
                    )
                )
                stage1_save = self._build_stage_cache_payload(
                    "decharging", stage1, stage1_states, _stage1_protocol_key,
                    optimized_lambdas_1, window_ranges_1,
                )
                stage1_save["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(stage1_file, "w", encoding="utf-8") as f:
                    json.dump(stage1_save, f, indent=2)
                self._update_stage_status(
                    stage1_key,
                    "completed",
                    {
                        "total_delta_G": stage1["total_delta_G"],
                    },
                )

            analysis_context["ligand_conformer_diagnostics"] = self._ligand_conformer_diagnostics()
            _atomic_write_json(os.path.join(self.checkpoint_dir, "analysis_context.json"),
                               _protocol_fingerprint(analysis_context))
            if should_run_stage2:
                self._log("\n[双λ] Stage 2: 去VDW (λ_coul=0, λ_vdw: 1→0)")
                # 🔑 [2026-10-26] stage 2 每段步数：本块里**所有**用到段长的地方都读它
                # （首次采样、LCR 轮次、自治控制器、复现节奏、rescue 默认）。不设
                # `complex_stage2_n_steps_per_window` ⟹ 等于 n_steps_per_window，逐字不变。
                _s2_steps_per_window = _complex_stage2_n_steps_per_window(kwargs, n_steps_per_window)
                if _s2_steps_per_window != int(n_steps_per_window):
                    self._log(
                        f"  stage 2 每段 {_s2_steps_per_window} 步"
                        f"（complex_stage2_n_steps_per_window；n_steps_per_window={int(n_steps_per_window)}）"
                    )

                # 闭包按引用取值，但先在这里落一个默认，避免任何提前调用踩 NameError。
                # 显式分窗、以及任何非默认分窗判据，产出的布局都与贪心等弧长分窗
                # 不同 ⟹ 必须声明权威，否则 _run_dual_lambda_stage 那道"重算并要求
                # 逐字相等"的门会拒掉它。
                # 路径已经演化过（v>1）时布局也刻意与全局分窗器不同（前缀被冻结），
                # 同样要声明权威。_path_record 在上面的分窗权威解析里已经解出来了。
                _stage2_path_evolved = bool(
                    kwargs.get("stage2_window_ranges")
                    or _partition_criterion != "arclength"
                    or int(_path_record["version"]) > 1
                )

                def _run_stage2_once(_n_states, _lambdas, _ranges, _production_step_overrides=None,
                                      _frozen_validation_step_overrides=None,
                                      _frozen_validation_is_final_rung=None,
                                      _provisional_production_windows=None,
                                      _resume_override=None,
                                      _output_dir_override=None,
                                      _checkpoint_dir_override=None,
                                      _initial_f_k_by_window=None,
                                      _only_window_indices=None,
                                      _authoritative_window_ranges=None,
                                      _stage_name=None,
                                      _allow_partial_rescue=False,
                                      _repro_fk_tilt_sign=None,
                                      _fixed_f_k_by_window=None,
                                      _segment_seed_tag=None,
                                      _window_start_positions=None,
                                      _save_window_final_state=False,
                                      _online_ibs_by_window=None):
                    # [2026-09-25] stage2 轮次控制器给的是**已倾斜好的固定 f_k**：
                    # 不再套复现节奏的默认倾斜（否则会倾斜两次）。
                    if _fixed_f_k_by_window is not None:
                        _repro_fk_tilt_sign = None
                    elif _repro_fk_tilt_sign is None and _repro_tilt_signs:
                        # 第 1 轮不经过重标定循环（走 path_evolution 的首次采样），
                        # 从这里拿它的那一项；后续轮次由循环显式传。
                        _repro_fk_tilt_sign = _repro_tilt_signs[0]
                    if _authoritative_window_ranges is None:
                        # 未显式指定时跟随"路径是否已演化"，免得每个调用点
                        # 都要记得传（rescue 那处漏传就再次被门拒绝）。
                        _authoritative_window_ranges = _stage2_path_evolved
                    return self._run_dual_lambda_stage(
                        # 默认仍是 "vanishing"；只有 IMMUTABLE_REWINDOW 这类
                        # **部分覆盖**的子系综采样才传 "vanishing_rescue"
                        # （那是已有的内部采样标签，映射回同一个物理 stage）。
                        _stage_name or "vanishing",
                        allow_partial_vanishing_rescue=bool(_allow_partial_rescue),
                        stage_output_dir_override=_output_dir_override,
                        checkpoint_dir_override=_checkpoint_dir_override,
                        initial_f_k_by_window=_initial_f_k_by_window,
                        only_window_indices=_only_window_indices,
                        authoritative_window_ranges=_authoritative_window_ranges,
                        remd_max_resident_contexts=kwargs.get(
                            "charging_max_resident_contexts"
                        ),
                        vanishing_min_states_per_window=kwargs.get(
                            "stage2_window_min_states"
                        ),
                        vanishing_max_states_per_window=kwargs.get(
                            "stage2_window_max_states"
                        ),
                        vanishing_last_window_max_states=kwargs.get(
                            "stage2_last_window_max_states"
                        ),
                        fixed_lam_coul=0.0,
                        fixed_lam_vdw=1.0,
                        potential_type=potential_type,
                        dexp_params=dexp_params,
                        n_states=_n_states,
                        n_steps_per_window=_s2_steps_per_window,
                        steps_per_update=steps_per_update,
                        system_type=system_type,
                        resume=(
                            resume
                            if _resume_override is None
                            else bool(_resume_override)
                        ),
                        optimized_lambdas=_lambdas,
                        window_ranges=_ranges,
                        enable_early_stop=enable_early_stop,
                        boresch_params=boresch_params,
                        enable_gradual_warmup=kwargs.get("enable_gradual_warmup", True),
                        warmup_steps=kwargs.get("warmup_steps", 500000),
                                min_bias_updates=kwargs.get("min_bias_updates", 12),
                        max_bias_updates=kwargs.get("max_bias_updates", 50),
                        required_consecutive_bias_updates=kwargs.get(
                            "required_consecutive_bias_updates", 3
                        ),
                        max_bias_warmup_steps=kwargs.get("max_bias_warmup_steps", 500000),
                        ibs_lse_log_residual_tolerance=kwargs.get(
                            "ibs_lse_log_residual_tolerance", 0.5
                        ),
                        # 🔑 [2026-09-22] 这个开关以前**没有透传**：~6984 那句
                        # 「要重新启用：stage2_independent_endpoint=True」走
                        # run_full_pipeline 根本打不开，因为这里逐个具名转发、
                        # 漏了它，_run_dual_lambda_stage 的 **kwargs 永远收不到。
                        # 跟 ~6948 记的 2026-08-30 那条 P0 同一形状（改了名没改接线）。
                        # 不传时 kwargs 里没有这个键 ⟹ run_config 指纹逐位不变。
                        stage2_independent_endpoint=kwargs.get(
                            "stage2_independent_endpoint", False
                        ),
                        # 🔑 [2026-09-23 / REPRO-01] 同一形状第 2 次：`_run_dual_lambda_stage`
                        # 读 `kwargs.get("stage2_frozen_layout")` 决定「预热不收敛也走临时
                        # 生产」，但这里没转发 ⟹ 恒 False ⟹ 那条分支从未生效。
                        # 生产路线不置位这个键 ⟹ 行为逐字不变。
                        stage2_frozen_layout=kwargs.get("stage2_frozen_layout", False),
                        # 🔑 [2026-09-23 / REPRO-01 判据 3] 同一形状第 3 次：runabfe 把 config 的
                        # `stage2_accept_recalibrated_f_k_without_gate` 放进 kwargs，
                        # `_run_dual_lambda_stage` 也读它，唯独这里没转发 ⟹ 开关从未生效。
                        # 默认 False ⟹ 未设置时行为逐字不变。
                        stage2_accept_recalibrated_f_k_without_gate=kwargs.get(
                            "stage2_accept_recalibrated_f_k_without_gate", False
                        ),
                        repro_fk_tilt_sign=_repro_fk_tilt_sign,
                        fixed_f_k_by_window=_fixed_f_k_by_window,
                        segment_seed_tag=_segment_seed_tag,
                        window_start_positions=_window_start_positions,
                        save_window_final_state=_save_window_final_state,
                        # 不传 / None ⟹ 调用与老路径逐字相同（见 _run_dual_lambda_stage）。
                        **({"online_ibs_by_window": _online_ibs_by_window}
                           if _online_ibs_by_window else {}),
                        fixed_f_k_burn_in_steps=int(
                            kwargs.get("stage2_lcr_burn_in_steps", 25000)),
                        production_step_overrides=_production_step_overrides,
                        frozen_validation_step_overrides=_frozen_validation_step_overrides,
                        frozen_validation_is_final_rung=_frozen_validation_is_final_rung,
                        provisional_production_windows=(
                            # 🔑 [2026-09-22] **debug 路线**：复现模式下默认授权
                            # **全部**窗口进临时生产。授权只是"允许带着未验证的
                            # f_k 继续跑"，证据强度仍由 `f_k_evidence_status=
                            # indeterminate` + warmup_failure.json 如实表达 ——
                            # 调试要的是把数跑出来看，不是在第 k 个窗口断掉。
                            list(range(len(_ranges)))
                            if (_repro_uniform_states
                                and _provisional_production_windows is None)
                            else _provisional_production_windows
                        ),
                        pilot_lambdas=stage2_pilot_lambdas,
                        pilot_mean_dU_dlambda=stage2_pilot_mean_dU_dlambda,
                        pilot_std_dU_dlambda=stage2_pilot_std_dU_dlambda,
                        pilot_n_dU_dlambda_samples=stage2_pilot_n_dU_dlambda_samples,
                        final_min_ess_ratio=kwargs.get("final_min_ess_ratio", 0.05),
                        final_min_absolute_ess=kwargs.get("final_min_absolute_ess", 50.0),
                        final_min_decorrelated_samples=kwargs.get(
                            "final_min_decorrelated_samples", 20
                        ),
                        final_max_uncertainty_kJ_mol=kwargs.get(
                            "final_max_uncertainty_kJ_mol", 1.0
                        ),
                        # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 物理目标支撑度硬门的两项
                        # 阈值，必须跟 _final_gate_thresholds 里记录的一字不差，否则协议
                        # 指纹记的阈值和真正生效的判据会对不上。
                        final_min_target_absolute_ess=kwargs.get(
                            "final_min_target_absolute_ess", TARGET_SUPPORT_MIN_ABSOLUTE_ESS
                        ),
                        final_max_top1pct_raw_weight=kwargs.get(
                            "final_max_top1pct_raw_weight", TARGET_SUPPORT_MAX_TOP1PCT_WEIGHT
                        ),
                    )

                vanishing_edge_ranges = [
                    (int(start), int(end) - 1)
                    for start, end in expected_vanishing_ranges
                ]
                vanishing_boundary_nodes = [
                    int(expected_vanishing_ranges[i][0])
                    for i in range(1, len(expected_vanishing_ranges))
                ]
                self._log(
                    "  Vanishing few-state："
                    f"λ interval 分区（半开、互不重复）={vanishing_edge_ranges}；"
                    f"各 ensemble 使用的 λ 节点范围（半开）={expected_vanishing_ranges}；"
                    f"共同边界节点={vanishing_boundary_nodes}。"
                    "边界节点会在相邻 ensemble 中各出现一次以对齐自由能参考；"
                    "未使用固定 λ=0.5，也未使用会重复一条 λ interval 的 legacy overlap=2，"
                    "基础 ensemble 不原地拆窗/插点；若生产 coverage 补采仍失败，"
                    "只会在独立目录新建使用现有 λ 节点的 rescue ensembles"
                )
                # 🔑 [path_evolution_v1] 路径演化闭环。默认策略 non_mutating_v1 时，
                # 这里退化成跟以前一模一样的一次 `_run_stage2_once` 调用（行为逐字
                # 不变）；只有显式 sampling_repair_policy="path_evolution_v1" 才会在
                # f_k 调不动时插 λ 并重试。注意必须用返回值覆盖 optimized_lambdas_2 /
                # expected_vanishing_ranges —— 路径可能已经演化，下游要拿新的去
                # 对指纹、算 window_ranges、落盘。
                # 🔑 路径一旦演化过，布局就刻意与全局分窗器不同（前缀被冻结）。
                # **每一处**后续调用都必须跟着声明权威，否则那道"重算并要求逐字
                # 相等"的门会在 rescue / 补采时把同一份布局再拒一次。
                # 🔑 [2026-09-25] stage2 轮次控制器（开关 `stage2_lcr_rounds`，默认关 ⟹
                # 下面老路径逐字不变）。它要求冻结布局（复现模式的等分 λ + 钉死分窗），
                # 并替掉：首次采样（含 LEARN）、复现固定节奏循环。
                # 设计：docs/design/PROPOSAL_stage2_lcr_rounds_2026-09-24.md。
                _lcr_on = bool(kwargs.get("stage2_lcr_rounds", False))
                if _lcr_on and not _repro_uniform_states:
                    raise ValueError(
                        "stage2_lcr_rounds=true 要求冻结布局：必须同时设 "
                        "stage2_uniform_lambda_states 与 stage2_window_ranges。")
                # 🔑 [2026-10-21] 在线 IBS 对照臂：只接管复合物腿（溶剂腿照旧走 LCR）。不设 ⟹ 逐字不变。
                _online_ibs_on = (
                    _lcr_on and kwargs.get("stage2_online_ibs") is not None
                    and (self.leg_name or "complex") != "solvent"
                )
                if _online_ibs_on:
                    stage2 = self._run_stage2_online_ibs(
                        _run_stage2_once,
                        lambdas_var=optimized_lambdas_2,
                        window_ranges=expected_vanishing_ranges,
                        kt=(unit.MOLAR_GAS_CONSTANT_R * self.temperature).value_in_unit(
                            unit.kilojoule_per_mole),
                        run_kwargs=kwargs,
                    )
                elif _lcr_on:
                    stage2 = self._run_stage2_rounds(
                        _run_stage2_once,
                        lambdas_var=optimized_lambdas_2,
                        window_ranges=expected_vanishing_ranges,
                        kt=(unit.MOLAR_GAS_CONSTANT_R * self.temperature).value_in_unit(
                            unit.kilojoule_per_mole),
                        pilot_lambdas=stage2_pilot_lambdas,
                        pilot_mean_dU_dlambda=stage2_pilot_mean_dU_dlambda,
                        pilot_std_dU_dlambda=stage2_pilot_std_dU_dlambda,
                        pilot_n_dU_dlambda_samples=stage2_pilot_n_dU_dlambda_samples,
                        n_steps_per_window=int(_s2_steps_per_window),
                        run_kwargs=kwargs,
                    )
                else:
                    (
                        stage2,
                        optimized_lambdas_2,
                        expected_vanishing_ranges,
                    ) = self._run_stage2_with_path_evolution(
                        _run_stage2_once,
                        optimized_lambdas_2,
                        expected_vanishing_ranges,
                        checkpoint_dir=self.checkpoint_dir,
                        preopt_file=preopt2_file,
                        repair_policy=_sampling_repair_policy,
                        max_insertions=int(kwargs.get("max_path_insertions", 3)),
                        explicit_window_ranges_pinned=bool(
                            kwargs.get("stage2_window_ranges")
                        ),
                        min_states_per_window=int(
                            kwargs.get("stage2_window_min_states", 4)
                        ),
                        max_states_per_window=int(
                            kwargs.get("stage2_window_max_states", 5)
                        ),
                        last_window_max_states=kwargs.get(
                            "stage2_last_window_max_states"),
                        partition_criterion=_partition_criterion,
                        # 路由信号只有在下游真有控制器接管时才允许被咽下去。
                        route_to_controller=bool(
                            kwargs.get("stage2_autonomous_controller", True)
                        ),
                    )
                stage2_states = len(optimized_lambdas_2)

                # 🔑🔑 [2026-09-11] **顶层自治循环：decide → execute → reread。**
                # [2026-09-25] stage2 轮次控制器开着时不许再有第二个控制器（一个 stage 一个控制器）。
                #
                # 老板的要求：「一次启动，无人干预；遇到采样/收敛问题，自己读证据、
                # 诊断原因、选择动作、执行、复验，直到完整结果。」
                #
                # 上面那次 `_run_stage2_with_path_evolution` 只是**第一次执行**；
                # 从这里开始由控制器接管：它读盘上的证据、按**因果依赖顺序**挑出最早
                # 的未解决窗口、选一个动作、执行、再重读 —— 直到三个真终态之一
                # （DONE / GLOBAL_BUDGET_EXHAUSTED / INVALID_INPUT 或 NO_FEASIBLE_ACTION）。
                # （2026-09-24 更正：终态以 `abfe_preoptimizer.EXIT_SPECS` 的 terminal=True 为准，已不止这几个。）
                # `LOCAL_VALIDATION_CAP` / `INSUFFICIENT_DATA` /
                # `CUMULATIVE_FK_MISALIGNMENT` / `SKIPPED_WINDOW` 全是**路由信号**，
                # 不得退出循环。
                # ⚠️ **默认关闭，直到 replay 对齐。**（2026-09-24 更正：下面五条已对齐，代码默认
                # `stage2_autonomous_controller=True`；只有复现模式强制关。）
                # 老板：「这几条没对齐前不能接 execute，否则它会自动做错事：
                # 跳过 win3 去跑 win5，并在真实零预算窗口继续尝试重标定。」
                # 五条已全部对齐（replay 实测）：
                #   1 fresh-run NameError —— plan() 显式接 blocked/earliest，
                #     四个入口场景（目录不存在/空目录/只有路径版本/只有 win0 部分
                #     warmup）实测都不炸
                #   2 Segment 聚合 —— for_physical_stage()，同一 stage 只出一个动作
                #   3 earliest-unresolved 优先 —— rep1 目标从 win5 改正为 **win3**
                #   4 预算可行性**先于选动作** —— 且"预算未知"fail-closed；
                #     run2 不再在零/未知预算上选 RECALIBRATE_FK
                #   5 replay 重跑 —— 老板列的三条 mismatch 全部清零
                if bool(kwargs.get("stage2_autonomous_controller", True)) and not _lcr_on:
                    try:
                        (
                            _auto_result,
                            optimized_lambdas_2,
                            expected_vanishing_ranges,
                        ) = self._run_stage2_autonomous(
                            _run_stage2_once,
                            lambdas_var=optimized_lambdas_2,
                            window_ranges=expected_vanishing_ranges,
                            checkpoint_dir=self.checkpoint_dir,
                            stage_dir=os.path.join(self.output_dir, "vanishing"),
                            kt=(
                                unit.MOLAR_GAS_CONSTANT_R * self.temperature
                            ).value_in_unit(unit.kilojoule_per_mole),
                            # 🔑🔑 [2026-09-15 审计 #2] **正式形参不在 `kwargs` 里。**
                            # `run_full_pipeline` 的签名里 `n_steps_per_window` 是
                            # 正式形参（默认 50000），Python 绑定时就把它取走了 ⟹
                            # `kwargs.get("n_steps_per_window", 250_000)` **恒取默认值
                            # 250000**，config 填什么都一样。实测：config 50000/250000/
                            # 500000 三档，自治循环收到的都是 250000。
                            # 后果是准入与执行不同口径：控制器按 provenance 里的真实
                            # 步数准入一个动作，执行器却按 250000 的 `base_unit` 补采
                            # —— 配 50000 时会超采 5 倍，配 500000 时会按 500k 拒掉一个
                            # 实际只跑 250k 的动作。首轮采样用的是真参数，所以这个偏差
                            # 只出现在自治补采上，更难看出来。
                            n_steps_per_window=int(_s2_steps_per_window),
                            # 审计 #1：控制器消费的**全部** 7 个配置键，从这一处
                            # 解析好的有效值组装，而不是让它去 run_dir 下找文件。
                            # 键名与 `Stage2RepairController.__init__` 读的完全一致；
                            # 少一个就是那个键悄悄退回默认值。
                            # 🔑🔑 **值为 None 的键必须整个不放进来。**
                            # 读侧一律是 `_cfg.get(key, <默认>)`，而
                            # `{"k": None}.get("k", 4)` 返回的是 **None 不是 4**
                            # （键存在，默认值用不上）⟹ `int(None)` 当场炸。
                            # 真机就是这么崩的：`stage2_max_production_blocks_per_window`
                            # 没配 ⟹ 显式传了个 None ⟹ 控制器一构造就 TypeError，
                            # 而这条路每一轮都要走，等于整个自治循环进不去。
                            # 「未知」的正确表达是**这个键不出现**，让读侧的默认值生效
                            # —— 不是塞一个 None 进去。（`stage2_production_budget_steps`
                            # 的 None 语义是"上限未知、不拦"，同样靠缺键表达。）
                            effective_config={
                                k: v for k, v in {
                                    "n_steps_per_window": int(_s2_steps_per_window),
                                    "stage2_window_min_states": kwargs.get(
                                        "stage2_window_min_states"),
                                    "stage2_window_max_states": kwargs.get(
                                        "stage2_window_max_states"),
                                    "stage2_window_partition": kwargs.get(
                                        "stage2_window_partition"),
                                    "max_path_insertions": kwargs.get(
                                        "max_path_insertions"),
                                    # [2026-09-22] 复现模式：控制器只留 f_k 那半。
                                    "stage2_frozen_layout": kwargs.get(
                                        "stage2_frozen_layout"),
                                    "stage2_production_budget_steps": kwargs.get(
                                        "stage2_production_budget_steps"),
                                    "stage2_max_production_blocks_per_window":
                                        kwargs.get(
                                            "stage2_max_production_blocks_per_window"),
                                }.items() if v is not None
                            },
                            min_states_per_window=int(
                                kwargs.get("stage2_window_min_states", 4)
                            ),
                            max_states_per_window=int(
                                kwargs.get("stage2_window_max_states", 5)
                            ),
                            last_window_max_states=kwargs.get(
                                "stage2_last_window_max_states"),
                            max_iterations=int(
                                kwargs.get("stage2_autonomous_max_iterations", 40)
                            ),
                            allow_untrusted_stage_results=bool(
                                kwargs.get("allow_untrusted_stage_results", False)
                            ),
                            f_k_reanchor_cadence_steps=int(
                                kwargs.get("stage2_f_k_reanchor_cadence_steps",
                                           500_000)
                            ),
                        )
                        if _auto_result is not None:
                            stage2 = _auto_result
                        # 🔑 [审计 #6] 循环的结论必须跟着结果走：`result` 为 None
                        # 时（整跑只发过子集动作）"控制器停在 NO_FEASIBLE_ACTION"
                        # 这件事在下游质量门那里就完全看不见了。
                        _auto_outcome = getattr(
                            self, "_stage2_autonomous_outcome", None)
                        if isinstance(stage2, dict) and _auto_outcome:
                            stage2["autonomous_outcome"] = dict(_auto_outcome)
                        stage2_states = len(optimized_lambdas_2)
                    except Exception as _auto_err:  # noqa: BLE001
                        # 自治循环炸了**不能吞**：它现在是主驱动，静默降级到旧流程
                        # 会让"为什么结果长这样"完全不可归因。
                        self._log(f"  [自治] 主循环异常：{_auto_err!r}")
                        raise
                # 🔑 路径演化只是**又一个**权威来源，不能覆盖前面基于配置的判断。
                # 用 `=` 而不是 `|=` 踩过一次：路径没演化（v1）时它把标志打回 False，
                # 后面所有调用点（生产补采、rescue 轮次）的显式分窗权威全丢，
                # 于是同一份布局在 stage2 主调用通过、到补采时被那道门拒掉。
                try:
                    import lambda_path_versions as _lpv_check
                    _cur = _lpv_check.load_current(self.checkpoint_dir)
                    _stage2_path_evolved = _stage2_path_evolved or bool(
                        _cur is not None and int(_cur["version"]) > 1
                    )
                except Exception:
                    pass
                # Production-quality rescue is deliberately separate from
                # warmup: only the failing production windows are extended,
                # from their existing production checkpoint, under the same
                # already-frozen f_k.  Good windows remain cache hits.  This
                # never changes the lambda grid or carries warmup frames into
                # production.
                production_rescue_targets: Dict[int, int] = {}
                # 🔑 [2026-09-01] 用户显式放行质量门时，两级 rescue 一并停掉。
                #
                # rescue 的全部意义是"再烧 GPU 把 converged 拱成 True"。一旦调用方
                # 已经决定「这道门没过也继续、结果标成 results_untrusted」，再跑
                # 2 轮 ×2 倍步数的生产补采 + 一轮 bridge rescue 就是纯粹的时间损耗：
                # 补采完照样不 converged，照样走同一条放行路径，只是晚几个小时。
                # 实测代价：window 5 的生产目标就是被 rescue 从 500k 抬到 1M 的。
                #
                # 放弃了什么，必须写清楚：不再尝试自动补救覆盖度不足的窗口，
                # 末窗口的 ESS/overlap 就停在当前值。这只在显式开关下发生，
                # 默认路径（开关关闭）行为逐字不变。
                _rescue_disabled_by_untrusted = bool(
                    (getattr(self, "_last_run_config", {}) or {}).get(
                        "allow_untrusted_stage_results", False
                    )
                )
                # 🔑🔑 [2026-09-12] **一个 stage 只许有一个控制器。**
                #
                # PLAN_PATH_REPAIR 里这些策略本来就是**同一个 `decide()` 的分支**：
                #   · 分支 5a  = 重标定 f_k      （对应 stage2_recalibrate_f_k_on_rescue）
                #   · 分支 5b/6 = 补采加帧        （对应 production coverage rescue）
                #   · 布局动作 = 插 λ / 拆末窗    （对应 path_evolution 的修复分支）
                # 所以把它们关掉**不丢任何能力**，只是不再让同一个决定被两套机制
                # 各判一次。
                #
                # 真机代价（2026-09-12 16:46）：自治循环在 win5 上退出后，旧 rescue
                # 立刻接管，拿**基准段**里旧 f_k 下的 win3（自治早已用段2 重标定解到
                # 10.52）去"追加窗口 [3,4,5] 到 500k 步"。两套判据直接打架：
                #   自治：加帧已被该窗口自己的数据证伪 ⟹ 插 λ 缩跨度
                #   rescue：低于门 ⟹ 步数翻倍
                # 而无意义的加帧会让 N_eff/g **越加越差**（同一个偏斜分布里 N 涨 g 也
                # 涨，比值不动甚至倒退 —— win4 实测 500→1000 帧 g 从 15.1 到 49.2）。
                _autonomous_on = bool(
                    kwargs.get("stage2_autonomous_controller", True)
                )
                production_rescue_rounds = max(
                    0, int(kwargs.get("stage2_production_rescue_rounds", 2))
                )
                # [2026-09-15] 假门驱动的补帧已停用（见 AUTO_RESAMPLE_ON_FITTED_GATES）。
                if production_rescue_rounds and not AUTO_RESAMPLE_ON_FITTED_GATES:
                    self._log(
                        f"  [rescue] 生产 coverage rescue（{production_rescue_rounds} 轮）"
                        "**已停用**：它的触发条件是 min_overlap / 绝对 ESS / 去相关样本数 / "
                        "端点 σ 这四个**未标定的拟合阈值**，不构成自动批 GPU 的理由。"
                        "诊断照报照落盘，不再自动补帧。"
                    )
                    production_rescue_rounds = 0
                if _autonomous_on:
                    _silenced = []
                    if production_rescue_rounds:
                        _silenced.append(
                            f"生产 coverage rescue（{production_rescue_rounds} 轮）")
                        production_rescue_rounds = 0
                    if bool(kwargs.get("stage2_recalibrate_f_k_on_rescue", False)):
                        _silenced.append("rescue 后 f_k 重标定")
                        kwargs["stage2_recalibrate_f_k_on_rescue"] = False
                    if _path_evolution_silenced_for_autonomous:
                        _silenced.append(
                            "path_evolution 的插 λ 修复分支（已在调用前降级为 "
                            "non_mutating_v1，指纹中性）")
                    if bool(kwargs.get("stage2_enable_bridge_rescue", True)):
                        _silenced.append("bridge rescue (open-loop ensembles)")
                    if _silenced:
                        self._log(
                            "  [控制器] 自治控制器已启用 ⟹ 关闭 "
                            + "、".join(_silenced)
                            + "。这些策略已经是 `decide()` 的分支（5a 重标定 / "
                            "5b·6 补采 / 布局动作），不再让同一个决定被两套机制各判"
                            "一次。"
                        )
                    # 硬断言：**不是靠我记得去 grep**。
                    assert production_rescue_rounds == 0, (
                        "自治控制器启用时不得并存 production rescue"
                    )
                    assert not kwargs.get("stage2_recalibrate_f_k_on_rescue"), (
                        "自治控制器启用时不得并存 rescue 后 f_k 重标定"
                    )
                    # 这一条先前只有日志、没有赋值也没有断言 —— 于是"已关闭"是假的。
                    assert _sampling_repair_policy != "path_evolution_v1", (
                        "自治控制器启用时不得并存 path_evolution 的插 λ 修复分支"
                    )
                _bridge_rescue_enabled = (
                    bool(kwargs.get("stage2_enable_bridge_rescue", True))
                    and not _autonomous_on
                )
                if _rescue_disabled_by_untrusted and production_rescue_rounds:
                    self._log(
                        "  [rescue] allow_untrusted_stage_results=True —— 跳过 "
                        f"{production_rescue_rounds} 轮生产 coverage rescue 与 bridge rescue。"
                        "理由：质量门已被显式放行，补采不会改变最终走向，只会增加 GPU 时间。"
                        "[WARN] 代价：覆盖度不足的窗口不再自动补救，末窗口 ESS/overlap 停在当前值，"
                        "本阶段 ΔG 只能作为推进到溶剂腿的中间量，不得作为可发布结果。"
                    )
                    production_rescue_rounds = 0
                production_rescue_growth = max(
                    1.1, float(kwargs.get("stage2_production_rescue_growth", 2.0))
                )

                # 🔑 [2026-09-11 / PLAN P2-9h] **在 rescue 之前先判一次：该重标定还是该加帧。**
                # 老板："判出偏斜就该更早触发重标定，少算几轮。"
                # 只判不动手 —— 落盘 + 报告，**不改本轮 rescue 的顺序或预算**。
                # 它回答的是计划 §3 判别表那一行（f_k 明确不符 ⟹ 只 recalibrate），
                # 而现在的实现恰恰是 §4 禁止的"先便宜后贵的阶梯"。
                try:
                    _, _fk_probe = self._recalibrate_f_k_and_resample_segment(
                        run_once=None,
                        segment_index=0,
                        stage_dir=os.path.join(self.output_dir, "vanishing"),
                        checkpoint_dir=self.checkpoint_dir,
                        window_ranges=expected_vanishing_ranges,
                        lambdas_var=optimized_lambdas_2,
                        kt=(
                            unit.MOLAR_GAS_CONSTANT_R * self.temperature
                        ).value_in_unit(unit.kilojoule_per_mole),
                        # ⚠️ 位移阈值**仅供报告**，不再是判据（win1/win2 两个实测
                        # 反例见 _recalibrate_f_k_and_resample_segment 的探针分支）。
                        min_adjacent_shift_kJ_mol=float(
                            kwargs.get("stage2_f_k_recalibration_min_shift", 0.5)
                        ),
                        probe_only=True,
                        # 固定节奏 = **上限兜底**（老板定的 1 ns = 500k 步 @2fs；
                        # 实测段2 win0 的脱轨点在 1.25~1.5 ns，1 ns 有余量）。
                        # 提前触发由自检算出的**边际断崖**给，谁先到用谁。
                        reanchor_cadence_steps=int(
                            kwargs.get("stage2_f_k_reanchor_cadence_steps", 500_000)
                        ),
                    )
                    stage2["f_k_recalibration_probe"] = _fk_probe
                    _atomic_write_json(
                        os.path.join(
                            self.checkpoint_dir, "stage2_fk_recalibration_probe.json"
                        ),
                        _fk_probe,
                    )
                except Exception as _probe_err:  # noqa: BLE001 —— 探针不得阻断 rescue
                    self._log(
                        f"  [f_k 探针] 计算失败（不影响本轮 rescue）：{_probe_err!r}"
                    )

                # production_rescue_rounds 现在恒为 0（见上），本循环不会执行。
                for rescue_round in range(1, production_rescue_rounds + 1):
                    if _stage_analysis_rejection_reason(stage2) is None:
                        break
                    failure_details = self._stage_quality_failure_details(stage2)
                    failing_windows = sorted({
                        int(item["window_index"])
                        for item in failure_details
                        if 0 <= int(item.get("window_index", -1))
                        < len(expected_vanishing_ranges)
                    })
                    if not failing_windows:
                        break
                    for failing_window in failing_windows:
                        old_target = int(
                            production_rescue_targets.get(
                                failing_window, _s2_steps_per_window
                            )
                        )
                        production_rescue_targets[failing_window] = int(
                            math.ceil(old_target * production_rescue_growth)
                        )
                    self._log(
                        f"  Stage 2 production coverage rescue round "
                        f"{rescue_round}/{production_rescue_rounds}: 仅追加窗口 "
                        f"{failing_windows}，累计生产目标={production_rescue_targets}。"
                        "沿用各窗口 production checkpoint 与已锁定 f_k；不重新学习、"
                        "不修改 f_k、不丢弃已有生产帧。当前瓶颈："
                        f"{self._format_stage_quality_failure_details(failure_details)}"
                    )
                    stage2 = _run_stage2_once(
                        stage2_states,
                        optimized_lambdas_2,
                        expected_vanishing_ranges,
                        _production_step_overrides=dict(production_rescue_targets),
                        _resume_override=True,
                    )
                stage2["production_rescue_targets"] = dict(
                    production_rescue_targets
                )
                # 🔑 [2026-09-10] 分析该读哪个采样段。默认是原路径；一旦下面的 f_k
                # 重标定采纳了第 2 段，后续所有"重新加载原始窗口"的地方都必须跟着改，
                # 否则会**悄悄退回段 1**（第一次真机跑就踩了：段 2 被采纳后 bridge
                # rescue 从写死的 vanishing/ 重新加载，把刚花 GPU 采的段 2 丢掉，
                # 最终报的是段 1 + rescue ensembles，而且把挂在 stage2 上的
                # f_k_recalibration 诊断一并覆盖，导致指标一个都没落盘）。
                _vanishing_analysis_dir = os.path.join(self.output_dir, "vanishing")
                _vanishing_analysis_ckpt = self.checkpoint_dir
                _fk_recalibration_diag = None
                # 所有采样段，按产生顺序。"相加而非替换"的唯一真源：后面每一处
                # 重新加载窗口产物都必须走它，否则又会悄悄只读一个目录丢掉一段。
                _vanishing_segment_dirs: List[Tuple[str, str]] = [
                    (_vanishing_analysis_dir, _vanishing_analysis_ckpt)
                ]
                # 🔑🔑 [2026-09-22] **复现模式的固定节奏：跑满一段 → 换 f_k → 再跑，共 N 轮。**
                #
                # 抓热力学循环 bug 要的是一条逐位可复现的协议，不是「控制器什么时候
                # 觉得该换」。所以这里**不问任何判据**：每轮都拿上一段的生产帧重解
                # 全部窗口的 f_k（位移阈值传 0.0 ⟹ 不按位移挑窗口），在独立段目录里
                # 再采一段，最后把所有段交给 multi_segment 合并求解。
                # 段长就是 `n_steps_per_window`（1.25 ns @2fs = 625000 步，由 config 给）。
                #
                # ⚠️ 只在**复现模式且控制器关闭**时生效。控制器开着时 `decide()` 的
                # 5a 分支做的是同一件事，两套并存正是本仓最贵的那个形状
                # （「同一不变量四份实现」）。
                _repro_cycles = int(kwargs.get("stage2_repro_fk_cycles", REPRO_FK_CYCLES_DEFAULT))
                if _repro_uniform_states and not _autonomous_on and _repro_cycles > 1 and not _lcr_on:
                    _kt_repro = (
                        unit.MOLAR_GAS_CONSTANT_R * self.temperature
                    ).value_in_unit(unit.kilojoule_per_mole)
                    _src_dir, _src_ckpt = _vanishing_analysis_dir, _vanishing_analysis_ckpt
                    for _cycle in range(2, _repro_cycles + 1):
                        self._log(
                            f"  [复现模式] f_k 固定节奏 {_cycle}/{_repro_cycles}："
                            "拿上一段的生产帧重解**全部**窗口的 f_k，再采一整段"
                            f"（{int(_s2_steps_per_window)} 步/窗）。不看任何判据。"
                        )
                        _seg_result, _seg_diag = self._recalibrate_f_k_and_resample_segment(
                            _run_stage2_once,
                            stage_dir=_vanishing_analysis_dir,
                            checkpoint_dir=self.checkpoint_dir,
                            window_ranges=expected_vanishing_ranges,
                            lambdas_var=optimized_lambdas_2,
                            kt=_kt_repro,
                            segment_index=_cycle,
                            # 源段是**上一段**，不是永远段 1：否则第 3 轮等于把
                            # 第 2 轮白跑了一遍。
                            source_stage_dir=_src_dir,
                            source_checkpoint_dir=_src_ckpt,
                            min_adjacent_shift_kJ_mol=0.0,
                            # 🔑 [2026-09-23] 点估计用全帧（抽帧把携权重的帧丢掉，
                            # F 只会被往上推）；各轮倾斜见 stage2_repro_fk_tilt_signs。
                            point_estimate_all_frames=True,
                            repro_fk_tilt_sign=(
                                _repro_tilt_signs[_cycle - 1]
                                if _repro_tilt_signs else None
                            ),
                        )
                        _fk_recalibration_diag = _seg_diag
                        if _seg_result is None:
                            self._log(
                                f"  [复现模式] 第 {_cycle} 轮一个窗口的 f_k 都没重解出来"
                                "（源段缺帧/缺冻结 f_k），固定节奏到此为止。"
                            )
                            break
                        _src_dir = _seg_diag["segment_output_dir"]
                        _src_ckpt = os.path.join(
                            self.checkpoint_dir,
                            f"segment_{int(_seg_diag['segment_index'])}",
                        )
                        _vanishing_segment_dirs.append((_src_dir, _src_ckpt))
                    if len(_vanishing_segment_dirs) > 1:
                        # 段间换过 f_k ⟹ 不是同一个采样分布，必须走 multi_segment
                        # 合并（把 u_kn 对每个 f_k 各算一次），不能把帧摞起来。
                        _merged = self._solve_stage_with_config_gates(
                            window_outputs=self._load_ibs_window_outputs_merged(
                                _vanishing_segment_dirs,
                                expected_vanishing_ranges,
                                [0.0] * len(optimized_lambdas_2),
                                optimized_lambdas_2,
                                window_label_prefix="merged_window",
                            ),
                            kt=_kt_repro,
                            stage_name="vanishing",
                            run_kwargs=kwargs,
                        )
                        if _merged.get("error"):
                            raise RuntimeError(
                                "复现模式固定节奏的合并求解失败："
                                f"error={_merged['error']}"
                            )
                        _merged["analysis_mode"] = "repro_fixed_fk_cycles"
                        _merged["repro_fk_cycles"] = len(_vanishing_segment_dirs)
                        _merged["segment_dirs"] = [d for d, _ in _vanishing_segment_dirs]
                        _merged["f_k_recalibration"] = _fk_recalibration_diag
                        # 合并结果自己不带 diagnostics（solve 不产这个键）——
                        # 缺了它，逐窗 g / overlap / split-half 全部无处可查。
                        self._populate_stage_diagnostics(_merged)
                        stage2 = _merged
                        self._log(
                            f"  [复现模式] {len(_vanishing_segment_dirs)} 段合并求解："
                            f"ΔG={_merged.get('total_delta_G', float('nan')):.4f} ± "
                            f"{_merged.get('total_error', float('nan')):.4f} kJ/mol，"
                            f"analysis_status={_merged.get('analysis_status')}。"
                        )
                # 🔑 [2026-09-10] 加帧不动比值时，先怀疑 f_k 而不是只怀疑 span。
                #
                # 上面那几轮 rescue 沿用**锁定的 f_k** 只加帧。但 warmup 判 f_k 的
                # loose gate 只用 200 帧、只要求 max|Δf−ΔF^MBAR| < 10 kJ/mol ≈ 4 kT，
                # 留下的偏置差几 kJ/mol 完全合法却足以让混合塌向少数态；那时加帧只是
                # 往同一个偏斜分布里加更多帧 —— 绝对样本数涨、ESS **比值**不动。
                # 实测（cyclod rep1，500k→1M）：window_2 六项里五项反而变差，
                # window_3 的 N_decorrelated 39→79 正好翻倍而 ESS_ratio 0.0415→0.0495
                # 几乎不动。合成对照（12 seed）：同预算全花在重解后的 f_k 上
                # RMSE 0.060 vs 沿用旧 f_k 0.114。
                #
                # 默认关闭：不设这个开关时上面几行之后逐字维持原行为。
                # [2026-09-15] 触发条件原为 `converged is not True`（= 四个拟合阈值的
                # 合取没过）⟹ 假门驱动的重采样，已停用。
                if (
                    AUTO_RESAMPLE_ON_FITTED_GATES
                    and not _rescue_disabled_by_untrusted
                    and bool(kwargs.get("stage2_recalibrate_f_k_on_rescue", False))
                ):
                    _seg_result, _seg_diag = self._recalibrate_f_k_and_resample_segment(
                        _run_stage2_once,
                        stage_dir=os.path.join(self.output_dir, "vanishing"),
                        checkpoint_dir=self.checkpoint_dir,
                        window_ranges=expected_vanishing_ranges,
                        lambdas_var=optimized_lambdas_2,
                        kt=(
                            unit.MOLAR_GAS_CONSTANT_R * self.temperature
                        ).value_in_unit(unit.kilojoule_per_mole),
                        min_adjacent_shift_kJ_mol=float(
                            kwargs.get("stage2_f_k_recalibration_min_shift", 0.5)
                        ),
                        production_step_overrides=dict(production_rescue_targets),
                    )
                    stage2["f_k_recalibration"] = _seg_diag
                    _fk_recalibration_diag = _seg_diag
                    if _seg_result is not None:
                        # 🔑 段 2 是**另一个采样分布**，但那不是"取代段 1"的理由 ——
                        # 采纳它等于把段 1 的帧全扔掉（实测：w1/w2/w3 里 2/3 到 4/5
                        # 的 ESS）。正确做法是按窗口**合并**：多段 entry 交给
                        # multi_segment_analysis 在最终帧集上自洽塌缩。
                        _seg_diag["previous_segment_delta_G"] = stage2.get(
                            "total_delta_G"
                        )
                        _vanishing_segment_dirs.append((
                            _seg_diag["segment_output_dir"],
                            os.path.join(
                                self.checkpoint_dir,
                                f"segment_{int(_seg_diag['segment_index'])}",
                            ),
                        ))
                        import multi_segment_analysis as _msa
                        try:
                            _merged_outputs = self._load_ibs_window_outputs_merged(
                                _vanishing_segment_dirs,
                                expected_vanishing_ranges,
                                [0.0] * len(optimized_lambdas_2),
                                optimized_lambdas_2,
                                window_label_prefix="merged_window",
                            )
                            _merged = self._solve_stage_with_config_gates(
                                window_outputs=_merged_outputs,
                                kt=(
                                    unit.MOLAR_GAS_CONSTANT_R * self.temperature
                                ).value_in_unit(unit.kilojoule_per_mole),
                                stage_name="vanishing",
                                run_kwargs=kwargs,
                            )
                            if _merged.get("error"):
                                raise _msa.MultiSegmentSolveError(
                                    f"合并求解返回 error={_merged['error']}"
                                )
                            _seg_diag["analysis_mode"] = "merged_segments"
                            _seg_diag["merge_succeeded"] = True
                            _seg_diag["segment_dirs"] = [
                                d for d, _ in _vanishing_segment_dirs
                            ]
                            _merged["f_k_recalibration"] = _seg_diag
                            _merged["production_rescue_targets"] = dict(
                                production_rescue_targets
                            )
                            stage2 = _merged
                            # 🔑🔑 [2026-09-20] **合并结果也要填 `diagnostics`。**
                            # `solve_stage_integrated` 自己不产出这个键；填它的是
                            # `_populate_stage_diagnostics`，而它此前只有两个调用点：
                            # `_run_dual_lambda_stage` 里那个（正常路径），以及下面
                            # bridge rescue 的那个 —— 后者嵌在 `if rescue_ranges:`
                            # 里面，跟本块是平级的两个 if。于是"走了 f_k 重标定合并、
                            # 没走 bridge rescue"的腿落盘时 `diagnostics` 是空 `{}`：
                            # covariance_chain_segments / 逐窗 g / overlap / split-half
                            # 全部无处可查，质量门也因此拿不到证据、只能空过
                            # （`stage_quality_failures=[]` 不是因为它好）。
                            # ⚠️ 这是**第三次**：`_populate_stage_diagnostics` 的
                            # docstring 记着 2026-07-27 vanishing rescue 那次，它被抽成
                            # 独立方法就是为了让每条绕过 `_run_ibs_stage`（已不存在，现为 `_run_dual_lambda_stage` 正常路径）的路径都调它。
                            self._populate_stage_diagnostics(stage2)
                            self._log(
                                "  [f_k 重标定] 两段**合并**求解："
                                f"ΔG={stage2.get('total_delta_G', float('nan')):.4f} ± "
                                f"{stage2.get('total_error', float('nan')):.4f} kJ/mol，"
                                f"analysis_status={stage2.get('analysis_status')}，"
                                f"完整路径={stage2.get('path_is_complete')}；"
                                f"段 1 单独 ΔG={_seg_diag['previous_segment_delta_G']}。"
                            )
                        except _msa.MultiSegmentSolveError as _merge_err:
                            # 🔑 **数值**失败可以降级，但绝不伪装成合并成功。
                            # 输入错误（能量错位/身份不一致/账本损坏）是
                            # MultiSegmentInputError，不在这里捕获，继续 fail-closed。
                            _seg_diag["analysis_mode"] = "independent_segments_fallback"
                            _seg_diag["merge_succeeded"] = False
                            _seg_diag["merge_failure"] = repr(_merge_err)
                            _seg_diag["segment_results"] = {
                                "segment_1_delta_G": _seg_diag[
                                    "previous_segment_delta_G"
                                ],
                                "segment_2_delta_G": _seg_result.get("total_delta_G"),
                            }
                            stage2["f_k_recalibration"] = _seg_diag
                            self._log(
                                f"  [WARN] [f_k 重标定] 合并求解失败（{_merge_err}）；"
                                "降级为各段独立分析，主结果保留**原段**（明确标为单段回退，"
                                "不按最小 σ 挑选、不把两段 ΔG 相加）。"
                            )
                        _fk_recalibration_diag = _seg_diag
                # If extra samples do not improve an ESS *ratio*, the
                # bottleneck is usually the ensemble span rather than raw
                # frame count.  Build new, smaller overlapping ensembles on
                # the existing immutable lambda grid in a separate rescue
                # directory.  Original production files remain untouched;
                # the failed ensemble is replaced only in the combined
                # analysis cover.
                # [2026-09-15] 同上：原触发条件是四个拟合阈值的合取没过 ⟹ 已停用。
                if (
                    AUTO_RESAMPLE_ON_FITTED_GATES
                    and not _rescue_disabled_by_untrusted
                    and _bridge_rescue_enabled
                ):
                    # ------------------------------------------------------
                    # 🔑 [P0，2026-08-30 / 判据前移 2026-08-31] rescue 会用**完整
                    # IBS 窗口集**重解并把 stage2 整个覆盖掉。如果本次 vanishing
                    # 已经走了独立端点段（IBS 段 + 独立固定-λ 端点段拼接），这一步
                    # 等于把根治路径的结果丢掉、静默退回旧的纯 IBS 架构——而那正是
                    # 被证明采不到「水塌进配体空腔」构型的那条路径。
                    #
                    # 正确做法是：rescue 只修 IBS 前半段，始终排除端点 IBS 窗口，
                    # 修完之后把新的 IBS 段与**原来的**独立端点段重新拼接。
                    # 那套逻辑尚未实现，所以这里 fail-closed，绝不静默降级。
                    #
                    # ⚠️ 2026-08-31：这道判据原来放在 `_run_dual_lambda_stage(
                    # "vanishing_rescue", ...)` **之后**——明知这条路必被拒绝，
                    # 却先烧掉一整轮 rescue ensembles 的 GPU 采样再抛错。跟
                    # [ATT-27] 是同一类缺陷（廉价的 fail-closed 判据摆在昂贵工作
                    # 后面），修法相同：提到进入 rescue 分支的第一件事，几秒内失败。
                    # 判据本身与移动前逐字不变，只改了求值时机。
                    # ------------------------------------------------------
                    if isinstance(stage2, dict) and stage2.get(
                        "independent_endpoint_diagnostics"
                    ) is not None:
                        raise RuntimeError(
                            "vanishing 已使用独立端点段，但 bridge rescue 目前只会用完整 "
                            "IBS 窗口集重解并覆盖该结果，等于静默退回旧的纯 IBS 架构。"
                            "拒绝继续。\n"
                            "需要先实现：rescue 只修 IBS 前半段（始终排除最高 λ 索引的"
                            "端点 IBS 窗口），再把 rescue 后的 IBS 段与原独立端点段"
                            "重新拼接。\n"
                            "在此之前，请针对失败窗口延长采样或调整 λ 布点，"
                            "不要走 rescue 路径。"
                        )
                    failure_details = self._stage_quality_failure_details(stage2)
                    failing_windows = sorted({
                        int(item["window_index"])
                        for item in failure_details
                        if 0 <= int(item.get("window_index", -1))
                        < len(expected_vanishing_ranges)
                    })
                    rescue_ranges = self._build_vanishing_rescue_ranges(
                        failing_windows, expected_vanishing_ranges
                    )
                    if rescue_ranges:
                        rescue_plan_id = hashlib.sha256(
                            json.dumps(rescue_ranges, sort_keys=True).encode("utf-8")
                        ).hexdigest()[:12]
                        rescue_output_dir = os.path.join(
                            self.output_dir,
                            "vanishing_rescue",
                            rescue_plan_id,
                        )
                        rescue_checkpoint_dir = os.path.join(
                            self.checkpoint_dir,
                            "vanishing_rescue",
                            rescue_plan_id,
                        )
                        rescue_steps = int(
                            kwargs.get(
                                "stage2_bridge_production_steps",
                                _s2_steps_per_window,
                            )
                        )
                        self._log(
                            "  Stage 2 追加采样后仍未通过：保留原生产数据，"
                            f"为失败窗口 {failing_windows} 新建 immutable rescue "
                            f"ensembles={rescue_ranges}（仅使用现有 λ 节点，"
                            f"{rescue_steps} production steps/ensemble）。"
                            "新 ensemble 各自预热一次后锁定自己的 f_k；生产阶段"
                            "仍禁止修改 f_k。"
                        )
                        self._run_dual_lambda_stage(
                            "vanishing_rescue",
                            remd_max_resident_contexts=kwargs.get(
                                "charging_max_resident_contexts"
                            ),
                            fixed_lam_coul=0.0,
                            fixed_lam_vdw=1.0,
                            potential_type=potential_type,
                            dexp_params=dexp_params,
                            n_states=stage2_states,
                            n_steps_per_window=rescue_steps,
                            steps_per_update=steps_per_update,
                            system_type=system_type,
                            resume=True,
                            optimized_lambdas=optimized_lambdas_2,
                            window_ranges=rescue_ranges,
                            enable_early_stop=enable_early_stop,
                            boresch_params=boresch_params,
                            enable_gradual_warmup=kwargs.get(
                                "enable_gradual_warmup", True
                            ),
                                        warmup_steps=kwargs.get("warmup_steps", 500000),
                            min_bias_updates=kwargs.get("min_bias_updates", 12),
                            max_bias_updates=kwargs.get("max_bias_updates", 50),
                            required_consecutive_bias_updates=kwargs.get(
                                "required_consecutive_bias_updates", 3
                            ),
                            max_bias_warmup_steps=kwargs.get(
                                "max_bias_warmup_steps", 500000
                            ),
                        ibs_lse_log_residual_tolerance=kwargs.get(
                            "ibs_lse_log_residual_tolerance", 0.5
                            ),
                            pilot_lambdas=stage2_pilot_lambdas,
                            pilot_mean_dU_dlambda=stage2_pilot_mean_dU_dlambda,
                            pilot_std_dU_dlambda=stage2_pilot_std_dU_dlambda,
                            pilot_n_dU_dlambda_samples=stage2_pilot_n_dU_dlambda_samples,
                            final_min_ess_ratio=kwargs.get(
                                "final_min_ess_ratio", 0.05
                            ),
                            final_min_absolute_ess=kwargs.get(
                                "final_min_absolute_ess", 50.0
                            ),
                            final_min_decorrelated_samples=kwargs.get(
                                "final_min_decorrelated_samples", 20
                            ),
                            final_max_uncertainty_kJ_mol=kwargs.get(
                                "final_max_uncertainty_kJ_mol", 1.0
                            ),
                            # [TARGET_SUPPORT_GATE_PROTOCOL_VERSION=1] 物理目标支撑度硬门的两项
                            # 阈值，必须跟 _final_gate_thresholds 里记录的一字不差，否则协议
                            # 指纹记的阈值和真正生效的判据会对不上。
                            final_min_target_absolute_ess=kwargs.get(
                                "final_min_target_absolute_ess", TARGET_SUPPORT_MIN_ABSOLUTE_ESS
                            ),
                            final_max_top1pct_raw_weight=kwargs.get(
                                "final_max_top1pct_raw_weight", TARGET_SUPPORT_MAX_TOP1PCT_WEIGHT
                            ),
                            allow_partial_vanishing_rescue=True,
                            stage_output_dir_override=rescue_output_dir,
                            checkpoint_dir_override=rescue_checkpoint_dir,
                        )

                        full_lambdas_coul = [0.0] * len(optimized_lambdas_2)
                        # 🔑 先按窗口收集**全部**采样段，再套原有的窗口替换规则。
                        # 只重载单个目录会在这里把另一段整个丢掉（实测踩过：段 2
                        # 被采纳后 bridge rescue 从写死的 vanishing/ 重载，最终报的
                        # 数既不是段 1 也不是段 2）。未被替换的窗口保留全部段。
                        original_outputs = self._load_ibs_window_outputs_merged(
                            _vanishing_segment_dirs,
                            expected_vanishing_ranges,
                            full_lambdas_coul,
                            optimized_lambdas_2,
                            excluded_local_windows=set(failing_windows),
                            window_label_prefix="original_window",
                        )
                        rescue_outputs = self._load_ibs_window_outputs_from_dir(
                            rescue_output_dir,
                            rescue_ranges,
                            full_lambdas_coul,
                            optimized_lambdas_2,
                            checkpoint_dir=rescue_checkpoint_dir,
                            window_index_offset=10_000,
                            window_label_prefix="rescue_window",
                            current_sampling_score_sha256=self.sampling_score_sha256,
                        )
                        combined_outputs = original_outputs + rescue_outputs
                        # ------------------------------------------------------
                        # 🔑 [P0，2026-08-30] rescue 会用**完整 IBS 窗口集**重解并把
                        # stage2 整个覆盖掉。该 fail-closed 判据已前移到进入
                        # bridge rescue 分支的第一件事（见上面 2026-08-31 那段），
                        # 所以走到这里时它必然已经通过；此处不再重复求值，避免
                        # "判据在昂贵采样之后"这个缺陷被无声地复活。
                        # ------------------------------------------------------
                        stage2 = self._solve_stage_with_config_gates(
                            window_outputs=combined_outputs,
                            kt=(
                                unit.MOLAR_GAS_CONSTANT_R * self.temperature
                            ).value_in_unit(unit.kilojoule_per_mole),
                            stage_name="vanishing",
                            run_kwargs=kwargs,
                        )
                        stage2["production_rescue_targets"] = dict(
                            production_rescue_targets
                        )
                        # 🔑 f_k 重标定的诊断必须跨这次 stage2 重赋值存活 —— 否则
                        # 整个机制从自己的产物里不可审计（第一次真机跑就是这样：
                        # max_adjacent_shift / f_k_consistency_sd 一个都没落盘）。
                        if _fk_recalibration_diag is not None:
                            stage2["f_k_recalibration"] = _fk_recalibration_diag
                        stage2["immutable_bridge_rescue"] = {
                            # 全部采样段的来源目录 —— 只记一个会让"丢了哪段"
                            # 事后完全无法追查。
                            "analysis_source_dirs": [
                                d for d, _ in _vanishing_segment_dirs
                            ],
                            "replaced_original_windows_in_analysis": failing_windows,
                            "rescue_ranges": [list(x) for x in rescue_ranges],
                            "output_dir": rescue_output_dir,
                            "plan_id": rescue_plan_id,
                        }
                        stage2["lambda_endpoint_diagnostics"] = (
                            _stage_lambda_endpoint_diagnostics(
                                "vanishing",
                                full_lambdas_coul,
                                optimized_lambdas_2,
                            )
                        )
                        stage2["n_states"] = int(stage2_states)
                        # 🔑 [P1-15] 这条路径绕过了 _run_ibs_stage（已不存在，现为 _run_dual_lambda_stage），此前从不填
                        # diagnostics，导致合并结果落盘时 diagnostics={}，
                        # 逐段 ΔG/σ、converged、ESS 与 rescue provenance 全部丢失。
                        self._populate_stage_diagnostics(stage2)
                        self._log(
                            "  Stage 2 rescue 合并求解完成："
                            f"ΔG={stage2.get('total_delta_G', float('nan')):.4f} ± "
                            f"{stage2.get('total_error', float('nan')):.4f} kJ/mol，"
                            f"analysis_status={stage2.get('analysis_status')}；"
                            f"被 rescue 取代的原始窗口={failing_windows}，"
                            f"rescue ranges={rescue_ranges}；"
                            f"min_overlap={stage2.get('min_overlap')}，"
                            f"min_occupancy_normalized={stage2.get('min_occupancy_normalized')}，"
                            f"min_decorrelated_samples={stage2.get('min_decorrelated_samples')}，"
                            f"max_endpoint_uncertainty="
                            f"{stage2.get('max_endpoint_uncertainty_kJ_mol')} kJ/mol"
                        )
                        for _seg in (stage2.get("covariance_chain_segments") or []):
                            self._log(
                                "     · 段 src_window="
                                f"{_seg.get('source_window_index', _seg.get('window_index'))} "
                                f"λ[{_seg.get('join_lambda_index')}→{_seg.get('end_lambda_index')}] "
                                f"ΔG={_seg.get('delta_G_kJ_mol'):.4f} "
                                f"σ={_seg.get('uncertainty_kJ_mol'):.4f} kJ/mol"
                            )
                window_ranges_2 = expected_vanishing_ranges
                # Direct few-state subdomain execution bypasses the retired
                # overlap-autorepair wrapper, so retain its non-mutating
                # postcondition gate explicitly.
                self._assert_stage_result_sane("Stage 2 (vanishing)", stage2)
                stage2_save = self._build_stage_cache_payload(
                    "vanishing", stage2, stage2_states, _stage2_protocol_key,
                    optimized_lambdas_2, window_ranges_2,
                    charge_transfer_handoff_active=self._charge_transfer_vanishing_handoff_active(),
                )
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                # 🔑🔑 [2026-09-14] **stage 缓存也必须盖当前 λ 路径版本号。**
                # 先前只有 `_persist_inprogress_stage_result` 写的中间产物盖版本，
                # 这份**完成标记**不盖。而控制器的 `_read_stage_result()` 对
                # "不带 path_version 的老产物"是"无法判定版本 ⟹ 放行"。于是：
                #   布局 v1 收敛 → 写下这份 converged=True → 后来 resume 插了 λ 变 v2
                #   → 中间产物因版本不符被跳过 → **这份老缓存被放行**
                #   → 控制器据此判 DONE，端出一个描述**另一条布局**的 ΔG。
                # 盖上之后，隔离在两类产物上口径一致；旧 run 没有这个字段 ⟹
                # 控制器侧 `stage_result_path_version_verified` 为 False ⟹ 保守不据此终止。
                try:
                    import lambda_path_versions as _lpv_cache
                    _cur_pv = (_lpv_cache.load_current(self.checkpoint_dir) or {}).get("version")
                    if _cur_pv is not None:
                        stage2_save["path_version"] = int(_cur_pv)
                except Exception as _pv_err:  # noqa: BLE001 —— 盖不上就保持未核实（保守）
                    self._log(f"  [Stage 2] 缓存盖路径版本号失败：{_pv_err!r}（按未核实处理）")
                stage2_save["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
                with open(stage2_file, "w", encoding="utf-8") as f:
                    json.dump(stage2_save, f, indent=2)
                self._update_stage_status(
                    stage2_key,
                    "completed",
                    {
                        "total_delta_G": stage2["total_delta_G"],
                    },
                )

            sampling = {
                "total_delta_G": (
                    float((stage0 or {}).get("attachment_delta_G_kJ_mol", 0.0) or 0.0)
                    + stage1["total_delta_G"]
                    + stage2["total_delta_G"]
                ),
                "total_error": np.sqrt(
                    float((stage0 or {}).get("attachment_error_kJ_mol", 0.0) or 0.0) ** 2
                    + stage1["total_error"] ** 2
                    + stage2["total_error"] ** 2
                ),
                "stage0": stage0,
                "stage1": stage1,
                "stage2": stage2,
            }
            
            # ✅ 【修复 1】延迟状态更新：确保 Boresch 修正与结果落盘成功后再标记 completed
            if system_type == "solvent" and not _has_valid_boresch_restraint(boresch_params):
                correction = {"delta_g_rest": 0.0, "error": 0.0}
            else:
                correction = self.apply_boresch_correction(
                    boresch_params,
                    autoload_from_disk=kwargs.get("allow_disk_boresch_autoload", True),
                )
                
            final = self.compute_final_results(sampling, correction, system=self.system)
            # 🔑 落盘的 final_results.json 必须带上本次运行的协议指纹，否则下次
            # --resume 时最上层的 "status==completed" 早退检查（见上面）无从校验，
            # 只能保守地拒绝复用——这里补写，就能在协议不变的情况下正常复用。
            final["protocol_key"] = _build_top_level_protocol_key()
            final["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
            with open(os.path.join(self.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, cls=NumpyEncoder)
            self.results["final"] = final

            # 仅当最终结果成功生成后，才标记阶段完成
            self._update_stage_status(
                sampling_key,
                "completed",
                {"total_delta_G": sampling.get("total_delta_G")},
            )
            return final  # ✅ 新增：阻断落入末尾通用汇总块，避免二次写入与重复计算
        elif decoupling_scheme == "single_lambda":
            path_cache_file = os.path.join(self.checkpoint_dir, "path_single_lambda.json")
            path_1d = None
            if resume and os.path.exists(path_cache_file):
                try:
                    path_1d = _load_validated_simple_path(path_cache_file, "single_lambda")
                    self._log(f"  已加载 single_lambda 路径缓存 ({len(path_1d)} 个状态)")
                except Exception as e:
                    self._log(f"  [WARN] 加载 single_lambda 路径缓存失败: {e}，将重新生成")

            if path_1d is None:
                lambdas = np.linspace(1.0, 0.0, n_states_per_stage).tolist()
                path_1d = [(lam, lam) for lam in lambdas]
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(path_cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "path": path_1d,
                            "scheme": "single_lambda",
                            "protocol_key": _build_sampling_protocol_key(path_1d, "single_lambda"),
                        },
                        f,
                        indent=2,
                    )

            scheme_protocol_key = _build_sampling_protocol_key(
                path_1d, "single_lambda"
            )

            _samp_file = os.path.join(self.checkpoint_dir, "sampling_single_lambda.json")
            _should_run = True
            if resume:
                _key = "sampling_single_lambda"
                _status = stages.get(_key, {}).get("status")
                if _status == "completed" and os.path.exists(_samp_file):
                    try:
                        with open(_samp_file, encoding="utf-8") as f:
                            cached_sample = json.load(f)
                        if (
                            isinstance(cached_sample, dict)
                            and cached_sample.get("protocol_key") == scheme_protocol_key
                            and "total_delta_G" in cached_sample
                            and "total_error" in cached_sample
                            # 🔑 [P1-11] 缓存命中走与写缓存同一 sanity gate。
                            and _sampling_result_convergence_rejection_reason(cached_sample) is None
                        ):
                            sample_result = cached_sample
                            self._log("  single_lambda 采样已完成，协议指纹一致，跳过")
                            _should_run = False
                        else:
                            self._log(
                                "  [WARN] single_lambda 外层采样缓存协议指纹缺失/不匹配或未通过"
                                "收敛 sanity gate（converged/有限性），拒绝复用并重新执行采样"
                            )
                    except Exception as exc:
                        self._log(
                            f"  [WARN] single_lambda 外层采样缓存读取失败: {exc}，"
                            "重新执行采样"
                        )

            if _should_run:
                sample_result = self._run_2d_lambda_stage(
                    path_2d=path_1d,
                    label="single_lambda",
                    n_steps_per_window=n_steps_per_window,
                    steps_per_update=steps_per_update,
                    system_type=system_type,
                    resume=resume,
                    potential_type=potential_type,
                    dexp_params=dexp_params,
                    enable_early_stop=enable_early_stop,
                    boresch_params=boresch_params,
                    enable_gradual_warmup=kwargs.get("enable_gradual_warmup", True),
                    warmup_steps=kwargs.get("warmup_steps", 500000),
                )
                _save = {
                    "protocol_key": scheme_protocol_key,
                    "total_delta_G": sample_result["total_delta_G"],
                    "total_error": sample_result["total_error"],
                    # [P1-11] 收敛状态必须进缓存，命中检查才走得通同一 gate。
                    "converged": sample_result.get("converged"),
                    "min_overlap": sample_result.get("min_overlap"),
                    "min_overlap_threshold": sample_result.get("min_overlap_threshold"),
                }
                # 🔑 [P1-11] 写缓存与缓存命中走同一 sanity gate。
                _assert_sampling_result_converged(
                    _save, context="single_lambda sampling cache"
                )
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(_samp_file, "w", encoding="utf-8") as f:
                    json.dump(_save, f, indent=2)
                self._update_stage_status(
                    "sampling_single_lambda",
                    "completed",
                    {"total_delta_G": sample_result["total_delta_G"]},
                )

            sampling = {
                "stage0": stage0,
                "total_delta_G": sample_result["total_delta_G"],
                "total_error": sample_result["total_error"],
            }

            if system_type == "solvent" and not _has_valid_boresch_restraint(boresch_params):
                correction = {"delta_g_rest": 0.0, "error": 0.0}
            else:
                correction = self.apply_boresch_correction(
                    boresch_params,
                    autoload_from_disk=kwargs.get("allow_disk_boresch_autoload", True),
                )

            final = self.compute_final_results(
                sampling,
                correction,
                system=self.system,
                decoupling_scheme="single_lambda",
            )
            final["protocol_key"] = _build_top_level_protocol_key()
            final["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
            with open(os.path.join(self.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, cls=NumpyEncoder)
            self.results["final"] = final
            return final
        elif decoupling_scheme == "2d_diagonal":
            # === 生成对角线路径 ===
            path_cache_file = os.path.join(self.checkpoint_dir, "path_2d_diagonal.json")
            path_2d = None
            if resume and os.path.exists(path_cache_file):
                try:
                    path_2d = _load_validated_simple_path(path_cache_file, "2d_diagonal")
                    self._log(f"  已加载对角线 2D 路径缓存 ({len(path_2d)} 个状态)")
                except Exception as e:
                    self._log(f"  [WARN] 加载 2D 路径缓存失败: {e}，将重新生成")

            if path_2d is None:
                planner = TwoDimensionalLambdaPathPlanner(
                    n_points=n_states_per_stage, path_type="diagonal"
                )
                path_2d = planner.generate_path()
                self._log(f"  生成了对角线 2D 路径 ({len(path_2d)} 个状态)")
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(path_cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "path": path_2d,
                            "scheme": "2d_diagonal",
                            "protocol_key": _build_sampling_protocol_key(path_2d, "2d_diagonal"),
                        },
                        f,
                        indent=2,
                    )

            scheme_protocol_key = _build_sampling_protocol_key(
                path_2d, "2d_diagonal"
            )

            # === 采样 ===
            _samp_file = os.path.join(self.checkpoint_dir, "sampling_2d_diagonal.json")
            _should_run = True
            if resume:
                _key = "sampling_2d_diagonal"
                _status = stages.get(_key, {}).get("status")
                if _status == "completed" and os.path.exists(_samp_file):
                    try:
                        with open(_samp_file, encoding="utf-8") as f:
                            cached_sample = json.load(f)
                        if (
                            isinstance(cached_sample, dict)
                            and cached_sample.get("protocol_key") == scheme_protocol_key
                            and "total_delta_G" in cached_sample
                            and "total_error" in cached_sample
                            # 🔑 [P1-11] 缓存命中走与写缓存同一 sanity gate。
                            and _sampling_result_convergence_rejection_reason(cached_sample) is None
                        ):
                            sample_result = cached_sample
                            self._log("  对角线 2D 采样已完成，协议指纹一致，跳过")
                            _should_run = False
                        else:
                            self._log(
                                "  [WARN] 对角线 2D 外层采样缓存协议指纹缺失/不匹配或未通过"
                                "收敛 sanity gate（converged/有限性），拒绝复用并重新执行采样"
                            )
                    except Exception as exc:
                        self._log(
                            f"  [WARN] 对角线 2D 外层采样缓存读取失败: {exc}，"
                            "重新执行采样"
                        )

            if _should_run:
                sample_result = self._run_2d_lambda_stage(
                    path_2d=path_2d,
                    label="2d_diagonal",
                    n_steps_per_window=n_steps_per_window,
                    steps_per_update=steps_per_update,
                    system_type=system_type,
                    resume=resume,
                    potential_type=potential_type,
                    dexp_params=dexp_params,
                    enable_early_stop=enable_early_stop,
                    boresch_params=boresch_params,
                    enable_gradual_warmup=kwargs.get("enable_gradual_warmup", True),
                    warmup_steps=kwargs.get("warmup_steps", 500000),
                )
                _save = {
                    "protocol_key": scheme_protocol_key,
                    "total_delta_G": sample_result["total_delta_G"],
                    "total_error": sample_result["total_error"],
                    # [P1-11] 收敛状态必须进缓存，命中检查才走得通同一 gate。
                    "converged": sample_result.get("converged"),
                    "min_overlap": sample_result.get("min_overlap"),
                    "min_overlap_threshold": sample_result.get("min_overlap_threshold"),
                }
                # 🔑 [P1-11] 写缓存与缓存命中走同一 sanity gate：converged 不是
                # True 就拒绝写完成缓存/标记 completed（改为直接 raise）。
                _assert_sampling_result_converged(
                    _save, context="2d_diagonal sampling cache"
                )
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(_samp_file, "w", encoding="utf-8") as f:
                    json.dump(_save, f, indent=2)
                self._update_stage_status("sampling_2d_diagonal", "completed",
                                          {"total_delta_G": sample_result["total_delta_G"]})

            sampling = {"stage0": stage0,
                        "total_delta_G": sample_result["total_delta_G"],
                        "total_error": sample_result["total_error"]}

            if system_type == "solvent" and not _has_valid_boresch_restraint(boresch_params):
                correction = {"delta_g_rest": 0.0, "error": 0.0}
            else:
                correction = self.apply_boresch_correction(
                    boresch_params,
                    autoload_from_disk=kwargs.get("allow_disk_boresch_autoload", True),
                )

            final = self.compute_final_results(
                sampling, correction, system=self.system, decoupling_scheme="2d_diagonal"
            )
            final["protocol_key"] = _build_top_level_protocol_key()
            final["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
            with open(os.path.join(self.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, cls=NumpyEncoder)
            self.results["final"] = final
            return final
        elif decoupling_scheme == "2d_geodesic":
            # === 测地线路径优化 ===
            path_cache_file = os.path.join(self.checkpoint_dir, "path_2d_geodesic.json")
            geodesic_path_protocol_key = _build_geodesic_path_protocol_key()
            path_2d = None
            if resume and os.path.exists(path_cache_file):
                try:
                    with open(path_cache_file, encoding="utf-8") as f:
                        _cached = json.load(f)
                    if _cached.get("protocol_key") != geodesic_path_protocol_key:
                        self._log(
                            "  [WARN] 测地线路径缓存协议指纹缺失或不匹配，"
                            "拒绝复用并重新优化路径"
                        )
                    else:
                        raw_path = _cached.get("path")
                        # A geodesic path is a route through an n_grid×n_grid
                        # metric graph; its number of retained points is not
                        # required to equal the grid dimension (Dijkstra may
                        # use diagonal/knight moves and the post-processing
                        # removes duplicate points).  Only the endpoint and
                        # finite/monotone invariants are cache contracts.
                        if not isinstance(raw_path, list) or len(raw_path) < 2:
                            raise ValueError("测地线路径缓存至少需要两个端点")
                        path_2d = []
                        for point in raw_path:
                            if not isinstance(point, (list, tuple)) or len(point) != 2:
                                raise ValueError("测地线路径缓存点必须是二维")
                            values = [float(point[0]), float(point[1])]
                            if not np.all(np.isfinite(values)) or any(v < 0.0 or v > 1.0 for v in values):
                                raise ValueError("测地线路径缓存包含非法 lambda")
                            path_2d.append(tuple(values))
                        if path_2d[0] != (1.0, 1.0) or path_2d[-1] != (0.0, 0.0):
                            raise ValueError("测地线路径缓存端点必须为 (1,1) -> (0,0)")
                        path_array = np.asarray(path_2d, dtype=float)
                        if np.any(np.diff(path_array, axis=0) > 1.0e-12):
                            raise ValueError("测地线路径缓存 lambda 必须逐步单调不增")
                        if np.any(path_array[:, 1] + 1.0e-12 < path_array[:, 0]):
                            raise ValueError(
                                "测地线路径缓存违反 lambda_vdw >= lambda_coul 的路径约束"
                            )
                        if _cached.get("path_fingerprint") != _path_content_fingerprint(path_2d):
                            raise ValueError("测地线路径内容指纹缺失或不匹配")
                        self._log(f"  已加载测地线 2D 路径缓存 ({len(path_2d)} 个状态)")
                except Exception as e:
                    self._log(f"  [WARN] 加载测地线路径缓存失败: {e}，将重新优化")

            if path_2d is None:
                from abfe_preoptimizer import optimize_2d_geodesic_path
                # 🔑 [0831issue P2] 测地线寻径失败会回退到对角线线性路径，而回退
                # 路径与成功路径在返回值上**完全无法区分**，于是次优路径会被当成功
                # 结果写进 geodesic_path.json 并被后续 run 复用。这里接住寻径
                # provenance 一起落盘，让缓存能被审计（也能被人工判定该重算）。
                _geodesic_diag: Dict[str, Any] = {}
                path_2d = optimize_2d_geodesic_path(
                    diagnostics=_geodesic_diag,
                    system=self.system,
                    topology=self.topology,
                    positions=self.positions,
                    box_vectors=self.box_vectors,
                    ligand_indices=self.ligand_indices,
                    n_grid=n_states_per_stage,
                    n_steps_per_point=3000,
                    temperature=self.temperature.value_in_unit(unit.kelvin),
                    platform_name=self.platform_name,
                    co_alchemical_ion_spec=(
                        self.resolve_co_alchemical_ion_spec()
                        if getattr(self, "charge_treatment", None)
                        else None
                    ),
                )
                if _geodesic_diag.get("fallback"):
                    self._log(
                        "  [WARN] 2D 路径其实是**寻径失败后的对角线线性回退**"
                        f"（原因：{_geodesic_diag.get('fallback_reason')}），"
                        "不是测地线结果；它会照常被缓存复用，但不应被当作已优化路径引用。"
                    )
                self._log(f"  测地线优化完成 ({len(path_2d)} 个状态)")
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(path_cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "path": path_2d,
                            "scheme": "2d_geodesic",
                            "protocol_key": geodesic_path_protocol_key,
                            "path_fingerprint": _path_content_fingerprint(path_2d),
                            # [0831issue P2] fallback=True 表示这份"测地线路径"其实
                            # 是寻径失败后的对角线线性路径，不是测地线结果。
                            "search_diagnostics": dict(_geodesic_diag),
                        },
                        f,
                        indent=2,
                    )

            scheme_protocol_key = _build_sampling_protocol_key(
                path_2d, "2d_geodesic"
            )

            # === 采样 (复用 _run_2d_lambda_stage) ===
            _samp_file = os.path.join(self.checkpoint_dir, "sampling_2d_geodesic.json")
            _should_run = True
            if resume:
                _key = "sampling_2d_geodesic"
                _status = stages.get(_key, {}).get("status")
                if _status == "completed" and os.path.exists(_samp_file):
                    try:
                        with open(_samp_file, encoding="utf-8") as f:
                            cached_sample = json.load(f)
                        if (
                            isinstance(cached_sample, dict)
                            and cached_sample.get("protocol_key") == scheme_protocol_key
                            and "total_delta_G" in cached_sample
                            and "total_error" in cached_sample
                            # 🔑 [P1-11] 缓存命中走与写缓存同一 sanity gate。
                            and _sampling_result_convergence_rejection_reason(cached_sample) is None
                        ):
                            sample_result = cached_sample
                            self._log("  测地线 2D 采样已完成，协议指纹一致，跳过")
                            _should_run = False
                        else:
                            self._log(
                                "  [WARN] 测地线 2D 外层采样缓存协议指纹缺失/不匹配或未通过"
                                "收敛 sanity gate（converged/有限性），拒绝复用并重新执行采样"
                            )
                    except Exception as exc:
                        self._log(
                            f"  [WARN] 测地线 2D 外层采样缓存读取失败: {exc}，"
                            "重新执行采样"
                        )

            if _should_run:
                sample_result = self._run_2d_lambda_stage(
                    path_2d=path_2d,
                    label="2d_geodesic",
                    n_steps_per_window=n_steps_per_window,
                    steps_per_update=steps_per_update,
                    system_type=system_type,
                    resume=resume,
                    potential_type=potential_type,
                    dexp_params=dexp_params,
                    enable_early_stop=enable_early_stop,
                    boresch_params=boresch_params,
                    enable_gradual_warmup=kwargs.get("enable_gradual_warmup", True),
                    warmup_steps=kwargs.get("warmup_steps", 500000),
                )
                _save = {
                    "protocol_key": scheme_protocol_key,
                    "total_delta_G": sample_result["total_delta_G"],
                    "total_error": sample_result["total_error"],
                    # [P1-11] 收敛状态必须进缓存，命中检查才走得通同一 gate。
                    "converged": sample_result.get("converged"),
                    "min_overlap": sample_result.get("min_overlap"),
                    "min_overlap_threshold": sample_result.get("min_overlap_threshold"),
                }
                # 🔑 [P1-11] 写缓存与缓存命中走同一 sanity gate。
                _assert_sampling_result_converged(
                    _save, context="2d_geodesic sampling cache"
                )
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(_samp_file, "w", encoding="utf-8") as f:
                    json.dump(_save, f, indent=2)
                self._update_stage_status("sampling_2d_geodesic", "completed",
                                          {"total_delta_G": sample_result["total_delta_G"]})

            sampling = {"stage0": stage0,
                        "total_delta_G": sample_result["total_delta_G"],
                        "total_error": sample_result["total_error"]}

            if system_type == "solvent" and not _has_valid_boresch_restraint(boresch_params):
                correction = {"delta_g_rest": 0.0, "error": 0.0}
            else:
                correction = self.apply_boresch_correction(
                    boresch_params,
                    autoload_from_disk=kwargs.get("allow_disk_boresch_autoload", True),
                )

            final = self.compute_final_results(
                sampling, correction, system=self.system, decoupling_scheme="2d_geodesic"
            )
            final["protocol_key"] = _build_top_level_protocol_key()
            final["production_box_volume_nm3"] = self._production_box_volume_nm3()  # #149
            with open(os.path.join(self.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, cls=NumpyEncoder)
            self.results["final"] = final
            return final
        else:
            raise ValueError(f"不支持的解耦方案: {decoupling_scheme}")




# ============================================================================
# 8. 传统 ABFE-REMD 流水线 (从 traditional_abfe_remd.py 迁移)
# ============================================================================
class TraditionalABFEPipeline:
    """传统 REMD + 离线 MBAR 双阶段 ABFE 流水线"""
    def __init__(
        self,
        system: openmm.System,
        topology: app.Topology,
        positions,
        box_vectors,
        ligand_indices: List[int],
        temperature: float = 300.0,
        platform_name: str = "CUDA",
        output_dir: str = "./traditional_abfe",
        repeat_seed: Optional[int] = None,
        leg_name: Optional[str] = None,
    ):
        self.system = system
        self.topology = topology
        self.positions = positions
        self.box_vectors = box_vectors
        self.ligand_indices = ligand_indices
        self.temperature = temperature
        self.platform_name = platform_name
        self.output_dir = output_dir
        self.repeat_seed = int(repeat_seed) if repeat_seed is not None else None
        self.leg_name = str(leg_name) if leg_name is not None else "traditional"
        if self.repeat_seed is not None:
            if self.repeat_seed <= 0:
                raise ValueError("traditional repeat_seed must be positive")
            if self.leg_name not in {"complex", "solvent"}:
                raise ValueError(
                    "seeded traditional pipelines require leg_name='complex' or 'solvent'"
                )
            self.seed_ledger = Exp019SeedLedger(self.repeat_seed, self.leg_name)
        else:
            self.seed_ledger = None

        # Traditional PME-REMD has no implemented co-alchemical ion
        # Hamiltonian.  Validate that limitation during construction, before
        # REMDManager can create any Context.  This keeps neutral fresh/resume
        # runs working while charged routes fail with an actionable protocol
        # error instead of missing-method AttributeError.
        raw_charge = float(_compute_ligand_net_charge(system, self.ligand_indices))
        if not np.isfinite(raw_charge):
            raise ValueError(f"traditional 配体净电荷不是有限数：{raw_charge!r}")
        integer_charge = int(round(raw_charge))
        if abs(raw_charge - integer_charge) > LIGAND_NET_CHARGE_INTEGER_TOLERANCE_E:
            raise ValueError(
                f"traditional 配体净电荷 {raw_charge:+.8f} e 不接近整数"
                f"（容差 {LIGAND_NET_CHARGE_INTEGER_TOLERANCE_E:g} e）"
            )
        if integer_charge != 0:
            raise RuntimeError(
                "traditional PME-REMD 当前只支持中性配体；检测到配体净电荷 "
                f"{integer_charge:+d} e。该路径尚未实现 co-alchemical ion，"
                "已在创建任何 OpenMM Context 前拒绝运行。请使用 IBS dual_lambda "
                "并显式配置 charge_treatment。"
            )
        os.makedirs(output_dir, exist_ok=True)

    def resolve_co_alchemical_ion_spec(self) -> None:
        """Traditional is constructor-qualified as neutral, so no co-ion exists."""
        return None

    def _seed_for(
        self,
        phase: str,
        stage: str,
        window: Any,
        stream: str,
        attempt: int = 0,
    ) -> Optional[int]:
        if self.seed_ledger is None:
            return None
        return self.seed_ledger.derive(phase, stage, window, stream, attempt)

    def pre_equilibration_identity_fingerprint(
        self, requested_steps: Optional[int]
    ) -> str:
        """预平衡缓存身份。**两侧必须都调它**，否则时序不同 ⇒ 永远不匹配。

        坐标取构造期冻结的那份并量化，因此不受 PBC 修复/居中/再平衡影响，
        也不受 GRO↔mmCIF 往返浮点噪声影响。
        """
        return _pre_equilibration_fingerprint(
            self.system,
            self.ligand_indices,
            self.temperature,
            self.pressure,
            positions=getattr(self, "_identity_positions", self.positions),
            box_vectors=getattr(self, "_identity_box_vectors", self.box_vectors),
            requested_steps=requested_steps,
            # getattr：`__init__` 总会设它；只有绕过 `__init__` 的替身（测试里的
            # `object.__new__` stub）没有。None = legacy soluble，指纹与不传逐字节相同。
            barostat_protocol=getattr(self, "barostat_protocol", None),
        )

    def seed_contract_identity(self) -> Optional[Dict[str, Any]]:
        """种子契约的**稳定身份**，供缓存/协议指纹使用。

        🔑 [2026-09-01] 与 `seed_contract_snapshot()` 的区别是**不含 derived_seed_map**。
        那张表记的是"本进程到此刻为止派生过哪些种子"，随执行路径增长：首跑时预平衡
        真跑过、派生了 equilibration/* 的种子；resume 时预平衡走 checkpoint 没派生，
        同一份配置下快照就不同。实测事故（4W53 resume_v3.log）：Stage 1 结果缓存因
        `seed_contract.derived_seed_map.equilibration/pre_equilibration/...
        缓存=285721177 -> 当前='<missing>'` 判失配，整段 Stage 1 重算。
        缓存键必须只依赖**配置身份**，不能依赖**执行历史**。
        """
        _ledger = getattr(self, "seed_ledger", None)
        if _ledger is None:
            return None
        # 优先用 ledger 自己的稳定身份；但 ledger 是 duck-typed 的（测试里有只实现
        # snapshot() 的替身），所以没有 identity() 时从 snapshot 里剥掉那张
        # 随执行路径增长的 derived_seed_map —— 语义保证与实现无关。
        _identity = getattr(_ledger, "identity", None)
        if callable(_identity):
            return _identity()
        _snap = _ledger.snapshot()
        if isinstance(_snap, dict):
            return {k: v for k, v in _snap.items() if k != "derived_seed_map"}
        return _snap

    def seed_contract_snapshot(self) -> Optional[Dict[str, Any]]:
        # `seed_ledger` 在 __init__ 里无条件赋值（有 repeat_seed 时是 ledger、
        # 否则 None），所以生产路径上一定存在。用 getattr 兜底是为了让
        # `object.__new__(ABFEPipeline)` 造的测试 stub 也能安全调用——与同类的
        # `residual_sampling_protocol_payload()` 用 getattr 读 flag 同一惯用法。
        # 2026-08-31 起本方法进了 stage/顶层/single·2D 三个协议键，调用面变宽了。
        _ledger = getattr(self, "seed_ledger", None)
        return _ledger.snapshot() if _ledger is not None else None

    @classmethod
    def from_gromacs(
        cls,
        gro_file: str,
        top_file: str,
        ligand_resname: str,
        temperature: float = 300.0,
        platform_name: str = "CUDA",
        output_dir: str = "./traditional_abfe",
        gmx_include_dir: str = None,
        repeat_seed: Optional[int] = None,
        leg_name: Optional[str] = None,
    ):
        gro = app.GromacsGroFile(gro_file)
        # 走唯一入口（见 abfe_core.load_gromacs_topology_for_openmm 的说明）。
        top = load_gromacs_topology_for_openmm(
            top_file,
            periodicBoxVectors=gro.getPeriodicBoxVectors(),
            includeDir=gmx_include_dir,
        )
        system = top.createSystem(
            nonbondedMethod=app.PME, nonbondedCutoff=1.0*unit.nanometer,
            constraints=app.HBonds, rigidWater=True,
        )
        topology = top.topology
        positions = gro.positions
        box_vectors = gro.getPeriodicBoxVectors()
        ligand_indices = [a.index for a in topology.atoms() if a.residue.name == ligand_resname]
        return cls(
            system=system, topology=topology,
            positions=positions, box_vectors=box_vectors,
            ligand_indices=ligand_indices,
            temperature=temperature, platform_name=platform_name,
            output_dir=output_dir,
            repeat_seed=repeat_seed, leg_name=leg_name,
        )

    def run_leg(
        self,
        stage_name: str,
        lambdas_coul: List[float],
        lambdas_vdw: List[float],
        n_steps: int = 500000,
        exchange_interval: int = 1000,
        resume: bool = False,
        boresch_params: Optional[Dict] = None,
        potential_type: str = "softcore",
    ) -> Dict:
        print(f"\n{'='*60}\n开始 {stage_name} 腿解耦\n{'='*60}")
        if len(lambdas_coul) != len(lambdas_vdw):
            raise ValueError("传统 REMD 腿的 lambdas_coul/lambdas_vdw 长度必须一致。")
        if potential_type == "dexp":
            raise NotImplementedError(
                "traditional / PME-REMD 路径当前未实现 DEXP 或混合 softcore 替代势；"
                "如需 DEXP，请使用 IBS dual_lambda。"
            )
        stage_output_dir = os.path.join(self.output_dir, stage_name)
        os.makedirs(stage_output_dir, exist_ok=True)
        traj_files = _expected_remd_traj_files(stage_output_dir, stage_name, len(lambdas_coul))
        u_kn_path = os.path.join(self.output_dir, f"{stage_name}_u_kn.npy")
        n_k_path = u_kn_path + ".n_k.npy"
        u_kn_meta_path = u_kn_path + ".meta.json"
        remd_meta_path = os.path.join(stage_output_dir, f"{stage_name}_remd.meta.json")
        sampling_fingerprint = _protocol_fingerprint({
            "kind": "traditional_remd_sampling",
            "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
            "stage_name": stage_name,
            "system_xml_sha256": _system_xml_hash(self.system),
            "topology_sha256": _topology_hash(self.topology),
            "initial_positions_sha256": _positions_hash(self.positions),
            "ligand_indices": [int(i) for i in self.ligand_indices],
            "constraint_identity": constraint_identity_fingerprint(
                self.system, self.ligand_indices
            ),
            "lambdas_coul": _lambda_signature(lambdas_coul),
            "lambdas_vdw": _lambda_signature(lambdas_vdw),
            "temperature_K": float(self.temperature),
            "n_steps": int(n_steps),
            "exchange_interval": int(exchange_interval),
            # 🔑 [2026-09-01] 同 `_stage_protocol_key`，见那里的说明。
            "boresch_params": _preopt_boresch_protocol_payload(boresch_params),
            "potential_type": potential_type,
            # 🔑 [P1-18] 同 `_remd_sampling_fingerprint`：REM 动力学消费的
            # repeat-seed contract 身份必须进 sampling fingerprint，否则换
            # repeat_seed 的独立重复会复用旧 DCD/u_kn。
            "seed_contract": self.seed_contract_identity(),
            # 🔑 [2026-08-24 修] 同 `_stage_protocol_key`/`_build_top_level_protocol_key`：
            # 曾经这里还有 `"code_sha256": _code_hash()`，删掉——同一个"不相关文件改动
            # 强制整段 REMD 重跑"的问题，只是这次是 traditional/PME-REMD 路径。
        })
        analysis_fingerprint = _protocol_fingerprint({
            "kind": "traditional_mbar_u_kn",
            "sampling_fingerprint_sha256": sampling_fingerprint["sha256"],
            "traditional_lj_lrc_protocol_version": (
                TRADITIONAL_LJ_LRC_PROTOCOL_VERSION
            ),
            "pme_decharge_model_version": PME_DECHARGE_MODEL_VERSION,
        })

        if resume and os.path.exists(u_kn_path):
            cached_meta = None
            if os.path.exists(u_kn_meta_path):
                try:
                    with open(u_kn_meta_path, "r", encoding="utf-8") as handle:
                        cached_meta = json.load(handle)
                except Exception as exc:
                    print(f"  [WARN] u_kn 元数据不可读 ({exc})，拒绝复用")
            if (
                cached_meta is not None
                and cached_meta.get("analysis_fingerprint") == analysis_fingerprint
                and os.path.exists(n_k_path)
            ):
                u_kn = np.load(u_kn_path)
                n_k = np.load(n_k_path)
                if (
                    u_kn.ndim == 2
                    and u_kn.shape[0] == len(lambdas_coul)
                    and int(np.sum(n_k)) == u_kn.shape[1]
                    and np.all(np.isfinite(u_kn))
                ):
                    print("  u_kn 完整协议指纹一致，跳过 REMD 与能量重算")
                    analyzer = TraditionalMBARAnalyzer(temperature=self.temperature)
                    analyzer._last_n_k = n_k
                    analyzer._last_lj_lrc_metadata = cached_meta.get(
                        "traditional_lj_lrc", {}
                    )
                    result = analyzer.solve(u_kn)
                    result.setdefault("diagnostics", {})["traditional_lj_lrc"] = (
                        analyzer._last_lj_lrc_metadata
                    )
                    return result
                print("  [WARN] u_kn/n_k 内容或形状无效，拒绝复用")
            else:
                print("  [WARN] u_kn 缺少或不匹配完整协议指纹，拒绝复用")

        expected_frames = max(1, _expected_remd_frame_count(n_steps))
        remd_fingerprint_matches = False
        if resume and os.path.exists(remd_meta_path):
            try:
                with open(remd_meta_path, "r", encoding="utf-8") as handle:
                    remd_fingerprint_matches = _protocol_fingerprint_ignoring_code_hash(
                        json.load(handle).get("sampling_fingerprint")
                    ) == _protocol_fingerprint_ignoring_code_hash(sampling_fingerprint)
            except Exception as exc:
                print(f"  [WARN] REMD 元数据不可读 ({exc})，拒绝复用轨迹")
        if resume and remd_fingerprint_matches and _all_remd_trajs_valid(
            stage_output_dir,
            stage_name,
            len(lambdas_coul),
            min_frames=expected_frames,
        ):
            print("  检测到完整 REMD DCD，视为采样已完成，跳过 REMD 继续离线 MBAR")
        else:
            remd = REMDManager(
                system_template=self.system,
                topology=self.topology,
                positions=self.positions,
                box_vectors=self.box_vectors,
                ligand_indices=self.ligand_indices,
                lambdas_coul=lambdas_coul,
                lambdas_vdw=lambdas_vdw,
                temperature=self.temperature,
                platform_name=self.platform_name,
                output_dir=stage_output_dir,
                boresch_params=boresch_params,
                # [MEM-00c] 所有 replica 共用同一份冻结身份。
                co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
                random_seed=self._seed_for(
                    "charging", stage_name, "exchange", "numpy"
                ),
                seed_ledger=self.seed_ledger,
                seed_stage=stage_name,
                seed_leg=self.leg_name,
            )
            traj_files = remd.run(
                n_steps=n_steps,
                exchange_interval=exchange_interval,
                stage_name=stage_name,
            )
            with open(remd_meta_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {"sampling_fingerprint": sampling_fingerprint},
                    handle,
                    indent=2,
                    ensure_ascii=False,
                )

        analyzer = TraditionalMBARAnalyzer(temperature=self.temperature)
        u_kn = analyzer.compute_u_kn(
            traj_files=traj_files,
            system_template=self.system,
            ligand_indices=self.ligand_indices,
            lambdas_coul=lambdas_coul,
            lambdas_vdw=lambdas_vdw,
            platform_name="CPU",
            topology=self.topology,
            reference_positions=self.positions,
            reference_box_vectors=self.box_vectors,
            boresch_params=boresch_params,
            # [MEM-00c] 重算用动力学当时冻结的粒子，不按 reference_positions 重选。
            co_alchemical_ion_spec=self.resolve_co_alchemical_ion_spec(),
        )
        np.save(u_kn_path, u_kn)
        np.save(n_k_path, analyzer._last_n_k)
        with open(u_kn_meta_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "analysis_fingerprint": analysis_fingerprint,
                    "sampling_fingerprint": sampling_fingerprint,
                    "traditional_lj_lrc": analyzer._last_lj_lrc_metadata,
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
        result = analyzer.solve(u_kn)
        result.setdefault("diagnostics", {})["traditional_lj_lrc"] = (
            analyzer._last_lj_lrc_metadata
        )
        return result

    def run_full(
        self,
        n_lambda: int = 12,
        n_steps_per_leg: int = 500000,
        boresch_correction: float = 0.0,
        boresch_params: Optional[Dict] = None,
        potential_type: str = "softcore",
        resume: bool = False,
        attachment_result: Optional[Dict] = None,
        allow_untrusted_stage_results: bool = False,
    ) -> Dict:
        # 🔑 [2026-09-10] 这个参数原来不存在，而 runabfe 的两个 traditional 调用点
        # （runabfe.py ~6143 / ~6229）一直在传它 ⟹ `--mode traditional` 必抛
        # `TypeError: got an unexpected keyword argument`，且是在复合物腿基线预平衡 +
        # Boresch 估算跑完之后才抛，白烧几小时 GPU。
        #
        # 语义与 `ABFEPipeline.run_full_pipeline` 的同名参数对齐：它放行的是
        # **收敛质量门**，不是身份校验，默认仍然 fail-closed。
        if attachment_result is not None and boresch_params is None:
            raise RuntimeError(
                "attachment_result 不能脱离 boresch_params 使用；"
                "否则会把不对应当前 Hamiltonian 的 attachment 自由能并入传统腿。"
            )
        if boresch_params is not None and attachment_result is None:
            raise RuntimeError(
                "Traditional+Boresch 必须先完成 A'→A attachment leg；"
                "缺少 attachment_result，拒绝在仅有解析 release 的不闭合循环上采样。"
            )
        if attachment_result is not None:
            dg_attach, err_attach = validate_boresch_attachment_result(attachment_result)
        else:
            dg_attach = 0.0
            err_attach = 0.0
        try:
            boresch_correction = float(boresch_correction)
        except (TypeError, ValueError) as exc:
            raise ValueError("boresch_correction 必须是有限数值") from exc
        if not np.isfinite(boresch_correction):
            raise ValueError("boresch_correction 必须是有限数值")
        lambdas_coul = np.linspace(1.0, 0.0, n_lambda).tolist()
        lambdas_vdw = [1.0] * n_lambda
        res_coul = self.run_leg(
            "decharging",
            lambdas_coul,
            lambdas_vdw,
            n_steps_per_leg,
            resume=resume,
            boresch_params=boresch_params,
            potential_type=potential_type,
        )

        _untrusted_coul = _assert_or_warn_sampling_converged(
            {"total_delta_G": res_coul.get("delta_G"), "total_error": res_coul.get("error"),
             "converged": res_coul.get("converged")},
            context="traditional decharging",
            allow_untrusted=allow_untrusted_stage_results,
            log=self._log if hasattr(self, "_log") else print,
        )

        lambdas_coul = [0.0] * n_lambda
        lambdas_vdw = np.linspace(1.0, 0.0, n_lambda).tolist()
        res_vdw = self.run_leg(
            "vanishing",
            lambdas_coul,
            lambdas_vdw,
            n_steps_per_leg,
            resume=resume,
            boresch_params=boresch_params,
            potential_type=potential_type,
        )

        _untrusted_vdw = _assert_or_warn_sampling_converged(
            {"total_delta_G": res_vdw.get("delta_G"), "total_error": res_vdw.get("error"),
             "converged": res_vdw.get("converged")},
            context="traditional vanishing",
            allow_untrusted=allow_untrusted_stage_results,
            log=self._log if hasattr(self, "_log") else print,
        )

        dg_leg = res_coul["delta_G"] + res_vdw["delta_G"]
        err_leg = np.sqrt(res_coul["error"]**2 + res_vdw["error"]**2)
        dg_total = dg_leg + dg_attach + boresch_correction
        err_total = float(np.sqrt(err_leg**2 + err_attach**2))

        _untrusted = [r for r in (_untrusted_coul, _untrusted_vdw) if r]
        final = {
            # 放行过质量门的结果不许自称 converged —— 否则它和一次真正收敛的
            # 运行在产物里长得一模一样。
            "converged": not _untrusted,
            "stage_quality_failures": _untrusted,
            "allow_untrusted_stage_results": bool(allow_untrusted_stage_results),
            "stage_decharging": res_coul,
            "stage_vanishing": res_vdw,
            "delta_G_leg_kJ_mol": dg_leg,
            # 🔑 [0831issue P2] 字段名与内容确实不配对：`delta_G_leg_kJ_mol` **不含**
            # attachment，而这里是含 attachment 的 err_total。
            # **但值不能改成 err_leg**：`abfe_core.py` 的 schema 把
            # ("delta_G_total_kJ_mol", "error_leg_kJ_mol") 声明为**同一对**，
            # 下游（runabfe.py 两处 traditional 汇总）也确实是拿它配 delta_G_total 用的
            # ——那个组合在数值上是对的。按 issue 原建议改成 err_leg 会把 err_attach
            # 从 delta_G_total 的 ± 里悄悄丢掉，是引入新 bug 而不是修 bug。
            # 因此保留历史数值语义（= error_total_kJ_mol，配 delta_G_total），
            # 另外补一个名副其实的字段供需要"不含 attachment"那一半的消费者使用。
            "error_leg_kJ_mol": err_total,
            "error_leg_excluding_attachment_kJ_mol": float(err_leg),
            "error_leg_kJ_mol_pairs_with": "delta_G_total_kJ_mol",
            "error_total_kJ_mol": err_total,
            "boresch_correction_kJ_mol": boresch_correction,
            "boresch_attachment_delta_G_kJ_mol": dg_attach,
            "boresch_attachment_error_kJ_mol": err_attach,
            "boresch_attachment_result": attachment_result,
            "constraint_identity": constraint_identity_fingerprint(
                self.system, self.ligand_indices
            ),
            # ✅ dg_total = dg_leg + boresch_correction：本函数的 delta_G_total_kJ_mol
            # 恒已把传入的 boresch_correction 加总在内。调用方（如 runabfe.py 的
            # traditional 模式）若显式传 boresch_correction=0.0 并在外层单独扣减
            # Boresch，则本文件里的 boresch_correction_kJ_mol 会是 0，如实反映"未包含"；
            # 但只要调用方传入非零值，此标记即为 True，不应再对 delta_G_total_kJ_mol 二次扣减。
            "boresch_correction_already_included_in_total_delta_G": True,
            "delta_G_total_kJ_mol": dg_total,
            "delta_G_total_kcal_mol": dg_total / 4.184,
        }
        with open(os.path.join(self.output_dir, "final_results.json"), "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2)
        print(f"\n[OK] 传统腿完成 | ΔG_leg = {dg_total:.2f} ± {err_total:.2f} kJ/mol")
        return final
