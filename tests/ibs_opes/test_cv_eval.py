"""A5 测试:口袋水合数 CV(纯 OpenMM 表达式,benchmark 同款 quintic 乘积式)。

覆盖施工文档 §6.2 工程符合性 + Milestone A5 验收:

1. 表达式值 vs 标量参考实现(逐水 [1−Π(1−S)] 手算);
2. 端点分支:r ≤ r_on 饱和(含 r=0 无 NaN)、r ≥ r_off 零贡献、中点 t=0.5
   (r² 中点)的 q = 0.5;单对扫描的方向/单调/连续性;
2b. 与 openmm-ES `cv/reference.py` hydration 定义逐值对拍(A5,含 PBC);
3. 能量中心差分 == Context 力(全表达式梯度链:quintic/exp/log);
4. PBC 最小像一致性:跨界配置与直距配置同值;periodic 开关真实生效;
5. spec 校验 fail-closed;
6. 嵌套集成:水合 CV 进 build_opes_bias_force + 恒等表 ⇒ 偏置能量 == N
   (生产形态的真实嵌套:CCBF ⊂ CustomCVForce ⊂ CustomCVForce)。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_opes.bias_injection import FrozenBiasTable, build_opes_bias_force
from ibs_opes.cv_eval import (
    HydrationCVSpec,
    build_hydration_cv_force,
    evaluate_cv_energy,
    hydration_number_scalar,
)

N_PARTICLES = 7          # 0-2 水氧,3-6 "配体重原子"
WATERS = (0, 1, 2)
PARTNERS = (3, 4, 5, 6)


def _spec(periodic: bool = False) -> HydrationCVSpec:
    return HydrationCVSpec(
        name="nw_test",
        water_indices=WATERS,
        partner_indices=PARTNERS,
        periodic=periodic,
    )


def _far(positions: np.ndarray, idx: int) -> None:
    positions[idx] = [5.0 + 0.5 * idx, 0.0, 0.0]


def _config_all_far() -> np.ndarray:
    positions = np.zeros((N_PARTICLES, 3))
    for idx in range(N_PARTICLES):
        _far(positions, idx)
    return positions


def _forces_of(force_factory, positions: np.ndarray, box=None) -> tuple[float, np.ndarray]:
    """force_factory 是无参工厂:每次 System 构建都要全新 Force(OpenMM 所有权契约)。"""
    force = force_factory()
    system = openmm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(1.0)
    if box is not None:
        a, b, c = box
        system.setDefaultPeriodicBoxVectors(a, b, c)
    system.addForce(force)
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    return energy, forces


# ------------------------------------------------------------ 1/2. 值与分支


def test_value_matches_scalar_reference() -> None:
    spec = _spec()
    rng = np.random.default_rng(20261114)
    for _ in range(6):
        positions = rng.uniform(0.0, 2.0, size=(N_PARTICLES, 3))
        n_expr = evaluate_cv_energy(build_hydration_cv_force(spec), positions, n_particles=N_PARTICLES)
        n_ref = 0.0
        for w in WATERS:
            dists = [float(np.linalg.norm(positions[w] - positions[p])) for p in PARTNERS]
            n_ref += hydration_number_scalar(dists, spec.r_on_nm, spec.r_off_nm, spec.saturation_floor)
        assert n_expr == pytest.approx(n_ref, abs=1e-9), f"expr={n_expr}, ref={n_ref}"


def test_saturation_branch_no_nan() -> None:
    """水与全部重原子重合(r=0 ≤ r_on):该项饱和为 1,无 NaN。"""
    positions = _config_all_far()
    positions[0] = [0.0, 0.0, 0.0]
    for p in PARTNERS:
        positions[p] = [0.0, 0.0, 0.0]
    n = evaluate_cv_energy(build_hydration_cv_force(_spec()), positions, n_particles=N_PARTICLES)
    assert n == pytest.approx(1.0, abs=1e-10)


def test_far_branch_zero_contribution() -> None:
    """全部水都在 r_off 之外:S=0 ⇒ 每项 1−exp(0)=0,N=0。"""
    positions = _config_all_far()
    n = evaluate_cv_energy(build_hydration_cv_force(_spec()), positions, n_particles=N_PARTICLES)
    assert n == pytest.approx(0.0, abs=1e-12)


def test_midpoint_quintic_value() -> None:
    """单对 r² = (r_on² + r_off²)/2(t=0.5):q=0.5 ⇒ 1−Π = 0.5(解析已知)。"""
    spec = _spec()
    r_mid = math.sqrt(0.5 * (spec.r_on_nm**2 + spec.r_off_nm**2))
    positions = _config_all_far()
    positions[0] = [r_mid, 0.0, 0.0]
    positions[3] = [0.0, 0.0, 0.0]
    n = evaluate_cv_energy(build_hydration_cv_force(spec), positions, n_particles=N_PARTICLES)
    assert n == pytest.approx(0.5, abs=1e-10)


def test_single_pair_direction_and_continuity() -> None:
    """单对扫 r ∈ [0.30, 0.40]:N 从 1 单调降到 0、两端连续(无跳变)。

    2026-11-14 修复前的实现在 r_on、r_off 处各有一次 1→0 跳变且中段单调递增,
    本测试对它必然失败(t=0.5 的中点测试对方向翻转不敏感)。
    """
    spec = _spec()
    radii = np.linspace(0.30, 0.40, 201)        # 步长 5e-4 nm
    values = []
    for r in radii:
        positions = _config_all_far()
        positions[0] = [float(r), 0.0, 0.0]
        positions[3] = [0.0, 0.0, 0.0]
        values.append(evaluate_cv_energy(build_hydration_cv_force(spec), positions, n_particles=N_PARTICLES))
    values = np.asarray(values)
    assert values[radii <= spec.r_on_nm] == pytest.approx(1.0, abs=1e-10)
    assert values[radii >= spec.r_off_nm] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(values) <= 1e-12), "N(r) 必须单调不增"
    # 连续性:最大相邻步差受 |dN/dr| 上界约束(quintic 最大斜率 1.875/Δt,Δt/Δr ≤ 2r_off/(r_off²−r_on²))
    max_slope = 1.875 * 2.0 * spec.r_off_nm / (spec.r_off_nm**2 - spec.r_on_nm**2)
    assert np.max(np.abs(np.diff(values))) <= max_slope * (radii[1] - radii[0]) * 1.01


def _load_openmm_es_reference():
    """只读加载 openmm-ES 的 numpy 参考实现(单文件,不触发包 __init__);缺失则跳过。"""
    import importlib.util
    import os

    src = os.environ.get("OPENMM_ES_SRC", "/home/ruigengji/openmm-ES/src")
    path = os.path.join(src, "om_sampling", "cv", "reference.py")
    if not os.path.isfile(path):
        pytest.skip(f"openmm-ES reference.py 不可用: {path}")
    spec = importlib.util.spec_from_file_location("_openmm_es_cv_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("periodic", [False, True])
def test_matches_openmm_es_reference(periodic: bool) -> None:
    """A5 验收:与 openmm-ES `cv/reference.py` 的 hydration 定义逐值对拍。

    配置刻意让大量配对落在开关壳层 [r_on, r_off] 内(粒子挤在 0.7 nm 的立方里),
    periodic 情形再把一半粒子平移一个盒长检验最小像。
    """
    import types

    ref = _load_openmm_es_reference()
    spec = _spec(periodic=periodic)
    box_nm = 2.0
    box_np = np.diag([box_nm] * 3)
    box_q = tuple(unit.Quantity(list(row), unit.nanometer) for row in box_np)
    cv = types.SimpleNamespace(
        kind="hydration",
        name=spec.name,
        atoms=(WATERS, PARTNERS),
        parameters={"r_on": spec.r_on_nm, "r_off": spec.r_off_nm},
        pbc=periodic,
        period=0.0,          # 水合数是非周期 CV(reference.evaluate 末尾统一读取)
    )
    rng = np.random.default_rng(1114)
    n_in_shell = 0
    for _ in range(20):
        positions = rng.uniform(0.6, 1.3, size=(N_PARTICLES, 3))
        for w in WATERS:
            for p in PARTNERS:
                r = float(np.linalg.norm(positions[w] - positions[p]))
                n_in_shell += int(spec.r_on_nm < r < spec.r_off_nm)
        if periodic:
            positions[list(PARTNERS[:2])] += box_nm        # 跨像:最小像下距离不变
        n_ours = evaluate_cv_energy(
            build_hydration_cv_force(spec), positions, n_particles=N_PARTICLES,
            periodic_box_vectors=box_q if periodic else None,
        )
        n_ref = ref.evaluate([cv], positions, box_np, masses=None, use_pbc=periodic)[spec.name]
        assert n_ours == pytest.approx(n_ref, abs=1e-9), f"ours={n_ours}, openmm-ES={n_ref}"
    assert n_in_shell >= 10, f"壳层内配对太少({n_in_shell}),对拍没有覆盖开关区"


def test_fd_matches_forces_in_switching_shell() -> None:
    """配对贴近 r_on / r_off 两端与中段时,能量中心差分 == Context 力。"""
    spec = _spec()
    force_factory = lambda: build_hydration_cv_force(spec)
    positions = _config_all_far()
    positions[3] = [0.0, 0.0, 0.0]
    positions[4] = [0.0, 3.0, 0.0]
    positions[0] = [spec.r_on_nm + 0.003, 0.0, 0.0]                  # 近 r_on
    positions[1] = [0.0, 3.0 + spec.r_off_nm - 0.003, 0.0]           # 近 r_off(对 p4)
    positions[2] = [0.25, 0.2, 0.12]                                 # 对 p3 r≈0.342,壳中段
    energy, forces = _forces_of(force_factory, positions)
    assert 0.0 < energy < 3.0
    h = 1e-6
    for particle in (0, 1, 2, 3, 4):
        for axis in range(3):
            perturbed_p = positions.copy()
            perturbed_m = positions.copy()
            perturbed_p[particle, axis] += h
            perturbed_m[particle, axis] -= h
            fd = (_forces_of(force_factory, perturbed_p)[0] - _forces_of(force_factory, perturbed_m)[0]) / (2 * h)
            analytic = -forces[particle, axis]
            assert abs(fd - analytic) <= 1e-5 + 1e-5 * abs(analytic), (
                f"粒子 {particle} 轴 {axis}: FD={fd}, 力={analytic}"
            )


# --------------------------------------------------------------- 3. FD 力


def test_fd_matches_forces() -> None:
    force_factory = lambda: build_hydration_cv_force(_spec())
    rng = np.random.default_rng(20261114)
    positions = rng.uniform(0.0, 1.5, size=(N_PARTICLES, 3))
    energy, forces = _forces_of(force_factory, positions)
    h = 1e-5
    checked = 0
    for particle in range(N_PARTICLES):
        for axis in range(3):
            e_plus, e_minus = None, None
            for sign in (+1.0, -1.0):
                perturbed = positions.copy()
                perturbed[particle, axis] += sign * h
                ctx_energy, _ = _forces_of(force_factory, perturbed)
                if sign > 0:
                    e_plus = ctx_energy
                else:
                    e_minus = ctx_energy
            fd = (e_plus - e_minus) / (2.0 * h)
            analytic = -forces[particle, axis]
            assert abs(fd - analytic) <= 1e-4 + 1e-4 * abs(analytic), (
                f"粒子 {particle} 轴 {axis}: FD={fd}, 力={analytic}"
            )
            checked += 1
    assert checked == 21
    assert math.isfinite(energy)


# ---------------------------------------------------------------- 4. PBC


def test_pbc_minimum_image_consistency() -> None:
    """跨界对(d_min=0.2)与直距对同值;periodic=False 时跨界对归零(开关真实生效)。

    背景粒子全部盒内,两两最小像距离 ≥0.71 nm(手算核对),只有目标对
    (水 0 ↔ 重原子 3)随配置移动。
    """
    box = (
        unit.Quantity([2.0, 0.0, 0.0], unit.nanometer),
        unit.Quantity([0.0, 2.0, 0.0], unit.nanometer),
        unit.Quantity([0.0, 0.0, 2.0], unit.nanometer),
    )
    background = {
        1: (1.25, 0.25, 0.0),   # w1
        2: (0.25, 1.25, 0.0),   # w2
        4: (0.75, 0.75, 0.0),   # p4
        5: (1.25, 1.25, 0.0),   # p5
        6: (0.75, 1.75, 0.0),   # p6
    }

    def config(water0_xyz, partner3_xyz) -> np.ndarray:
        positions = np.zeros((N_PARTICLES, 3))
        for idx, xyz in background.items():
            positions[idx] = xyz
        positions[0] = water0_xyz
        positions[3] = partner3_xyz
        return positions

    # 跨界:水 (1.9,·,·) / 重原子 (0.1,·,·),最小像距离 0.2 ≤ r_on ⇒ 饱和
    wrapped_positions = config((1.9, 0.5, 0.5), (0.1, 0.5, 0.5))
    # 直距对照:水 (0.7,·,·) / 重原子 (0.9,·,·),直距 0.2
    direct_positions = config((0.7, 0.5, 0.5), (0.9, 0.5, 0.5))

    n_wrapped = evaluate_cv_energy(
        build_hydration_cv_force(_spec(periodic=True)), wrapped_positions,
        n_particles=N_PARTICLES, periodic_box_vectors=box,
    )
    n_direct = evaluate_cv_energy(
        build_hydration_cv_force(_spec(periodic=True)), direct_positions,
        n_particles=N_PARTICLES, periodic_box_vectors=box,
    )
    assert n_wrapped == pytest.approx(n_direct, abs=1e-10)
    assert n_wrapped == pytest.approx(1.0, abs=1e-9)

    n_nonperiodic = evaluate_cv_energy(
        build_hydration_cv_force(_spec(periodic=False)), wrapped_positions,
        n_particles=N_PARTICLES, periodic_box_vectors=box,
    )
    assert n_nonperiodic == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------ 5. spec 校验


def test_spec_validation_fail_closed() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        HydrationCVSpec(name="x", water_indices=(), partner_indices=PARTNERS)
    with pytest.raises(ValueError, match="重复"):
        HydrationCVSpec(name="x", water_indices=(0, 0, 1), partner_indices=PARTNERS)
    with pytest.raises(ValueError, match="不相交"):
        HydrationCVSpec(name="x", water_indices=(3, 1, 2), partner_indices=PARTNERS)
    with pytest.raises(ValueError, match="r_off > r_on"):
        HydrationCVSpec(name="x", water_indices=WATERS, partner_indices=PARTNERS, r_on_nm=0.4, r_off_nm=0.4)


# --------------------------------------------------------- 6. 嵌套集成


def test_nesting_with_identity_table() -> None:
    """水合 CV ⊂ 偏置 wrapper(恒等表)⇒ 偏置能量 == N,力 == −∇N。

    这是生产形态的真实嵌套:CCBF ⊂ CustomCVForce ⊂ CustomCVForce。
    """
    table = FrozenBiasTable(
        s_min=0.0,
        s_max=10.0,
        values=tuple(float(i) for i in np.linspace(0.0, 10.0, 201)),   # B(N) = N
        table_id="identity-test",
    )
    bias_factory = lambda: build_opes_bias_force(build_hydration_cv_force(_spec()), table)
    rng = np.random.default_rng(424242)
    positions = rng.uniform(0.0, 1.5, size=(N_PARTICLES, 3))
    energy, forces = _forces_of(bias_factory, positions)
    n_alone = evaluate_cv_energy(build_hydration_cv_force(_spec()), positions, n_particles=N_PARTICLES)
    assert energy == pytest.approx(n_alone, abs=1e-9)
    h = 1e-5
    for particle in (0, 3):
        e_plus, e_minus = None, None
        for sign in (+1.0, -1.0):
            perturbed = positions.copy()
            perturbed[particle, 0] += sign * h
            e_p, _ = _forces_of(bias_factory, perturbed)
            if sign > 0:
                e_plus = e_p
            else:
                e_minus = e_p
        fd = (e_plus - e_minus) / (2.0 * h)
        assert abs(fd - (-forces[particle, 0])) <= 1e-4 + 1e-4 * abs(fd)
