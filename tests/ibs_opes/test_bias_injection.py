"""A1 回归测试:OPES 偏置经 with_residual_basis 注入 Group-1 的正确性。

覆盖施工文档 Milestone A1/A4 的验收口径:

1. None 路径字节恒等:不传残差参数时,IBSBiasForce 与直接构造逐字节一致
   (XML 串相等、无 s_residual/exp025_residual_basis 痕迹)。本分支对
   ibs_engine.py 零改动,此测试钉住"挂接不污染无偏路径"这一事实;
2. V1 表达式形态:A_k≡1、offset=0 时每个判别式恰好获得
   ``+ abfe_s_residual*(1)*(exp025_residual_basis - (0))``;
   A_k=0 的态按主线约定整个省略残差项(V2 对角系数的地基);
3. B≡0 表数值恒等:能量与力与无偏路径一致(≤1e-12);
4. B≠0 表能量平移精确:E_res − E_leg == 独立求值的 B_table(s(x));
   且总能量中心差分与 Context 力一致(Richardson 量级容差);
5. CV 预算 fail-closed:omit 形态下 n_states+1 > 32 拒绝构造;
6. 系数校验 fail-closed:长度/非有限值/单边给参全部拒绝;
7. V1WindowBiasCoordinator 工厂契约:缺失/重复/未知窗口/乱序全部拒绝。

全部测试只需 OpenMM Reference 平台(cpu_only)。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_engine import IBSBiasForce
from ibs_opes.bias_injection import (
    FrozenBiasTable,
    OPES_BIAS_CV_NAME,
    OPES_BIAS_TAB_NAME,
    V1WindowBiasCoordinator,
    build_opes_bias_force,
    v1_coefficients,
    window_key,
)

pytestmark = pytest.mark.cpu_only

N_PARTICLES = 4
RNG_SEED = 20261114


# ---------------------------------------------------------------- toy helpers


def _state_cv_force(k: int) -> openmm.CustomExternalForce:
    """第 k 个 λ 态的替身 CV:粒子 k 的二维谐振子(逐态可分辨)。"""
    cx, cy = 0.2 + 0.15 * k, 0.3 + 0.10 * k
    force = openmm.CustomExternalForce(f"0.5*(x-({cx:.17g}))^2 + 0.5*(y-({cy:.17g}))^2")
    force.addParticle(k, [])
    return force


def _s_cv_force() -> openmm.CustomExternalForce:
    """偏置自变量 s(x) 的替身 CV:粒子 0 的 x 坐标(单位 nm)。"""
    force = openmm.CustomExternalForce("x")
    force.addParticle(0, [])
    return force


def _dummy_residual_force() -> openmm.CustomExternalForce:
    """构造期占位残差 Force(不做 Context,只测构造校验)。"""
    force = openmm.CustomExternalForce("x")
    force.addParticle(0, [])
    return force


def _random_positions(rng: np.random.Generator) -> np.ndarray:
    """粒子 0 的 x 落在表范围内部(避开 Continuous1DFunction 范围外 abort)。"""
    positions = np.zeros((N_PARTICLES, 3))
    positions[0, 0] = rng.uniform(0.3, 1.7)
    positions[0, 1:] = rng.uniform(0.2, 0.8, size=2)
    positions[1:, :] = rng.uniform(0.2, 0.8, size=(N_PARTICLES - 1, 3))
    return positions


def _build_context(
    n_states: int,
    residual_kwargs_factory: "callable | None",
    positions: np.ndarray,
) -> tuple[openmm.Context, IBSBiasForce]:
    """最小 Group-1 系统:仅 IBSBiasForce + 替身 CV,Reference 平台。

    ``residual_kwargs_factory`` 是无参工厂,**每次调用返回全新的残差参数字典**
    (内含全新构建的 bias Force)。原因:OpenMM ``addCollectiveVariable`` 会收走
    传入 Force 的所有权(thisown→False),一个对象只能注册进一个父 CustomCVForce;
    生产契约是逐窗 force_factory() 造新对象,测试必须遵守同一契约。
    """
    system = openmm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(1.0)
    if residual_kwargs_factory is None:
        wrapper = IBSBiasForce(n_states, 300.0, prefix="abfe")
    else:
        wrapper = IBSBiasForce.with_residual_basis(
            n_states, 300.0, prefix="abfe", **residual_kwargs_factory()
        )
    for k in range(n_states):
        wrapper.addCollectiveVariable(f"cv_{k}_int", _state_cv_force(k))
    wrapper.validate_wiring()
    system.addForce(wrapper.get_force())
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions * unit.nanometer)
    return context, wrapper


def _energy(context: openmm.Context) -> float:
    state = context.getState(getEnergy=True)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _forces(context: openmm.Context) -> np.ndarray:
    state = context.getState(getForces=True)
    return state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)


def _sample_table(s_min: float = 0.1, s_max: float = 1.9, n_points: int = 81) -> FrozenBiasTable:
    """解析已知的非零表:B(s) = 4 sin(2.5 s) + 1.5 s(kJ/mol)。"""
    grid = np.linspace(s_min, s_max, n_points)
    values = 4.0 * np.sin(2.5 * grid) + 1.5 * grid
    return FrozenBiasTable(
        s_min=s_min,
        s_max=s_max,
        values=tuple(float(v) for v in values),
        table_id="analytic-sine-test-v1",
    )


def _zero_table(n_points: int = 65) -> FrozenBiasTable:
    return FrozenBiasTable(
        s_min=0.1,
        s_max=1.9,
        values=tuple(0.0 for _ in range(n_points)),
        table_id="zero-test-v1",
    )


def _v1_residual_kwargs_factory(table: FrozenBiasTable) -> "callable":
    """V1 残差参数工厂:每次调用返回全新 bias Force 的参数字典(见 _build_context)。"""

    def factory() -> dict:
        return {
            "residual_basis_force": build_opes_bias_force(_s_cv_force(), table),
            "residual_state_coefficients": v1_coefficients(3),
            "residual_energy_offset_kj_mol": 0.0,
        }

    return factory


# ------------------------------------------------------------ 1. None 路径恒等


def test_none_path_byte_identical_to_direct_construction() -> None:
    """不传残差参数时,with_residual_basis(None) 与直接构造逐字节一致。"""
    legacy = IBSBiasForce(3, 300.0, prefix="abfe")
    disabled = IBSBiasForce.with_residual_basis(
        3, 300.0, prefix="abfe", residual_basis_force=None
    )
    xml_legacy = openmm.XmlSerializer.serialize(legacy.force)
    xml_disabled = openmm.XmlSerializer.serialize(disabled.force)
    assert xml_legacy == xml_disabled
    assert "exp025_residual_basis" not in xml_legacy
    assert "s_residual" not in xml_legacy
    # omit 形态:表达式里没有任何 cv_k_rest 占位(IBS_BIAS_OMIT_ZERO_REST_CVS=True)。
    assert "cv_0_rest" not in xml_legacy


def test_none_path_energy_matches_direct_construction() -> None:
    rng = np.random.default_rng(RNG_SEED)
    positions = _random_positions(rng)
    context_a, _ = _build_context(3, None, positions)
    context_b, _ = _build_context(3, lambda: {"residual_basis_force": None}, positions)
    assert _energy(context_a) == _energy(context_b)


# --------------------------------------------------------- 2. V1 表达式形态


def test_v1_expression_and_globals() -> None:
    """A_k≡1、offset=0:每个判别式恰好获得同一残差增量,全局参数齐备。"""
    wrapper = IBSBiasForce.with_residual_basis(
        3,
        300.0,
        prefix="abfe",
        residual_basis_force=_dummy_residual_force(),
        residual_state_coefficients=v1_coefficients(3),
        residual_energy_offset_kj_mol=0.0,
    )
    xml = openmm.XmlSerializer.serialize(wrapper.force)
    for k in range(3):
        expected_term = (
            f"(cv_{k}_int + abfe_s_residual*(1)*(exp025_residual_basis - (0)) - abfe_f_{k})"
        )
        assert expected_term in xml, f"state {k} 的判别式增量不匹配"
    assert wrapper.force.getGlobalParameterName(0) == "kt"
    param_names = {wrapper.force.getGlobalParameterName(i) for i in range(wrapper.force.getNumGlobalParameters())}
    assert "abfe_s_residual" in param_names
    assert wrapper.force.getGlobalParameterDefaultValue(
        next(i for i in range(wrapper.force.getNumGlobalParameters()) if wrapper.force.getGlobalParameterName(i) == "abfe_s_residual")
    ) == 1.0
    assert wrapper.residual_enabled is True
    np.testing.assert_allclose(wrapper.get_sampling_state_coefficients(), [1.0, 1.0, 1.0])


def test_zero_coefficient_state_omits_residual_term() -> None:
    """A_k=0 的态(如物理端点)按主线约定整个省略残差项 —— V2 对角系数的地基。"""
    wrapper = IBSBiasForce.with_residual_basis(
        3,
        300.0,
        prefix="abfe",
        residual_basis_force=_dummy_residual_force(),
        residual_state_coefficients=[1.0, 0.0, 1.0],
        residual_energy_offset_kj_mol=0.0,
    )
    xml = openmm.XmlSerializer.serialize(wrapper.force)
    assert "(cv_1_int - abfe_f_1)" in xml
    assert "abfe_s_residual*(0)" not in xml


# ----------------------------------------------------- 3/4. B 表数值行为


def test_b_zero_table_numerical_identity() -> None:
    """B≡0:能量与力与无偏路径一致(≤1e-12)。"""
    rng = np.random.default_rng(RNG_SEED)
    kwargs_factory = _v1_residual_kwargs_factory(_zero_table())
    for _ in range(3):
        positions = _random_positions(rng)
        ctx_leg, _ = _build_context(3, None, positions)
        ctx_res, _ = _build_context(3, kwargs_factory, positions)
        assert abs(_energy(ctx_leg) - _energy(ctx_res)) <= 1e-12
        f_leg, f_res = _forces(ctx_leg), _forces(ctx_res)
        assert float(np.max(np.abs(f_leg - f_res))) <= 1e-12


def test_b_table_energy_shift_is_exact() -> None:
    """E_res − E_leg == 独立求值的 B_table(s(x))(同一张表的样条插值)。"""
    rng = np.random.default_rng(RNG_SEED)
    table = _sample_table()
    kwargs_factory = _v1_residual_kwargs_factory(table)
    # 独立偏置 Context:同一 positions 下其能量就是 B_table(s(x))。
    bias_system = openmm.System()
    for _ in range(N_PARTICLES):
        bias_system.addParticle(1.0)
    bias_system.addForce(build_opes_bias_force(_s_cv_force(), table))
    bias_ctx = openmm.Context(bias_system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))

    for _ in range(4):
        positions = _random_positions(rng)
        ctx_leg, _ = _build_context(3, None, positions)
        ctx_res, _ = _build_context(3, kwargs_factory, positions)
        bias_ctx.setPositions(positions * unit.nanometer)
        e_shift = _energy(ctx_res) - _energy(ctx_leg)
        e_bias = _energy(bias_ctx)
        assert abs(e_shift - e_bias) <= 1e-8, f"平移不精确: {e_shift} vs {e_bias}"


def test_b_table_forces_match_central_finite_difference() -> None:
    """总能量中心差分 == Context 力(样条 + 嵌套 CV 的力链路自洽)。"""
    rng = np.random.default_rng(RNG_SEED)
    kwargs_factory = _v1_residual_kwargs_factory(_sample_table())
    positions = _random_positions(rng)
    ctx_res, _ = _build_context(3, kwargs_factory, positions)
    forces = _forces(ctx_res)
    h = 1e-5  # nm
    for particle in (0, 1):
        for axis in (0, 1):
            e_plus = e_minus = None
            for sign in (+1.0, -1.0):
                perturbed = positions.copy()
                perturbed[particle, axis] += sign * h
                ctx_p, _ = _build_context(3, kwargs_factory, perturbed)
                if sign > 0:
                    e_plus = _energy(ctx_p)
                else:
                    e_minus = _energy(ctx_p)
            fd = (e_plus - e_minus) / (2.0 * h)
            analytic = -forces[particle, axis]
            assert abs(fd - analytic) <= 1e-4, (
                f"粒子 {particle} 轴 {axis}: FD={fd}, 力={analytic}"
            )


# ------------------------------------------------------ 5/6. 构造期 fail-closed


def test_cv_budget_fail_closed() -> None:
    """omit 形态:n_states+1 > 32 拒绝构造;31 恰好放行(31*1+1=32)。"""
    with pytest.raises(ValueError, match="32"):
        IBSBiasForce.with_residual_basis(
            32, 300.0, prefix="abfe",
            residual_basis_force=_dummy_residual_force(),
            residual_state_coefficients=v1_coefficients(32),
            residual_energy_offset_kj_mol=0.0,
        )
    wrapper = IBSBiasForce.with_residual_basis(
        31, 300.0, prefix="abfe",
        residual_basis_force=_dummy_residual_force(),
        residual_state_coefficients=v1_coefficients(31),
        residual_energy_offset_kj_mol=0.0,
    )
    assert wrapper.residual_enabled is True


def test_coefficient_validation_fail_closed() -> None:
    dummy = _dummy_residual_force()
    with pytest.raises(ValueError, match="exactly n_states"):
        IBSBiasForce.with_residual_basis(
            3, 300.0, prefix="abfe",
            residual_basis_force=dummy,
            residual_state_coefficients=[1.0, 1.0],
        )
    with pytest.raises(ValueError, match="finite"):
        IBSBiasForce.with_residual_basis(
            3, 300.0, prefix="abfe",
            residual_basis_force=dummy,
            residual_state_coefficients=[1.0, math.nan, 1.0],
        )
    with pytest.raises(ValueError, match="both or neither"):
        IBSBiasForce.with_residual_basis(
            3, 300.0, prefix="abfe",
            residual_basis_force=None,
            residual_state_coefficients=[1.0, 1.0, 1.0],
        )
    with pytest.raises(ValueError, match="both or neither"):
        IBSBiasForce.with_residual_basis(
            3, 300.0, prefix="abfe",
            residual_basis_force=None,
            residual_energy_offset_kj_mol=1.0,
        )


# ------------------------------------------------------ 7. 协调器工厂契约


def _coordinator_tables() -> dict:
    key = window_key([0.0, 0.2], [0.4, 0.6])
    return {key: _sample_table(n_points=33)}


def test_coordinator_happy_path_and_guards() -> None:
    builder_calls = []

    def cv_builder() -> openmm.CustomExternalForce:
        builder_calls.append(1)
        return _s_cv_force()

    tables = _coordinator_tables()
    coord = V1WindowBiasCoordinator(tables, cv_builder)

    with pytest.raises(RuntimeError, match="coefficients_factory"):
        coord.force_factory()  # 乱序:力工厂先于系数工厂

    coefficients = coord.coefficients_factory([0.0, 0.2], [0.4, 0.6])
    assert coefficients == [1.0, 1.0]
    force = coord.force_factory()
    assert isinstance(force, openmm.CustomCVForce)
    assert force.getEnergyFunction() == f"{OPES_BIAS_TAB_NAME}({OPES_BIAS_CV_NAME})"
    assert len(builder_calls) == 1

    with pytest.raises(RuntimeError, match="严格成对"):
        coord.force_factory()  # 重复消费


def test_coordinator_rejects_unknown_window() -> None:
    coord = V1WindowBiasCoordinator(_coordinator_tables(), _s_cv_force)
    with pytest.raises(KeyError, match="未登记的窗口"):
        coord.coefficients_factory([9.9], [1.1])


def test_coordinator_stale_pending_is_overwritten_not_masking() -> None:
    """主线在两次工厂调用之间报错后,下一个窗口照常构建,且拿到的是**新**窗口的表。

    [2026-11-14] 旧行为是对第二次 coefficients_factory() 抛 RuntimeError,会盖住
    主线的原始错误;现在给 RuntimeWarning 并覆盖暂存表。
    """
    table_a = _sample_table(n_points=33)
    table_b = _zero_table(n_points=17)
    key_a = window_key([0.0, 0.2], [0.4, 0.6])
    key_b = window_key([0.2, 0.4], [0.6, 0.8])
    coord = V1WindowBiasCoordinator({key_a: table_a, key_b: table_b}, _s_cv_force)
    coord.coefficients_factory([0.0, 0.2], [0.4, 0.6])     # 窗口 a:随后主线报错,force_factory 未被调用
    with pytest.warns(RuntimeWarning, match="未被 force_factory"):
        coord.coefficients_factory([0.2, 0.4], [0.6, 0.8])
    force = coord.force_factory()
    tab = force.getTabulatedFunction(0)
    values, _s_min, _s_max = tab.getFunctionParameters()
    assert tuple(values) == table_b.values                  # 是 b 的表,不是 a 的
    with pytest.raises(RuntimeError, match="严格成对"):
        coord.force_factory()                               # 重复消费仍然拒绝


def test_window_key_quantized_like_mainline() -> None:
    """窗口键按 8 位小数量化(主线 LAMBDA_DECIMALS 同口径):1/3 的不同浮点尾数是同一窗口。"""
    from ibs_opes.snapshot_registry import canonical_window_key

    third = 1.0 / 3.0
    assert window_key([third, 0.5], [-0.0]) == window_key([0.33333333, 0.5], [0.0])
    assert window_key([third], [1.0]) == canonical_window_key([third], [1.0])
    stored_key = canonical_window_key([third, 2.0 / 3.0], [1.0, 1.0])   # 注册表持久化口径
    coord = V1WindowBiasCoordinator({stored_key: _sample_table(n_points=33)}, _s_cv_force)
    assert coord.coefficients_factory([third, 2.0 / 3.0], [1.0, 1.0]) == [1.0, 1.0]  # 主线原始浮点能查到
    assert isinstance(coord.force_factory(), openmm.CustomCVForce)


def test_window_key_rejects_empty() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        window_key([], [0.4])


# ------------------------------------------------------------ 8. 表校验


def test_frozen_bias_table_validation() -> None:
    with pytest.raises(ValueError, match="s_max > s_min"):
        FrozenBiasTable(s_min=1.0, s_max=1.0, values=(0.0, 0.0), table_id="x")
    with pytest.raises(ValueError, match="至少 2 个格点"):
        FrozenBiasTable(s_min=0.0, s_max=1.0, values=(0.0,), table_id="x")
    with pytest.raises(ValueError, match="有限实数"):
        FrozenBiasTable(s_min=0.0, s_max=1.0, values=(0.0, math.inf), table_id="x")
    with pytest.raises(ValueError, match="fail-closed"):
        FrozenBiasTable(s_min=0.0, s_max=1.0, values=(0.0, 0.0), table_id="x", protocol_version=99)
    table = _sample_table(n_points=33)
    assert table.n_points == 33
    assert not table.is_identically_zero
    assert _zero_table().is_identically_zero
