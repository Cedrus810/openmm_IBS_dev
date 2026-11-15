"""A4 退化测试(研究稿 §8.1,施工文档 Milestone A4)。

1. offset gauge:V1(A_k ≡ 1)下改 U_off ⇒ 生成势整体平移一个常数,力逐点不变
   (因此采样分布恒等);
2. K=1:单态 + 冻结偏置 = 该态能量 + B(s) − U_off(逐构型恒等);按 exp(+β(B − U_off))
   重加权,偏置系综的平均值回到无偏 target(1D 网格积分,确定性)。

"B_k = B ⇒ V2 = V1" 需要 V2(conditional.py)实现后再加;"B=0 ⇒ 原 IBS" 在
test_bias_injection.py(test_b_zero_table_numerical_identity)。
全部只用 Reference 平台(cpu_only)。
"""

from __future__ import annotations

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_engine import IBSBiasForce
from ibs_opes.bias_injection import FrozenBiasTable, build_opes_bias_force, v1_coefficients

pytestmark = pytest.mark.cpu_only

N_PARTICLES = 4
TEMPERATURE_K = 300.0
KT = (unit.MOLAR_GAS_CONSTANT_R * TEMPERATURE_K * unit.kelvin).value_in_unit(unit.kilojoule_per_mole)


def _state_cv_force(k: int) -> openmm.CustomExternalForce:
    """第 k 个 λ 态的替身能量:粒子 0 沿 x 的双势阱(势垒随 k 变)+ y 方向谐振子。"""
    a = 1.0 + 0.5 * k
    force = openmm.CustomExternalForce(f"{a:.17g}*8*((x-1.0)^2-0.16)^2 + 0.5*(y-0.5)^2")
    force.addParticle(0, [])
    return force


def _s_cv_force() -> openmm.CustomExternalForce:
    force = openmm.CustomExternalForce("x")
    force.addParticle(0, [])
    return force


def _table() -> FrozenBiasTable:
    grid = np.linspace(0.1, 1.9, 91)
    values = 3.0 * np.sin(3.0 * grid) - 2.0 * grid
    return FrozenBiasTable(0.1, 1.9, tuple(float(v) for v in values), "a4-degenerate-v1")


def _context(n_states: int, *, table: FrozenBiasTable | None, offset: float = 0.0) -> openmm.Context:
    system = openmm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(1.0)
    if table is None:
        wrapper = IBSBiasForce(n_states, TEMPERATURE_K, prefix="abfe")
    else:
        wrapper = IBSBiasForce.with_residual_basis(
            n_states, TEMPERATURE_K, prefix="abfe",
            residual_basis_force=build_opes_bias_force(_s_cv_force(), table),
            residual_state_coefficients=v1_coefficients(n_states),
            residual_energy_offset_kj_mol=offset,
        )
    for k in range(n_states):
        wrapper.addCollectiveVariable(f"cv_{k}_int", _state_cv_force(k))
    wrapper.validate_wiring()
    system.addForce(wrapper.get_force())
    return openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))


def _energy_forces(context: openmm.Context, positions: np.ndarray) -> tuple[float, np.ndarray]:
    context.setPositions(positions * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
    )


def _positions_with_x(x: float) -> np.ndarray:
    positions = np.full((N_PARTICLES, 3), 0.5)
    positions[0, 0] = x
    positions[0, 1] = 0.55
    return positions


def _table_value(table: FrozenBiasTable, s: float) -> float:
    """独立复算 B(s):单独一个只含偏置 Force 的 Context(与生产同一 Continuous1DFunction)。"""
    system = openmm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(1.0)
    system.addForce(build_opes_bias_force(_s_cv_force(), table))
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    return _energy_forces(ctx, _positions_with_x(s))[0]


# ------------------------------------------------------------ 1. offset gauge


@pytest.mark.parametrize("n_states", [1, 3])
def test_offset_gauge_shifts_energy_by_constant_and_keeps_forces(n_states: int) -> None:
    table = _table()
    ctx0 = _context(n_states, table=table, offset=0.0)
    ctx1 = _context(n_states, table=table, offset=7.3)
    rng = np.random.default_rng(1114)
    for _ in range(8):
        positions = _positions_with_x(float(rng.uniform(0.3, 1.7)))
        positions[1:] += rng.uniform(-0.1, 0.1, size=(N_PARTICLES - 1, 3))
        e0, f0 = _energy_forces(ctx0, positions)
        e1, f1 = _energy_forces(ctx1, positions)
        # A_k ≡ 1:每个判别式同减 U_off ⇒ G 整体 −U_off;力不变
        assert e1 - e0 == pytest.approx(-7.3, abs=1e-9)
        assert np.max(np.abs(f1 - f0)) <= 1e-9


# ------------------------------------------------------------------ 2. K = 1


def test_k1_generator_is_state_energy_plus_bias() -> None:
    table = _table()
    ctx_unbiased = _context(1, table=None)
    ctx_biased = _context(1, table=table, offset=1.25)
    for x in np.linspace(0.2, 1.8, 17):
        positions = _positions_with_x(float(x))
        e_u, _ = _energy_forces(ctx_unbiased, positions)
        e_b, _ = _energy_forces(ctx_biased, positions)
        assert e_b - e_u == pytest.approx(_table_value(table, float(x)) - 1.25, abs=1e-9)


def test_k1_reweighting_recovers_unbiased_target() -> None:
    """1D 网格积分:偏置系综按 exp(+β(E_b − E_u)) 重加权 ⇒ ⟨x⟩、P(x<1) 回到无偏值。

    同时确认偏置确实改变了分布(否则这个检查没有区分力)。
    """
    table = _table()
    ctx_unbiased = _context(1, table=None)
    ctx_biased = _context(1, table=table, offset=1.25)
    xs = np.linspace(0.15, 1.85, 1701)
    e_u = np.array([_energy_forces(ctx_unbiased, _positions_with_x(float(x)))[0] for x in xs])
    e_b = np.array([_energy_forces(ctx_biased, _positions_with_x(float(x)))[0] for x in xs])

    def normalized(log_w: np.ndarray) -> np.ndarray:
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    p_target = normalized(-e_u / KT)
    p_biased = normalized(-e_b / KT)
    p_reweighted = normalized(np.log(p_biased) + (e_b - e_u) / KT)

    mean_target = float(np.sum(p_target * xs))
    mean_biased = float(np.sum(p_biased * xs))
    assert abs(mean_biased - mean_target) > 1e-2, "偏置没有改变分布,本检查失去区分力"
    assert float(np.sum(p_reweighted * xs)) == pytest.approx(mean_target, abs=1e-10)
    left = xs < 1.0
    assert float(np.sum(p_reweighted[left])) == pytest.approx(float(np.sum(p_target[left])), abs=1e-10)
