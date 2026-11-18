"""v2_force:V2 生成势(B_k 在 LSE 内)的回归测试,只用 Reference 平台。

1. 全部表为 None ⇒ 与主线无偏 IBSBiasForce 能量、力一致;
2. 全部态同一张表 B ⇒ 与主线 V1(with_residual_basis,A_k≡1,offset 0)一致;
3. 各态不同表 ⇒ 能量 == numpy 的 −kT ln Σ exp(−β(cv_k + B_k(s) − f_k))(cv_k、B_k(s) 各自独立求值),
   力 == 能量中心差分;
4. K=1;CV 预算超限报错。
"""

from __future__ import annotations

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_engine import IBSBiasForce
from ibs_opes.bias_injection import FrozenBiasTable, build_opes_bias_force, v1_coefficients
from ibs_opes.v2_force import build_v2_force

pytestmark = pytest.mark.cpu_only

N_PARTICLES = 4
T = 300.0
KT = (unit.MOLAR_GAS_CONSTANT_R * T * unit.kelvin).value_in_unit(unit.kilojoule_per_mole)
F_K = [0.3, -0.5, 1.1]


def _state_cv_force(k: int) -> openmm.CustomExternalForce:
    cx, cy = 0.2 + 0.15 * k, 0.3 + 0.10 * k
    force = openmm.CustomExternalForce(f"0.5*(x-({cx:.17g}))^2 + 0.5*(y-({cy:.17g}))^2")
    force.addParticle(k, [])
    return force


def _s_cv_force() -> openmm.CustomExternalForce:
    force = openmm.CustomExternalForce("x")
    force.addParticle(0, [])
    return force


def _table(a: float, b: float, tag: str) -> FrozenBiasTable:
    grid = np.linspace(0.1, 1.9, 81)
    return FrozenBiasTable(0.1, 1.9, tuple(float(v) for v in a * np.sin(2.5 * grid) + b * grid), tag)


def _context(force: openmm.Force) -> openmm.Context:
    system = openmm.System()
    for _ in range(N_PARTICLES):
        system.addParticle(1.0)
    system.addForce(force)
    return openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))


def _ef(ctx: openmm.Context, pos: np.ndarray) -> tuple[float, np.ndarray]:
    ctx.setPositions(pos * unit.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def _positions(rng) -> np.ndarray:
    pos = np.zeros((N_PARTICLES, 3))
    pos[0, 0] = rng.uniform(0.3, 1.7)
    pos[0, 1:] = rng.uniform(0.2, 0.8, size=2)
    pos[1:] = rng.uniform(0.2, 0.8, size=(N_PARTICLES - 1, 3))
    return pos


def _mainline(n: int, residual_kwargs=None) -> openmm.Force:
    if residual_kwargs is None:
        w = IBSBiasForce(n, T, prefix="abfe")
    else:
        w = IBSBiasForce.with_residual_basis(n, T, prefix="abfe", **residual_kwargs)
    for k in range(n):
        w.addCollectiveVariable(f"cv_{k}_int", _state_cv_force(k))
    w.validate_wiring()
    f = w.get_force()
    for i in range(f.getNumGlobalParameters()):
        name = f.getGlobalParameterName(i)
        if name.startswith("abfe_f_"):
            f.setGlobalParameterDefaultValue(i, F_K[int(name.rsplit("_", 1)[1])])
    return f


def _assert_same(ctx_a, ctx_b, n_conf: int = 8) -> None:
    rng = np.random.default_rng(1117)
    for _ in range(n_conf):
        pos = _positions(rng)
        ea, fa = _ef(ctx_a, pos)
        eb, fb = _ef(ctx_b, pos)
        assert ea == pytest.approx(eb, abs=1e-9)
        assert np.max(np.abs(fa - fb)) <= 1e-9


def test_no_tables_equals_mainline_unbiased_ibs() -> None:
    v2 = build_v2_force([_state_cv_force(k) for k in range(3)], F_K, T)
    _assert_same(_context(v2), _context(_mainline(3)))


def test_identical_tables_equal_mainline_v1() -> None:
    b = _table(4.0, 1.5, "same")
    v2 = build_v2_force([_state_cv_force(k) for k in range(3)], F_K, T, s_force=_s_cv_force(), tables=[b, b, b])
    v1 = _mainline(3, {"residual_basis_force": build_opes_bias_force(_s_cv_force(), b),
                        "residual_state_coefficients": v1_coefficients(3),
                        "residual_energy_offset_kj_mol": 0.0})
    _assert_same(_context(v2), _context(v1))


def test_distinct_tables_energy_and_forces() -> None:
    tables = [_table(4.0, 1.5, "k0"), None, _table(-3.0, 0.5, "k2")]
    factory = lambda: build_v2_force([_state_cv_force(k) for k in range(3)], F_K, T,  # noqa: E731
                                     s_force=_s_cv_force(), tables=tables)
    ctx = _context(factory())
    cv_ctx = [_context(_state_cv_force(k)) for k in range(3)]
    b_ctx = {k: _context(build_opes_bias_force(_s_cv_force(), t)) for k, t in enumerate(tables) if t is not None}
    rng = np.random.default_rng(42)
    for _ in range(6):
        pos = _positions(rng)
        e, f = _ef(ctx, pos)
        x = np.array([_ef(cv_ctx[k], pos)[0] + (_ef(b_ctx[k], pos)[0] if k in b_ctx else 0.0) - F_K[k]
                      for k in range(3)])
        m = np.max(-x / KT)
        e_ref = -KT * (m + np.log(np.sum(np.exp(-x / KT - m))))
        assert e == pytest.approx(e_ref, abs=1e-9)
        h = 1e-5
        for particle, axis in ((0, 0), (0, 1), (1, 0), (2, 1)):
            pp, pm = pos.copy(), pos.copy()
            pp[particle, axis] += h
            pm[particle, axis] -= h
            fd = (_ef(ctx, pp)[0] - _ef(ctx, pm)[0]) / (2 * h)
            assert abs(fd + f[particle, axis]) <= 1e-5 + 1e-5 * abs(fd)


def test_single_state_and_budget() -> None:
    b = _table(2.0, 0.0, "k1")
    v2 = build_v2_force([_state_cv_force(0)], [0.7], T, s_force=_s_cv_force(), tables=[b])
    ctx, cv0, bb = _context(v2), _context(_state_cv_force(0)), _context(build_opes_bias_force(_s_cv_force(), b))
    pos = _positions(np.random.default_rng(3))
    assert _ef(ctx, pos)[0] == pytest.approx(_ef(cv0, pos)[0] + _ef(bb, pos)[0] - 0.7, abs=1e-9)
    with pytest.raises(ValueError, match="超过上限"):
        build_v2_force([_state_cv_force(0) for _ in range(32)], [0.0] * 32, T,
                       s_force=_s_cv_force(), tables=[b] * 32)
    with pytest.raises(ValueError, match="s_force"):
        build_v2_force([_state_cv_force(0)], [0.0], T, tables=[b])
