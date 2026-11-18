"""online_v2_multi:(λ, CV) 双重混合的力与学习器(Reference 平台,短程)。

1. N=1 时与 v2_force 的 V2 能量、力数值恒等;
2. N=2:能量 == numpy 的 −kT ln Σ_{k,i}(1/N)exp(−β(cv_k + B_{k,i}(s_i) − f_k))(MultiParams.reduced),
   力 == 能量中心差分;
3. 二维 toy 上几个 batch:每 batch OpenMM 能量与 numpy 复算一致(run_online_multi 内部核对)、表写进 Context。
"""

from __future__ import annotations

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_opes.bias_injection import FrozenBiasTable
from ibs_opes.online_v2_multi import (MultiConfig, MultiLearner, MultiParams, build_multi_force,
                                      run_online_multi, tab_name)
from ibs_opes.toy_v2_hidden import HI, LO, build
from ibs_opes.v2_force import build_v2_force

pytestmark = pytest.mark.cpu_only
T = 300.0
KT = (unit.MOLAR_GAS_CONSTANT_R * T * unit.kelvin).value_in_unit(unit.kilojoule_per_mole)
F_K = [0.0, 0.8, -0.4]


def _cv(k):
    f = openmm.CustomExternalForce(f"0.5*(x-{0.4 + 0.2 * k})^2 + 0.7*(y-{0.6 + 0.1 * k})^2")
    f.addParticle(0, [])
    return f


def _s(c):
    f = openmm.CustomExternalForce(c)
    f.addParticle(0, [])
    return f


def _tab(a, b, tag):
    g = np.linspace(LO, HI, 121)
    return FrozenBiasTable(LO, HI, tuple(float(v) for v in a * np.sin(2.0 * g) + b * g), tag)


def _ctx(force):
    s = openmm.System()
    s.addParticle(1.0)
    s.addForce(force)
    return openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))


def _ef(ctx, pos):
    ctx.setPositions([pos] * unit.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)[0])


def test_single_cv_equals_v2_force() -> None:
    tabs = [_tab(3.0, 1.0, "a"), _tab(-2.0, 0.5, "b"), _tab(1.0, -1.0, "c")]
    m = build_multi_force([_cv(k) for k in range(3)], F_K, T, [_s("x")], [[t] for t in tabs])
    v = build_v2_force([_cv(k) for k in range(3)], F_K, T, s_force=_s("x"), tables=tabs)
    cm, cvv = _ctx(m), _ctx(v)
    rng = np.random.default_rng(1)
    for _ in range(6):
        pos = [rng.uniform(0.0, 2.0), rng.uniform(0.0, 2.0), 0.3]
        em, fm = _ef(cm, pos)
        ev, fv = _ef(cvv, pos)
        assert em == pytest.approx(ev, abs=1e-9) and np.max(np.abs(np.array(fm) - np.array(fv))) <= 1e-9


def test_two_cvs_energy_and_forces() -> None:
    tabs = [[_tab(3.0, 1.0, f"{k}x"), _tab(-2.0 + k, 0.5, f"{k}y")] for k in range(3)]
    force = build_multi_force([_cv(k) for k in range(3)], F_K, T, [_s("x"), _s("y")], tabs)
    ctx = _ctx(force)
    params = MultiParams(np.array(F_K), [[np.array(t.values) for t in row] for row in tabs], [(LO, HI), (LO, HI)])
    rng = np.random.default_rng(2)
    for _ in range(5):
        pos = np.array([rng.uniform(0.0, 2.0), rng.uniform(0.0, 2.0), 0.3])
        e, f = _ef(ctx, pos)
        cvv = np.array([[_ef(_ctx(_cv(k)), pos)[0] for k in range(3)]])
        assert e == pytest.approx(float(params.reduced(cvv, pos[None, :2], KT)[0] * KT), abs=1e-9)
        h = 1e-5
        for ax in (0, 1):
            pp, pm = pos.copy(), pos.copy()
            pp[ax] += h
            pm[ax] -= h
            fd = (_ef(ctx, pp)[0] - _ef(ctx, pm)[0]) / (2 * h)
            assert abs(fd + f[ax]) <= 1e-5 + 1e-5 * abs(fd)


def test_toy2d_short_online_run() -> None:
    ctx, force, grp = build(3, 12.0, 4.0, 12.0, 3.0, T, ["x", "y"], platform="Reference", seed=4)
    cfg = MultiConfig(n_states=3, temperature_k=T, ranges=[(LO, HI), (LO, HI)], bandwidths=[0.05, 0.05],
                      n_points=241, barrier_kj_mol=15.0, min_frames_for_update=40)
    learner = run_online_multi(ctx, force, MultiLearner(cfg, np.zeros(3)), n_batches=3, frames_per_batch=40,
                               steps_per_frame=50, force_group=grp, log=lambda m: None)
    assert len(learner.batches) == 3
    assert any(np.max(np.abs(t)) > 0 for row in learner.tables for t in row)
    names = [force.getTabulatedFunctionName(j) for j in range(force.getNumTabulatedFunctions())]
    vals, _, _ = force.getTabulatedFunction(names.index(tab_name(2, 1))).getFunctionParameters()
    assert np.allclose(np.array(vals), learner.tables[2][1])
