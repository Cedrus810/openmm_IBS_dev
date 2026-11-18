"""online_v2 / online_v2_runner:在线 V2 预热的组件与端到端打通(Reference 平台,短程)。

1. numpy 表求值(自然三次样条)== OpenMM Continuous1DFunction;
2. MBAR 自洽解在两个解析生成势上给出已知自由能差(5σ 内);
3. toy 体系端到端:几个 batch 后 B_k 表与 f_k 真被写进 Context,每个 batch 的 OpenMM G^(2) == numpy 复算;
4. 续跑:中断后同一条调用从下一个 batch 继续,结果与一次跑完逐位相同(同种子、同平台)。
"""

from __future__ import annotations

import numpy as np
import pytest

import openmm
import openmm.unit as unit

from ibs_opes.online_v2 import OnlineV2Config, OnlineV2Learner, solve_mbar, table_values_at
from ibs_opes.online_v2_runner import run_online
from ibs_opes.toy_v2 import S_MAX, S_MIN, build_toy

pytestmark = pytest.mark.cpu_only

T = 300.0


def test_numpy_spline_matches_openmm_table() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(size=41) * 5.0
    lo, hi = -0.5, 2.5
    system = openmm.System()
    system.addParticle(1.0)
    cv = openmm.CustomExternalForce("x")
    cv.addParticle(0, [])
    f = openmm.CustomCVForce("tab(s)")
    f.addCollectiveVariable("s", cv)
    f.addTabulatedFunction("tab", openmm.Continuous1DFunction(list(values), lo, hi))
    system.addForce(f)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    xs = rng.uniform(lo, hi, size=50)
    e_mm = []
    for x in xs:
        ctx.setPositions([[x, 0.0, 0.0]] * unit.nanometer)
        e_mm.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    assert np.max(np.abs(np.array(e_mm) - table_values_at(values, lo, hi, xs))) < 1e-9
    with pytest.raises(ValueError, match="超出表范围"):
        table_values_at(values, lo, hi, np.array([3.0]))


def test_mbar_two_gaussian_generators() -> None:
    """g_a = x²/2,g_b = (x−1)²/2 + c ⇒ 约化自由能差 f_b − f_a = c(配分函数的高斯部分相同)。"""
    rng = np.random.default_rng(9)
    c = 1.7
    xa, xb = rng.normal(0.0, 1.0, 20000), rng.normal(1.0, 1.0, 20000)
    x = np.concatenate([xa, xb])
    g = np.stack([0.5 * x * x, 0.5 * (x - 1.0) ** 2 + c], axis=1)
    f = solve_mbar(g, np.array([20000.0, 20000.0]))
    # 两分布重叠良好,统计误差 ~ 1/sqrt(N) 量级;5σ 用 σ ≈ sqrt(2·(e^{1}−1)/N)(高斯重叠的方差估计,偏保守)
    sigma = np.sqrt(2.0 * (np.e - 1.0) / 20000.0)
    assert abs(f[1] - f[0] - c) < 5 * sigma


def _cfg() -> OnlineV2Config:
    return OnlineV2Config(n_states=3, temperature_k=T, s_min=S_MIN, s_max=S_MAX, n_points=241,
                          bandwidth=0.05, barrier_kj_mol=15.0, min_frames_for_update=40)


def _run(n_batches: int, ckpt_dir=None):
    ctx, force, grp = build_toy(3, h=12.0, tau=4.0, temperature_k=T, seed=3)
    learner = OnlineV2Learner(_cfg(), np.zeros(3), [np.zeros(241) for _ in range(3)])
    learner = run_online(ctx, force, learner, n_batches=n_batches, frames_per_batch=40, steps_per_frame=50,
                         force_group=grp, checkpoint_dir=ckpt_dir, energy_check_tol_kj_mol=1e-6,
                         log=lambda m: None)
    return ctx, force, learner


def test_end_to_end_tables_and_f_reach_context() -> None:
    ctx, force, learner = _run(3)
    assert len(learner.batches) == 3 and len(learner.history) == 3
    # 第 1 个 batch 后累计 40 帧 ≥ min_frames_for_update ⇒ 表已非零,且写进了 Context
    assert any(np.max(np.abs(t)) > 0 for t in learner.table_values)
    names = [force.getTabulatedFunctionName(i) for i in range(force.getNumTabulatedFunctions())]
    vals, lo, hi = force.getTabulatedFunction(names.index("v2_B1")).getFunctionParameters()
    assert np.allclose(np.array(vals), learner.table_values[1])
    for k in range(3):
        assert ctx.getParameter(f"v2_f_{k}") == pytest.approx(learner.f[k])
    # batch 2、3 的生成势已带非零表:run_online 内部逐 batch 的能量核对(≤1e-6)已通过,否则会抛错


def test_resume_is_bitwise_identical(tmp_path) -> None:
    _, _, full = _run(3)
    d = str(tmp_path / "ck")
    _run(2, ckpt_dir=d)
    _, _, resumed = _run(3, ckpt_dir=d)
    assert len(resumed.batches) == 3
    for a, b in zip(full.batches, resumed.batches):
        assert np.array_equal(a["cv"], b["cv"]) and np.array_equal(a["s"], b["s"])
    assert np.array_equal(full.f, resumed.f)


def test_incremental_g_cache_equals_full_recompute() -> None:
    """增量缓存的 g_b(x_n) 与全量重算逐位相同(batch 只追加、参数不可变)。"""
    _, _, learner = _run(3)
    cv = np.concatenate([b["cv"] for b in learner.batches])
    s = np.concatenate([b["s"] for b in learner.batches])
    full = np.stack([b["params"].reduced(cv, s, learner.kt) for b in learner.batches], axis=1)
    assert learner._g.shape == full.shape and np.array_equal(learner._g, full)
