"""frozen_v2:预热 → 冻结 → 生产(Reference 平台,短程)。

1. freeze 写出的参数 == 预热最终参数;重复调用直接读文件(续跑时不变);
2. 生产期间 Context 里的 f_k 与表不变,且等于冻结参数;每 chunk 能量核对(run_frozen 内部,≤1e-6);
3. 生产续跑:中断后同一调用继续,与一次跑完逐位相同;
4. estimate 的形状与 F_0 = 0。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from ibs_opes.frozen_v2 import estimate, freeze, run_frozen
from ibs_opes.online_v2 import OnlineV2Config, OnlineV2Learner
from ibs_opes.online_v2_runner import run_online
from ibs_opes.toy_v2 import S_MAX, S_MIN, build_toy

pytestmark = pytest.mark.cpu_only
T = 300.0


def _cfg() -> OnlineV2Config:
    return OnlineV2Config(n_states=3, temperature_k=T, s_min=S_MIN, s_max=S_MAX, n_points=241,
                          bandwidth=0.05, barrier_kj_mol=15.0, min_frames_for_update=40)


@pytest.fixture(scope="module")
def warm(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("warm"))
    ctx, force, grp = build_toy(3, h=12.0, tau=4.0, temperature_k=T, seed=7)
    learner = OnlineV2Learner(_cfg(), np.zeros(3), [np.zeros(241) for _ in range(3)])
    learner = run_online(ctx, force, learner, n_batches=3, frames_per_batch=40, steps_per_frame=50,
                         force_group=grp, checkpoint_dir=os.path.join(d, "ckpt"), log=lambda m: None)
    return d, learner


def _fresh_from_warmup(d):
    ctx, force, grp = build_toy(3, h=12.0, tau=4.0, temperature_k=T, seed=99)
    with open(os.path.join(d, "ckpt", "context.chk"), "rb") as fh:
        ctx.loadCheckpoint(fh.read())
    return ctx, force, grp


def test_freeze_matches_learner_and_is_stable(warm, tmp_path) -> None:
    d, learner = warm
    out = str(tmp_path / "frozen.npz")
    p1 = freeze(os.path.join(d, "ckpt", "learner.npz"), _cfg(), out)
    assert np.array_equal(p1.f, learner.f)
    for a, b in zip(p1.table_values, learner.table_values):
        assert np.array_equal(a, b)
    p2 = freeze("不存在的路径.npz", _cfg(), out)          # 已有冻结文件 ⇒ 直接读,不再碰 learner
    assert np.array_equal(p2.f, p1.f)


def test_production_keeps_params_fixed(warm, tmp_path) -> None:
    d, _ = warm
    p = freeze(os.path.join(d, "ckpt", "learner.npz"), _cfg(), str(tmp_path / "frozen.npz"))
    ctx, force, grp = _fresh_from_warmup(d)
    res = run_frozen(ctx, force, p, _cfg(), n_frames=120, steps_per_frame=50, frames_per_chunk=40,
                     force_group=grp, out_dir=str(tmp_path / "prod"), log=lambda m: None)
    assert res["cv"].shape == (120, 3)
    for k in range(3):
        assert ctx.getParameter(f"v2_f_{k}") == pytest.approx(p.f[k])
    names = [force.getTabulatedFunctionName(i) for i in range(force.getNumTabulatedFunctions())]
    vals, _, _ = force.getTabulatedFunction(names.index("v2_B2")).getFunctionParameters()
    assert np.allclose(np.array(vals), p.table_values[2])
    est = estimate(res["cv"], res["s"], p, T, basin_threshold=1.0)
    assert len(est["F_kj_mol"]) == 3 and est["F_kj_mol"][0] == 0.0 and est["n_frames_used"] == 108


def test_production_resume_bitwise(warm, tmp_path) -> None:
    d, _ = warm
    p = freeze(os.path.join(d, "ckpt", "learner.npz"), _cfg(), str(tmp_path / "frozen.npz"))
    ctx, force, grp = _fresh_from_warmup(d)
    full = run_frozen(ctx, force, p, _cfg(), n_frames=120, steps_per_frame=50, frames_per_chunk=40,
                      force_group=grp, out_dir=str(tmp_path / "full"), log=lambda m: None)
    ctx, force, grp = _fresh_from_warmup(d)
    run_frozen(ctx, force, p, _cfg(), n_frames=80, steps_per_frame=50, frames_per_chunk=40,
               force_group=grp, out_dir=str(tmp_path / "part"), log=lambda m: None)
    ctx, force, grp = _fresh_from_warmup(d)
    resumed = run_frozen(ctx, force, p, _cfg(), n_frames=120, steps_per_frame=50, frames_per_chunk=40,
                         force_group=grp, out_dir=str(tmp_path / "part"), log=lambda m: None)
    assert np.array_equal(full["cv"], resumed["cv"]) and np.array_equal(full["s"], resumed["s"])
