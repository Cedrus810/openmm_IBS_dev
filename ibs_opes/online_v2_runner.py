"""在线 V2 预热的 OpenMM 驱动(与体系无关):跑 batch → 记录逐帧 cv_k 与 s → 学习器更新 → 写回 Context。

约定:Context 里的 V2 力由 `v2_force.build_v2_force` 构建,学 B_k 时**每个态都要带表**(初始全 0 表),
否则表达式里没有表项、之后无法写入。CV 注册顺序 = cv_0_int … cv_{K−1}_int, v2_s。

每个 batch 结束时核对:OpenMM 在该 batch 最后一帧的 V2 力能量 == numpy 复算的 G^(2)(同一组参数)。
这是"帧在产生时的生成势下可精确复算"的直接检查(研究稿 §4.3 第 1 条),不一致就抛错停下。

续跑:checkpoint_dir 下有 learner.npz + context.chk 时,重跑同一条命令从下一个 batch 继续。
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

import numpy as np

import openmm
import openmm.unit as unit

from .online_v2 import GeneratorParams, OnlineV2Config, OnlineV2Learner
from .v2_force import f_param_name


def push_params(context: openmm.Context, force: openmm.CustomCVForce, learner: OnlineV2Learner) -> None:
    for k, fk in enumerate(learner.f):
        context.setParameter(f_param_name(k), float(fk))
    if any(t is not None for t in learner.table_values):
        names = [force.getTabulatedFunctionName(i) for i in range(force.getNumTabulatedFunctions())]
        for k, t in enumerate(learner.table_values):
            if t is None:
                continue
            i = names.index(f"v2_B{k}")
            force.getTabulatedFunction(i).setFunctionParameters(
                [float(v) for v in t], learner.cfg.s_min, learner.cfg.s_max)
        force.updateParametersInContext(context)


def v2_energy(context: openmm.Context, group: int) -> float:
    st = context.getState(getEnergy=True, groups={group})
    return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def run_online(
    context: openmm.Context,
    force: openmm.CustomCVForce,
    learner: OnlineV2Learner,
    *,
    n_batches: int,
    frames_per_batch: int,
    steps_per_frame: int,
    force_group: int,
    checkpoint_dir: Optional[str] = None,
    energy_check_tol_kj_mol: float = 1e-6,
    log: Callable[[str], None] = print,
) -> OnlineV2Learner:
    """在线预热主循环。energy_check_tol:Reference/CPU 双精度下实测 ≲1e-9;mixed 精度 GPU 需按实测放宽。"""
    k_states = learner.cfg.n_states
    lp = os.path.join(checkpoint_dir, "learner.npz") if checkpoint_dir else None
    cp = os.path.join(checkpoint_dir, "context.chk") if checkpoint_dir else None
    if lp and os.path.exists(lp) and os.path.exists(cp):
        learner = OnlineV2Learner.load(lp, learner.cfg)
        with open(cp, "rb") as fh:
            context.loadCheckpoint(fh.read())
        log(f"续跑:已有 {len(learner.batches)} 个 batch")
    push_params(context, force, learner)
    while len(learner.batches) < n_batches:
        params = learner.current_params()
        cv = np.empty((frames_per_batch, k_states))
        s = np.empty(frames_per_batch)
        t0 = time.time()
        for i in range(frames_per_batch):
            context.getIntegrator().step(steps_per_frame)
            vals = force.getCollectiveVariableValues(context)
            cv[i] = vals[:k_states]
            s[i] = vals[k_states] if len(vals) > k_states else 0.0
        if not (np.all(np.isfinite(cv)) and np.all(np.isfinite(s))):
            raise RuntimeError(f"batch {len(learner.batches)}: CV 出现非有限值")
        e_mm = v2_energy(context, force_group)
        e_np = float(params.reduced(cv[-1:], s[-1:], learner.kt)[0] * learner.kt)
        if abs(e_mm - e_np) > energy_check_tol_kj_mol:
            raise RuntimeError(f"batch {len(learner.batches)}: OpenMM G^(2) {e_mm:.9f} ≠ numpy {e_np:.9f} kJ/mol")
        learner.add_batch(cv, s, params)
        diag = learner.update()
        push_params(context, force, learner)
        log(f"batch {len(learner.batches)}/{n_batches}  {time.time() - t0:.1f}s  |ΔE|={abs(e_mm - e_np):.1e}  "
            f"f={np.round(learner.f, 3).tolist()}  s=[{s.min():.2f},{s.max():.2f}]  ess={np.round(diag['ess_k'], 0).tolist()}")
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            learner.save(lp)
            tmp = cp + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(context.createCheckpoint())
            os.replace(tmp, cp)
    return learner


__all__ = ["push_params", "run_online", "v2_energy"]
