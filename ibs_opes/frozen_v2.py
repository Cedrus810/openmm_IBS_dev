"""stage2 的冻结生产段:取在线预热的最终 f_k、B_k,冻结后用固定 G^(2) 生产,并在生产段上精确估计。

施工文档 §2.4("freeze → 生产 → 联合估计")、未确认节第 12 条(converge-then-freeze)。

- 冻结:从预热的 learner.npz 读最终 f_k 与 B_k 表,写 `frozen_params.npz`(生产期间不再改);
- 生产:从预热末态(context.chk)接着跑;逐帧记 cv_k 与 s;每 chunk 写一次 checkpoint
  (prod.npz 原子替换 + context.chk),重跑同一条命令从下一个 chunk 继续;每 chunk 末帧核对
  OpenMM 的 G^(2) 与 numpy 复算(研究稿 §4.3 第 1 条);
- 估计:单一冻结生成势 ⇒ 权重 w_{n,k} ∝ exp(−u_k(x_n) + g(x_n)) 精确;F_k − F_0、5 块标准误、Kish ESS、
  各态 s < 阈值 的占比(按盆分解用)。丢弃前 discard_fraction 的帧作热化。

只依赖 `online_v2`(GeneratorParams / OnlineV2Learner)与 `online_v2_runner.push_params`,不改它们。
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

import numpy as np

import openmm
import openmm.unit as unit

from .online_v2 import GeneratorParams, OnlineV2Config, OnlineV2Learner, _lse
from .online_v2_runner import push_params, v2_energy


def freeze(learner_path: str, cfg: OnlineV2Config, out_path: str) -> GeneratorParams:
    """从预热 checkpoint 冻结最终参数,写 out_path(npz)。已存在则直接读(续跑时参数不变)。"""
    if os.path.exists(out_path):
        z = np.load(out_path)
        tv = [np.array(z[f"table_{k}"]) if f"table_{k}" in z.files else None for k in range(cfg.n_states)]
        return GeneratorParams(np.array(z["f"]), tv, cfg.s_min, cfg.s_max)
    learner = OnlineV2Learner.load(learner_path, cfg)
    p = learner.current_params()
    arrays = {"f": p.f, "n_warmup_batches": np.array(len(learner.batches))}
    for k, t in enumerate(p.table_values):
        if t is not None:
            arrays[f"table_{k}"] = np.asarray(t)
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out_path)
    return p


def _set_frozen(context: openmm.Context, force: openmm.CustomCVForce, params: GeneratorParams,
                cfg: OnlineV2Config) -> None:
    holder = OnlineV2Learner(cfg, params.f.copy(), [None if t is None else t.copy() for t in params.table_values])
    push_params(context, force, holder)


def run_frozen(
    context: openmm.Context,
    force: openmm.CustomCVForce,
    params: GeneratorParams,
    cfg: OnlineV2Config,
    *,
    n_frames: int,
    steps_per_frame: int,
    frames_per_chunk: int,
    force_group: int,
    out_dir: str,
    energy_check_tol_kj_mol: float = 1e-6,
    log: Callable[[str], None] = print,
) -> dict:
    """冻结生产。返回 {"cv": (N,K), "s": (N,)}(含续跑前已有的帧)。"""
    os.makedirs(out_dir, exist_ok=True)
    pp, cp = os.path.join(out_dir, "prod.npz"), os.path.join(out_dir, "prod_context.chk")
    k_n = cfg.n_states
    cv_all, s_all = np.empty((0, k_n)), np.empty(0)
    if os.path.exists(pp) and os.path.exists(cp):
        z = np.load(pp)
        cv_all, s_all = np.array(z["cv"]), np.array(z["s"])
        with open(cp, "rb") as fh:
            context.loadCheckpoint(fh.read())
        log(f"生产续跑:已有 {len(s_all)} 帧")
    _set_frozen(context, force, params, cfg)
    kt = OnlineV2Learner(cfg, params.f).kt
    while len(s_all) < n_frames:
        m = min(frames_per_chunk, n_frames - len(s_all))
        cv, s = np.empty((m, k_n)), np.empty(m)
        t0 = time.time()
        for i in range(m):
            context.getIntegrator().step(steps_per_frame)
            vals = force.getCollectiveVariableValues(context)
            cv[i], s[i] = vals[:k_n], vals[k_n]
        e_mm = v2_energy(context, force_group)
        e_np = float(params.reduced(cv[-1:], s[-1:], kt)[0] * kt)
        if abs(e_mm - e_np) > energy_check_tol_kj_mol:
            raise RuntimeError(f"生产帧 {len(s_all) + m}: OpenMM G^(2) {e_mm:.9f} ≠ numpy {e_np:.9f} kJ/mol")
        cv_all, s_all = np.concatenate([cv_all, cv]), np.concatenate([s_all, s])
        tmp = pp + ".tmp.npz"
        np.savez(tmp, cv=cv_all, s=s_all)
        os.replace(tmp, pp)
        with open(cp + ".tmp", "wb") as fh:
            fh.write(context.createCheckpoint())
        os.replace(cp + ".tmp", cp)
        log(f"生产 {len(s_all)}/{n_frames} 帧  {time.time() - t0:.1f}s  |ΔE|={abs(e_mm - e_np):.1e}  "
            f"s=[{s.min():.2f},{s.max():.2f}]")
    return {"cv": cv_all, "s": s_all}


def estimate(cv: np.ndarray, s: np.ndarray, params: GeneratorParams, temperature_k: float, *,
             discard_fraction: float = 0.1, n_blocks: int = 5, basin_threshold: Optional[float] = None) -> dict:
    """单一冻结生成势上的精确重加权估计。"""
    from .conditional import kt_kj_mol

    kt = kt_kj_mol(temperature_k)
    n0 = int(len(s) * discard_fraction)
    cv, s = np.asarray(cv)[n0:], np.asarray(s)[n0:]
    g = params.reduced(cv, s, kt)
    a = -cv / kt + g[:, None]

    def free(sl):
        z = a[sl]
        f = -kt * _lse(z, axis=0)
        return f - f[0]

    big_f = free(slice(None))
    n = len(s)
    blocks = np.array([free(slice(i * n // n_blocks, (i + 1) * n // n_blocks)) for i in range(n_blocks)])
    lw = a - _lse(a, axis=0)[None, :]
    w = np.exp(lw)
    out = {"n_frames_used": int(n), "F_kj_mol": big_f.tolist(),
           "F_block_se_kj_mol": (blocks.std(axis=0, ddof=1) / np.sqrt(n_blocks)).tolist(),
           "ess_k": (1.0 / np.sum(w * w, axis=0)).tolist()}
    if basin_threshold is not None:
        out["frac_below_threshold"] = (w * (s < basin_threshold)[:, None]).sum(axis=0).tolist()
        out["crossings"] = int(np.sum(np.abs(np.diff((s < basin_threshold).astype(int)))))
    return out


__all__ = ["estimate", "freeze", "run_frozen"]
