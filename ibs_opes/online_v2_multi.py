"""V2 的 (λ, CV) 双重混合:每个 λ 态内部再按候选 CV 做 PBMetaD 式的 LSE(试验,用户 2026-11-18"你先试试 toy")。

    G(x) = −kT ln Σ_k Σ_i (1/N) exp{−β[cv_k(x) + B_{k,i}(s_i(x)) − f_k]}

- N=1 时就是 `v2_force` 的 V2(数值恒等,有测试)。
- 学习:同一组全历史 MBAR 权重 w[n,k](每个 batch 是短冻结生成势),对每个 CV i 各做逐态加权 KDE →
  B_{k,i}(s_i) = well-tempered(p_k(s_i)) + C_{k,i},gauge ⟨e^{−βB_{k,i}}⟩_k = 1(每对 (k,i) 各自)。
  于是每个分量的有效自由能都是 F_k,i 上等权 ⇒ 态 k 的总权重仍 ∝ e^{−βF_k},f_k 的目标仍是 F_k、λ 占比不变。
  (这是 Claude 的推导与选择;PBMetaD 原版的沉积是 softmax 分摊高度的在线 MetaD,与此不同。)
- 与 PBMetaD(openmm-ES `docs/design_pbmetad.md` §2.1)同构的部分:CV 方向的 LSE、1/N 常数、力 = 责任 × 表导数。

独立模块:不改正在跑的 SERT 作业所 import 的 `online_v2.py` / `v2_force.py` / `online_v2_runner.py`。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

import openmm
import openmm.unit as unit

from .bias_injection import FrozenBiasTable
from .conditional import build_conditional_bias, kt_kj_mol
from .online_v2 import TMBAR_DAMPING, _lse, solve_mbar, table_values_at, target_log_weights
from .v2_force import CUSTOM_CV_MAX_VARIABLES, f_param_name


def s_name(i: int) -> str:
    return f"v2_s{i}"


def tab_name(k: int, i: int) -> str:
    return f"v2_B{k}_{i}"


def multi_energy_expression(n_states: int, n_cvs: int) -> str:
    comps = [(k, i) for k in range(n_states) for i in range(n_cvs)]
    names = [f"X{k}_{i}" for k, i in comps]

    def x(k: int, i: int) -> str:
        return f"cv_{k}_int + {tab_name(k, i)}({s_name(i)}) - {f_param_name(k)}"

    if len(comps) == 1:
        return f"{names[0]}; {names[0]} = {x(0, 0)}"
    ref = names[0]
    pivot = "0"
    for j in range(1, len(comps)):
        pivot = f"max({pivot}, L{j})"
    terms = ["exp(0 - M)"] + [f"exp(L{j} - M)" for j in range(1, len(comps))]
    parts = [f"{ref} - kt*(M + log(max(1e-300, {' + '.join(terms)})) - log({n_cvs}))", f"M = {pivot}"]
    parts += [f"L{j} = -beta*({names[j]} - {ref})" for j in range(1, len(comps))]
    parts += [f"{names[j]} = {x(*comps[j])}" for j in range(len(comps))]
    return "; ".join(parts)


def build_multi_force(cv_int_forces: Sequence[openmm.Force], f_k: Sequence[float], temperature_k: float,
                      s_forces: Sequence[openmm.Force], tables: Sequence[Sequence[FrozenBiasTable]],
                      force_group: int = 1) -> openmm.CustomCVForce:
    k_n, i_n = len(cv_int_forces), len(s_forces)
    if k_n < 1 or i_n < 1 or len(f_k) != k_n:
        raise ValueError("cv_int_forces / s_forces 至少各 1 个,f_k 与态数相同")
    if len(tables) != k_n or any(len(row) != i_n for row in tables):
        raise ValueError(f"tables 须为 {k_n}×{i_n}")
    if k_n + i_n > CUSTOM_CV_MAX_VARIABLES:
        raise ValueError(f"需要 {k_n + i_n} 个 CV,超过上限 {CUSTOM_CV_MAX_VARIABLES}")
    kt = kt_kj_mol(temperature_k)
    force = openmm.CustomCVForce(multi_energy_expression(k_n, i_n))
    force.addGlobalParameter("kt", kt)
    force.addGlobalParameter("beta", 1.0 / kt)
    for k in range(k_n):
        force.addGlobalParameter(f_param_name(k), float(f_k[k]))
    for k, cv in enumerate(cv_int_forces):
        force.addCollectiveVariable(f"cv_{k}_int", cv)
    for i, sf in enumerate(s_forces):
        force.addCollectiveVariable(s_name(i), sf)
    for k in range(k_n):
        for i in range(i_n):
            t = tables[k][i]
            force.addTabulatedFunction(tab_name(k, i), openmm.Continuous1DFunction(list(t.values), t.s_min, t.s_max))
    force.setForceGroup(int(force_group))
    return force


@dataclass
class MultiParams:
    f: np.ndarray                       # (K,)
    tables: list                        # K × N 个 np.ndarray
    ranges: list                        # N 个 (s_min, s_max)

    def reduced(self, cv: np.ndarray, s: np.ndarray, kt: float) -> np.ndarray:
        cv, s = np.asarray(cv, float), np.asarray(s, float)
        k_n, i_n = cv.shape[1], s.shape[1]
        x = np.empty((cv.shape[0], k_n, i_n))
        for k in range(k_n):
            for i in range(i_n):
                lo, hi = self.ranges[i]
                x[:, k, i] = cv[:, k] - self.f[k] + table_values_at(self.tables[k][i], lo, hi, s[:, i])
        flat = (-x / kt).reshape(x.shape[0], -1)
        return -_lse(flat, axis=1) + np.log(i_n)


@dataclass
class MultiConfig:
    n_states: int
    temperature_k: float
    ranges: list                        # N 个 (s_min, s_max)
    bandwidths: list                    # N 个
    n_points: int
    barrier_kj_mol: float
    damping: float = TMBAR_DAMPING
    learn_bias: bool = True
    min_frames_for_update: int = 200


@dataclass
class MultiLearner:
    cfg: MultiConfig
    f: np.ndarray
    tables: list = field(default_factory=list)
    batches: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.f = np.asarray(self.f, float)
        self.kt = kt_kj_mol(self.cfg.temperature_k)
        n_cv = len(self.cfg.ranges)
        if not self.tables:
            self.tables = [[np.zeros(self.cfg.n_points) for _ in range(n_cv)] for _ in range(self.cfg.n_states)]
        self._g = np.zeros((0, 0))
        self._f_b = None

    def params(self) -> MultiParams:
        return MultiParams(self.f.copy(), [[t.copy() for t in row] for row in self.tables], list(self.cfg.ranges))

    def add_batch(self, cv, s, params: MultiParams) -> None:
        self.batches.append({"cv": np.asarray(cv, float), "s": np.asarray(s, float), "params": params})

    def _stack(self):
        cv = np.concatenate([b["cv"] for b in self.batches])
        s = np.concatenate([b["s"] for b in self.batches])
        n_b = np.array([len(b["cv"]) for b in self.batches], float)
        n_old, b_old = self._g.shape
        g = np.empty((len(cv), len(self.batches)))
        g[:n_old, :b_old] = self._g
        if n_old < len(cv) and b_old > 0:
            g[n_old:, :b_old] = np.stack([b["params"].reduced(cv[n_old:], s[n_old:], self.kt)
                                          for b in self.batches[:b_old]], axis=1)
        for j in range(b_old, len(self.batches)):
            g[:, j] = self.batches[j]["params"].reduced(cv, s, self.kt)
        self._g = g
        return cv, s, n_b, g

    def update(self) -> dict:
        cv, s, n_b, g = self._stack()
        f_b = solve_mbar(g, n_b, f_init=self._f_b)
        self._f_b = f_b
        log_w, big_f = target_log_weights(cv / self.kt, g, n_b, f_b)
        f_hat = big_f * self.kt
        learning = len(cv) >= self.cfg.min_frames_for_update
        if learning:
            self.f = self.f + self.cfg.damping * (f_hat - self.f)
            self.f -= self.f[0]
            if self.cfg.learn_bias:
                for i, (lo, hi) in enumerate(self.cfg.ranges):
                    cb = build_conditional_bias(s[:, i], log_w, s_min=lo, s_max=hi, n_points=self.cfg.n_points,
                                                bandwidth=self.cfg.bandwidths[i], temperature_k=self.cfg.temperature_k,
                                                barrier_kj_mol=self.cfg.barrier_kj_mol)
                    for k in range(self.cfg.n_states):
                        self.tables[k][i] = cb.bias[:, k].copy()
        diag = {"n_frames": int(len(cv)), "learning": bool(learning), "F_hat": f_hat.tolist(), "f": self.f.tolist(),
                "ess_k": (1.0 / np.sum(np.exp(2 * log_w), axis=0)).tolist()}
        self.history.append(diag)
        return diag


def push(context: openmm.Context, force: openmm.CustomCVForce, learner: MultiLearner) -> None:
    for k, fk in enumerate(learner.f):
        context.setParameter(f_param_name(k), float(fk))
    names = [force.getTabulatedFunctionName(j) for j in range(force.getNumTabulatedFunctions())]
    for k, row in enumerate(learner.tables):
        for i, t in enumerate(row):
            lo, hi = learner.cfg.ranges[i]
            force.getTabulatedFunction(names.index(tab_name(k, i))).setFunctionParameters([float(v) for v in t], lo, hi)
    force.updateParametersInContext(context)


def sample(context, force, n_frames: int, steps: int, k_n: int, i_n: int):
    cv, s = np.empty((n_frames, k_n)), np.empty((n_frames, i_n))
    for j in range(n_frames):
        context.getIntegrator().step(steps)
        vals = force.getCollectiveVariableValues(context)
        cv[j], s[j] = vals[:k_n], vals[k_n:k_n + i_n]
    return cv, s


def run_online_multi(context, force, learner: MultiLearner, *, n_batches: int, frames_per_batch: int,
                     steps_per_frame: int, force_group: int, energy_check_tol_kj_mol: float = 1e-6,
                     log: Callable[[str], None] = print) -> MultiLearner:
    k_n, i_n = learner.cfg.n_states, len(learner.cfg.ranges)
    push(context, force, learner)
    while len(learner.batches) < n_batches:
        p = learner.params()
        t0 = time.time()
        cv, s = sample(context, force, frames_per_batch, steps_per_frame, k_n, i_n)
        e_mm = context.getState(getEnergy=True, groups={force_group}).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)
        e_np = float(p.reduced(cv[-1:], s[-1:], learner.kt)[0] * learner.kt)
        if abs(e_mm - e_np) > energy_check_tol_kj_mol:
            raise RuntimeError(f"batch {len(learner.batches)}: OpenMM {e_mm:.9f} ≠ numpy {e_np:.9f}")
        learner.add_batch(cv, s, p)
        d = learner.update()
        push(context, force, learner)
        log(f"batch {len(learner.batches)}/{n_batches} {time.time() - t0:.1f}s |ΔE|={abs(e_mm - e_np):.1e} "
            f"f={np.round(learner.f, 2).tolist()} ess={np.round(d['ess_k'], 0).tolist()}")
    return learner


__all__ = ["MultiConfig", "MultiLearner", "MultiParams", "build_multi_force", "multi_energy_expression", "push",
           "run_online_multi", "sample", "s_name", "tab_name"]
