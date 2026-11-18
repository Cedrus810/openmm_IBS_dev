"""V2 在线预热学习器:f_k 与 B_k(s) 同时在线学,收敛后冻结生产(施工文档未确认节第 12 条,用户"可以试试")。

结构照主线 IBS 的在线 f_k 更新(`ibs_engine.py` `update_weights`:minibatch 进持久历史 → 全历史 TMBAR
绝对候选 → 阻尼 0.10 移动,论文 eq.15),推广到 V2:

  - 每个 batch 内 f_k、B_k 不变 ⇒ 每个 batch 是一个短的**冻结**生成势 g_b(x) = β G^(2)_b(x);
    帧在其产生时的生成势下可精确复算(B_k 表按 OpenMM Continuous1DFunction 的自然三次样条求值);
  - 每次更新对全部历史 batch 解 MBAR(生成势自由能 f̂_b 自洽)→ 物理态权重
        log w_{n,k} ∝ −u_k(x_n) − ln Σ_b N_b exp(f̂_b − g_b(x_n))   (研究稿 §4.1)
  - F̂_k 由同一组权重得到;f_k ← f_k + η(F̂_k − f_k),η = 0.10(主线 IBS_TMBAR_UPDATE_DAMPING 同值);
  - 同一组权重 → `conditional.build_conditional_bias` → 新 B_k(gauge ⟨e^{−βB_k}⟩_k = 1 ⇒ f_k 目标仍是 F_k)。

单位:能量 kJ/mol;u = β·E。cv[n, k] = 第 k 态的 cv_k_int(kJ/mol,不含 −f_k),s[n] = CV 值。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline

from .bias_injection import FrozenBiasTable
from .conditional import build_conditional_bias, kt_kj_mol

TMBAR_DAMPING = 0.10   # 与主线 IBS_TMBAR_UPDATE_DAMPING 同值


def _lse(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


# ------------------------------------------------------------ 表求值(与 OpenMM 一致)


def table_values_at(values: np.ndarray, s_min: float, s_max: float, s: np.ndarray) -> np.ndarray:
    """OpenMM Continuous1DFunction(非周期)= 均匀节点上的自然三次样条。范围外报错,不外推。"""
    s = np.asarray(s, dtype=np.float64)
    if np.any(s < s_min) or np.any(s > s_max):
        raise ValueError(f"s 超出表范围 [{s_min}, {s_max}]: min {s.min()}, max {s.max()}")
    grid = np.linspace(s_min, s_max, len(values))
    return CubicSpline(grid, np.asarray(values, dtype=np.float64), bc_type="natural")(s)


@dataclass
class GeneratorParams:
    """一个 batch 的生成势参数(冻结期间不变)。tables[k] 为 None ⇒ 该态无偏置。"""

    f: np.ndarray                                   # (K,) kJ/mol
    table_values: list                              # K 项:np.ndarray 或 None
    s_min: float
    s_max: float

    def reduced(self, cv: np.ndarray, s: np.ndarray, kt: float) -> np.ndarray:
        """g(x_n) = β G^(2)(x_n) = −ln Σ_k exp(−β(cv_k + B_k(s) − f_k))。"""
        x = np.asarray(cv, dtype=np.float64) - self.f[None, :]
        for k, tv in enumerate(self.table_values):
            if tv is not None:
                x[:, k] += table_values_at(tv, self.s_min, self.s_max, s)
        return -_lse(-x / kt, axis=1)


# ------------------------------------------------------------------ MBAR


def solve_mbar(g_nb: np.ndarray, n_b: np.ndarray, tol: float = 1e-10, max_iter: int = 20000,
               f_init: Optional[np.ndarray] = None) -> np.ndarray:
    """生成势的约化自由能 f̂_b(f̂_0 = 0),自洽迭代 f_b = −ln Σ_n exp(−g_b(x_n)) / Σ_a N_a exp(f_a − g_a(x_n))。

    tol 是 f̂ 的最大变化量(无量纲);迭代到不再变化为止,不设质量门。
    """
    g = np.asarray(g_nb, dtype=np.float64)
    n_b = np.asarray(n_b, dtype=np.float64)
    log_n = np.log(n_b)
    f = np.zeros(g.shape[1])
    if f_init is not None:                      # 热启动:上一次的解(新 batch 补 0 之外的近邻值)
        f[:len(f_init)] = f_init
        if len(f_init) < len(f):
            f[len(f_init):] = f_init[-1]
    for _ in range(max_iter):
        log_denom = _lse(log_n[None, :] + f[None, :] - g, axis=1)          # (N,)
        f_new = -_lse(-g - log_denom[:, None], axis=0)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            return f_new
        f = f_new
    raise RuntimeError(f"MBAR 自洽迭代 {max_iter} 次未收敛(最后变化 {np.max(np.abs(f_new - f)):.3e})")


def target_log_weights(u: np.ndarray, g_nb: np.ndarray, n_b: np.ndarray, f_b: np.ndarray):
    """物理态 k 的帧权重(对 n 归一)与约化自由能 F̂_k/kT(F̂_0 = 0)。"""
    log_denom = _lse(np.log(n_b)[None, :] + f_b[None, :] - g_nb, axis=1)
    a = -np.asarray(u) - log_denom[:, None]
    lse_k = _lse(a, axis=0)
    log_w = a - lse_k[None, :]
    big_f = -lse_k
    return log_w, big_f - big_f[0]


# -------------------------------------------------------------- 学习器


@dataclass
class OnlineV2Config:
    n_states: int
    temperature_k: float
    s_min: float
    s_max: float
    n_points: int
    bandwidth: float
    barrier_kj_mol: float
    damping: float = TMBAR_DAMPING
    learn_bias: bool = True          # False ⇒ 只学 f_k(纯 IBS 在线,对照用)
    # 累计帧少于此数时 f_k 与 B_k 都保持初值(2026-11-17 SERT 冒烟:10 帧时 ESS 3–20,阻尼更新已把 f_k 推走
    # 1.25 kJ/mol)。只推迟学习起点,不拦运行。
    min_frames_for_update: int = 200


@dataclass
class OnlineV2Learner:
    cfg: OnlineV2Config
    f: np.ndarray
    table_values: list = field(default_factory=list)
    batches: list = field(default_factory=list)       # 每项:{"cv": (N,K), "s": (N,), "params": GeneratorParams}
    history: list = field(default_factory=list)       # 每次 update 的诊断

    def __post_init__(self) -> None:
        self.f = np.asarray(self.f, dtype=np.float64)
        self._g = np.zeros((0, 0))      # 增量缓存:g_b(x_n),(帧, batch);batch 只追加、参数不可变 ⇒ 老元素不变
        self._f_b = None
        if not self.table_values:
            self.table_values = [None] * self.cfg.n_states
        self.kt = kt_kj_mol(self.cfg.temperature_k)

    def current_params(self) -> GeneratorParams:
        return GeneratorParams(self.f.copy(), [None if t is None else np.array(t) for t in self.table_values],
                               self.cfg.s_min, self.cfg.s_max)

    def current_tables(self) -> list:
        return [None if t is None else FrozenBiasTable(self.cfg.s_min, self.cfg.s_max, tuple(float(v) for v in t),
                                                       f"online-v2/b{len(self.batches)}/state{k}")
                for k, t in enumerate(self.table_values)]

    def add_batch(self, cv: np.ndarray, s: np.ndarray, params: GeneratorParams) -> None:
        cv = np.asarray(cv, dtype=np.float64)
        s = np.asarray(s, dtype=np.float64)
        if cv.ndim != 2 or cv.shape[1] != self.cfg.n_states or s.shape != (cv.shape[0],):
            raise ValueError(f"batch 形状不符: cv {cv.shape}, s {s.shape}")
        self.batches.append({"cv": cv, "s": s, "params": params})

    def _stack(self):
        cv = np.concatenate([b["cv"] for b in self.batches])
        s = np.concatenate([b["s"] for b in self.batches])
        n_b = np.array([len(b["s"]) for b in self.batches], dtype=np.float64)
        n_old, b_old = self._g.shape
        g = np.empty((len(s), len(self.batches)))
        g[:n_old, :b_old] = self._g
        if n_old < len(s) and b_old > 0:          # 新帧 × 老生成势
            g[n_old:, :b_old] = np.stack([b["params"].reduced(cv[n_old:], s[n_old:], self.kt)
                                          for b in self.batches[:b_old]], axis=1)
        for j in range(b_old, len(self.batches)):  # 全部帧 × 新生成势
            g[:, j] = self.batches[j]["params"].reduced(cv, s, self.kt)
        self._g = g
        return cv, s, n_b, g

    def estimate(self):
        """全历史 MBAR:逐态权重、F̂_k(kJ/mol)、各 batch 生成势自由能。"""
        cv, s, n_b, g_nb = self._stack()
        f_b = solve_mbar(g_nb, n_b, f_init=self._f_b)
        self._f_b = f_b
        log_w, big_f = target_log_weights(cv / self.kt, g_nb, n_b, f_b)
        return {"cv": cv, "s": s, "log_w": log_w, "F": big_f * self.kt, "f_b": f_b}

    def update(self) -> dict:
        est = self.estimate()
        f_old = self.f.copy()
        n_frames = len(est["s"])
        learning = n_frames >= self.cfg.min_frames_for_update
        if learning:
            self.f = self.f + self.cfg.damping * (est["F"] - self.f)
            self.f -= self.f[0]
        diag = {"n_batches": len(self.batches), "n_frames": int(n_frames), "learning": bool(learning),
                "f_old": f_old.tolist(), "F_hat": est["F"].tolist(), "f_new": self.f.tolist(),
                "ess_k": (1.0 / np.sum(np.exp(2 * est["log_w"]), axis=0)).tolist()}
        if self.cfg.learn_bias and learning:
            cb = build_conditional_bias(est["s"], est["log_w"], s_min=self.cfg.s_min, s_max=self.cfg.s_max,
                                        n_points=self.cfg.n_points, bandwidth=self.cfg.bandwidth,
                                        temperature_k=self.cfg.temperature_k,
                                        barrier_kj_mol=self.cfg.barrier_kj_mol)
            self.table_values = [cb.bias[:, k].copy() for k in range(self.cfg.n_states)]
            diag["gauge"] = cb.gauge.tolist()
        self.history.append(diag)
        return diag

    # ------------------------------------------------------------ 续跑
    def save(self, path: str) -> None:
        """原子写:npz(全部 batch 数据 + 参数)+ 同名 json(诊断)。"""
        arrays = {"f": self.f, "n_batches": np.array(len(self.batches))}
        for k, t in enumerate(self.table_values):
            if t is not None:
                arrays[f"table_{k}"] = np.asarray(t)
        for i, b in enumerate(self.batches):
            arrays[f"b{i}_cv"], arrays[f"b{i}_s"], arrays[f"b{i}_f"] = b["cv"], b["s"], b["params"].f
            for k, t in enumerate(b["params"].table_values):
                if t is not None:
                    arrays[f"b{i}_table_{k}"] = np.asarray(t)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        with open(path + ".json.tmp", "w") as fh:
            json.dump({"history": self.history}, fh)
        os.replace(path + ".json.tmp", path + ".json")

    @classmethod
    def load(cls, path: str, cfg: OnlineV2Config) -> "OnlineV2Learner":
        z = np.load(path)
        tables = [np.array(z[f"table_{k}"]) if f"table_{k}" in z.files else None for k in range(cfg.n_states)]
        obj = cls(cfg, np.array(z["f"]), tables)
        for i in range(int(z["n_batches"])):
            tv = [np.array(z[f"b{i}_table_{k}"]) if f"b{i}_table_{k}" in z.files else None
                  for k in range(cfg.n_states)]
            obj.batches.append({"cv": np.array(z[f"b{i}_cv"]), "s": np.array(z[f"b{i}_s"]),
                                "params": GeneratorParams(np.array(z[f"b{i}_f"]), tv, cfg.s_min, cfg.s_max)})
        if os.path.exists(path + ".json"):
            with open(path + ".json") as fh:
                obj.history = json.load(fh)["history"]
        return obj


__all__ = ["GeneratorParams", "OnlineV2Config", "OnlineV2Learner", "TMBAR_DAMPING", "solve_mbar",
           "table_values_at", "target_log_weights"]
