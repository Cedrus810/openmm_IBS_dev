"""V2 条件偏置:用 IBS 责任权重 π_k(x) 估计各 λ 态的 CV 分布 p_k(s),构造 λ-dependent bias B_k(s)。

用户 2026-11-14:"利用 IBS 已有的 \\(\\pi_k(x)\\)，估计不同 λ 条件下的构象分布，构造 λ-dependent bias"。
施工文档 §2.2 / §3 `conditional.py` / Milestone C;研究稿 §3.3、§4.1、§6.2。

单位:能量 kJ/mol,约化量无量纲(u = β·E)。

1. 逐态目标权重(研究稿 §4.1)
   对来自单个冻结生成势 G 的帧 x_n,物理态 k(U_k = V_k + c_k)的重加权权重
       w_{n,k} ∝ exp(−u_k(x_n) + g(x_n)),  g = β·G,  对 n 归一化。
   - 无偏 IBS:G = −β⁻¹ ln Σ_j exp(−β(V_j − f_j)) ⇒ w_{n,k} ∝ π_k(x_n)(常数 c_k、f_k 归一化时消去);
   - V1(所有态同一 B(s)):w_{n,k} ∝ π_k(x_n)·exp(βB(s_n))(π_k 逐点不变);
   - V2(B_k 在 LSE 内):w_{n,k} ∝ ρ_k(x_n)·exp(βB_k(s_n))。
   多个生成势合并时 g 要换成 −ln Σ_a N_a exp(f̂_a − g_a)(需 MBAR 的 f̂_a,由调用方给),本模块不解 MBAR。
   在线(非冻结)OPES 段用最终 bias 当 g 只是近似(研究稿 §4.2:默认不进主要 MBAR)。
   任何重加权都造不出没采到的构型:ESS_k 照报,由调用方判读(不在此设门)。

2. 逐态加权 KDE:p̂_k(s) = Σ_n w_{n,k} N(s; s_n, h)(高斯核,带宽 h 由调用方给)。

3. 条件 well-tempered bias(研究稿 §3.3):t_k ∝ p_k^{1/γ},
       B̃_k(s) = (1 − 1/γ)·kT·ln( p̂_k(s)/max_s p̂_k + ε ),  ε = exp(−ΔE / ((1 − 1/γ)·kT)),
   B̃_k ∈ [−ΔE, (1−1/γ)kT·ln(1+ε)]:高概率处≈0,低概率处被压低至多 ΔE(OPES_METAD 同款 ε 正则,
   但以 max 归一而非 OPES 的 Z;这是本模块的选择,不是 PLUMED 语义)。

4. gauge(研究稿 §3.3-1:B_k 的加性常数等价于改 offset,会改变 λ 占比)。默认规范
       C_k = kT·ln ⟨exp(−β B̃_k)⟩_k   ⇒   B_k = B̃_k + C_k 满足 ⟨exp(−β B_k)⟩_k = 1,
   于是带偏置后态 k 的有效自由能 F_k^{B_k} = F_k − kT ln⟨e^{−βB_k}⟩_k = F_k:
   - 原 IBS 的 f_k(= F_k + 常数)继续是合适的 offset,窗口内各 λ 态占比不变(不需要重平衡);
   - f_k 仍可直接当热力学自由能读(施工文档未确认节第 7 条的修正项在此规范下为零,至估计误差)。
   ⟨·⟩_k 用同一批帧的 w_{n,k} 估计;B̃_k 在帧处按表线性插值(OpenMM Continuous1DFunction 是样条,
   两者差异随网格加密消失)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

import openmm.unit as unit

from .bias_injection import FrozenBiasTable


def kt_kj_mol(temperature_k: float) -> float:
    return float((unit.MOLAR_GAS_CONSTANT_R * temperature_k * unit.kelvin).value_in_unit(unit.kilojoule_per_mole))


def _logsumexp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


# ---------------------------------------------------------------- 1. 权重


def state_log_weights(u_states: np.ndarray, g_generator: np.ndarray) -> np.ndarray:
    """log w_{n,k}(对 n 归一化):log w ∝ −u_k(x_n) + g(x_n)。

    u_states: (N, K) 约化目标态势能 β(V_k + c_k);g_generator: (N,) 约化生成势 β·G(含偏置)。
    """
    u = np.asarray(u_states, dtype=np.float64)
    g = np.asarray(g_generator, dtype=np.float64)
    if u.ndim != 2 or g.shape != (u.shape[0],):
        raise ValueError(f"形状不符:u_states {u.shape}, g_generator {g.shape}")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(g))):
        raise ValueError("u_states / g_generator 含非有限值")
    a = -u + g[:, None]
    return a - _logsumexp(a, axis=0)[None, :]


def ibs_generator_reduced(u_states: np.ndarray, f_k: Sequence[float], temperature_k: float,
                          bias_kj_mol: Optional[np.ndarray] = None) -> np.ndarray:
    """g = β·G,G = −β⁻¹ ln Σ_k exp(−β(V_k − f_k)) [+ B(s_n)](V1 全局偏置可选)。

    u_states 这里取 βV_k(不含 c_k;c_k 是常数,不影响生成势的形状,只影响 f_k 的约定)。
    """
    u = np.asarray(u_states, dtype=np.float64)
    beta_f = np.asarray(f_k, dtype=np.float64) / kt_kj_mol(temperature_k)
    g = -_logsumexp((-u + beta_f[None, :]).T, axis=0)
    if bias_kj_mol is not None:
        g = g + np.asarray(bias_kj_mol, dtype=np.float64) / kt_kj_mol(temperature_k)
    return g


def responsibilities(u_states: np.ndarray, f_k: Sequence[float], temperature_k: float) -> np.ndarray:
    """π_k(x_n) = softmax_k(−(u_k − βf_k)),(N, K)。"""
    u = np.asarray(u_states, dtype=np.float64)
    a = -u + (np.asarray(f_k, dtype=np.float64) / kt_kj_mol(temperature_k))[None, :]
    return np.exp(a - _logsumexp(a.T, axis=0)[:, None])


def kish_ess(log_w: np.ndarray) -> np.ndarray:
    """每列的 Kish ESS = 1/Σ w²(log_w 已按列归一)。"""
    return 1.0 / np.sum(np.exp(2.0 * np.asarray(log_w)), axis=0)


# --------------------------------------------------------------- 2. KDE


def weighted_kde(s: np.ndarray, log_w: np.ndarray, grid: np.ndarray, bandwidth: float,
                 chunk: int = 20000) -> np.ndarray:
    """p̂_k(grid) = Σ_n w_{n,k} N(grid; s_n, h),返回 (n_grid, K)。分块求和,确定性。"""
    s = np.asarray(s, dtype=np.float64)
    lw = np.asarray(log_w, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    if lw.shape[0] != s.shape[0]:
        raise ValueError(f"s 与 log_w 帧数不符: {s.shape[0]} vs {lw.shape[0]}")
    if not bandwidth > 0:
        raise ValueError(f"bandwidth 必须 > 0, got {bandwidth}")
    w = np.exp(lw)
    norm = 1.0 / (bandwidth * np.sqrt(2.0 * np.pi))
    out = np.zeros((grid.size, lw.shape[1]))
    for i0 in range(0, s.size, chunk):
        d = (grid[:, None] - s[None, i0:i0 + chunk]) / bandwidth
        out += np.exp(-0.5 * d * d) @ w[i0:i0 + chunk]
    return out * norm


# ------------------------------------------------------- 3/4. 偏置与 gauge


def well_tempered_bias(p_grid: np.ndarray, temperature_k: float, barrier_kj_mol: float,
                       biasfactor: Optional[float] = None) -> np.ndarray:
    """B̃(s) = (1−1/γ)·kT·ln(p/max p + ε),逐列;γ 缺省 = ΔE/kT(OPES barrier 约定)。"""
    p = np.asarray(p_grid, dtype=np.float64)
    if np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError("密度必须非负有限")
    kt = kt_kj_mol(temperature_k)
    gamma = barrier_kj_mol / kt if biasfactor is None else float(biasfactor)
    if not gamma > 1.0:
        raise ValueError(f"biasfactor γ 必须 > 1, got {gamma}")
    pref = 1.0 - 1.0 / gamma
    eps = np.exp(-barrier_kj_mol / (pref * kt))
    pmax = np.max(p, axis=0, keepdims=True)
    if np.any(pmax <= 0):
        raise ValueError("某个态的密度在网格上全为 0(没有样本落在网格范围内)")
    return pref * kt * np.log(p / pmax + eps)


def gauge_constants(bias_at_frames: np.ndarray, log_w: np.ndarray, temperature_k: float) -> np.ndarray:
    """C_k = kT·ln ⟨exp(−β B̃_k)⟩_k,使 ⟨exp(−β(B̃_k + C_k))⟩_k = 1(态 k 的有效自由能不变)。"""
    kt = kt_kj_mol(temperature_k)
    a = np.asarray(log_w) - np.asarray(bias_at_frames) / kt
    return kt * _logsumexp(a, axis=0)


@dataclass(frozen=True)
class ConditionalBias:
    """一组逐态冻结偏置 B_k(s)(同一网格)+ 诊断。"""

    grid: np.ndarray                 # (n_grid,)
    bias: np.ndarray                 # (n_grid, K),已含 gauge 常数,kJ/mol
    gauge: np.ndarray                # (K,) C_k
    ess: np.ndarray                  # (K,) 逐态 Kish ESS(输入帧上)
    temperature_k: float
    barrier_kj_mol: float
    bandwidth: float
    biasfactor: Optional[float] = None
    meta: dict = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return self.bias.shape[1]

    def bias_at(self, s: np.ndarray) -> np.ndarray:
        """B_k(s_n),(N, K);线性插值,网格外报错(不静默 clamp,施工文档 §6.2-3)。"""
        s = np.asarray(s, dtype=np.float64)
        if np.any(s < self.grid[0]) or np.any(s > self.grid[-1]):
            raise ValueError(f"s 超出表范围 [{self.grid[0]}, {self.grid[-1]}]")
        return np.stack([np.interp(s, self.grid, self.bias[:, k]) for k in range(self.n_states)], axis=1)

    def to_frozen_tables(self, table_id_prefix: str) -> list[FrozenBiasTable]:
        return [
            FrozenBiasTable(
                s_min=float(self.grid[0]), s_max=float(self.grid[-1]),
                values=tuple(float(v) for v in self.bias[:, k]),
                table_id=f"{table_id_prefix}/state{k}",
            )
            for k in range(self.n_states)
        ]


def build_conditional_bias(
    s: np.ndarray,
    log_w: np.ndarray,
    *,
    s_min: float,
    s_max: float,
    n_points: int,
    bandwidth: float,
    temperature_k: float,
    barrier_kj_mol: float,
    biasfactor: Optional[float] = None,
    gauge: str = "preserve_state_free_energy",
) -> ConditionalBias:
    """帧 + 逐态权重 → 逐态 B_k(s)(研究稿 §6.2 流程的前四步)。

    gauge:"preserve_state_free_energy"(默认,见模块文档第 4 节)或 "none"(B̃_k 原样,仅供对照)。
    """
    s = np.asarray(s, dtype=np.float64)
    lw = np.asarray(log_w, dtype=np.float64)
    if not (np.isfinite(s_min) and np.isfinite(s_max) and s_max > s_min) or n_points < 2:
        raise ValueError(f"非法网格 [{s_min}, {s_max}] × {n_points}")
    grid = np.linspace(s_min, s_max, n_points)
    p = weighted_kde(s, lw, grid, bandwidth)
    bt = well_tempered_bias(p, temperature_k, barrier_kj_mol, biasfactor)
    tmp = ConditionalBias(grid, bt, np.zeros(lw.shape[1]), kish_ess(lw), temperature_k,
                          barrier_kj_mol, bandwidth, biasfactor)
    if gauge == "preserve_state_free_energy":
        inside = (s >= s_min) & (s <= s_max)
        if not np.all(inside):
            raise ValueError(f"{int(np.sum(~inside))} 帧的 s 在表范围外;表范围应覆盖全部样本(+margin)")
        c = gauge_constants(tmp.bias_at(s), lw, temperature_k)
    elif gauge == "none":
        c = np.zeros(lw.shape[1])
    else:
        raise ValueError(f"未知 gauge: {gauge!r}")
    return ConditionalBias(grid, bt + c[None, :], c, tmp.ess, temperature_k, barrier_kj_mol, bandwidth,
                           biasfactor, meta={"gauge": gauge})


__all__ = [
    "ConditionalBias",
    "build_conditional_bias",
    "gauge_constants",
    "ibs_generator_reduced",
    "kish_ess",
    "kt_kj_mol",
    "responsibilities",
    "state_log_weights",
    "weighted_kde",
    "well_tempered_bias",
]
