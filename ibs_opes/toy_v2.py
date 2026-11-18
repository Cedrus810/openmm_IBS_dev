"""E0 一维 toy 的 OpenMM 体系(单粒子),供在线 V2 的测试与实验共用。

s = 粒子 0 的 x(nm)。K 个 λ 态:
    cv_k(x) = H·(((x − 1)/0.5)² − 1)² + τ_k·(x − 1)/0.5,  τ_k 从 +τ 线性到 −τ
干盆 x≈0.5、湿盆 x≈1.5;高 λ(k=0)偏干、低 λ(k=K−1)偏湿(与 test_conditional 的 toy 同构,坐标缩放不同)。
y、z 上共同的谐振子(不进 IBS,各态相同)。F_k 由 x 方向一维积分精确给出。
"""

from __future__ import annotations

import numpy as np

import openmm
import openmm.unit as unit

from .bias_injection import FrozenBiasTable
from .conditional import kt_kj_mol
from .v2_force import build_v2_force

S_MIN, S_MAX = -0.5, 2.5


def taus(n_states: int, tau: float) -> np.ndarray:
    return np.linspace(tau, -tau, n_states)


def cv_expr(h: float, tau_k: float) -> str:
    return f"{h:.17g}*(((x-1)/0.5)^2-1)^2 + ({tau_k:.17g})*(x-1)/0.5"


def cv_numpy(x: np.ndarray, h: float, tau_k: np.ndarray) -> np.ndarray:
    u = (np.asarray(x)[:, None] - 1.0) / 0.5
    return h * (u * u - 1.0) ** 2 + np.asarray(tau_k)[None, :] * u


def exact_free_energies(h: float, tau_k: np.ndarray, temperature_k: float) -> np.ndarray:
    """F_k − F_0(kJ/mol),x 方向积分(y、z 部分各态相同,相消)。"""
    kt = kt_kj_mol(temperature_k)
    x = np.linspace(S_MIN, S_MAX, 300001)
    a = -cv_numpy(x, h, tau_k) / kt
    m = a.max(axis=0)
    f = -kt * (m + np.log(np.exp(a - m).sum(axis=0) * (x[1] - x[0])))
    return f - f[0]


def exact_dry_fraction(h: float, tau_k: np.ndarray, temperature_k: float) -> np.ndarray:
    kt = kt_kj_mol(temperature_k)
    x = np.linspace(S_MIN, S_MAX, 300001)
    a = -cv_numpy(x, h, tau_k) / kt
    p = np.exp(a - a.max(axis=0))
    return p[x < 1.0].sum(axis=0) / p.sum(axis=0)


def build_toy(n_states: int, h: float, tau: float, temperature_k: float, *, f0=None, with_tables: bool = True,
              n_points: int = 241, platform: str = "Reference", seed: int = 1, mass: float = 12.0,
              timestep_ps: float = 0.002, friction_per_ps: float = 1.0):
    """返回 (context, v2_force, force_group)。with_tables ⇒ 每态带全 0 表(在线学 B_k 用)。"""
    tk = taus(n_states, tau)
    system = openmm.System()
    system.addParticle(mass)
    common = openmm.CustomExternalForce("50*((y-1)^2 + (z-1)^2)")
    common.addParticle(0, [])
    common.setForceGroup(0)
    system.addForce(common)
    cvs = []
    for k in range(n_states):
        f = openmm.CustomExternalForce(cv_expr(h, tk[k]))
        f.addParticle(0, [])
        cvs.append(f)
    s_force = None
    tables = None
    if with_tables:
        s_force = openmm.CustomExternalForce("x")
        s_force.addParticle(0, [])
        zero = tuple(0.0 for _ in range(n_points))
        tables = [FrozenBiasTable(S_MIN, S_MAX, zero, f"toy-zero/state{k}") for k in range(n_states)]
    f_init = np.zeros(n_states) if f0 is None else np.asarray(f0, float)
    v2 = build_v2_force(cvs, f_init, temperature_k, s_force=s_force, tables=tables, force_group=1)
    system.addForce(v2)
    integ = openmm.LangevinMiddleIntegrator(temperature_k * unit.kelvin, friction_per_ps / unit.picosecond,
                                            timestep_ps * unit.picosecond)
    integ.setRandomNumberSeed(seed)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(platform))
    ctx.setPositions([[0.5, 1.0, 1.0]] * unit.nanometer)
    ctx.setVelocitiesToTemperature(temperature_k * unit.kelvin, seed)
    return ctx, v2, 1


__all__ = ["S_MAX", "S_MIN", "build_toy", "cv_expr", "cv_numpy", "exact_dry_fraction", "exact_free_energies", "taus"]
