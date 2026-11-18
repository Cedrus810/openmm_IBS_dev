"""E0 二维 toy:可见坐标 x + 隐坐标 y,两者的盆偏好都随 λ 变(单粒子,可分离势,参考值精确)。

    cv_k(x, y) = Hx·dw(ux) + τ_k·ux + Hy·dw(uy) + ν_k·uy,  u = (坐标 − 1)/0.5,dw(u) = (u² − 1)²
τ_k 从 +τ 到 −τ、ν_k 从 +ν 到 −ν(高 λ 两坐标都偏 <1 的盆)。z 上共同谐振子(不进 IBS)。
只偏置 x 时 y 的势垒(Hy,默认 25 kJ/mol ≈ 10 kT)不受推动 ⇒ y 是"隐变量"。
可分离 ⇒ F_k = F^x_k + F^y_k、各坐标的盆占比都由一维积分精确给出。
"""

from __future__ import annotations

import numpy as np

import openmm
import openmm.unit as unit

from .bias_injection import FrozenBiasTable
from .conditional import kt_kj_mol
from .online_v2_multi import build_multi_force

LO, HI = -0.5, 2.5


def _dw(coord: str, h: float, tilt: float) -> str:
    u = f"(({coord}-1)/0.5)"
    return f"{h:.17g}*({u}^2-1)^2 + ({tilt:.17g})*{u}"


def _ref_1d(h: float, tilts: np.ndarray, kt: float):
    x = np.linspace(LO, HI, 300001)
    u = (x[:, None] - 1.0) / 0.5
    a = -(h * (u * u - 1.0) ** 2 + tilts[None, :] * u) / kt
    m = a.max(axis=0)
    p = np.exp(a - m)
    f = -kt * (m + np.log(p.sum(axis=0) * (x[1] - x[0])))
    low = p[x < 1.0].sum(axis=0) / p.sum(axis=0)
    return f, low


def exact(n_states: int, hx: float, tau: float, hy: float, nu: float, temperature_k: float):
    kt = kt_kj_mol(temperature_k)
    fx, lowx = _ref_1d(hx, np.linspace(tau, -tau, n_states), kt)
    fy, lowy = _ref_1d(hy, np.linspace(nu, -nu, n_states), kt)
    f = fx + fy
    return {"F": (f - f[0]).tolist(), "x_low": lowx.tolist(), "y_low": lowy.tolist()}


def build(n_states: int, hx: float, tau: float, hy: float, nu: float, temperature_k: float, cvs: list[str],
          *, n_points: int = 241, platform: str = "CPU", seed: int = 1, mass: float = 12.0):
    """cvs ⊂ {"x","y"}:对哪些坐标挂偏置表(全 0 初值)。返回 (context, force, group)。"""
    taus, nus = np.linspace(tau, -tau, n_states), np.linspace(nu, -nu, n_states)
    system = openmm.System()
    system.addParticle(mass)
    common = openmm.CustomExternalForce("50*(z-1)^2")
    common.addParticle(0, [])
    system.addForce(common)
    cv_int = []
    for k in range(n_states):
        f = openmm.CustomExternalForce(_dw("x", hx, taus[k]) + " + " + _dw("y", hy, nus[k]))
        f.addParticle(0, [])
        cv_int.append(f)
    s_forces = []
    for c in cvs:
        sf = openmm.CustomExternalForce(c)
        sf.addParticle(0, [])
        s_forces.append(sf)
    zero = tuple(0.0 for _ in range(n_points))
    tables = [[FrozenBiasTable(LO, HI, zero, f"toy2d-zero/{k}/{c}") for c in cvs] for k in range(n_states)]
    force = build_multi_force(cv_int, np.zeros(n_states), temperature_k, s_forces, tables, force_group=1)
    system.addForce(force)
    integ = openmm.LangevinMiddleIntegrator(temperature_k * unit.kelvin, 1.0 / unit.picosecond,
                                            0.002 * unit.picosecond)
    integ.setRandomNumberSeed(seed)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(platform))
    ctx.setPositions([[0.5, 0.5, 1.0]] * unit.nanometer)     # 两坐标都从高 λ 偏好的盆(<1)出发
    ctx.setVelocitiesToTemperature(temperature_k * unit.kelvin, seed)
    return ctx, force, 1


__all__ = ["HI", "LO", "build", "exact"]
