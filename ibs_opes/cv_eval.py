"""GPU-free CV 实现(1D):benchmark 同款口袋水合数,纯 OpenMM 表达式。

CV 定义(**只读**取自主 benchmark 实验
`experiments/2026-11-01_hsp90_25_w3_hydration_opes/run_opes.py` 的 openmm-ES
`hydration` CV,验收记录:openmm-ES `experiments/2026-11-01_hydration_cv/RESULTS.md`,
与 hard 0.35 nm 计数 3600 帧合并相关 0.992、平均偏差 +0.12):

    N(x) = Σ_{水氧 i} [ 1 − Π_{配体重原子 j} q(r_ij) ],   q = 1 − S
    S    = 紧支撑 quintic smoothstep,**在 r² 上**插值,[r_on, r_off] = [0.325, 0.375] nm:
           t = clip((r² − r_on²)/(r_off² − r_on²), 0, 1)
           q(t) = t³(10 − 15t + 6t²)   (r ≤ r_on → q=0, S=1;r ≥ r_off → q=1, S=0)
    逐式对应 openmm-ES `src/om_sampling/cv/reference.py`(kind == "hydration" 分支)
    与 `backends/torch/hydration.py`;q 在 t=0、t=1 处 C2 连续。

    [2026-11-14 修复] 旧实现把 S 写成 6t⁵−15t⁴+10t³(漏了 "1 −",方向反了),
    且 t 按 r 而非 r² 插值:S 在 r_on 处 1→0、在 r_off 处 1→0 双重跳变,
    不是 benchmark 的 N。旧文件留档于
    `experiments/2026-11-14_cv_eval_switch_fix/cv_eval.py.orig`。

工程形态(施工文档 D2 首选路线):`CustomCompoundBondForce`,每个水一根键
(键粒子 = 水氧 + 全体配体重原子),逐水表达式
`1 − exp(Σ_j log(max(q_j, floor)))`;q 下限 floor(默认 1e-12)防 log(0)
(openmm-ES torch 后端用 1e-30;差异 ≤ floor×M 量级,远低于 CV 分辨率)。作为 CV 挂进
`bias_injection.build_opes_bias_force` 的内层(其"能量"即 s(x) = N)。

符合性四道关(施工文档 §6.2)在本模块落地三道:可微(FD 测试)、PBC 语义
(周期开关显式、最小像一致性测试)、可复算(表达式 + 原子索引 + 开关参数
全部来自 spec,`definition_payload()` 供 manifest 哈希)。值域契约由
snapshot/table 侧承载(s_min/s_max 来自 M0 无偏轨迹普查)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import openmm
import openmm.unit as unit

# 开关函数形式标签(进 definition_payload / snapshot 身份)。
HYDRATION_SWITCH_FORM = "openmm-es-hydration:quintic-in-r2:q=t^3(10-15t+6t^2)"


@dataclass(frozen=True)
class HydrationCVSpec:
    """口袋水合数 CV 的完整定义(表达式、原子、开关参数,可哈希)。"""

    name: str
    water_indices: tuple[int, ...]
    partner_indices: tuple[int, ...]
    r_on_nm: float = 0.325
    r_off_nm: float = 0.375
    periodic: bool = True       # 生产溶剂体系开 PBC;toy/气相测试关
    saturation_floor: float = 1e-12

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("HydrationCVSpec: name 不能为空")
        if len(self.water_indices) == 0 or len(self.partner_indices) == 0:
            raise ValueError("HydrationCVSpec: water/partner 索引不能为空")
        if len(set(self.water_indices)) != len(self.water_indices):
            raise ValueError("HydrationCVSpec: water_indices 有重复")
        if len(set(self.partner_indices)) != len(self.partner_indices):
            raise ValueError("HydrationCVSpec: partner_indices 有重复")
        if set(self.water_indices) & set(self.partner_indices):
            raise ValueError("HydrationCVSpec: water 与 partner 索引必须不相交")
        if not (self.r_off_nm > self.r_on_nm > 0.0):
            raise ValueError(
                f"HydrationCVSpec: 需要 r_off > r_on > 0, got [{self.r_on_nm}, {self.r_off_nm}]"
            )
        if not (0.0 < self.saturation_floor < 1.0):
            raise ValueError(f"HydrationCVSpec: saturation_floor 必须 ∈ (0,1), got {self.saturation_floor}")

    def definition_payload(self) -> dict:
        """进 snapshot manifest 哈希的 CV 定义(canonical、自足)。"""
        return {
            "kind": "hydration",
            # 开关函数形式显式进身份:2026-11-14 修复前的错误形式与本形式必须是两个身份。
            "switch": HYDRATION_SWITCH_FORM,
            "name": self.name,
            "water_indices": list(self.water_indices),
            "partner_indices": list(self.partner_indices),
            "r_on_nm": self.r_on_nm,
            "r_off_nm": self.r_off_nm,
            "periodic": self.periodic,
            "saturation_floor": self.saturation_floor,
        }


def _hydration_bond_expression(m: int, r_on: float, r_off: float, floor: float) -> str:
    """逐水键表达式:1 − exp(Σ_j log(max(q_j, floor))),q_j = q(t(r_j²))。

    用 Lepton 的 ";" 中间量写法,每个配对 j(粒子 p{j},j = 2..m+1)三行:
        L_j = log(max(q_j, floor));  q_j = t_j^3*(10 + t_j*(-15 + 6*t_j));
        t_j = min(max((distance(p1, p_j)^2 - r_on²)*inv_w, 0), 1)
    """
    on2 = f"{r_on * r_on:.17g}"
    inv_w = f"{1.0 / (r_off * r_off - r_on * r_on):.17g}"
    floor_g = f"{floor:.17g}"
    head = "1 - exp(" + " + ".join(f"L{j}" for j in range(2, m + 2)) + ")"
    defs = []
    for j in range(2, m + 2):
        defs.append(f"L{j} = log(max(q{j}, {floor_g}))")
        defs.append(f"q{j} = t{j}^3*(10 + t{j}*(-15 + 6*t{j}))")
        defs.append(f"t{j} = min(max((distance(p1, p{j})^2 - {on2})*{inv_w}, 0), 1)")
    return "; ".join([head, *defs])


def build_hydration_cv_force(spec: HydrationCVSpec) -> openmm.CustomCompoundBondForce:
    """构建水合数 CV Force:其"能量"就是 s(x) = N(无量纲)。

    每个水一根键(粒子 = [水氧] + partner_indices),键数 = 水数;CCBF 自动对
    键求和得到 N。键尺寸统一(= 1 + len(partner)),满足 CCBF 同尺寸约束。
    """
    m = len(spec.partner_indices)
    n_per_bond = 1 + m
    bond_energy = _hydration_bond_expression(m, spec.r_on_nm, spec.r_off_nm, spec.saturation_floor)
    force = openmm.CustomCompoundBondForce(n_per_bond, bond_energy)
    force.setUsesPeriodicBoundaryConditions(bool(spec.periodic))
    for water in spec.water_indices:
        force.addBond([int(water), *(int(p) for p in spec.partner_indices)], [])
    return force


def evaluate_cv_energy(
    force: openmm.Force,
    positions_nm,
    *,
    n_particles: int,
    periodic_box_vectors=None,
    platform_name: str = "Reference",
) -> float:
    """离线复算 CV 值(分析侧用):独立 System + Reference Context 求该 Force 能量。"""
    system = openmm.System()
    for _ in range(int(n_particles)):
        system.addParticle(1.0)
    if periodic_box_vectors is not None:
        system.setDefaultPeriodicBoxVectors(*periodic_box_vectors)
    system.addForce(force)
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName(platform_name)
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions_nm * unit.nanometer)
    state = context.getState(getEnergy=True)
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


def _q_scalar(r: float, r_on: float, r_off: float) -> float:
    """q = 1 − S,直接按 t³(10 − 15t + 6t²) 求(避免 1 − S 的抵消误差)。"""
    t = (r * r - r_on * r_on) / (r_off * r_off - r_on * r_on)
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def quintic_smoothstep_scalar(r: float, r_on: float = 0.325, r_off: float = 0.375) -> float:
    """S(r) 的 python 参考实现:r ≤ r_on → 1,r ≥ r_off → 0,中间按 r² 的 quintic 递减。"""
    return 1.0 - _q_scalar(r, r_on, r_off)


def hydration_number_scalar(pairs_distances: Sequence[float], r_on: float = 0.325, r_off: float = 0.375,
                            saturation_floor: float = 1e-12) -> float:
    """单水的 [1 − Π max(q, floor)] 参考实现(测试对照,与表达式同一 floor)。"""
    prod = 1.0
    for r in pairs_distances:
        prod *= max(_q_scalar(r, r_on, r_off), saturation_floor)
    return 1.0 - prod


__all__ = [
    "HYDRATION_SWITCH_FORM",
    "HydrationCVSpec",
    "build_hydration_cv_force",
    "evaluate_cv_energy",
    "quintic_smoothstep_scalar",
    "hydration_number_scalar",
]
