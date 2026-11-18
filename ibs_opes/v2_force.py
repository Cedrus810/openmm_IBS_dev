"""V2 生成势的 OpenMM 力:逐态条件偏置放进 IBS 的 log-sum-exp(研究稿 §3.3,施工文档 §2.2)。

    G^(2)(x) = −kT ln Σ_k exp(−β X_k),   X_k = cv_k_int + B_k(s(x)) − f_k
    F^(2)    = Σ_k ρ_k (F_k − ∂B_k/∂s ∇s),  ρ_k = softmax_k(−β X_k)

结构:一个 CustomCVForce,注册 K 个 cv_k_int(调用方给的逐态能量 CV)+ 一个共享的 s(x) CV
(只算一次)+ K 张表 B_k = Continuous1DFunction(冻结表就是能量定义本身)。CV 数 = K + 1。
某态的表给 None ⇒ 该态没有偏置项(全部 None 且 s_force=None ⇒ 纯 IBS)。

LSE 写法与主线 `IBSBiasForce`(ibs_engine.py `_state_expr` 之后的 max-pivot 形式)一致:
    E = X_0 − kt·(M + ln Σ_k exp(L_k − M)),L_0 = 0,L_k = −β(X_k − X_0),M = max(0, L_1, …)
因此 B_k 全为 None 时与主线无偏 IBS 数值恒等,B_k 全相同时与主线 V1(with_residual_basis,A_k≡1)
数值恒等——这两条是本模块的回归测试。

本模块不改主线:用于独立的实验 runner(把窗口 System 里的主线 Group-1 力换成这个)。并入主线
的挂接方式见施工文档未确认节第 10 条。f_k 是全局参数 `v2_f_<k>`,可用 setParameter 在线更新。
"""

from __future__ import annotations

from typing import Optional, Sequence

import openmm
import openmm.unit as unit

from .bias_injection import FrozenBiasTable

# 与主线 ibs_engine.OPENMM_CUSTOM_CV_MAX_VARIABLES 同值(主线按此做 CV 预算 fail-closed)。
CUSTOM_CV_MAX_VARIABLES = 32
V2_S_NAME = "v2_s"


def _table_name(k: int) -> str:
    return f"v2_B{k}"


def f_param_name(k: int) -> str:
    return f"v2_f_{k}"


def v2_energy_expression(n_states: int, has_table: Sequence[bool]) -> str:
    def x_expr(k: int) -> str:
        b = f" + {_table_name(k)}({V2_S_NAME})" if has_table[k] else ""
        return f"cv_{k}_int{b} - {f_param_name(k)}"

    if n_states == 1:
        return f"{x_expr(0)}"
    terms = ["exp(0 - M)"] + [f"exp(L{k} - M)" for k in range(1, n_states)]
    pivot = "0"
    for k in range(1, n_states):
        pivot = f"max({pivot}, L{k})"
    parts = [f"X0 - kt*(M + log(max(1e-300, {' + '.join(terms)})))", f"M = {pivot}"]
    parts += [f"L{k} = -beta*(X{k} - X0)" for k in range(1, n_states)]
    parts += [f"X{k} = {x_expr(k)}" for k in range(n_states)]
    return "; ".join(parts)


def build_v2_force(
    cv_int_forces: Sequence[openmm.Force],
    f_k: Sequence[float],
    temperature_k: float,
    *,
    s_force: Optional[openmm.Force] = None,
    tables: Optional[Sequence[Optional[FrozenBiasTable]]] = None,
    force_group: int = 1,
) -> openmm.CustomCVForce:
    """组装 V2 生成势。cv_int_forces / s_force 的所有权移交给返回的 Force(每次构建给新对象)。"""
    n = len(cv_int_forces)
    if n < 1 or len(f_k) != n:
        raise ValueError(f"cv_int_forces 与 f_k 长度须相同且 ≥1: {n} vs {len(f_k)}")
    tables = list(tables) if tables is not None else [None] * n
    if len(tables) != n:
        raise ValueError(f"tables 长度 {len(tables)} ≠ 态数 {n}")
    has_table = [t is not None for t in tables]
    for t in tables:
        if t is not None and not isinstance(t, FrozenBiasTable):
            raise TypeError(f"tables 元素须为 FrozenBiasTable 或 None, got {type(t)!r}")
    if any(has_table) and s_force is None:
        raise ValueError("给了偏置表就必须给 s_force(表的自变量 s(x))")
    if not any(has_table) and s_force is not None:
        raise ValueError("没有任何偏置表时不要传 s_force(否则白算一个 CV)")
    n_cv = n + (1 if any(has_table) else 0)
    if n_cv > CUSTOM_CV_MAX_VARIABLES:
        raise ValueError(f"V2 需要 {n_cv} 个 CV(K+1),超过上限 {CUSTOM_CV_MAX_VARIABLES}")
    kt = float((unit.MOLAR_GAS_CONSTANT_R * temperature_k * unit.kelvin).value_in_unit(unit.kilojoule_per_mole))
    force = openmm.CustomCVForce(v2_energy_expression(n, has_table))
    force.addGlobalParameter("kt", kt)
    force.addGlobalParameter("beta", 1.0 / kt)
    for k in range(n):
        force.addGlobalParameter(f_param_name(k), float(f_k[k]))
    for k, cv in enumerate(cv_int_forces):
        force.addCollectiveVariable(f"cv_{k}_int", cv)
    if any(has_table):
        force.addCollectiveVariable(V2_S_NAME, s_force)
        for k, t in enumerate(tables):
            if t is not None:
                force.addTabulatedFunction(
                    _table_name(k), openmm.Continuous1DFunction(list(t.values), t.s_min, t.s_max)
                )
    force.setForceGroup(int(force_group))
    return force


__all__ = ["CUSTOM_CV_MAX_VARIABLES", "V2_S_NAME", "build_v2_force", "f_param_name", "v2_energy_expression"]
