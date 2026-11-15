"""OPES 偏置注入 Group-1 IBS mixture(V1 全局偏置)。

本模块是施工文档 D1/D2 决策的实现载体:把**冻结**的 OPES 偏置 B(s)
经主线既有的 ``IBSBiasForce.with_residual_basis`` 挂接点(ibs_engine.py:6681,
EXP-025 G4 Layer-2 先例)注入窗口的 Group-1 CustomCVForce。

数学契约(研究稿 §3.2):

    X_k = cv_k_int + A_k*(B(s(x)) - U_off) - f_k     (omit 形态,无 cv_k_rest)
    A_k ≡ 1(V1)⇒ 每个判别式获得同一增量 ⇒ softmax 责任 π_k 逐点不变,
    G_a^(1)(x) = G_a^IBS(x) + B(s(x)) - U_off,
    F^(1)(x)   = Σ_k π_k F_k(x) - ∇B(s(x))。

与主线的对接契约(逐字对应 IBSWindowManagerDualLambda 的逐窗构建序列,
ibs_engine.py:15099-15115):

1. 先调 ``coefficients_factory(lc_win, lv_win)`` —— 它负责按窗口键查找冻结表、
   校验态数,并返回逐态系数 A_k(V1 恒为全 1);
2. 后调 ``force_factory()``(无参)—— 它消费步骤 1 暂存的当前窗口表,
   现场构建偏置 Force 并返回。

这个"系数工厂先、力工厂后"的顺序由主线逐窗构建代码硬性保证;本模块用
``_pending_table`` 单槽暂存 + 双重 fail-closed 守卫(缺失即炸、重复调用即炸)
把这个隐式契约变成显式契约。

命名与保留名:
- 挂进 Group-1 时,主线把我们的偏置 Force 注册为保留名 ``exp025_residual_basis``
  的 CV(名字是 EXP-025 遗留,无法在本分支不改主线的情况下更换,接受并记录);
- 本模块自建 wrapper 内部的 CV/表名用 ``opes_bias_s`` / ``opes_bias_tab``,
  与主线命名空间无冲突。

单位约定:全部 kJ/mol、nm(OpenMM 默认单位系统)。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import openmm

from . import OPES_BIAS_PROTOCOL_VERSION

# 本模块 wrapper 内部使用的 CV / 表函数名(仅存在于我们自建的 CustomCVForce 里)。
OPES_BIAS_CV_NAME = "opes_bias_s"
OPES_BIAS_TAB_NAME = "opes_bias_tab"

# 主线 Group-1 里给残差 CV 保留的名字(挂接点硬编码,仅在此记录)。
MAINLINE_RESERVED_RESIDUAL_CV_NAME = "exp025_residual_basis"


@dataclass(frozen=True)
class FrozenBiasTable:
    """一张冻结的 1D 偏置表 —— 它就是能量定义本身。

    ``values[i]`` 是均匀格点 ``s_min + i*ds`` 上的 B 值(kJ/mol),与
    ``openmm.Continuous1DFunction`` 的等距格点约定一致。冻结之后不可变
    (frozen dataclass);任何语义改动都必须生成新表并 bump 包级
    ``OPES_BIAS_PROTOCOL_VERSION``。

    范围契约:OpenMM 对非周期 Continuous1DFunction 在范围外求值会直接
    abort(openmm-ES N1–N4 的教训)。运行期保证 s(x) ∈ [s_min, s_max]
    是 cv_eval/系统构建侧(墙)的责任,本模块只做静态校验并在此明示。
    """

    s_min: float
    s_max: float
    values: tuple[float, ...]
    table_id: str
    protocol_version: int = OPES_BIAS_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.protocol_version != OPES_BIAS_PROTOCOL_VERSION:
            raise ValueError(
                f"FrozenBiasTable: 表协议版本 {self.protocol_version} 与本包 "
                f"{OPES_BIAS_PROTOCOL_VERSION} 不一致 —— 旧 snapshot 必须显式迁移,"
                "不允许静默兼容(fail-closed)"
            )
        if not (self.s_max > self.s_min):
            raise ValueError(f"FrozenBiasTable: 需要 s_max > s_min, got [{self.s_min}, {self.s_max}]")
        if len(self.values) < 2:
            raise ValueError(f"FrozenBiasTable: 至少 2 个格点, got {len(self.values)}")
        if not all(_is_finite_float(v) for v in self.values):
            raise ValueError("FrozenBiasTable: values 必须全部为有限实数")
        if not (_is_finite_float(self.s_min) and _is_finite_float(self.s_max)):
            raise ValueError("FrozenBiasTable: s_min/s_max 必须为有限实数")

    @property
    def n_points(self) -> int:
        return len(self.values)

    @property
    def is_identically_zero(self) -> bool:
        return all(v == 0.0 for v in self.values)


def _is_finite_float(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def build_opes_bias_force(
    cv_force: openmm.Force,
    table: FrozenBiasTable,
) -> openmm.CustomCVForce:
    """把冻结表渲染成可挂接的偏置 Force。

    结构(两层):

        outer = CustomCVForce("opes_bias_tab(opes_bias_s)")
            ├─ CV  "opes_bias_s"  = 调用方提供的 cv_force(其"能量"即 s(x))
            └─ tab "opes_bias_tab" = Continuous1DFunction(table.values)

    返回的 outer 即 ``IBSBiasForce.with_residual_basis(residual_basis_force=...)``
    所需的 Force:它的"能量"是标量 B(s(x)),被主线注册为
    ``exp025_residual_basis`` 这一个 CV。

    参数:
        cv_force: 由 cv_eval 侧构建的 CV Force(例如 CustomCompoundBondForce
            计算平滑配位数)。每次窗口构建必须给**新对象**——一个 openmm.Force
            只能属于一个 System,跨窗复用会直接挂。
        table: 该窗口的冻结偏置表。

    返回: 新的 CustomCVForce(不设置 force group——作为 CV 挂入 Group-1 后
    由父 Force 统一计组)。
    """
    if not isinstance(cv_force, openmm.Force):
        raise TypeError(f"cv_force 必须是 openmm.Force, got {type(cv_force)!r}")
    if not isinstance(table, FrozenBiasTable):
        raise TypeError(f"table 必须是 FrozenBiasTable, got {type(table)!r}")

    outer = openmm.CustomCVForce(f"{OPES_BIAS_TAB_NAME}({OPES_BIAS_CV_NAME})")
    outer.addCollectiveVariable(OPES_BIAS_CV_NAME, cv_force)
    outer.addTabulatedFunction(
        OPES_BIAS_TAB_NAME,
        openmm.Continuous1DFunction(list(table.values), table.s_min, table.s_max),
    )
    return outer


def v1_coefficients(n_states: int) -> list[float]:
    """V1 的逐态系数:A_k ≡ 1(B(s) 无差别进入每个判别式)。"""
    if n_states < 1:
        raise ValueError(f"n_states 必须 >= 1, got {n_states}")
    return [1.0] * n_states


# 与主线 lambda_path_versions.LAMBDA_DECIMALS / abfe_pipeline._lambda_signature 同口径。
WINDOW_KEY_LAMBDA_DECIMALS = 8


def window_key(lc_win: Sequence[float], lv_win: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """窗口身份键:λ 按 8 位小数量化(−0.0 归一为 0.0)。

    [2026-11-14] 原为精确 float;与 snapshot_registry 的持久化键(8 位量化)口径不一,
    从注册表加载的表在 λ 超过 8 位小数(如 1/3)时会查不到。现在内存查表与持久化
    身份共用这一个函数(snapshot_registry.canonical_window_key 即本函数)。
    """
    def _q(values: Sequence[float]) -> tuple[float, ...]:
        return tuple(round(float(v), WINDOW_KEY_LAMBDA_DECIMALS) + 0.0 for v in values)

    lc, lv = _q(lc_win), _q(lv_win)
    if not lc or not lv:
        raise ValueError(f"窗口键不能为空: lc_win={lc!r}, lv_win={lv!r}")
    return (lc, lv)


class V1WindowBiasCoordinator:
    """逐窗供给冻结偏置表的协调器(对接主线工厂契约)。

    主线的逐窗构建序列(ibs_engine.py:15099→15113)是:

        window_coefficients = residual_state_coefficients_factory(lc_win, lv_win)
        ...                 # 组装本窗口其它 Force
        residual_force      = residual_basis_force_factory()      # 无参!

    力工厂拿不到窗口参数,所以窗口身份只能经由系数工厂传递:本协调器在
    ``coefficients_factory`` 里按窗口键查出冻结表暂存到单槽 ``_pending_table``,
    ``force_factory`` 立即消费并清槽。两次调用之间不得插入其它窗口的构建
    (主线序列保证);任何违约(缺槽、重复消费、未知窗口、态数不符)一律
    fail-closed 抛异常,绝不静默给错表。

    ``cv_force_builder`` 是无参可调用对象,每次调用必须返回**全新的** CV
    Force(openmm.Force 不能跨 System 复用)。
    """

    def __init__(
        self,
        tables_by_window: Mapping[tuple[tuple[float, ...], tuple[float, ...]], FrozenBiasTable],
        cv_force_builder: Callable[[], openmm.Force],
    ) -> None:
        if not tables_by_window:
            raise ValueError("tables_by_window 不能为空 —— 没有表就该走无偏路径(工厂整体传 None)")
        if not callable(cv_force_builder):
            raise TypeError("cv_force_builder 必须可调用")
        self._tables_by_window = dict(tables_by_window)
        self._cv_force_builder = cv_force_builder
        self._pending_table: Optional[FrozenBiasTable] = None

    def coefficients_factory(self, lc_win: Sequence[float], lv_win: Sequence[float]) -> list[float]:
        key = window_key(lc_win, lv_win)
        if key not in self._tables_by_window:
            known = sorted({f"lc={k[0]!r}/lv={k[1]!r}" for k in self._tables_by_window})
            raise KeyError(
                f"V1WindowBiasCoordinator: 未登记的窗口 {key!r};已登记 {len(self._tables_by_window)} 个: {known}"
            )
        table = self._tables_by_window[key]
        n_states = len(lc_win)
        if n_states < 1:
            raise ValueError(f"窗口态数必须 >= 1, got {n_states}")
        if self._pending_table is not None:
            # [2026-11-14] 原为抛 RuntimeError。唯一的真实触发路径是:主线在两次工厂
            # 调用之间自己报错(ibs_engine.py:15106-15115 的长度/有限性/None 检查),
            # 暂存表没被消费;调用方若捕获后继续建下一个窗口,旧守卫会抛一个新错误、
            # 盖住原始错误。覆盖暂存表是正确语义:force_factory() 总是服务于**最近一次**
            # coefficients_factory() 的窗口(主线构建序列保证)。
            warnings.warn(
                "V1WindowBiasCoordinator: 上一窗口的暂存表未被 force_factory() 消费"
                "(上一次窗口构建在两次工厂调用之间中断),已由当前窗口覆盖",
                RuntimeWarning,
                stacklevel=2,
            )
        self._pending_table = table
        return v1_coefficients(n_states)

    def force_factory(self) -> openmm.CustomCVForce:
        if self._pending_table is None:
            raise RuntimeError(
                "V1WindowBiasCoordinator: force_factory() 在 coefficients_factory() 之前被调用 —— "
                "主线的系数工厂/力工厂必须严格成对调用,拒绝在不知道当前窗口的情况下猜测偏置表"
            )
        table = self._pending_table
        self._pending_table = None
        return build_opes_bias_force(self._cv_force_builder(), table)
