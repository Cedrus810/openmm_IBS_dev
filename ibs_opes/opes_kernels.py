"""OPES kernel bank(1D)—— PLUMED 2.10 语义的忠实移植,供 IBS–OPES 冻结偏置使用。

语义来源:**只读移植** openmm-ES `src/om_sampling/sidecar/methods/opes.py`
(其本身是 PLUMED 2.10.1 `src/opes/OPESmetad.cpp` 的逐行移植,并经
`plumed driver` replay 测试验证)。本模块与其差异仅有三点,全部显式:

1. **1D**(d=1):V1 的 CV 都是 1 维(平滑水合数/扭转)。d>1 与周期轴网格
   打包留到 Milestone C(conditional.py 一起做);
2. **网格自由**:`grid_values(s_min, s_max, n_points)` 直接产出我们注入用
   ``Continuous1DFunction`` 的节点值(节点 = s_min + i·(s_max−s_min)/(n−1)),
   不绑定 PlumedGrid 的 NBIN 布局;V(s) 函数值本身与布局无关;
3. `_merge` 里 pooled 方差在浮点下可能算出 −1e-18 量级负数,加
   ``max(ss, 0.0)`` 防爆(代数上 ss ≥ 0,仅舍入触发;合法区间行为与参考一致)。

数学契约(deposit 的标量次序与参考一致,保证 replay 可对齐):
- 常数:kbt = KB_PLUMED·T;gamma = barrier/kbt(或显式 biasfactor);prefactor
  = 1 − 1/gamma;epsilon = exp(−barrier/(prefactor·kbt));cutoff =
  sqrt(2·barrier/(prefactor·kbt));
- 状态:kernels=[[height, center, sigma], ...](PLUMED kernels_ 序)、counter=1、
  sum_weights=epsilon^prefactor、sum_weights2、zed=1;kdenorm = sum_weights;
- deposit(每次更新采样,初始样本由驱动方跳过):先算当前 bias(新 kernel 之前),
  log_weight = bias/kbt,height = exp(log_weight),neff = (1+sw)²/(1+sw²),
  sigma = sigma0·(neff·3/4)^(−1/5)(d=1),height *= sigma0/sigma,压缩合入;
- 偏置:V(x) = kbt·prefactor·log(P(x)/zed + epsilon),P = Σ kernels/kdenorm。

冻结语义:``state()`` 的 kernel 列表 + 计数器就是"该轮偏置"的完整定义;
``grid_values`` 是其确定性函数(同 state ⇒ 逐位同表,A3 的 manifest 钉这个)。
训练/在线期产出的非平衡片段默认不进主要 MBAR(施工文档 §0-6)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import OPES_BIAS_PROTOCOL_VERSION

# kJ/(mol·K),PLUMED tools/Tools.h kBoltzmann(openmm-ES metad.py:35 同值)。
KB_PLUMED = 0.0083144621


@dataclass(frozen=True)
class OPESHyperparameters:
    """OPES 偏置超参(barrier 制,PLUMED OPES_METAD 默认路径)。"""

    temperature: float          # K
    barrier: float              # kJ/mol;gamma = barrier/kbt
    sigma0: float               # 初始 kernel 宽度(如热 σ,nm)
    sigma_min: float | None = None
    fixed_sigma: bool = False
    biasfactor: float | None = None      # 显式 gamma(>1);None ⇒ barrier/kbt
    epsilon: float | None = None         # None ⇒ exp(−barrier/(prefactor·kbt))
    kernel_cutoff: float | None = None   # None ⇒ sqrt(2·barrier/(prefactor·kbt))
    compression_threshold: float = 1.0
    no_zed: bool = False
    recursive_merge: bool = True

    def __post_init__(self) -> None:
        if not (self.temperature > 0):
            raise ValueError(f"temperature 必须 > 0, got {self.temperature}")
        if not (self.barrier > 0):
            raise ValueError(f"barrier 必须 > 0, got {self.barrier}")
        if not (self.sigma0 > 0):
            raise ValueError(f"sigma0 必须 > 0, got {self.sigma0}")
        if self.sigma_min is not None and not (self.sigma_min > 0):
            raise ValueError(f"sigma_min 必须 > 0, got {self.sigma_min}")
        if self.biasfactor is not None and not self.biasfactor > 1.0:
            raise ValueError(f"biasfactor 必须 > 1, got {self.biasfactor}")
        if self.compression_threshold < 0:
            raise ValueError(f"compression_threshold 必须 >= 0, got {self.compression_threshold}")


class OPESKernelBank1D:
    """1D OPES kernel bank:deposit / 压缩合并 / zed / 冻结表求值。

    状态 = kernel 列表 + (counter, sum_weights, sum_weights2, zed)。
    所有标量运算按 PLUMED 次序用 ``math.exp``/``math.log`` 执行(与参考实现、
    进而与 `plumed driver` 的舍入历史对齐);网格求值用 numpy 向量化,
    逐 kernel 定序累加(确定性,同 state ⇒ 同表)。
    """

    def __init__(self, params: OPESHyperparameters) -> None:
        if not isinstance(params, OPESHyperparameters):
            raise TypeError(f"params 必须是 OPESHyperparameters, got {type(params)!r}")
        self.params = params
        kbt = KB_PLUMED * params.temperature
        barrier = params.barrier
        biasfactor = barrier / kbt if params.biasfactor is None else float(params.biasfactor)
        prefactor = 1.0 - 1.0 / biasfactor
        epsilon = math.exp(-barrier / prefactor / kbt) if params.epsilon is None else float(params.epsilon)
        if not epsilon > 0:
            raise ValueError(f"epsilon 必须 > 0(biasfactor={biasfactor} 太接近 1?)")
        cutoff = (
            math.sqrt(2.0 * barrier / prefactor / kbt)
            if params.kernel_cutoff is None
            else float(params.kernel_cutoff)
        )
        if not cutoff > 0:
            raise ValueError(f"kernel_cutoff 必须 > 0, got {cutoff}")
        threshold2 = params.compression_threshold * params.compression_threshold
        if threshold2 != 0 and not (0 < threshold2 < cutoff * cutoff):
            raise ValueError(
                f"compression_threshold 必须小于 kernel_cutoff: {params.compression_threshold} vs {cutoff}"
            )
        self.kbt = kbt
        self.biasfactor = biasfactor
        self.prefactor = prefactor
        self.epsilon = epsilon
        self.cutoff2 = cutoff * cutoff
        self.val_at_cutoff = math.exp(-0.5 * self.cutoff2)
        self.threshold2 = threshold2
        self.kernels: list[list[float]] = []   # [height, center, sigma]
        self.counter = 1
        if params.no_zed:
            self.sum_weights, self.sum_weights2 = 1.0, 1.0
        else:
            self.sum_weights = epsilon ** prefactor   # PLUMED:w0 = exp(beta·V0) 防 NaN
            self.sum_weights2 = self.sum_weights * self.sum_weights
        self.zed = 1.0
        self.kdenorm = self.sum_weights
        self.delta: list[list[float]] = []     # 本轮 deposit 的 kernel 增量(zed 的 delta 路径用)
        self.protocol_version = OPES_BIAS_PROTOCOL_VERSION

    # ------------------------------------------------------------------ 状态
    def state(self) -> dict:
        """冻结快照:kernel 列表 + 计数器(完整定义当前偏置)。"""
        return {
            "protocol_version": self.protocol_version,
            "kernels": [[float(h), float(c), float(s)] for h, c, s in self.kernels],
            "counter": int(self.counter),
            "sum_weights": float(self.sum_weights),
            "sum_weights2": float(self.sum_weights2),
            "zed": float(self.zed),
        }

    def load(self, state: dict) -> None:
        """从快照恢复(逐字段校验,fail-closed;恢复后 grid_values 逐位可复现)。"""
        if int(state.get("protocol_version", -1)) != OPES_BIAS_PROTOCOL_VERSION:
            raise ValueError(
                f"OPESKernelBank1D.load: 快照协议版本 {state.get('protocol_version')!r} 与本包 "
                f"{OPES_BIAS_PROTOCOL_VERSION} 不一致,拒绝静默兼容"
            )
        kernels = state["kernels"]
        self.kernels = [[float(h), float(c), float(s)] for h, c, s in kernels]
        for h, c, s in self.kernels:
            if not (math.isfinite(h) and math.isfinite(c) and math.isfinite(s)) or s <= 0:
                raise ValueError(f"OPESKernelBank1D.load: 非法 kernel [h={h}, c={c}, s={s}]")
        self.counter = int(state["counter"])
        self.sum_weights = float(state["sum_weights"])
        self.sum_weights2 = float(state["sum_weights2"])
        self.zed = float(state["zed"])
        self.kdenorm = self.sum_weights
        self.delta = []

    # ------------------------------------------------------------ PLUMED 内核
    def _kernel(self, h: float, c: float, s: float, x: float) -> float:
        """evaluateKernel(无导数):h·(exp(−½d²) − val_at_cutoff),cutoff 外为 0。"""
        d = (x - c) / s
        n2 = d * d
        if n2 >= self.cutoff2:
            return 0.0
        return h * (math.exp(-0.5 * n2) - self.val_at_cutoff)

    def bias_and_derivative(self, x: float) -> tuple[float, float]:
        """calculate():当前 bank 的 V(x) 与 **PLUMED 口径**的 dV/dx(直接 kernel 求和)。

        注意(参考实现 opes.py:158-184 同款):PLUMED 的 OPES 力用 shifted
        kernel 值 ``h·(exp(−½d²) − val_at_cutoff)`` 求导,常数项导数应为零却被
        带入,故这不是严格的 −dV/ds(openmm-ES physics_contract §5.1,O-V2;
        design_opes.md design §1)。严格导数见 :meth:`true_bias_derivative`。
        对本项目的注入路径,动力学历程里的力来自冻结表(−∇V_table),不经过
        这个口径;保留它只为与 PLUMED/参考实现逐位对齐与 replay 对照。
        """
        prob = 0.0
        der = 0.0
        for h, c, s in self.kernels:
            d = (x - c) / s
            n2 = d * d
            if n2 >= self.cutoff2:
                continue
            val = h * (math.exp(-0.5 * n2) - self.val_at_cutoff)
            der -= d / s * val
            prob += val
        prob /= self.kdenorm
        der /= self.kdenorm
        q = prob / self.zed + self.epsilon
        v = self.kbt * self.prefactor * math.log(q)
        dv = self.kbt * self.prefactor / q * der / self.zed
        return v, dv

    def true_bias_derivative(self, x: float) -> float:
        """严格的 dV/dx(对 V(x) = kbt·prefactor·log(P/zed + ε) 逐项求导)。

        dP/dx 用未平移的 kernel 值 ``h·exp(−½d²)``;这是注入路径里 OpenMM
        实际施加的力(表插值后)所对应的导数口径。
        """
        prob = 0.0
        der = 0.0
        for h, c, s in self.kernels:
            d = (x - c) / s
            n2 = d * d
            if n2 >= self.cutoff2:
                continue
            der -= d / s * h * math.exp(-0.5 * n2)
            prob += h * (math.exp(-0.5 * n2) - self.val_at_cutoff)
        prob /= self.kdenorm
        der /= self.kdenorm
        q = prob / self.zed + self.epsilon
        return self.kbt * self.prefactor / q * der / self.zed

    def bias_at(self, x: float) -> float:
        return self.bias_and_derivative(x)[0]

    # ------------------------------------------------------------------- 合并
    def _mergeable(self, giver_center: float, giver_k: int) -> int:
        """getMergeableKernel:以 taker 自己的 sigma 量距,阈值内最近者;并列取低索引。"""
        min_k, min_n2 = len(self.kernels), self.threshold2
        for k, (_h, c, s) in enumerate(self.kernels):
            if k == giver_k:
                continue
            d = (giver_center - c) / s
            n2 = d * d
            if n2 >= min_n2:
                continue
            min_n2, min_k = n2, k
        return min_k

    def _merge(self, k1: list[float], k2: list[float]) -> None:
        """mergeKernels(k1 ← k2):守恒高度与一、二阶矩。"""
        h = k1[0] + k2[0]
        c = (k1[0] * k1[1] + k2[0] * k2[1]) / h
        ss = (k1[0] * (k1[2] * k1[2] + k1[1] * k1[1]) + k2[0] * (k2[2] * k2[2] + k2[1] * k2[1])) / h - c * c
        k1[1] = c
        # fp 守卫:代数上 ss ≥ 0,极端舍入下可能出 −1e-18;max() 只在该情形生效。
        k1[2] = math.sqrt(max(ss, 0.0))
        k1[0] = h

    def _add_kernel(self, height: float, center: float, sigma: float) -> list[tuple[int, int]]:
        """addKernel 带压缩:阈值内并入最近 kernel(守恒矩),否则追加;递归合并。"""
        merges: list[tuple[int, int]] = []
        if self.threshold2 != 0:
            taker = self._mergeable(center, len(self.kernels))
            if taker < len(self.kernels):
                kt = self.kernels[taker]
                self.delta.append([-kt[0], kt[1], kt[2]])
                self._merge(kt, [height, center, sigma])
                self.delta.append([kt[0], kt[1], kt[2]])
                merges.append(("new", taker))
                if self.params.recursive_merge:
                    giver = taker
                    taker = self._mergeable(self.kernels[giver][1], giver)
                    while taker < len(self.kernels):
                        self.delta.pop()
                        kt = self.kernels[taker]
                        self.delta.append([-kt[0], kt[1], kt[2]])
                        merges.append((giver, taker))
                        if taker > giver:   # PLUMED 保低索引
                            taker, giver = giver, taker
                        self._merge(self.kernels[taker], self.kernels[giver])
                        kt = self.kernels[taker]
                        self.delta.append([kt[0], kt[1], kt[2]])
                        del self.kernels[giver]
                        giver = taker
                        taker = self._mergeable(self.kernels[giver][1], giver)
                return merges
        self.kernels.append([height, center, sigma])
        self.delta.append([height, center, sigma])
        return merges

    # ------------------------------------------------------------------ 沉积
    def deposit(self, center: float) -> dict:
        """在 center 处沉积一个 kernel(更新样本;初始样本由驱动方跳过)。

        返回本轮诊断(bias/rct/zed/neff/nker/merges),供训练日志与 A4 退化分析。
        """
        if not math.isfinite(center):
            raise ValueError(f"deposit: center 非有限: {center!r}")
        bias, _ = self.bias_and_derivative(center)          # 本步 bias,新 kernel 之前
        old_kdenorm, old_nker = self.kdenorm, len(self.kernels)
        self.delta = []
        log_weight = bias / self.kbt
        height = math.exp(log_weight)
        self.counter += 1
        self.sum_weights += height
        self.sum_weights2 += height * height
        neff = math.pow(1.0 + self.sum_weights, 2) / (1.0 + self.sum_weights2)
        self.kdenorm = self.sum_weights
        sigma = self.params.sigma0
        if not self.params.fixed_sigma:
            sigma = sigma * math.pow(neff * 3.0 / 4.0, -1.0 / 5.0)   # d=1
            if self.params.sigma_min is not None:
                sigma = max(sigma, self.params.sigma_min)
        height *= self.params.sigma0 / sigma
        merges = self._add_kernel(height, center, sigma)
        if not self.params.no_zed:
            ks, ds = len(self.kernels), len(self.delta)
            if ks * ks < (3 * ks * ds + 2 * ds * ds + 100):      # few_kernels(单线程)
                sum_uprob = 0.0
                for k in range(ks):
                    ck = self.kernels[k][1]
                    for kk in range(ks):
                        h2, c2, s2 = self.kernels[kk]
                        sum_uprob += self._kernel(h2, c2, s2, ck)
            else:
                delta_sum_uprob = 0.0
                for k in range(ks):
                    for dk in self.delta:
                        sign = -1.0 if dk[0] < 0 else 1.0
                        delta_sum_uprob += self._kernel(dk[0], dk[1], dk[2], self.kernels[k][1])
                        delta_sum_uprob += sign * self._kernel(self.kernels[k][0], self.kernels[k][1], self.kernels[k][2], dk[1])
                for dk in self.delta:
                    sign = -1.0 if dk[0] < 0 else 1.0
                    for ddk in self.delta:
                        delta_sum_uprob -= sign * self._kernel(ddk[0], ddk[1], ddk[2], dk[1])
                sum_uprob = self.zed * old_kdenorm * old_nker + delta_sum_uprob
            self.zed = sum_uprob / self.kdenorm / len(self.kernels)
        self.delta = []
        return {
            "bias": bias,
            "log_weight": log_weight,
            "height": height,
            "rct": self.kbt * math.log(self.sum_weights / self.counter),
            "zed": self.zed,
            "neff": neff,
            "nker": len(self.kernels),
            "merges": merges,
        }

    # ------------------------------------------------------------------ 诊断
    @property
    def neff(self) -> float:
        return math.pow(1.0 + self.sum_weights, 2) / (1.0 + self.sum_weights2)

    @property
    def rct(self) -> float:
        return self.kbt * math.log(self.sum_weights / self.counter)

    @property
    def nker(self) -> int:
        return len(self.kernels)

    # ------------------------------------------------------------------ 冻结表
    def grid_values(self, s_min: float, s_max: float, n_points: int) -> np.ndarray:
        """V 在均匀节点上的值(节点 = s_min + i·(s_max−s_min)/(n−1))。

        与参考实现同构:每个 kernel 只在自己 cutoff 盒内的节点上求值;节点累加
        严格按 kernel 顺序(循环序),因此本函数是 state 的确定性函数——
        同一 state 重放(包括从 load() 恢复)给出逐位相同的表。
        """
        if n_points < 2:
            raise ValueError(f"n_points 必须 >= 2, got {n_points}")
        if not (math.isfinite(s_min) and math.isfinite(s_max)) or not s_max > s_min:
            raise ValueError(f"非法网格范围 [{s_min}, {s_max}]")
        dx = (s_max - s_min) / (n_points - 1)
        nodes = s_min + dx * np.arange(n_points)
        p = np.zeros(n_points)
        for h, c, sig in self.kernels:            # kernel 顺序累加 ⇒ 确定性
            cell = int(math.floor((c - s_min) / dx))
            nn = int(math.ceil(math.sqrt(self.cutoff2) * sig / dx))
            lo = max(0, cell - nn)
            hi = min(n_points - 1, cell + nn)
            if lo > hi:
                continue
            idx = np.arange(lo, hi + 1)
            d = (nodes[idx] - c) / sig
            n2 = d * d
            val = np.where(n2 < self.cutoff2, h * (np.exp(-0.5 * n2) - self.val_at_cutoff), 0.0)
            p[idx] += val                          # 盒内索引唯一,+= 无重复索引问题
        prob = p / self.kdenorm
        return self.kbt * self.prefactor * np.log(prob / self.zed + self.epsilon)


__all__ = ["OPESHyperparameters", "OPESKernelBank1D", "KB_PLUMED"]
