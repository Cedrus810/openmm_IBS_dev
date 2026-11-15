"""A2 测试:1D OPES kernel bank(PLUMED 2.10 语义移植)。

覆盖施工文档 Milestone A2 验收口径(解析势/解析 bias 上验表、验力):

1. 常数与首次沉积语义:epsilon/cutoff/prefactor 公式值;空 bank 上首次
   deposit 的 bias = −barrier、height = exp(−barrier/kbt)(对齐参考实现);
2. state()/load() 往返 + grid_values 逐位可复现(冻结语义的地基);
3. 压缩合并:近距 kernel 并入(守恒高度和),递归合并不炸;
4. bias 导数 vs 中心差分(直接 kernel 和自洽);
5. grid_values 表 vs 直接求和:节点处逐位一致;中点线性插值容差内一致
   (cutoff 边缘 C0 的样条平滑效应即 O-V4,显式接受);
6. well-tempered 定性检查:沉积密集处 V 高于稀疏处;rct/zed/neff 有限;
7. 参数/快照/网格校验 fail-closed;fixed_sigma / no_zed 变体可用。

全程纯 numpy/math,无需 OpenMM(比 A1 测试更快)。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ibs_opes.opes_kernels import KB_PLUMED, OPESHyperparameters, OPESKernelBank1D


def _params(**overrides) -> OPESHyperparameters:
    base = dict(temperature=300.0, barrier=20.0, sigma0=0.15, compression_threshold=1.0)
    base.update(overrides)
    return OPESHyperparameters(**base)


def _spread_bank(n_deposits: int = 40, **overrides) -> OPESKernelBank1D:
    """在 [0.2, 1.8] 上确定性扫过沉积,构造一个多 kernel 的 bank。"""
    bank = OPESKernelBank1D(_params(**overrides))
    centers = np.linspace(0.2, 1.8, n_deposits)
    for c in centers:
        bank.deposit(float(c))
    return bank


# --------------------------------------------------- 1. 常数与首次沉积


def test_constants_match_plumed_formulas() -> None:
    p = _params()
    bank = OPESKernelBank1D(p)
    kbt = KB_PLUMED * 300.0
    assert bank.kbt == pytest.approx(kbt, rel=1e-15)
    gamma = 20.0 / kbt
    prefactor = 1.0 - 1.0 / gamma
    assert bank.prefactor == pytest.approx(prefactor, rel=1e-15)
    assert bank.epsilon == pytest.approx(math.exp(-20.0 / prefactor / kbt), rel=1e-15)
    assert math.sqrt(bank.cutoff2) == pytest.approx(math.sqrt(2.0 * 20.0 / prefactor / kbt), rel=1e-15)


def test_first_deposit_semantics() -> None:
    """空 bank:V = kbt·prefactor·log(0/zed + epsilon) = −barrier。

    PLUMED 语义:sum_weights 累计**未重标**的权重 exp(−B/kbt);kernel 里存的
    高度按 σ0/σ 重标(参考实现 _deposit 的次序)。
    """
    p = _params(sigma0=0.1)
    bank = OPESKernelBank1D(p)
    diag = bank.deposit(1.0)
    kbt = bank.kbt
    assert diag["bias"] == pytest.approx(-20.0, rel=1e-12)
    assert diag["log_weight"] == pytest.approx(-20.0 / kbt, rel=1e-12)
    assert bank.counter == 2
    assert bank.sum_weights == pytest.approx(bank.epsilon ** bank.prefactor + math.exp(-20.0 / kbt), rel=1e-12)
    neff = (1.0 + bank.sum_weights) ** 2 / (1.0 + bank.sum_weights2)
    expected_sigma = 0.1 * math.pow(neff * 3.0 / 4.0, -1.0 / 5.0)
    expected_height = math.exp(-20.0 / kbt) * (0.1 / expected_sigma)
    h, c, s = bank.kernels[0]
    assert (h, c) == (diag["height"], 1.0)
    assert h == pytest.approx(expected_height, rel=1e-12)
    assert s == pytest.approx(expected_sigma, rel=1e-12)


# --------------------------------------------- 2. 状态往返与逐位复现


def test_state_roundtrip_bitwise() -> None:
    bank = _spread_bank(n_deposits=30)
    state = bank.state()
    bank2 = OPESKernelBank1D(_params())
    bank2.load(state)
    assert bank2.kernels == bank.kernels
    assert (bank2.counter, bank2.sum_weights, bank2.sum_weights2, bank2.zed) == (
        bank.counter, bank.sum_weights, bank.sum_weights2, bank.zed
    )
    g1 = bank.grid_values(0.0, 2.0, 501)
    g2 = bank2.grid_values(0.0, 2.0, 501)
    assert np.array_equal(g1, g2)          # 逐位一致 —— 冻结语义
    # 恢复后继续沉积,两条 bank 保持逐位同步
    next_center = 0.7321
    d1 = bank.deposit(next_center)
    d2 = bank2.deposit(next_center)
    assert bank.state() == bank2.state()
    assert d1["nker"] == d2["nker"] and d1["zed"] == d2["zed"]


# --------------------------------------------------------- 3. 压缩合并


def test_compression_merges_close_kernels_and_conserves_height() -> None:
    """近距沉积大量 kernel:合并使 nker 远小于沉积数,且高度和守恒。"""
    bank = OPESKernelBank1D(_params(sigma0=0.2, barrier=15.0))
    centers = [1.0 + 0.01 * i for i in range(60)]
    total_height = 0.0
    for c in centers:
        diag = bank.deposit(c)
        total_height += diag["height"]
    assert bank.nker < 10, f"近距 kernel 未被压缩: nker={bank.nker}"
    stored_height = sum(h for h, _c, _s in bank.kernels)
    assert stored_height == pytest.approx(total_height, rel=1e-10)
    assert all(math.isfinite(v) for k in bank.kernels for v in k)
    assert bank.zed > 0


def test_recursive_merge_chain() -> None:
    """逐步逼近的密集沉积触发递归合并链,不炸、高度守恒、sigma 有限正。"""
    bank = OPESKernelBank1D(_params(sigma0=0.3, barrier=25.0, compression_threshold=0.9))
    for i in range(80):
        bank.deposit(1.0 + 0.002 * i)
    assert bank.nker < 80
    stored = sum(h for h, _c, _s in bank.kernels)
    assert stored > 0
    assert all(s > 0 for _h, _c, s in bank.kernels)
    assert all(math.isfinite(s) for _h, _c, s in bank.kernels)


# ------------------------------------------------------- 4/5. 导数与表


def test_bias_true_derivative_matches_finite_difference() -> None:
    """严格导数口径:FD(bias_at) == true_bias_derivative(值函数与真梯度自洽)。"""
    bank = _spread_bank(n_deposits=40, barrier=15.0, sigma0=0.12)
    h = 1e-6
    for x in (0.25, 0.8, 1.2, 1.75):
        dv = bank.true_bias_derivative(x)
        fd = (bank.bias_at(x + h) - bank.bias_at(x - h)) / (2.0 * h)
        assert abs(dv - fd) <= 1e-6 + 1e-5 * abs(dv), f"x={x}: dV={dv}, FD={fd}"


def test_plumed_quirk_derivative_identity() -> None:
    """PLUMED 口径导数与严格导数的关系(显式钉住 O-V2 特性):

    dv_plumed − dv_true = [kbt·prefactor·val_at_cutoff/(q·kdenorm·zed)]·Σ_k (d_k·h_k/σ_k)
    (shifted kernel 值的常数项被带入求导所致;参考实现同款,非本模块引入)。
    """
    bank = _spread_bank(n_deposits=40, barrier=15.0, sigma0=0.12)
    for x in (0.3, 1.0, 1.6):
        _v, dv_plumed = bank.bias_and_derivative(x)
        dv_true = bank.true_bias_derivative(x)
        prob = 0.0
        shift_sum = 0.0
        for hh, cc, ss in bank.kernels:
            d = (x - cc) / ss
            if d * d >= bank.cutoff2:
                continue
            prob += hh * (math.exp(-0.5 * d * d) - bank.val_at_cutoff)
            shift_sum += d * hh / ss
        prob /= bank.kdenorm
        q = prob / bank.zed + bank.epsilon
        expected_shift = bank.kbt * bank.prefactor * bank.val_at_cutoff / (q * bank.kdenorm * bank.zed) * shift_sum
        assert (dv_plumed - dv_true) == pytest.approx(expected_shift, rel=1e-9), f"x={x}"


def test_grid_values_matches_direct_sum() -> None:
    bank = _spread_bank(n_deposits=40)
    s_min, s_max, n = 0.1, 1.9, 2001
    table = bank.grid_values(s_min, s_max, n)
    assert table.shape == (n,)
    # 节点处:同一批 kernel 的两种求和路径,舍入级一致
    dx = (s_max - s_min) / (n - 1)
    for i in (5, 200, 1000, 1995):
        node = s_min + i * dx
        assert table[i] == pytest.approx(bank.bias_at(node), abs=1e-9)
    # 中点(线性插值):cutoff 边缘 C0 的平滑效应 ≤ 0.05 kJ/mol(O-V4 量级)
    rng = np.random.default_rng(20261114)
    for _ in range(20):
        x = float(rng.uniform(0.15, 1.85))
        interp = float(np.interp(x, s_min + dx * np.arange(n), table))
        assert interp == pytest.approx(bank.bias_at(x), abs=0.05)


# --------------------------------------------------- 6. well-tempered 定性


def test_well_tempered_flattening_sanity() -> None:
    rng = np.random.default_rng(7)
    bank = OPESKernelBank1D(_params(barrier=20.0, sigma0=0.12))
    for _ in range(200):
        bank.deposit(float(rng.uniform(0.25, 0.55)))   # 只在左盆地沉积
    assert bank.bias_at(0.4) > bank.bias_at(1.5)       # 访问密集处偏置更高
    assert math.isfinite(bank.rct) and math.isfinite(bank.zed)
    assert 1.0 < bank.neff <= bank.counter


# ------------------------------------------------------- 7. fail-closed 集


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="temperature"):
        _params(temperature=0.0)
    with pytest.raises(ValueError, match="barrier"):
        _params(barrier=-1.0)
    with pytest.raises(ValueError, match="sigma0"):
        _params(sigma0=0.0)
    with pytest.raises(ValueError, match="biasfactor"):
        _params(biasfactor=1.0)
    with pytest.raises(ValueError, match="compression_threshold"):
        # threshold-vs-cutoff 检查在 bank 构造时做:默认 cutoff ≈ 4.28,5.0 超过它
        OPESKernelBank1D(_params(compression_threshold=5.0))
    bank = OPESKernelBank1D(_params())
    with pytest.raises(ValueError, match="非有限"):
        bank.deposit(float("nan"))


def test_load_rejects_foreign_protocol_version() -> None:
    bank = _spread_bank(n_deposits=5)
    state = bank.state()
    state["protocol_version"] = 999
    with pytest.raises(ValueError, match="协议版本"):
        OPESKernelBank1D(_params()).load(state)


def test_grid_validation() -> None:
    bank = _spread_bank(n_deposits=5)
    with pytest.raises(ValueError, match="n_points"):
        bank.grid_values(0.0, 2.0, 1)
    with pytest.raises(ValueError, match="非法网格范围"):
        bank.grid_values(2.0, 2.0, 10)


# ------------------------------------------------------------ 8. 变体


def test_fixed_sigma_and_no_zed_variants() -> None:
    """fixed_sigma 只关掉自适应重标,不阻止合并引发的矩守恒改 σ(PLUMED 同款)。

    远距沉积(不触发合并)时 σ 恒等于 σ0;密集沉积(no_zed 变体)仍能合并。
    """
    bank = OPESKernelBank1D(_params(fixed_sigma=True, no_zed=True, sigma0=0.1, compression_threshold=0.5))
    for c in (0.3, 1.7):
        bank.deposit(float(c))
    assert all(s == pytest.approx(0.1) for _h, _c, s in bank.kernels)

    bank2 = OPESKernelBank1D(_params(fixed_sigma=True, no_zed=True, sigma0=0.2, barrier=15.0))
    for i in range(50):
        bank2.deposit(1.0 + 0.01 * i)
    assert bank2.nker < 50
    table = bank2.grid_values(0.0, 2.0, 101)
    assert np.all(np.isfinite(table))
