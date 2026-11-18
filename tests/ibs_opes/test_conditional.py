"""Milestone C:conditional.py(π_k 加权估计逐态 CV 分布 → λ-dependent bias)在解析 toy 上的检验。

toy(E0 一维版):s 即"水合数",K=6 个 λ 态
    V_k(s) = H·(((s−10)/5)² − 1)² + τ_k·(s−10)/5,  H = 12 kJ/mol,τ_k 从 +6(高 λ,偏干)线性到 −6(低 λ,偏湿)
干盆 s≈5、湿盆 s≈15,偏好在窗口中间翻转(施工文档 §1.2 的现象)。p_k ∝ exp(−βV_k)、F_k 用细网格积分精确得到。
样本:无偏 IBS 混合(f_k = F_k ⇒ 各态等占比)的精确独立抽样(先抽 k 再逆 CDF 抽 s),固定种子。

容差都按统计误差设(5σ),σ 由同一批样本算出;不是拍脑袋的阈值。
"""

from __future__ import annotations

import numpy as np
import pytest

from ibs_opes.conditional import (
    build_conditional_bias,
    ibs_generator_reduced,
    kish_ess,
    kt_kj_mol,
    responsibilities,
    state_log_weights,
    weighted_kde,
    well_tempered_bias,
)

pytestmark = pytest.mark.cpu_only

T = 300.0
KT = kt_kj_mol(T)
K = 6
H = 12.0
TAU = np.linspace(6.0, -6.0, K)
FINE = np.linspace(-2.0, 22.0, 24001)          # 积分 / 逆 CDF 网格,ds = 1e-3
DS = FINE[1] - FINE[0]
BARRIER = 15.0
BANDWIDTH = 0.5
TABLE = dict(s_min=-2.0, s_max=22.0, n_points=481)


def v_states(s: np.ndarray) -> np.ndarray:
    x = (np.asarray(s)[:, None] - 10.0) / 5.0
    return H * (x * x - 1.0) ** 2 + TAU[None, :] * x


def exact_densities() -> tuple[np.ndarray, np.ndarray]:
    """p_k 在 FINE 上(各自归一),与 F_k(kJ/mol)。"""
    v = v_states(FINE)
    a = -v / KT
    z = np.exp(a - a.max(axis=0)) .sum(axis=0) * DS
    f = -KT * (np.log(z) + a.max(axis=0))
    p = np.exp(a + f[None, :] / KT)
    return p, f


@pytest.fixture(scope="module")
def samples():
    p, f = exact_densities()
    rng = np.random.default_rng(20261117)
    n = 120000
    ks = rng.integers(0, K, size=n)
    cdf = np.cumsum(p, axis=0) * DS
    cdf /= cdf[-1:, :]
    s = np.empty(n)
    for k in range(K):
        idx = ks == k
        s[idx] = np.interp(rng.uniform(size=int(idx.sum())), cdf[:, k], FINE)
    u = v_states(s) / KT
    g = ibs_generator_reduced(u, f, T)            # 无偏 IBS,f_k = F_k
    return {"s": s, "u": u, "g": g, "f": f, "p": p}


# ------------------------------------------------------------- 权重路径一致


def test_weight_paths_agree(samples) -> None:
    """一般式 exp(−u_k + g) 与 π_k 路径(无偏、V1 全局偏置两种)给出同一逐态权重。"""
    u, f, s = samples["u"], samples["f"], samples["s"]
    lw_general = state_log_weights(u, samples["g"])
    pi = responsibilities(u, f, T)
    lw_pi = np.log(pi) - np.log(pi.sum(axis=0))[None, :]
    assert np.max(np.abs(lw_general - lw_pi)) < 1e-9

    b = 4.0 * np.sin(0.5 * s)                     # 任意 V1 全局偏置
    lw_v1 = state_log_weights(u, ibs_generator_reduced(u, f, T, bias_kj_mol=b))
    a = np.log(pi) + b[:, None] / KT
    lw_v1_pi = a - np.log(np.exp(a).sum(axis=0))[None, :]
    assert np.max(np.abs(lw_v1 - lw_v1_pi)) < 1e-9


# --------------------------------------------- π_k 加权 KDE 还原逐态分布


def test_pi_weighted_kde_recovers_state_densities(samples) -> None:
    """p̂_k 与"精确 p_k 卷同一高斯核"之差在 5σ 内(σ = 点估计统计误差,用 ESS_k)。"""
    s, lw = samples["s"], state_log_weights(samples["u"], samples["g"])
    grid = np.linspace(0.0, 20.0, 201)
    p_hat = weighted_kde(s, lw, grid, BANDWIDTH)
    ess = kish_ess(lw)
    kern = np.exp(-0.5 * ((grid[:, None] - FINE[None, :]) / BANDWIDTH) ** 2) / (BANDWIDTH * np.sqrt(2 * np.pi))
    p_h = kern @ samples["p"] * DS
    r_k = 1.0 / (2.0 * np.sqrt(np.pi))           # 高斯核的 ∫K²
    sigma = np.sqrt(np.maximum(p_h, 1e-12) * r_k / (ess[None, :] * BANDWIDTH))
    z = np.abs(p_hat - p_h) / sigma
    assert np.max(z) < 5.0, f"max z = {np.max(z):.2f}"
    # 物理现象确实在 toy 里:高 λ 偏干、低 λ 偏湿
    dry = grid < 10.0
    frac_dry = (p_h[dry].sum(axis=0)) / p_h.sum(axis=0)
    assert frac_dry[0] > 0.9 and frac_dry[-1] < 0.1


# ---------------------------------------------- well-tempered 公式与符号


def test_well_tempered_bias_gives_p_to_one_over_gamma(samples) -> None:
    """精确 p_k 进 → p_k·exp(−βB̃_k) ∝ p_k^{1/γ}(ε 可忽略处),逐态。"""
    p = samples["p"]
    bt = well_tempered_bias(p, T, BARRIER)
    gamma = BARRIER / KT
    eps = np.exp(-BARRIER / ((1 - 1 / gamma) * KT))
    pm = p.max(axis=0, keepdims=True)
    # resid = (1−1/γ)[ln p_max − ln(1 + ε p_max/p)]:在 p > 100·ε·p_max 处 ptp ≤ (1−1/γ)·ln(1.01)(精确上界)
    # (2026-11-17 更正:原写 1e4·ε,而 ε ≈ 7.4e-4 时 1e4·ε > 1,区域为空集)
    region = p > 100.0 * eps * pm
    resid = np.log(p) - bt / KT - np.log(p) / gamma
    bound = (1.0 - 1.0 / gamma) * np.log(1.01) + 1e-12
    for k in range(K):
        r = resid[region[:, k], k]
        assert r.size > 1000, f"state {k}: 比较区域只有 {r.size} 点"
        assert np.ptp(r) <= bound, f"state {k}: ptp {np.ptp(r)} > {bound}"
    # 值域 [−ΔE, (1−1/γ)·kT·ln(1+ε)](模块文档串;2026-11-17 更正:原上界误写 1e-9,实际 ≈1.5e-3 kJ/mol)
    upper = (1.0 - 1.0 / gamma) * KT * np.log1p(eps)
    assert np.all(bt <= upper + 1e-12) and np.all(bt >= -BARRIER - 1e-9)
    assert np.max(bt) == pytest.approx(upper, rel=1e-12)
    # 符号:高概率处偏置高(≈0)、低概率处被压低
    k_dry = 0
    assert bt[np.argmax(p[:, k_dry]), k_dry] > bt[np.argmin(np.abs(FINE - 15.0)), k_dry] + 5.0


# --------------------------------- gauge:各 λ 占比不变(与 V1 全局偏置对照)


def _occupancy_under(bias_fine: np.ndarray, p: np.ndarray) -> np.ndarray:
    """f_k = F_k 时,生成势 G = −kT ln Σ_k exp(−β(V_k − F_k + B_k)) 下态 k 的占比 ∝ ⟨exp(−βB_k)⟩_k。"""
    m = (p * np.exp(-bias_fine / KT)).sum(axis=0) * DS
    return m / m.sum()


def test_gauge_preserves_lambda_occupancy_unlike_global_bias(samples) -> None:
    s, lw = samples["s"], state_log_weights(samples["u"], samples["g"])
    p = samples["p"]
    cb = build_conditional_bias(s, lw, bandwidth=BANDWIDTH, temperature_k=T, barrier_kj_mol=BARRIER, **TABLE)
    b_fine = np.stack([np.interp(FINE, cb.grid, cb.bias[:, k]) for k in range(K)], axis=1)

    # 精确积分下 kT ln⟨e^{−βB_k}⟩_k 应为 0;误差来自 C_k 的样本估计,σ 由样本算
    y = np.exp(-cb.bias_at(s) / KT)
    w = np.exp(lw)
    ybar = (w * y).sum(axis=0)
    sd_ln = np.sqrt((w * w * (y / ybar[None, :] - 1.0) ** 2).sum(axis=0))
    ln_exact = np.log((p * np.exp(-b_fine / KT)).sum(axis=0) * DS)
    assert np.all(np.abs(ln_exact) < 5.0 * sd_ln + 1e-3), f"ln⟨e^-βB⟩ = {ln_exact}, 5σ = {5 * sd_ln}"

    occ_v2 = _occupancy_under(b_fine, p)
    assert np.max(np.abs(occ_v2 * K - 1.0)) < 0.05, occ_v2   # 均匀 1/K(f_k 不用重平衡)

    # 对照:V1 全局偏置(从混合分布学一个 B,所有态同用,f_k 不动)会把 λ 占比推歪
    lw_mix = np.full((s.size, 1), -np.log(s.size))
    b1 = build_conditional_bias(s, lw_mix, bandwidth=BANDWIDTH, temperature_k=T, barrier_kj_mol=BARRIER,
                                gauge="none", **TABLE)
    b1_fine = np.repeat(np.interp(FINE, b1.grid, b1.bias[:, 0])[:, None], K, axis=1)
    occ_v1 = _occupancy_under(b1_fine, p)
    # (2026-11-17 更正:原断言 max/min > 1.5 是无依据的阈值,实测 1.33)
    # 判据:V1 偏离均匀的幅度落在 V2 的容差带(0.05)之外,且 ≥ V2 实际偏离的 10 倍
    dev_v1 = np.max(np.abs(occ_v1 * K - 1.0))
    dev_v2 = np.max(np.abs(occ_v2 * K - 1.0))
    assert dev_v1 > 0.05 and dev_v1 > 10.0 * dev_v2, (occ_v1, occ_v2)


# --------------------------------------------------------------- 极限


def test_identical_states_give_identical_bias() -> None:
    """所有态相同 ⇒ 所有 B_k 逐位相同(V2 退化为 V1 的偏置构造层面)。"""
    rng = np.random.default_rng(7)
    s = rng.normal(10.0, 3.0, size=5000)
    u = np.repeat((0.5 * ((s - 10.0) / 3.0) ** 2)[:, None], 3, axis=1)
    lw = state_log_weights(u, ibs_generator_reduced(u, [0.0, 0.0, 0.0], T))
    cb = build_conditional_bias(s, lw, s_min=-10.0, s_max=30.0, n_points=201, bandwidth=0.5,
                                temperature_k=T, barrier_kj_mol=BARRIER)
    assert np.array_equal(cb.bias[:, 0], cb.bias[:, 1]) and np.array_equal(cb.bias[:, 0], cb.bias[:, 2])


def test_out_of_range_is_an_error_not_clamped(samples) -> None:
    s, lw = samples["s"], state_log_weights(samples["u"], samples["g"])
    with pytest.raises(ValueError, match="表范围外"):
        # [4, 16] 一定有样本在外(干盆 s≈5、宽 ≈0.8;2026-11-17 更正:原 [0, 20] 实际覆盖全部样本)
        build_conditional_bias(s, lw, s_min=4.0, s_max=16.0, n_points=201, bandwidth=BANDWIDTH,
                               temperature_k=T, barrier_kj_mol=BARRIER)
    cb = build_conditional_bias(s, lw, bandwidth=BANDWIDTH, temperature_k=T, barrier_kj_mol=BARRIER, **TABLE)
    with pytest.raises(ValueError, match="超出表范围"):
        cb.bias_at(np.array([25.0]))
    tables = cb.to_frozen_tables("toy-v2")
    assert len(tables) == K and tables[0].n_points == TABLE["n_points"]
