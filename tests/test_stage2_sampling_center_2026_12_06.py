"""#148 / ACCURACY-1003 A4：补段中心用实际采样态的合并 F_k，不用含 LJ 尾项的目标态 F_k。

改编自 2026-10-20 方法核查（docs/archive/method_audit_20261020/）里中心映射那部分测试；
去相关 fallback 那部分不在本次范围。规范保持「首态为 0」（未采用补丁里的均值归零）。
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymbar")

import stage2_rounds as sr
import stage2_rounds_evidence as sre

ROOT = Path(__file__).resolve().parents[1]
KT = 2.494


def evidence(sampling_f, target_f=None, **kw):
    n = len(sampling_f)
    values = dict(window=0, lambdas_vdw=list(np.linspace(1, .2, n)),
                  state_ess=[100.] * n, top1pct_weight=.1, sigma_mbar_kJ=.1,
                  loo_delta_f_kJ=[0., 4., 8.], n_independent_seeds=3,
                  merged_f_k_kJ=list(sampling_f if target_f is None else target_f),
                  merged_sampling_f_k_kJ=list(sampling_f))
    values.update(kw)
    return sr.WindowEvidence(**values)


def normal_mixture(centers, offsets, n=1200, seed=19):
    """精确抽样：各态配分函数相等的谐振子混合。"""
    rng = np.random.default_rng(seed)
    p = np.exp((offsets - np.max(offsets)) / KT)
    p /= p.sum()
    comp = rng.choice(len(centers), size=n, p=p)
    x = rng.normal(np.asarray(centers)[comp], 1.)
    return .5 * KT * (x[None, :] - np.asarray(centers)[:, None]) ** 2


def test_tail_constants_drop_out_of_the_center_and_flatten_populations():
    c = np.array([0., 1.4, 2.4])
    f = np.zeros(3)
    u = normal_mixture([0., .5, 1.], f)
    result = sre.window_evidence_numbers([u], [u + c[:, None]], [f], KT)
    phys = np.array(result["merged_f_k_kJ"])
    samp = np.array(result["merged_sampling_f_k_kJ"])
    np.testing.assert_allclose(phys - samp, c - c[0], atol=1e-12)
    chosen, _ = sr._next_center(evidence(samp, phys), 50.)
    np.testing.assert_allclose(chosen, samp, atol=1e-12)
    np.testing.assert_allclose(samp, 0., atol=.12)          # 各态配分函数相等
    assert abs(np.exp((chosen[-1] - chosen[0]) / KT) - 1.) < .08
    assert np.exp((phys[-1] - phys[0]) / KT) > 2.3          # 旧口径会带 ~2.6 倍的倾斜


def test_trust_region_compares_the_sampling_center_with_the_anchor():
    anchor = np.array([0., 1., 2.])
    c = np.array([0., 10., 20.])
    out, kind = sr._next_center(evidence(anchor, anchor + c, state_ess=[10.] * 3,
                                         anchor_f_k_kJ=anchor.tolist(), trust_radius_kJ=.25), 50.)
    assert kind == sr.CENTER_MERGED
    np.testing.assert_allclose(out, anchor)


def test_outer_like_residual_uses_actual_sampling_energies():
    # S_k = .5 kT (x − μ_k)² 配分函数相等；目标 U_k = .5 kT x² + c_k，二者之差随 x 变（像 outer 残差）。
    centers = np.array([-.5, 0., .5])
    c = np.array([0., 1., 2.])
    rng = np.random.default_rng(7)
    x = rng.normal(centers[rng.integers(0, 3, size=2400)], 1.)
    samp = .5 * KT * (x[None, :] - centers[:, None]) ** 2
    target = np.broadcast_to(.5 * KT * x[None, :] ** 2, (3, len(x))) + c[:, None]
    result = sre.window_evidence_numbers([samp], [target], [np.zeros(3)], KT)
    np.testing.assert_allclose(result["merged_f_k_kJ"], c - c[0], atol=1e-12)
    np.testing.assert_allclose(result["merged_sampling_f_k_kJ"], 0., atol=.1)
    assert np.ptp(target[0] - samp[0]) > KT


@pytest.mark.parametrize("bad", [[0., float("nan")], [0., float("inf")], [0.], None])
def test_missing_nonfinite_or_mismatched_sampling_center_is_rejected(bad):
    with pytest.raises(ValueError, match="采样态"):
        sr._next_center(evidence([0., 1.], merged_sampling_f_k_kJ=bad), 50.)


def _harness():
    spec = importlib.util.spec_from_file_location(
        "stage2_controller_harness", ROOT / "tests/test_stage2_rounds_controller_2026_09_25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tail_engine(harness, tmp_path):
    class TailEngine(harness._FakeEngine):
        def __call__(self, *args, **kw):
            result = super().__call__(*args, **kw)
            (window,) = kw["_only_window_indices"]
            directory = Path(kw["_output_dir_override"] or (tmp_path / "vanishing"))
            p = directory / f"dual_window_{window}_vdw_energies.npy"
            target = np.load(p)
            np.save(p, target + np.linspace(0., 100., target.shape[0])[:, None])
            return result
    return TailEngine(tmp_path)


def test_pipeline_plans_round_two_from_sampling_f_k(tmp_path):
    h = _harness()
    out = h._run(h._Stub(tmp_path), _tail_engine(h, tmp_path),
                 stage2_lcr_trust_min_ess=0., stage2_lcr_max_rounds=2)
    ledger = out["ledger"]
    first = ledger["rounds"][0]["evidence"]["1"]
    physical = np.array(first["merged_f_k_kJ"])
    sampling = np.array(first["merged_sampling_f_k_kJ"])
    np.testing.assert_allclose(physical - sampling, [0., 100.], atol=1e-10)
    assert ledger["rounds"][1]["center_f_k_definition"] == "sampling_states_merged_f_k"
    new = next(s for s in ledger["rounds"][1]["specs"] if s["window"] == 1)
    np.testing.assert_allclose(new["center_f_k_kJ"], sampling, atol=1e-10)


def test_old_evidence_without_sampling_f_k_is_recomputed_from_segments(tmp_path):
    """旧账本（evidence v1，无 merged_sampling_f_k_kJ）续跑：从段产物重算证据，不报错、不重采。"""
    h = _harness()
    stub = h._Stub(tmp_path)
    engine = h._FakeEngine(tmp_path)
    out = h._run(stub, engine, stage2_lcr_max_rounds=1)
    ledger = out["ledger"]
    for ev in ledger["rounds"][-1]["evidence"].values():
        if ev:
            ev.pop("merged_sampling_f_k_kJ")
            ev["protocol_version"] = 1
    stub._stage2_rounds_ledger_save(out["ledger_path"], ledger)
    n_calls = len(engine.calls)
    out2 = h._run(stub, engine, stage2_lcr_max_rounds=1)
    assert len(engine.calls) == n_calls
    for ev in out2["ledger"]["rounds"][-1]["evidence"].values():
        if ev:
            assert "merged_sampling_f_k_kJ" in ev and ev["protocol_version"] == 2
