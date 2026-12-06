"""#149 / ACCURACY-1003 A5：已提交生产盒的核对覆盖 stage / final 缓存早退与离线分析回退。

不进任何协议指纹（既有缓存不失配）：作为单独字段写进 stage 缓存、final_results.json、
analysis_context.json，复用前与当前盒比。记过且不同 ⟹ 不复用；没记 ⟹ 照常复用、标未验证。
"""
import inspect

import numpy as np
import pytest

pytest.importorskip("openmm")

import abfe_pipeline as ap
import ibs_engine as ie
import runabfe
import test_resume_reuse_contracts as t
from test_resume_reuse_contracts import _matching_conv


@pytest.mark.parametrize("recorded,current,expect", [
    (27.0, 27.0, "match"),
    (27.0, 27.0 * (1 + 1e-12), "match"),
    (27.0, 30.0, "mismatch"),
    (None, 27.0, "unverified"),
    (27.0, None, "unverified"),
])
def test_box_volume_status(recorded, current, expect):
    assert ap._production_box_volume_status(recorded, current) == expect


def _stage_result(lam, ranges, key, **extra):
    r = {"stage": "vanishing", "n_states": len(lam), "protocol_key": key,
         "lambda_path_fingerprint": ap.ABFEPipeline._lambda_path_fingerprint(lam, ranges)}
    r.update(extra)
    return r


@pytest.fixture
def validator(monkeypatch):
    monkeypatch.setattr(ap, "_stage_analysis_rejection_reason", lambda r: None)
    monkeypatch.setattr(ap.ABFEPipeline, "_assert_reusable_stage_cache_sane", lambda self, n, c: None)
    v = ap.ABFEPipeline.__new__(ap.ABFEPipeline)
    v.box_vectors = np.diag([3.0, 3.0, 3.0])
    return v


LAM, RANGES = [1.0, 0.5, 0.0], [(0, 3)]
KEY = ap._protocol_fingerprint({"kind": "test"})


def test_stage_cache_with_matching_box_is_verified(validator):
    out = validator._validate_stage_checkpoint(
        _stage_result(LAM, RANGES, KEY, production_box_volume_nm3=27.0), "vanishing", KEY, LAM, RANGES)
    assert out["production_box_volume_verified"] is True


def test_stage_cache_with_other_box_is_not_reused(validator):
    with pytest.raises(ValueError, match="生产盒体积"):
        validator._validate_stage_checkpoint(
            _stage_result(LAM, RANGES, KEY, production_box_volume_nm3=30.0), "vanishing", KEY, LAM, RANGES)


def test_legacy_stage_cache_without_box_is_reused_but_unverified(validator):
    out = validator._validate_stage_checkpoint(_stage_result(LAM, RANGES, KEY), "vanishing", KEY, LAM, RANGES)
    assert out["production_box_volume_verified"] is False


def test_final_early_return_checks_the_box_before_returning():
    src = inspect.getsource(ap.ABFEPipeline.run_full_pipeline)
    i = src.index('self._log(f"  {decoupling_scheme} 采样已完成，协议指纹一致，跳过")')
    head = src[i - 1500:i]
    assert "_production_box_volume_status(" in head and '"mismatch"' in head
    assert src.count('final["production_box_volume_nm3"] = self._production_box_volume_nm3()') == 4
    assert '"production_box_volume_nm3": self._production_box_volume_nm3(),' in src  # analysis_context


def test_window_gate_reports_unverified_when_current_box_is_unknown():
    common = (t.GOOD_SHAPE, t.LC_WIN, t.LV_WIN, t.REPAIR_POLICY, t.LSE_TOL, False,
              dict(t.EARLY_STOP_CONFIG), t.TARGET_STEPS)
    conv = _matching_conv(lj_tail_lrc_box_volume_nm3=308.0)
    unknown = ie._resume_cached_window_gate_status(conv, *common)
    known = ie._resume_cached_window_gate_status(conv, *common, current_box_volume_nm3=308.0)
    assert unknown["usable"] is True and unknown["box_volume_verified"] is False
    assert known["usable"] is True and known["box_volume_verified"] is True


def test_offline_fallback_takes_the_committed_box(tmp_path):
    assert runabfe._committed_production_box_volume_nm3(str(tmp_path), {"production_box_volume_nm3": 308.0}) == 308.0
    assert runabfe._committed_production_box_volume_nm3(str(tmp_path), {}) is None
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    np.savez(ck / ap.ABFEPipeline.PRE_EQUILIBRATION_FINAL_STATE_FILENAME,
             positions_nm=np.zeros((1, 3)), box_nm=np.diag([2.0, 3.0, 4.0]),
             identity_fingerprint=np.asarray("x"))
    assert runabfe._committed_production_box_volume_nm3(str(tmp_path), {}) == pytest.approx(24.0)
    src = inspect.getsource(runabfe._analyze_dual_leg_artifacts)
    assert "current_box_volume_nm3=_committed_production_box_volume_nm3(base_dir, expected_context)" in src
