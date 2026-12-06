"""#146 / ACCURACY-1003 A1：AIBS 轮次账本绑定 vanishing 采样协议与已提交生产盒。

- 新账本记 `sampling_identity`；resume 时协议或盒变了 ⟹ 拒绝续用（与布局变了同一处理），旧段不被复用。
- 旧账本没记 ⟹ 标 `unverified_legacy`，不补写当前身份。
- 段产物自己记的协议 / 盒（convergence json）与当前不同 ⟹ 证据重算与 finalize 合并前拒绝混用。
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymbar")

import abfe_pipeline as ap

ROOT = Path(__file__).resolve().parents[1]


def _harness():
    spec = importlib.util.spec_from_file_location(
        "stage2_controller_harness_146", ROOT / "tests/test_stage2_rounds_controller_2026_09_25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _key(temperature_K):
    return ap._protocol_fingerprint({"kind": "dual_lambda_stage", "stage_name": "vanishing",
                                     "temperature_K": temperature_K, "run_config": {}})


def _stub(h, tmp_path, temperature_K=298.15, box=3.0):
    stub = h._Stub(tmp_path)
    stub._analysis_stage_protocols = {"vanishing": _key(temperature_K)}
    stub.box_vectors = np.diag([box, box, box])
    return stub


def test_new_ledger_records_the_identity(tmp_path):
    h = _harness()
    out = h._run(_stub(h, tmp_path), h._FakeEngine(tmp_path), stage2_lcr_max_rounds=1)
    ident = out["ledger"]["sampling_identity"]
    assert ident["stage_sampling_identity_sha256"] == ap._stage_sampling_identity_sha256(_key(298.15))
    assert ident["production_box_volume_nm3"] == pytest.approx(27.0)


@pytest.mark.parametrize("change", [{"temperature_K": 310.0}, {"box": 3.1}])
def test_protocol_or_box_change_refuses_to_reuse_old_segments(tmp_path, change):
    h = _harness()
    engine = h._FakeEngine(tmp_path)
    h._run(_stub(h, tmp_path), engine, stage2_lcr_max_rounds=1)
    n_calls = len(engine.calls)
    with pytest.raises(RuntimeError, match="采样协议 / 生产盒与当前不同"):
        h._run(_stub(h, tmp_path, **change), engine, stage2_lcr_max_rounds=1)
    assert len(engine.calls) == n_calls          # 没开新段，也没复用旧段出结果


def test_same_protocol_resumes_without_resampling(tmp_path):
    h = _harness()
    engine = h._FakeEngine(tmp_path)
    h._run(_stub(h, tmp_path), engine, stage2_lcr_max_rounds=1)
    n_calls = len(engine.calls)
    h._run(_stub(h, tmp_path), engine, stage2_lcr_max_rounds=1)
    assert len(engine.calls) == n_calls


def test_legacy_ledger_is_marked_unverified_and_not_restamped(tmp_path):
    h = _harness()
    stub = _stub(h, tmp_path)
    engine = h._FakeEngine(tmp_path)
    out = h._run(stub, engine, stage2_lcr_max_rounds=1)
    ledger = out["ledger"]
    ledger.pop("sampling_identity")
    stub._stage2_rounds_ledger_save(out["ledger_path"], ledger)
    out2 = h._run(_stub(h, tmp_path, temperature_K=310.0), engine, stage2_lcr_max_rounds=1)
    assert out2["ledger"]["sampling_identity_status"] == "unverified_legacy"
    assert "sampling_identity" not in out2["ledger"]


def test_segment_recorded_protocol_mismatch_is_refused_before_merging(tmp_path):
    h = _harness()
    stub = _stub(h, tmp_path)
    engine = h._FakeEngine(tmp_path)
    out = h._run(stub, engine, stage2_lcr_max_rounds=1)
    seg_dir, _ = stub._stage2_segment_dirs(str(tmp_path / "vanishing"), stub.checkpoint_dir, 2)
    conv = Path(seg_dir) / "dual_window_0_vdw_convergence.json"
    conv.write_text(json.dumps({"stage_protocol_key": _key(310.0), "lj_tail_lrc_box_volume_nm3": 27.0}))
    ledger = out["ledger"]
    ledger["rounds"][-1]["evidence"] = None          # 迫使证据从段产物重算
    stub._stage2_rounds_ledger_save(out["ledger_path"], ledger)
    with pytest.raises(RuntimeError, match="段 2 窗口 0 的采样协议"):
        h._run(stub, engine, stage2_lcr_max_rounds=1)
    conv.write_text(json.dumps({"stage_protocol_key": _key(298.15), "lj_tail_lrc_box_volume_nm3": 27.0}))
    assert stub._stage2_rounds_check_segment_identity(
        str(tmp_path / "vanishing"), stub.checkpoint_dir, 0, 2) == "match"
