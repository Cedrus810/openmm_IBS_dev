"""#153 / REFINE-EXTRA-LAYER：`stage2_refine_extra_points_per_segment` 归 preopt 采样层。

它是 pilot 陡段里真跑的额外探针点数（`_refine_pilot_grid_in_steep_segments`）⟹ 改它，
旧 pilot 测量不可复用。原先归派生层 ⟹ resume 时走离线重算、新值不生效、新指纹照写。
修后：改它 = 采样层失配（重跑 pilot）；payload 里照旧有这个键 ⟹ 既有指纹不变。
"""

import pytest

import abfe_pipeline as ap

pytestmark = pytest.mark.cpu_only

_BASE = {
    "kind": "dual_lambda_preopt",
    "pilot_traversal": ap.PILOT_TRAVERSAL_SEMANTICS,
    "pilot_n_steps_per_state": 15000,
    "stage2_final_n_states": 16,
    "stage2_window_min_states": 4,
    "stage2_window_max_states": 5,
    "stage2_refine_extra_points_per_segment": 4,
}


def test_changing_refine_points_fails_the_sampling_layer():
    s_base, d_base = ap._split_preopt_protocol_key(_BASE)
    s_new, d_new = ap._split_preopt_protocol_key(dict(_BASE, stage2_refine_extra_points_per_segment=8))
    assert s_base != s_new, "改加密探针点数必须让采样层失配（重跑 pilot）"
    assert d_base == d_new, "不该再走派生层离线重算"


def test_refine_points_stay_in_the_preopt_payload_table():
    """payload 按 `_PREOPT_DERIVED_PATH_KEYS` 铺键：键留在表里 ⟹ 既有指纹逐位不变。"""
    assert "stage2_refine_extra_points_per_segment" in ap._PREOPT_DERIVED_PATH_KEYS


def test_legacy_key_missing_equals_explicit_none():
    """旧指纹缺这个键 ≡ 新指纹里值为 None（不设），不引起采样层失配。"""
    legacy = {k: v for k, v in _BASE.items() if k != "stage2_refine_extra_points_per_segment"}
    s_legacy, _ = ap._split_preopt_protocol_key(legacy)
    s_none, _ = ap._split_preopt_protocol_key(dict(_BASE, stage2_refine_extra_points_per_segment=None))
    assert s_legacy == s_none
