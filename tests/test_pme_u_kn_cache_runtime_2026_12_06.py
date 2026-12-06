"""#152 / PME-RUNTIME-ID：u_kn 缓存兼容比较不看 runtime 版本串。

换节点（内核串 / python 构建串不同）时缓存应仍命中；物理身份（温度）变了照旧失配。
"""

import json

import abfe_pipeline as ap

_KW = dict(
    stage_name="decharging",
    n_states=3,
    lambdas_coul=[1.0, 0.5, 0.0],
    lambdas_vdw=[1.0, 1.0, 1.0],
    temperature_k=298.15,
    system=None,
    topology=None,
    ligand_indices=[10, 11, 12],
    boresch_params=None,
)


def _write_then_edit(tmp_path, edit):
    ap._write_pme_u_kn_meta(str(tmp_path), **_KW)
    path = ap._pme_u_kn_meta_path(str(tmp_path), _KW["stage_name"])
    meta = json.loads(open(path, encoding="utf-8").read())
    edit(meta)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def test_cache_hits_when_only_runtime_strings_differ(tmp_path):
    def edit(meta):
        meta["runtime"]["platform"] = "Linux-6.1.0-other-node-x86_64"
        meta["runtime"]["python"] = "3.12.0 (other build)"
    _write_then_edit(tmp_path, edit)
    assert ap._is_pme_u_kn_cache_compatible(str(tmp_path), **_KW)


def test_cache_misses_when_temperature_differs(tmp_path):
    def edit(meta):
        meta["temperature_k"] = 310.0
    _write_then_edit(tmp_path, edit)
    assert not ap._is_pme_u_kn_cache_compatible(str(tmp_path), **_KW)
