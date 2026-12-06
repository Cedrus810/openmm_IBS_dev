"""#154 / BORESCH-K-RESUME：resume 命中 boresch_{source}.json 时，K 覆盖变了要重新生成。

原先缓存命中先 return，`boresch_fixed_k_angle_kj_per_mol_rad2` 的新设 / 改值 / 删掉都不生效。
修后：缓存里记录的覆盖（diagnostics.fixed_k_angle_override_kj_per_mol_rad2）与本次 config 一致才复用；
不一致就落到重新估算路径（本测试里没有预平衡轨迹 ⟹ 抛「预平衡轨迹不存在」，以此判定没返回旧缓存）。
"""

import json
import types

import pytest

import runabfe


class _Cfg(types.SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def _cached_params(k_override):
    kang = 334.72 if k_override is None else k_override
    params = {
        "receptor_indices": [1, 2, 3],
        "ligand_indices": [10, 11, 12],
        "equilibrium_values": {"r0": 0.6, "thetaA0": 1.5, "thetaB0": 1.5,
                               "phiA0": 0.1, "phiB0": 0.2, "phiC0": 0.3},
        "force_constants": {"kr": 4184.0, "kthetaA": kang, "kthetaB": kang,
                            "kphiA": kang, "kphiB": kang, "kphiC": kang},
        "geometry_convention_version": runabfe.BORESCH_GEOMETRY_CONVENTION_VERSION,
        "real_bond_protocol_version": runabfe.BORESCH_REAL_BOND_PROTOCOL_VERSION,
        "diagnostics": {},
    }
    if k_override is not None:
        params["diagnostics"]["fixed_k_angle_override_kj_per_mol_rad2"] = k_override
    return params


def _run(tmp_path, monkeypatch, cached_k, requested_k):
    (tmp_path / "boresch_simple.json").write_text(json.dumps(_cached_params(cached_k)))
    monkeypatch.setattr(runabfe, "equilibrium_is_done", lambda *a, **k: True)
    monkeypatch.setattr(runabfe, "_adopt_pre_equilibrated_state_or_raise", lambda *a, **k: None)
    monkeypatch.setattr(runabfe, "_checkpoint_probe_simulation", lambda *a, **k: None)
    pipeline = types.SimpleNamespace(pre_equilibration_identity_fingerprint=lambda n: "fp")
    cfg = _Cfg(boresch=True, boresch_source="simple", output=str(tmp_path), reset=False, resume=True,
               boresch_force_constant_mode="openfe_fixed",
               boresch_fixed_k_angle_kj_per_mol_rad2=requested_k)
    return runabfe.resolve_boresch_restraint(cfg, pipeline)


@pytest.mark.parametrize("cached_k", [None, 1000.0])
def test_same_override_reuses_cache(tmp_path, monkeypatch, cached_k):
    params = _run(tmp_path, monkeypatch, cached_k, cached_k)
    assert params["force_constants"]["kthetaA"] == pytest.approx(334.72 if cached_k is None else cached_k)


@pytest.mark.parametrize("cached_k,requested_k", [(None, 1000.0), (1000.0, None), (1000.0, 500.0)])
def test_changed_override_regenerates(tmp_path, monkeypatch, cached_k, requested_k):
    with pytest.raises(RuntimeError, match="预平衡轨迹不存在"):
        _run(tmp_path, monkeypatch, cached_k, requested_k)
