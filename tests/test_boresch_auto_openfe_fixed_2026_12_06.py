"""#145 / BORESCH-AUTO-01：openfe_fixed 下 auto（Orb）链不能被 kr 上限全拒。

openfe_fixed 时 `_apply_hybrid_filter` 恒返回 kr = OPENFE_FIXED_KR_KJ_PER_MOL_NM2 = 4184，
大于 `estimate_multiple_anchors_from_trajectory` 的默认 `max_kr=2000`。修前快速验证与
finalize 两处都把候选拒掉（另有按 kr 值去重，kr 为常数时只剩第一个），
`resolve_boresch_restraint` 的 auto 分支随后抛「自动 Boresch 估算失败」。

Orb 上下文、力常数估计、几何判据都打桩；只测候选筛选逻辑。
"""

import numpy as np
import pytest

md = pytest.importorskip("mdtraj")

import abfe_core


def _toy_traj():
    top = md.Topology()
    chain = top.add_chain()
    # 10 个只有 CA 的残基；0/3/6/9 号靠近配体（残基间隔 ≥ 3），其余放远。
    ca_xyz = []
    near = {0: (0.6, 0.0, 0.0), 3: (0.0, 0.6, 0.0), 6: (-0.6, 0.0, 0.0), 9: (0.0, -0.6, 0.0)}
    for i in range(10):
        res = top.add_residue("ALA", chain)
        top.add_atom("CA", md.element.carbon, res)
        ca_xyz.append(near.get(i, (5.0 + i, 5.0, 5.0)))
    lig = top.add_residue("LIG", chain)
    lig_xyz = [(0.0, 0.0, 0.2), (0.2, 0.0, 0.2), (0.0, 0.2, 0.2)]
    for k in range(3):
        top.add_atom(f"C{k}", md.element.carbon, lig)
    xyz0 = np.array(ca_xyz + lig_xyz, dtype=np.float32)
    rng = np.random.default_rng(0)
    xyz = xyz0[None] + rng.normal(scale=0.005, size=(5,) + xyz0.shape).astype(np.float32)
    return md.Trajectory(xyz, top)


def _fixed_ks():
    kang = abfe_core.OPENFE_FIXED_KANGLE_KJ_PER_MOL_RAD2
    return {"kr": abfe_core.OPENFE_FIXED_KR_KJ_PER_MOL_NM2, "kthetaA": kang, "kthetaB": kang,
            "kphiA": kang, "kphiB": kang, "kphiC": kang}


def _stub_estimator(monkeypatch, mode):
    est = object.__new__(abfe_core.OrbBoreschEstimator)
    est.config = {"rmsf_cutoff_nm": 0.5, "boresch_anchor_mode": "openfe",
                  "boresch_force_constant_mode": mode}
    est.T = 300.0
    est.device = "cpu"
    monkeypatch.setattr(abfe_core, "OrbVacuumContext", lambda *a, **k: None)
    est.openfe_ligand_anchor_pool = lambda top, traj, resname: (top.select(f"resname {resname}"), "stub")
    est._validate_boresch_geometry_strict = lambda rec, lig, xyz: (True, "")
    est.openfe_anchor_metrics = lambda rec, lig, traj, k_angle=None, temperature_k=None: (True, "", 0.1, {})
    est._quick_validate = lambda *a, **k: _fixed_ks()
    est._finalize_candidate = lambda cand, traj, ctx, sel, cap: {
        "rec_anchors": cand["rec_anchors"], "lig_anchors": cand["lig_anchors"],
        "res_key": cand["res_key"],
        "eq": {"r0": 0.6, "thetaA0": np.pi / 2, "thetaB0": np.pi / 2},
        "ks": _fixed_ks(),
    }
    est._score_candidate_comprehensive = lambda **kw: (1.0, {})
    return est


def test_openfe_fixed_default_max_kr_returns_multiple_qualified_candidates(monkeypatch):
    est = _stub_estimator(monkeypatch, "openfe_fixed")
    results = est.estimate_multiple_anchors_from_trajectory(
        _toy_traj(), "LIG", n_candidates=3, frame_interval_ps=20.0)
    assert len(results) == 3
    assert all(r["method"] == "finite_combo_v6.5_last5ns" for r in results)
    assert all(r["force_constants"]["kr"] == abfe_core.OPENFE_FIXED_KR_KJ_PER_MOL_NM2 for r in results)


def test_fitted_mode_still_applies_kr_cap(monkeypatch):
    """非 openfe_fixed 档的 kr 上限照旧：快速验证 kr 超限即拒。"""
    est = _stub_estimator(monkeypatch, "fitted")
    results = est.estimate_multiple_anchors_from_trajectory(
        _toy_traj(), "LIG", n_candidates=3, frame_interval_ps=20.0)
    assert results == []
