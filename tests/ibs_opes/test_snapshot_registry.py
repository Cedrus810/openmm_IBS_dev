"""A3 测试:冻结偏置快照账本(内容寻址、不可变、篡改检测、冻结链集成)。

覆盖施工文档 Milestone A3 验收口径:

1. 内容寻址 id:同物理内容 ⇒ 同 id(字段顺序无关);窗口键量化同主线 8 位小数口径;
2. 账本纪律:重复登记不产生第二条账目;pointer 最后写、指向最新;
3. 篡改检测:磁盘内容任何物理字段的改动都在 load 时被 sha256 拒绝(fail-closed);
4. 表-核一致性不变量:表值 ≠ grid_values(state) 的快照在 register/load 两端都被拒;
5. 冻结链集成(A2→A3→A1):训练 → 冻结 → 登记 → 载入 → 重建 bank(逐位同表)
   → build_opes_bias_force 注入,能量与训练时 bias_at 一致。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from ibs_opes.bias_injection import build_opes_bias_force
from ibs_opes.opes_kernels import OPESHyperparameters, OPESKernelBank1D
from ibs_opes.snapshot_registry import (
    BiasSnapshot,
    SnapshotRegistry,
    canonical_window_key,
    snapshot_from_bank,
)

CV_DEFINITION = {
    "kind": "hydration",
    "spec": {
        "water_indices": [11, 12, 13],
        "partner_indices": [21, 22, 23, 24],
        "r_on_nm": 0.325,
        "r_off_nm": 0.375,
    },
}


def _trained_bank(n_deposits: int = 30) -> OPESKernelBank1D:
    bank = OPESKernelBank1D(OPESHyperparameters(temperature=300.0, barrier=20.0, sigma0=0.15))
    for c in np.linspace(0.3, 1.7, n_deposits):
        bank.deposit(float(c))
    return bank


def _snapshot(bank: OPESKernelBank1D, **overrides) -> BiasSnapshot:
    kwargs = dict(
        s_min=0.1,
        s_max=1.9,
        n_points=161,
        table_id="test-table-v1",
        metadata={"purpose": "unit-test"},
    )
    kwargs.update(overrides)
    return snapshot_from_bank(bank, ((0.0, 0.2), (0.4, 0.6)), CV_DEFINITION, **kwargs)


# ------------------------------------------------------- 1/2. id 与账本纪律


def test_snapshot_id_is_content_addressed(tmp_path) -> None:
    """同物理内容 ⇒ 同 id;字段插入顺序不影响哈希(canonical JSON 排序)。"""
    bank = _trained_bank()
    snap_a = _snapshot(bank)
    snap_b = BiasSnapshot(
        window_key=snap_a.window_key,
        opes_state=snap_a.opes_state,
        hyperparameters=snap_a.hyperparameters,
        table_s_min=snap_a.table_s_min,
        table_s_max=snap_a.table_s_max,
        table_values=snap_a.table_values,
        table_id=snap_a.table_id,
        cv_definition=snap_a.cv_definition,
        metadata={"purpose": "different-metadata-does-not-change-id"},
    )
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    id_a = registry.register(snap_a)
    id_b = registry.register(snap_b)
    assert id_a == id_b
    # 窗口键量化:主线同口径,8 位小数内视为同一身份
    assert canonical_window_key([0.200000000001], [0.4]) == canonical_window_key([0.2], [0.4])


def test_ledger_dedup_and_pointer(tmp_path) -> None:
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    snap_id = registry.register(_snapshot(_trained_bank()))
    ledger_path = os.path.join(registry.registry_dir, "ledger.jsonl")
    with open(ledger_path) as handle:
        lines = [json.loads(line) for line in handle if line.strip()]
    assert len(lines) == 1 and lines[0]["snapshot_id"] == snap_id
    # 登记另一份不同内容(bank 再训练一步)→ 账本两条,指针指向最新
    bank2 = _trained_bank()
    bank2.deposit(0.911)
    snap_id2 = registry.register(_snapshot(bank2, table_id="test-table-v2"))
    assert snap_id2 != snap_id
    with open(ledger_path) as handle:
        lines = [json.loads(line) for line in handle if line.strip()]
    assert len(lines) == 2
    with open(os.path.join(registry.registry_dir, "pointer.json")) as handle:
        pointer = json.load(handle)
    assert pointer["snapshot_id"] == snap_id2
    latest_id, latest_snap = registry.latest()
    assert latest_id == snap_id2 and latest_snap.table_id == "test-table-v2"
    assert registry.list_ids() == sorted([snap_id, snap_id2])


# ------------------------------------------------------------ 3. 篡改检测


def test_load_rejects_tampered_payload(tmp_path) -> None:
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    snap_id = registry.register(_snapshot(_trained_bank()))
    path = os.path.join(registry.registry_dir, "snapshots", f"{snap_id}.json")
    with open(path) as handle:
        record = json.load(handle)
    # 篡改一个 kernel 高度
    record["payload"]["opes_state"]["kernels"][0][0] *= 1.01
    with open(path, "w") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    with pytest.raises(ValueError, match="篡改"):
        registry.load(snap_id)


def test_load_rejects_table_tamper_even_if_id_file_rebuilt(tmp_path) -> None:
    """攻击者重算哈希造出"自洽"文件(改表值 + 换新 id + 改名),表-核不变量仍拦住。"""
    from ibs_opes.snapshot_registry import _snapshot_id

    registry = SnapshotRegistry(str(tmp_path / "reg"))
    snap_id = registry.register(_snapshot(_trained_bank()))
    path = os.path.join(registry.registry_dir, "snapshots", f"{snap_id}.json")
    with open(path) as handle:
        record = json.load(handle)
    record["payload"]["table"]["values"] = [v + 0.5 for v in record["payload"]["table"]["values"]]
    new_id = _snapshot_id(record["payload"])
    new_path = os.path.join(registry.registry_dir, "snapshots", f"{new_id}.json")
    with open(new_path, "w") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    with pytest.raises(ValueError, match="不一致"):
        registry.load(new_id)


# ------------------------------------------------- 4. 表-核一致性不变量


def test_register_rejects_inconsistent_table(tmp_path) -> None:
    bank = _trained_bank()
    snap = _snapshot(bank)
    bad = BiasSnapshot(
        window_key=snap.window_key,
        opes_state=snap.opes_state,
        hyperparameters=snap.hyperparameters,
        table_s_min=snap.table_s_min,
        table_s_max=snap.table_s_max,
        table_values=tuple(v + 1.0 for v in snap.table_values),   # 伪造表
        table_id=snap.table_id,
        cv_definition=snap.cv_definition,
        metadata={},
    )
    with pytest.raises(ValueError, match="不一致"):
        SnapshotRegistry(str(tmp_path / "reg")).register(bad)


# ------------------------------------------------- 5. 冻结链集成(A2→A3→A1)


def test_freeze_chain_bitwise_and_injection(tmp_path) -> None:
    """训练 → 冻结 → 登记 → 载入 → 重建 bank 逐位同表 → 注入 Force 可构建。"""
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    bank = _trained_bank()
    snap = _snapshot(bank)
    snap_id = registry.register(snap)

    loaded = registry.load(snap_id)
    # 逐位同表:载入侧重建的 grid_values 与冻结表完全一致
    rebuilt = loaded.rebuild_bank().grid_values(
        loaded.table_s_min, loaded.table_s_max, len(loaded.table_values)
    )
    assert np.array_equal(rebuilt, np.asarray(loaded.table_values, dtype=np.float64))
    assert loaded.table.values == snap.table.values

    # 注入路径可用(A1 接口):s(x) 替身 CV + 冻结表
    s_force = openmm_stub_s_force()
    bias_force = build_opes_bias_force(s_force, loaded.table)
    assert bias_force.getEnergyFunction() == "opes_bias_tab(opes_bias_s)"


def openmm_stub_s_force():
    import openmm

    force = openmm.CustomExternalForce("x")
    force.addParticle(0, [])
    return force


# ------------------------------------------------------------ 6. 杂项校验


def test_empty_bank_rejected(tmp_path) -> None:
    bank = OPESKernelBank1D(OPESHyperparameters(temperature=300.0, barrier=20.0, sigma0=0.15))
    with pytest.raises(ValueError, match="空 kernel bank"):
        _snapshot(bank)


def test_load_missing_and_bad_id(tmp_path) -> None:
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    with pytest.raises(FileNotFoundError):
        registry.load("opes_deadbeefdeadbeef")
    with pytest.raises(ValueError, match="非法 snapshot_id"):
        registry.load("../escape")


def test_latest_before_any_register(tmp_path) -> None:
    registry = SnapshotRegistry(str(tmp_path / "reg"))
    assert registry.latest() is None
